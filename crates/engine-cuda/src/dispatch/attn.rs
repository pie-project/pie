use crate::kernels_cuda::attn::compressed::pool;
use crate::kernels_cuda::attn::dense;
use crate::kernels_cuda::attn::dense::voxel;
#[cfg(not(feature = "rocm"))]
use crate::kernels_cuda::attn::fa2;
#[cfg(feature = "rocm")]
use crate::kernels_cuda::attn::paged;
use crate::kernels_cuda::attn::{self, index, mla, plan, selected};
use poem_exec::{DispatchAttn, KernelError};
use poem_ir::VoxelSegment;
use poem_ir::{Attn, IndexScore, Operation, StructKind};

use crate::run::{Run, StructSlot};

fn segment(segment: VoxelSegment) -> voxel::Segment {
    match segment {
        VoxelSegment::Clip => voxel::Segment::Lane,
        VoxelSegment::Frames(n) => voxel::Segment::Frames(n),
    }
}

impl DispatchAttn for Run<'_> {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError> {
        self.attention(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    /// Where a capturing lane's rows lie: its reader's, through the fire's
    /// tables (`crate::scores`).
    fn capture_rows(
        &self,
        op: &'static str,
    ) -> Result<crate::kernels_cuda::attn::score::CaptureRows, crate::kernels_cuda::Error> {
        self.bindings()
            .score_rows
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: "this load captures no attention scores, so it laid no row tables"
                    .to_string(),
            })
    }

    pub(super) fn attention(&mut self, op: &Attn) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Attn::ScoreCapture {
                q,
                plan,
                cache,
                head_dim,
                kv_heads,
                q_heads,
                sm_scale,
                observe,
                into,
                ..
            } => {
                let mut q_rows = self.ragged(*q);
                q_rows.data = self.windowed(q_rows.data);
                crate::kernels_cuda::attn::score::capture(
                    self.ctx(),
                    q_rows,
                    self.prefill_plan(*plan),
                    &self.pool(*cache),
                    *head_dim,
                    *kv_heads,
                    *q_heads,
                    *sm_scale,
                    *observe,
                    self.window().span().lane_offset,
                    self.capture_rows("attn.score_capture")?,
                    into.is_none(),
                )
            }
            Attn::ScorePages { .. } => {
                let span = self.window().span();
                crate::kernels_cuda::attn::score::pages(
                    self.ctx(),
                    self.capture_rows("attn.score_pages")?,
                    span.lane_offset,
                    span.lanes,
                )
            }
            Attn::Voxel {
                q,
                k,
                v,
                grid,
                segment: how,
                sm_scale,
                o,
            } => voxel::attention(
                self.ctx(),
                self.tensor(*q),
                self.tensor(*k),
                self.tensor(*v),
                self.tensor(*grid),
                segment(*how),
                *sm_scale,
                &mut self.tensor(*o),
                self.grid_base(*grid, *q),
            ),
            Attn::Plan {
                kv_indptr,
                kv_indices: _,
                last_page_len: _,
                kv_len: _,
                q_heads: _,
                kv_heads: _,
                head_dim: _,
                window: _,
                plan,
            } => {
                let seat = self.planning(*kv_indptr, *plan)?;
                let use_decode = self.plan_as_decode(*plan, seat.shape, seat.window);
                if use_decode {
                    let built = {
                        let fire = self.bindings();
                        #[cfg(not(feature = "rocm"))]
                        let max_grid = fa2::decode_max_grid_size(
                            seat.shape.head_dim,
                            seat.shape.num_q_heads,
                            seat.shape.num_kv_heads,
                            &fire.device,
                        );
                        #[cfg(feature = "rocm")]
                        let max_grid = paged::decode_max_grid_size(
                            seat.shape.num_kv_heads,
                            fire.device.num_sm,
                        );
                        plan::plan_decode(
                            seat.kv_indptr,
                            seat.kv_len,
                            seat.shape,
                            seat.live,
                            seat.window,
                            fire.capture,
                            max_grid,
                            fire.toggles,
                            &fire.device,
                            seat.workspace,
                        )?
                    };
                    if crate::serve::diag::on().plan_trace.is_some() {
                        eprintln!(
                            "[plan-trace] decode capture={} rows={} live={:?} window={:?} grant={:?} info={:?}",
                            self.bindings().capture,
                            seat.rows,
                            seat.live,
                            seat.window,
                            seat.workspace,
                            built.info
                        );
                    }
                    let built = plan::DecodePlan {
                        mask_indptr: self.mask_indptr(),
                        mask_origin: self.mask_origin(),
                        ..built
                    };
                    built.stage(self.ctx())?;
                    self.put(*plan, StructSlot::Decode(built));
                } else {
                    let built = {
                        let fire = self.bindings();
                        let spans = self.mask_indptr();
                        debug_assert_eq!(seat.live.rows, self.total_tokens());
                        match self.declared(*plan) {
                            StructKind::AttnPlan => {
                                let mut built = plan::plan_prefill(
                                    self.qo_indptr_host(),
                                    seat.kv_indptr,
                                    seat.kv_len,
                                    seat.rows,
                                    seat.shape,
                                    seat.live,
                                    seat.window,
                                    true,
                                    fire.capture,
                                    spans,
                                    &fire.device,
                                    fire.toggles,
                                    seat.workspace,
                                )?;
                                built.mask_origin = self.mask_origin();
                                if let Some(wanted) =
                                    crate::serve::diag::on().plan_trace.as_deref()
                                    && (wanted == "all" || wanted == seat.rows.to_string())
                                {
                                    let ints: Vec<i32> = built
                                        .int_upload
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .take(96)
                                        .map(|b| i32::from_le_bytes(*b))
                                        .collect();
                                    eprintln!(
                                        "[plan-trace] capture={} rows={} live={:?} window={:?} grant={:?} info={:?} int_bytes={} float_bytes={} ints[..96]={:?}",
                                        fire.capture,
                                        seat.rows,
                                        seat.live,
                                        seat.window,
                                        seat.workspace,
                                        built.info,
                                        built.int_bytes,
                                        built.float_bytes,
                                        ints
                                    );
                                }
                                built.stage(self.ctx())?;
                                StructSlot::Prefill(built)
                            }
                            other => panic!(
                                "`attn.plan` defines a {other:?}, which is no attention plan kind"
                            ),
                        }
                    };
                    self.put(*plan, built);
                }
                Ok(())
            }
            Attn::Paged {
                q,
                plan,
                selection: Some(selection),
                cache,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                mask: _,
                bias: None,
                floor: None,
                causal: true,
                selected: Some(poem_ir::Blocks { ratio, per_head }),
                rel: None,
                lse: None,
            } => {
                if self.is_decode_plan(*plan) {
                    return selected::attention_decode_selected(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.tensor(*selection),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        *ratio,
                        *per_head,
                        &mut self.tensor(*o),
                    );
                }
                #[cfg(feature = "rocm")]
                if let StructSlot::Prefill(planned) = self.slot(*plan)
                    && attn::prefill_selected_tiled(
                        self.ctx(),
                        self.ragged_q(*q),
                        planned,
                        self.tensor(*selection),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *kv_heads,
                        *sm_scale,
                        *ratio,
                        *per_head,
                        &mut self.tensor(*o),
                    )?
                {
                    return Ok(());
                }
                selected::attention_prefill_selected(
                    self.ctx(),
                    self.ragged_q(*q),
                    self.tensor(*selection),
                    &self.pool_absolute(*cache),
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    *ratio,
                    *per_head,
                    &mut self.tensor(*o),
                )
            }
            Attn::Paged {
                q,
                plan,
                cache,
                bias: Some(bias),
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                mask: _,
                selection: None,
                floor: None,
                causal: true,
                selected: None,
                rel:
                    Some(poem_ir::Relative {
                        extent,
                        log_floor,
                        log_alpha,
                    }),
                lse: None,
            } => {
                let rel = attn::RelBias {
                    bias: self.tensor(*bias),
                    extent: *extent,
                    log_floor: *log_floor,
                    log_alpha: *log_alpha,
                };
                if self.is_decode_plan(*plan) {
                    attn::decode_rel(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.decode_plan(*plan),
                        &self.pool_absolute(*cache),
                        rel,
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                    )
                } else {
                    attn::prefill_rel(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.prefill_plan(*plan),
                        &self.pool_absolute(*cache),
                        rel,
                        *window,
                        *head_dim,
                        *kv_heads,
                        *sm_scale,
                        &mut self.tensor(*o),
                    )
                }
            }
            Attn::Paged {
                q,
                plan,
                cache,
                mask,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                lse: None,
                causal,
                selection: None,
                bias: None,
                floor: None,
                selected: None,
                rel: None,
            } => {
                // Tier-1 `.poem` `attn.paged` dispatch (`kernels/{cuda,rocm}/attn/attn.poem`):
                // - CUDA: dispatches BOTH decode (`decode_gqa_sm80` / FA2 Tensor Core) and
                //   prefill (SM100a tcgen05 / FA2 Tensor Core) across ALL prompt lengths
                //   (`span_rows`), BF16 & E4M3 KV pools, padded live widths, sliding window,
                //   causal & non-causal, and fire-staged custom/tree/wide masks.
                // - ROCm: unchanged (`is_decode_plan || span_rows <= 16` over BF16 pools).
                let mask_supported = match *mask {
                    None => true,
                    Some(m) => self.is_port_value(m),
                };
                #[cfg(feature = "rocm")]
                let use_poem_paged = {
                    let span_rows = self.window().span().rows;
                    self.is_decode_plan(*plan) || (span_rows > 0 && span_rows <= 16)
                };
                #[cfg(not(feature = "rocm"))]
                let use_poem_paged = true;
                if mask_supported
                    && use_poem_paged
                    && let Some(packs) = self.loaded_packs()
                    && packs.has_attn_paged()
                {
                    let pool = self.pool_absolute(*cache);
                    let q_t = self.tensor(*q);
                    #[cfg(feature = "rocm")]
                    let pool_ok = pool.keys.dtype == dtype::Dtype::Bf16
                        && pool.values.dtype == dtype::Dtype::Bf16
                        && pool.live == [0, 0];
                    #[cfg(not(feature = "rocm"))]
                    let pool_ok = attn::kv::native_bf16(&pool) || attn::kv::native_e4m3(&pool);
                    let k_bpe = pool.keys.dtype.bits().div_ceil(8).max(1);
                    let v_bpe = pool.values.dtype.bits().div_ceil(8).max(1);
                    if pool_ok
                        && q_t.dtype == dtype::Dtype::Bf16
                        && *head_dim > 0
                        && q_t.width.is_multiple_of(*head_dim)
                        && let (Ok(k_stride), Ok(v_stride)) = (
                            u32::try_from(pool.page_stride[0] / k_bpe),
                            u32::try_from(pool.page_stride[1] / v_bpe),
                        )
                    {
                        let q_heads = q_t.width / *head_dim;
                        let span = self.window().span();
                        let live_rows = if span.rows > 0 { span.rows } else { q_t.rows };
                        let max_lanes = self
                            .fire_lanes()
                            .max(span.lanes)
                            .max(self.window_bucket_rows(live_rows))
                            .max(1);
                        let mask_bits_ptr = self
                            .applied_masks(*mask)
                            .or_else(|| (!*causal).then(|| self.maybe_mask_bits()).flatten())
                            .map_or(0, |t| t.ptr);
                        let is_decode = self.is_decode_plan(*plan);
                        let hnd_layout = pool.layout != 0;
                        #[cfg(feature = "rocm")]
                        let chunk_floor_tokens = self.ctx().tuning().decode_chunk_floor_tokens();
                        #[cfg(not(feature = "rocm"))]
                        let chunk_floor_tokens = 0u32;
                        let mask_ready = mask_bits_ptr == 0
                            || (self.mask_indptr().is_some()
                                && (!is_decode || self.mask_origin().is_some()));
                        let has_mask = mask_bits_ptr != 0 && mask_ready;
                        if mask_ready {
                            let call = poem_ir::BoundCall {
                                symbol: "attn.paged".to_owned(),
                                alt: 0,
                                ins: vec![Some(*q), Some(*cache), None].into(),
                                outs: vec![Some(*o), None].into(),
                                attrs: vec![
                                    poem_ir::BoundAttr::U32(*head_dim),
                                    poem_ir::BoundAttr::U32(q_heads),
                                    poem_ir::BoundAttr::U32(*kv_heads),
                                    poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                                    poem_ir::BoundAttr::Bool(*causal),
                                    poem_ir::BoundAttr::F32(*sm_scale),
                                    poem_ir::BoundAttr::F32(0.0),
                                    poem_ir::BoundAttr::U32(max_lanes),
                                    poem_ir::BoundAttr::U32(k_stride),
                                    poem_ir::BoundAttr::U32(v_stride),
                                    poem_ir::BoundAttr::Bool(is_decode),
                                    poem_ir::BoundAttr::Bool(hnd_layout),
                                    poem_ir::BoundAttr::Bool(has_mask),
                                    poem_ir::BoundAttr::U32(chunk_floor_tokens),
                                ]
                                .into(),
                            };
                            match packs.try_dispatch_attn_paged(
                                self,
                                &call,
                                *cache,
                                live_rows,
                                mask_bits_ptr,
                            ) {
                                Ok(true) => return Ok(()),
                                Ok(false) => {}
                                Err(e) => {
                                    return Err(crate::kernels_cuda::Error::Backend {
                                        op: "attn.paged",
                                        detail: format!("{e}"),
                                    });
                                }
                            }
                        }
                    }
                }
                if self.is_decode_plan(*plan) {
                    return attn::decode(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.decode_plan(*plan),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                        self.applied_masks(*mask),
                    );
                }
                if !*causal && mask.is_none() {
                    return attn::masked(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.prefill_plan(*plan),
                        self.mask_bits(),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                    );
                }
                match self.applied_masks(*mask) {
                    Some(bits) => attn::masked(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.prefill_plan(*plan),
                        bits,
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                    ),
                    None => attn::prefill(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.prefill_plan(*plan),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *kv_heads,
                        *sm_scale,
                        &mut self.tensor(*o),
                    ),
                }
            }
            Attn::Dense {
                q,
                k,
                v,
                segments,
                head_dim,
                sm_scale,
                o,
            } => dense::bidirectional(
                self.ctx(),
                self.tensor(*q),
                self.tensor(*k),
                self.tensor(*v),
                self.tensor(*segments),
                *head_dim,
                *sm_scale,
                &mut self.tensor(*o),
            ),
            Attn::Paged {
                q,
                plan,
                cache,
                mask,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                lse: Some(lse),
                floor,
                causal,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
            } => {
                #[cfg(not(feature = "rocm"))]
                {
                    let mask_supported = match *mask {
                        None => true,
                        Some(m) => self.is_port_value(m),
                    };
                    let floor_ok =
                        floor.is_none() || !self.ctx().tuning().compressed_replay();
                    if mask_supported
                        && floor_ok
                        && let Some(packs) = self.loaded_packs()
                        && packs.has_attn_paged()
                    {
                        let pool = self.pool_absolute(*cache);
                        let q_t = self.tensor(*q);
                        let pool_ok =
                            attn::kv::native_bf16(&pool) || attn::kv::native_e4m3(&pool);
                        let k_bpe = pool.keys.dtype.bits().div_ceil(8).max(1);
                        let v_bpe = pool.values.dtype.bits().div_ceil(8).max(1);
                        if pool_ok
                            && q_t.dtype == dtype::Dtype::Bf16
                            && *head_dim > 0
                            && q_t.width.is_multiple_of(*head_dim)
                            && let (Ok(k_stride), Ok(v_stride)) = (
                                u32::try_from(pool.page_stride[0] / k_bpe),
                                u32::try_from(pool.page_stride[1] / v_bpe),
                            )
                        {
                            let q_heads = q_t.width / *head_dim;
                            let span = self.window().span();
                            let live_rows = if span.rows > 0 { span.rows } else { q_t.rows };
                            let max_lanes = self
                                .fire_lanes()
                                .max(span.lanes)
                                .max(self.window_bucket_rows(live_rows))
                                .max(1);
                            let mask_bits_ptr = self
                                .applied_masks(*mask)
                                .or_else(|| (!*causal).then(|| self.maybe_mask_bits()).flatten())
                                .map_or(0, |t| t.ptr);
                            let is_decode = self.is_decode_plan(*plan);
                            let hnd_layout = pool.layout != 0;
                            let mask_ready = mask_bits_ptr == 0
                                || (self.mask_indptr().is_some()
                                    && (!is_decode || self.mask_origin().is_some()));
                            let has_mask = mask_bits_ptr != 0 && mask_ready;
                            if mask_ready {
                                let call = poem_ir::BoundCall {
                                    symbol: "attn.paged".to_owned(),
                                    alt: 0,
                                    ins: vec![Some(*q), Some(*cache), None].into(),
                                    outs: vec![Some(*o), Some(*lse)].into(),
                                    attrs: vec![
                                        poem_ir::BoundAttr::U32(*head_dim),
                                        poem_ir::BoundAttr::U32(q_heads),
                                        poem_ir::BoundAttr::U32(*kv_heads),
                                        poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                                        poem_ir::BoundAttr::Bool(*causal),
                                        poem_ir::BoundAttr::F32(*sm_scale),
                                        poem_ir::BoundAttr::F32(0.0),
                                        poem_ir::BoundAttr::U32(max_lanes),
                                        poem_ir::BoundAttr::U32(k_stride),
                                        poem_ir::BoundAttr::U32(v_stride),
                                        poem_ir::BoundAttr::Bool(is_decode),
                                        poem_ir::BoundAttr::Bool(hnd_layout),
                                        poem_ir::BoundAttr::Bool(has_mask),
                                        poem_ir::BoundAttr::U32(0),
                                    ]
                                    .into(),
                                };
                                match packs.try_dispatch_attn_paged(
                                    self,
                                    &call,
                                    *cache,
                                    live_rows,
                                    mask_bits_ptr,
                                ) {
                                    Ok(true) => return Ok(()),
                                    Ok(false) => {}
                                    Err(e) => {
                                        return Err(crate::kernels_cuda::Error::Backend {
                                            op: "attn.paged",
                                            detail: format!("{e}"),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                if self.is_decode_plan(*plan) {
                    return attn::decode_lse(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.decode_plan(*plan),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                        &mut self.tensor(*lse),
                        self.applied_masks(*mask),
                    );
                }
                if !*causal && mask.is_none() {
                    return attn::masked_lse(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.prefill_plan(*plan),
                        self.mask_bits(),
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                        &mut self.tensor(*lse),
                    );
                }
                if let Some(bits) = self.applied_masks(*mask) {
                    return attn::masked_lse(
                        self.ctx(),
                        self.ragged_q(*q),
                        self.prefill_plan(*plan),
                        bits,
                        &self.pool_absolute(*cache),
                        *window,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                        &mut self.tensor(*lse),
                    );
                }
                if floor.is_some() && self.ctx().tuning().compressed_replay() {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: "attn.paged",
                        detail: "the window is held above a replay floor, which only the fused \
                                 `fused.pool_attention` reads"
                            .to_string(),
                    });
                }
                if attn::compressed::decode::ds_rows(&self.pool(*cache)) {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: "attn.paged",
                        detail: "the cache holds DeepSeek's quantized rows, which only the fused \
                                 `fused.pool_attention` and `fused.lse_sink` read"
                            .to_string(),
                    });
                }
                attn::prefill_lse(
                    self.ctx(),
                    self.ragged_q(*q),
                    self.prefill_plan(*plan),
                    &self.pool_absolute(*cache),
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    &mut self.tensor(*o),
                    &mut self.tensor(*lse),
                )
            }
            Attn::KvAppend {
                k,
                v: Some(v),
                cache,
                write_page,
                write_offset,
            } => attn::kv_append(
                self.ctx(),
                self.ragged_lanes(*k),
                self.tensor(*v),
                &self.pool(*cache),
                self.tensor(*write_page),
                self.tensor(*write_offset),
            ),
            Attn::KvAppend {
                k: plane,
                v: None,
                cache,
                write_page,
                write_offset,
            } => {
                let pool = self.pool(*cache);
                if attn::compressed::decode::ds_rows(&pool) {
                    // DeepSeek's quantized rows, quantized on the way in.
                    attn::compressed::kv_fp8::append(
                        self.ctx(),
                        self.ragged_lanes(*plane).data,
                        &pool,
                        self.tensor(*write_page),
                        self.tensor(*write_offset),
                    )
                } else {
                    attn::kv_append_shared(
                        self.ctx(),
                        self.ragged_lanes(*plane),
                        &pool,
                        self.tensor(*write_page),
                        self.tensor(*write_offset),
                    )
                }
            }
            Attn::MlaPlan {
                kv_indptr,
                kv_indices: _,
                last_page_len: _,
                kv_len: _,
                heads: _,
                kv_lora_rank: _,
                plan,
            } => {
                let built = {
                    let fire = self.bindings();
                    let seat = self.planning(*kv_indptr, *plan)?;
                    plan::plan_mla(
                        self.qo_indptr_host(),
                        seat.kv_indptr,
                        seat.kv_len,
                        seat.rows,
                        seat.shape.num_requests,
                        seat.live,
                        seat.shape.num_q_heads,
                        seat.shape.head_dim,
                        self.multi_token(),
                        &fire.device,
                        seat.workspace,
                    )?
                };
                // Only the dense FA2 arms read the plan off the card; a trunk
                // whose MLA reads are all selected (the sparse or naive
                // kernels) leaves its upload (some 600 KB a fire) unstaged.
                // A prefill fused for the expanded arm falls back to the FA2
                // one below `kernel.mla.expanded_from` rows, so it reads too.
                let read = self.nodes().iter().any(|node| {
                    let Operation::Attn(op) = &node.op else {
                        return false;
                    };
                    matches!(
                        op,
                        Attn::MlaPaged { plan: read, selection: None, .. }
                        if read == plan
                    )
                });
                if read {
                    built.stage(self.ctx())?;
                }
                self.put(*plan, StructSlot::Mla(built));
                Ok(())
            }
            Attn::MlaAbsorbQ {
                q_nope,
                kv_b,
                heads,
                kv_lora_rank,
                nope_dim,
                v_head_dim,
                q_latent,
            } => mla::absorb_q(
                self.ctx(),
                self.tensor(*q_nope),
                self.dense_or_decoded(
                    "attn.mla_absorb_q",
                    *kv_b,
                    heads * (nope_dim + v_head_dim),
                    *kv_lora_rank,
                )?,
                *heads,
                *kv_lora_rank,
                *nope_dim,
                *v_head_dim,
                &mut self.tensor(*q_latent),
            ),
            Attn::MlaAbsorbOut {
                latent,
                kv_b,
                heads,
                kv_lora_rank,
                v_head_dim,
                nope_dim,
                o,
            } => mla::absorb_out(
                self.ctx(),
                self.tensor(*latent),
                self.dense_or_decoded(
                    "attn.mla_absorb_out",
                    *kv_b,
                    heads * (nope_dim + v_head_dim),
                    *kv_lora_rank,
                )?,
                *heads,
                *kv_lora_rank,
                *v_head_dim,
                *nope_dim,
                &mut self.tensor(*o),
            ),
            Attn::MlaKvAppend {
                kv_c,
                k_pe,
                cache,
                write_page,
                write_offset,
            } => mla::kv_append(
                self.ctx(),
                self.ragged(*kv_c),
                self.tensor(*k_pe),
                &self.pool(*cache),
                self.tensor(*write_page),
                self.tensor(*write_offset),
            ),
            Attn::MlaPaged {
                q,
                plan,
                q_pe,
                cache,
                window,
                heads,
                kv_lora_rank,
                sm_scale,
                o,
                lse,
                selection: None,
            } => {
                if self.is_step_window() {
                    mla::attention_decode(
                        self.ctx(),
                        self.ragged(*q),
                        self.mla_plan(*plan),
                        self.tensor(*q_pe),
                        &self.pool(*cache),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        *window,
                        &mut self.tensor(*o),
                        lse.map(|lse| self.tensor(lse)).as_mut(),
                    )
                } else {
                    mla::attention_prefill(
                        self.ctx(),
                        self.ragged(*q),
                        self.mla_plan(*plan),
                        self.tensor(*q_pe),
                        &self.pool(*cache),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        *window,
                        &mut self.tensor(*o),
                        lse.map(|lse| self.tensor(lse)).as_mut(),
                    )
                }
            }
            Attn::MlaPaged {
                q,
                plan,
                q_pe,
                selection: Some(selection),
                cache,
                heads,
                kv_lora_rank,
                sm_scale,
                o,
                lse,
                window: None,
            } => {
                if self.is_step_window() {
                    mla::attention_decode_selected(
                        self.ctx(),
                        self.ragged_lanes(*q),
                        self.mla_plan(*plan),
                        self.tensor(*q_pe),
                        self.tensor(*selection),
                        &self.pool(*cache),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        &mut self.tensor(*o),
                        lse.map(|lse| self.tensor(lse)).as_mut(),
                    )
                } else {
                    mla::attention_prefill_selected(
                        self.ctx(),
                        self.ragged_lanes(*q),
                        self.mla_plan(*plan),
                        self.tensor(*q_pe),
                        self.tensor(*selection),
                        &self.pool(*cache),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        &mut self.tensor(*o),
                        lse.map(|lse| self.tensor(lse)).as_mut(),
                    )
                }
            }
            Attn::ReplayFloor {
                positions,
                state,
                mark,
                floor,
            } => crate::kernels_cuda::attn::kv_window::floor(
                self.ctx(),
                self.ragged_lanes(*positions),
                &self.recurrent_absolute(*state),
                *mark,
                &mut self.tensor(*floor),
            ),
            Attn::KvEnds {
                request_of_token,
                cache,
                ends,
            } => {
                // Each row's request against the whole fire's tables, as
                // the window that reads these ends does.
                let pool = self
                    .pool_whole(*cache)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.kv_ends",
                        detail: "a cache over gathered seats".to_string(),
                    })?;
                crate::kernels_cuda::attn::kv_window::kv_ends(
                    self.ctx(),
                    self.tensor(*request_of_token),
                    &pool,
                    &mut self.tensor(*ends),
                )
            }
            Attn::WindowSink {
                q,
                positions,
                request_of_token,
                cache,
                sink,
                window,
                head_dim,
                sm_scale,
                o,
            } => {
                const OP: &str = "attn.window_sink";
                // Each row reads its request's pages against the whole
                // fire's tables, as DeepSeek's fused decode does.
                let pool = self
                    .pool_whole(*cache)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: "a window over gathered seats".to_string(),
                    })?;
                let q = self.tensor(*q);
                crate::kernels_cuda::attn::compressed::decode::decode(
                    self.ctx(),
                    q,
                    self.tensor(*positions),
                    self.tensor(*request_of_token),
                    None,
                    &pool,
                    *window,
                    None,
                    self.tensor(*sink),
                    q.width / (*head_dim).max(1),
                    *head_dim,
                    *sm_scale,
                    None,
                    &mut self.tensor(*o),
                )
            }
            Attn::IndexTopk {
                q,
                weights,
                keys,
                heads,
                head_dim,
                top_k,
                ratio,
                score: IndexScore::Pooled,
                selection,
            } => index::topk(
                self.ctx(),
                self.ragged_lanes(*q),
                weights.map(|w| self.tensor(w)),
                &self.pool(*keys),
                *heads,
                *head_dim,
                *top_k,
                *ratio,
                &mut self.tensor(*selection),
            ),
            Attn::IndexTopk {
                q,
                weights,
                keys,
                heads,
                head_dim,
                top_k,
                ratio,
                score: IndexScore::PooledTokens,
                selection,
            } => index::topk_tokens(
                self.ctx(),
                self.ragged_lanes(*q),
                weights.map(|w| self.tensor(w)),
                &self.pool(*keys),
                *heads,
                *head_dim,
                *top_k,
                *ratio,
                &mut self.tensor(*selection),
            ),
            Attn::IndexTopk {
                q,
                weights,
                keys,
                heads,
                head_dim,
                top_k,
                ratio,
                score: IndexScore::BlockMax,
                selection,
            } => {
                if weights.is_some() {
                    return Err(crate::kernels_cuda::Error::Unsupported {
                        op: "attn.index_topk",
                    });
                }
                index::topk_block_max(
                    self.ctx(),
                    self.ragged_lanes(*q),
                    &self.pool(*keys),
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    &mut self.tensor(*selection),
                )
            }
            Attn::IndexKvAppend {
                k,
                keys,
                write_page,
                write_offset,
            } => index::kv_append(
                self.ctx(),
                self.ragged(*k),
                &self.pool(*keys),
                self.tensor(*write_page),
                self.tensor(*write_offset),
            ),
            Attn::IndexBlockMean {
                boundary_pos,
                boundary_req,
                keys,
                head_dim,
                ratio,
                entries,
            } => pool::block_mean(
                self.ctx(),
                self.tensor(*boundary_pos),
                self.tensor(*boundary_req),
                &self.pool(*keys),
                *head_dim,
                *ratio,
                &mut self.tensor(*entries),
            ),
            Attn::PoolBoundary {
                positions,
                row_valid,
                ratio,
                boundary_pos,
                boundary_req,
                boundary_rope,
            } => {
                if self.is_step_window() {
                    pool::boundary_decode(
                        self.ctx(),
                        self.tensor(*positions),
                        self.tensor(*row_valid),
                        *ratio,
                        &mut self.tensor(*boundary_pos),
                        &mut self.tensor(*boundary_req),
                        &mut self.tensor(*boundary_rope),
                    )
                } else {
                    pool::boundary_prefill(
                        self.ctx(),
                        self.ragged(*positions),
                        self.tensor(*row_valid),
                        *ratio,
                        &mut self.tensor(*boundary_pos),
                        &mut self.tensor(*boundary_req),
                        &mut self.tensor(*boundary_rope),
                    )
                }
            }
            Attn::PoolGather {
                boundary_pos,
                boundary_req,
                pages,
                ape,
                head_dim,
                ratio,
                entries,
            } => {
                let slabs = self.slabs(*pages);
                pool::gather(
                    self.ctx(),
                    self.tensor(*boundary_pos),
                    self.tensor(*boundary_req),
                    &self.pool(*pages),
                    *head_dim,
                    *ratio,
                    slabs.state_kv,
                    slabs.state_score,
                    slabs.stride,
                    ape.map_or(slabs.ape, |id| self.tensor(id)),
                    &mut self.tensor(*entries),
                )
            }
            Attn::PoolStateWrite {
                kv,
                score,
                pages,
                write_page,
                write_offset,
                head_dim,
                ratio,
            } => {
                let slabs = self.slabs(*pages);
                pool::state_write(
                    self.ctx(),
                    self.tensor(*kv),
                    self.tensor(*score),
                    &self.pool(*pages),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                    *head_dim,
                    *ratio,
                    slabs.state_kv,
                    slabs.state_score,
                    slabs.stride,
                )
            }
            Attn::PoolKvAppend {
                entries,
                boundary_pos,
                boundary_req,
                pool: into,
                write_page,
                write_offset,
            } => {
                let into = self.pool(*into);
                if attn::compressed::decode::ds_rows(&into) {
                    attn::compressed::kv_fp8::store_entries(
                        self.ctx(),
                        self.tensor(*entries),
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        &into,
                    )
                } else if attn::index::fp4_keys(&into) {
                    // DeepSeek-V4.1's FP4 index keys, quantized on the way in.
                    attn::index::store_fp4(
                        self.ctx(),
                        self.tensor(*entries),
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        &into,
                    )
                } else {
                    pool::kv_append(
                        self.ctx(),
                        self.tensor(*entries),
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        &into,
                        self.tensor(*write_page),
                        self.tensor(*write_offset),
                    )
                }
            }
            Attn::PoolLse {
                q,
                positions,
                request_of_token,
                entries,
                ratio,
                heads,
                head_dim,
                sm_scale,
                o,
                lse,
                selection: None,
                top_k: None,
            } => pool::attention_lse(
                self.ctx(),
                self.tensor(*q),
                self.tensor(*positions),
                self.tensor(*request_of_token),
                &self.pool(*entries),
                *ratio,
                *heads,
                *head_dim,
                *sm_scale,
                &mut self.tensor(*o),
                &mut self.tensor(*lse),
            ),
            Attn::PoolLse {
                q,
                positions,
                request_of_token,
                selection: Some(selection),
                entries,
                ratio,
                top_k: Some(top_k),
                heads,
                head_dim,
                sm_scale,
                o,
                lse,
            } => pool::attention_lse_selected(
                self.ctx(),
                self.tensor(*q),
                self.tensor(*positions),
                self.tensor(*request_of_token),
                self.tensor(*selection),
                &self.pool(*entries),
                *ratio,
                *top_k,
                *heads,
                *head_dim,
                *sm_scale,
                &mut self.tensor(*o),
                &mut self.tensor(*lse),
            ),
            Attn::Ragged {
                q,
                k,
                v,
                q_indptr,
                kv_indptr,
                head_dim,
                kv_heads: _,
                sm_scale,
                mask,
                o,
            } => {
                if self.run_index() > 0 {
                    return Ok(());
                }
                let packing = |id: poem_ir::ValueId| match self.values()[id.0 as usize].def {
                    poem_ir::Def::Input(poem_ir::RuntimeInput::Geometry {
                        kind: poem_ir::GeomKind::GroupIndptr { select },
                        ..
                    }) => Some(select),
                    _ => None,
                };
                let stated = packing(*q_indptr)
                    .zip(packing(*kv_indptr))
                    .and_then(|(q, kv)| self.group_mask(q, kv));
                let mask = match (mask, stated) {
                    (poem_ir::RaggedMask::Stated, Some(stated)) => {
                        crate::kernels_cuda::attn::ragged::RaggedMask::Custom {
                            bits: stated.bits,
                            indptr: stated.indptr,
                        }
                    }
                    (
                        poem_ir::RaggedMask::None
                        | poem_ir::RaggedMask::GroupBlockDiagonal
                        | poem_ir::RaggedMask::Stated,
                        None,
                    ) => crate::kernels_cuda::attn::ragged::RaggedMask::None,
                    (
                        poem_ir::RaggedMask::None | poem_ir::RaggedMask::GroupBlockDiagonal,
                        Some(_),
                    ) => {
                        return Err(crate::kernels_cuda::Error::Backend {
                            op: "attn.ragged",
                            detail: STATED_ONLY.to_string(),
                        });
                    }
                    (poem_ir::RaggedMask::RelativeBias { .. }, Some(_)) => {
                        return Err(crate::kernels_cuda::Error::Backend {
                            op: "attn.ragged",
                            detail: "a lane states an attention mask over an attention the \
                                  model already biases (a relative bias); the two do not \
                                  compose"
                                .to_string(),
                        });
                    }
                    (poem_ir::RaggedMask::RelativeBias { table, max_len }, None) => {
                        crate::kernels_cuda::attn::ragged::RaggedMask::RelativeBias {
                            table: self.tensor(*table),
                            max_len: *max_len,
                        }
                    }
                };
                crate::kernels_cuda::attn::ragged::ragged(
                    self.ctx(),
                    self.fire_wide(*q),
                    self.fire_wide(*k),
                    self.fire_wide(*v),
                    self.fire_wide(*q_indptr),
                    self.fire_wide(*kv_indptr),
                    *head_dim,
                    *sm_scale,
                    mask,
                    &mut self.fire_wide(*o),
                )
            }
            // A selection, a window, a relative bias and a mask no kernel here
            // combines.
            Attn::Paged { .. }
            | Attn::MlaPaged { .. }
            | Attn::PoolLse { .. }
            | Attn::PagedReadout { .. } => Err(crate::kernels_cuda::Error::Unsupported {
                op: poem_ir::Operands::name(op),
            }),
        }
    }
}

impl Run<'_> {
    /// The fire's mask bits an attention applies, where its op reads them
    /// (the plan binds each request's offset and word).
    pub(crate) fn applied_masks(
        &self,
        mask: Option<poem_ir::ValueId>,
    ) -> Option<crate::kernels_cuda::Tensor> {
        mask.map(|mask| self.tensor(mask))
    }

    pub(crate) fn dense_or_decoded(
        &self,
        op: &'static str,
        w: poem_ir::ValueId,
        n: u32,
        k: u32,
    ) -> Result<crate::kernels_cuda::Tensor, crate::kernels_cuda::Error> {
        match self.maybe_planes(w) {
            #[cfg(not(feature = "rocm"))]
            Some((codes, ..)) if codes.dtype == poem_ir::Dtype::E4m3tensor => {
                Err(crate::kernels_cuda::Error::Backend {
                    op,
                    detail: "a per-tensor e4m3 plane is read by the n-gram gather alone"
                        .to_string(),
                })
            }
            #[cfg(not(feature = "rocm"))]
            Some((codes, scales, biases)) if codes.dtype == poem_ir::Dtype::Nvfp4 => {
                crate::kernels_cuda::linear::dequant::nvfp4_plane(
                    self.ctx(),
                    op,
                    codes,
                    scales,
                    super::linear::tensor_scales(op, biases)?,
                    n,
                    k,
                    crate::kernels_cuda::linear::moe::GroupSeat::RESIDENT,
                )
            }
            #[cfg(not(feature = "rocm"))]
            Some((codes, scales, biases)) => crate::kernels_cuda::linear::dequant::decoded_plane(
                self.ctx(),
                op,
                codes,
                scales,
                crate::kernels_cuda::linear::affine::OffsetKind::Post,
                biases,
                poem_ir::Dtype::Bf16,
                n,
                k,
                crate::kernels_cuda::linear::moe::GroupSeat::RESIDENT,
            ),
            #[cfg(feature = "rocm")]
            Some((codes, scales, biases)) => crate::kernels_cuda::linear::dequant::decoded_plane(
                self.ctx(),
                op,
                codes,
                scales,
                crate::kernels_cuda::linear::affine::OffsetKind::Post,
                biases,
                poem_ir::Dtype::Bf16,
                n,
                k,
            ),
            None => Ok(self.tensor(w)),
        }
    }
}

/// Why a lane's mask over an attention its model does not state one on
/// (`RaggedMask::Stated`) is refused.
const STATED_ONLY: &str = "a lane states an attention mask over an attention its model states \
                           none on: only an attention the model text spells \
                           `stated_group_mask()` reads a lane's mask";
