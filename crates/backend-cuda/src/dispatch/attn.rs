use crate::kernels_cuda::attn::compressed::pool;
#[cfg(feature = "rocm")]
use crate::kernels_cuda::attn::dense;
#[cfg(not(feature = "rocm"))]
use crate::kernels_cuda::attn::fa2;
#[cfg(feature = "rocm")]
use crate::kernels_cuda::attn::paged;
use crate::kernels_cuda::attn::{self, index, mla, plan, selected};
use poem_exec::{DispatchAttn, KernelError};
use poem_ir::{Attn, IndexScore, Operation, StructKind};

use crate::run::{Run, StructSlot};

impl DispatchAttn for Run<'_> {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError> {
        self.attention(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    #[cfg(feature = "device")]
    fn try_attn_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        meta: crate::plugins::PrimitiveMeta,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let Some(packs) = self.loaded_packs() else {
            return Ok(false);
        };
        if !packs.has_primitive(op) {
            return Ok(false);
        }
        let call = poem_ir::BoundCall {
            symbol: op.to_owned(),
            alt: 0,
            ins: ins.into(),
            outs: outs.into(),
            attrs: attrs.into(),
        };
        self.try_attn_call(op, &call, meta)
    }

    /// `call` (an op's [`super::pack_call`]) on the loaded pack; `Ok(false)`
    /// where none takes it.
    #[cfg(feature = "device")]
    fn try_attn_call(
        &mut self,
        op: &'static str,
        call: &poem_ir::BoundCall,
        meta: crate::plugins::PrimitiveMeta,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let Some(packs) = self.loaded_packs() else {
            return Ok(false);
        };
        if !packs.has_primitive(op) {
            return Ok(false);
        }
        packs.try_dispatch_primitive(self, call, meta).map_err(|e| {
            crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    /// Where a capturing lane's rows lie: its reader's, through the fire's
    /// tables (`crate::scores`).
    pub(crate) fn capture_rows(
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

    /// Whether an attention's rows or its cache are f32, which the matrix
    /// cores' kernels do not read.
    fn attends_f32(&self, q: poem_ir::ValueId, cache: poem_ir::ValueId) -> bool {
        self.tensor(q).dtype == dtype::Dtype::F32 || attn::kv::native_f32(&self.pool(cache))
    }

    /// An `attn.paged` of any form over f32 rows or an f32 cache
    /// (`attn/paged_plain`).
    #[cfg_attr(not(feature = "device"), allow(unused_variables))]
    fn paged_plain(&mut self, op: &Attn) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "attn.paged";
        let Attn::Paged {
            q,
            plan,
            cache,
            mask,
            selection,
            bias,
            floor,
            ceiling,
            window,
            head_dim,
            kv_heads,
            causal,
            ahead,
            sm_scale,
            selected,
            rel,
            o,
            lse,
        } = op
        else {
            return Err(crate::kernels_cuda::Error::Unsupported { op: OP });
        };
        #[cfg(feature = "device")]
        {
            let rows = self.tensor(*q);
            let span = self.window().span();
            let live_rows = if !self.attends_a_row_a_lane(*q) && span.rows > 0 {
                span.rows
            } else {
                rows.rows
            };
            let mask_bits_ptr = self
                .applied_masks(*mask)
                .or_else(|| (!*causal).then(|| self.maybe_mask_bits()).flatten())
                .map_or(0, |t| t.ptr);
            let mask_ready = mask_bits_ptr == 0
                || (self.mask_indptr().is_some()
                    && (!self.is_decode_plan(*plan) || self.mask_origin().is_some()));
            let picks = match (selection, selected) {
                (Some(selection), Some(blocks)) => {
                    let runs = if blocks.per_head { *kv_heads } else { 1 };
                    self.tensor(*selection).width / runs.max(1)
                }
                _ => 0,
            };
            let int = |n: u32| poem_ir::BoundAttr::I32(i32::try_from(n).unwrap_or(i32::MAX));
            if mask_ready
                && self.try_attn_primitive(
                    "attn.paged_plain",
                    vec![Some(*q), Some(*cache), *ceiling, *floor, *selection, *bias],
                    vec![Some(*o), *lse],
                    vec![
                        poem_ir::BoundAttr::U32(*head_dim),
                        poem_ir::BoundAttr::U32(*kv_heads),
                        poem_ir::BoundAttr::F32(*sm_scale),
                        int(window.unwrap_or(0)),
                        int(u32::from(*causal)),
                        ahead.map_or(poem_ir::BoundAttr::I32(-1), int),
                        int(picks),
                        int(selected.map_or(1, |blocks| blocks.ratio)),
                        int(selected.map_or(0, |blocks| u32::from(blocks.per_head))),
                        int(rel.map_or(0, |rel| rel.extent)),
                        int(rel.map_or(0, |rel| rel.log_floor)),
                        poem_ir::BoundAttr::F32(rel.map_or(0.0, |rel| rel.log_alpha)),
                    ],
                    crate::plugins::PrimitiveMeta {
                        kv_cache: Some(*cache),
                        live_rows,
                        mask_bits_ptr,
                        ..Default::default()
                    },
                )?
            {
                return Ok(());
            }
        }
        Err(crate::kernels_cuda::Error::DtypeUnsupported {
            op: OP,
            dtype: self.tensor(*q).dtype,
        })
    }

    pub(super) fn attention(&mut self, op: &Attn) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Attn::Paged { q, cache, .. } if self.attends_f32(*q, *cache) => self.paged_plain(op),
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
                // (a head width no host plan is cut for has none to match)
                if let StructSlot::Prefill(plan) = self.slot(*plan) {
                    plan.accepts("attn.score_capture", *head_dim, Some(*kv_heads), None)?;
                }
                crate::kernels_cuda::attn::score::capture(
                    self.ctx(),
                    q_rows,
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
            } => {
                #[cfg(feature = "device")]
                {
                    let q_t = self.tensor(*q);
                    let k_t = self.tensor(*k);
                    let v_t = self.tensor(*v);
                    let o_t = self.tensor(*o);
                    let g_t = self.tensor(*grid);
                    let seg_frames = how.code();
                    let aligned16 = [q_t.ptr, k_t.ptr, v_t.ptr, o_t.ptr]
                        .iter()
                        .all(|p| p.is_multiple_of(16));
                    if let Some(seg_frames) = seg_frames
                        && g_t.dtype == dtype::Dtype::I32
                        && g_t.width == 4
                        && g_t.rows > 0
                        && self.try_attn_primitive(
                            "attn.voxel",
                            vec![Some(*q), Some(*k), Some(*v), Some(*grid)],
                            vec![Some(*o)],
                            vec![
                                poem_ir::BoundAttr::I32(seg_frames),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::U32(q_t.rows),
                                poem_ir::BoundAttr::U32(g_t.rows),
                                poem_ir::BoundAttr::Bool(aligned16),
                            ],
                            crate::plugins::PrimitiveMeta {
                                grid_bases: [self.grid_base(*grid, *q)?, 0],
                                unwindowed: true,
                                live_rows: q_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                let _ = (q, k, v, grid, how, sm_scale, o);
                Err(crate::kernels_cuda::Error::Unsupported { op: "attn.voxel" })
            }
            Attn::VoxelWindow { q, grid, .. } => {
                const OP: &str = "attn.voxel_window";
                #[cfg(feature = "device")]
                {
                    let (rows, clips) = (self.tensor(*q).rows, self.tensor(*grid).rows);
                    if rows == 0 || clips == 0 {
                        return Ok(());
                    }
                    let mut call = super::pack_call::attn_call(op, &|v| self.tensor(v).rows)
                        .expect("an attention over a box of voxels binds a pack call");
                    let boxes = self.grid_boxes(*grid);
                    if boxes.len() == clips as usize
                        && let Some(tiles) = call.attrs.last_mut()
                    {
                        *tiles = poem_ir::BoundAttr::U32(super::pack_call::voxel_tiles(&boxes));
                    }
                    if self.try_attn_call(
                        OP,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: [self.grid_base(*grid, *q)?, 0],
                            unwindowed: true,
                            live_rows: rows,
                            ..Default::default()
                        },
                    )? {
                        return Ok(());
                    }
                }
                let _ = (q, grid);
                Err(crate::kernels_cuda::Error::Unsupported { op: OP })
            }
            Attn::Channel {
                q,
                k,
                v,
                grid,
                head_dim,
                o,
            } => {
                const OP: &str = "attn.channel";
                #[cfg(feature = "device")]
                {
                    let q_t = self.tensor(*q);
                    let g_t = self.tensor(*grid);
                    if q_t.rows == 0 || g_t.rows == 0 {
                        return Ok(());
                    }
                    let call = super::pack_call::attn_call(op, &|v| self.tensor(v).rows)
                        .expect("a channel attention binds a pack call");
                    if self.try_attn_call(
                        OP,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: [self.grid_base(*grid, *q)?, 0],
                            unwindowed: true,
                            live_rows: q_t.rows,
                            ..Default::default()
                        },
                    )? {
                        return Ok(());
                    }
                }
                let _ = (q, k, v, grid, head_dim, o);
                Err(crate::kernels_cuda::Error::Unsupported { op: OP })
            }
            Attn::RelPos {
                q,
                k,
                v,
                grid,
                rel_k,
                bias_u,
                bias_v,
                heads,
                sm_scale,
                base,
                chunks,
                o,
            } => {
                const OP: &str = "attn.rel_pos";
                #[cfg(feature = "device")]
                {
                    let q_t = self.tensor(*q);
                    let g_t = self.tensor(*grid);
                    let call = super::pack_call::attn_call(op, &|v| self.tensor(v).rows)
                        .expect("a relative-position attention binds a pack call");
                    if q_t.rows > 0
                        && g_t.rows > 0
                        && self.try_attn_call(
                            OP,
                            &call,
                            crate::plugins::PrimitiveMeta {
                                grid_bases: [self.grid_base(*grid, *q)?, 0],
                                unwindowed: true,
                                live_rows: q_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                // (a shape its pack declines: no other attention stands in for it)
                let _ = (
                    q, k, v, grid, rel_k, bias_u, bias_v, heads, sm_scale, base, chunks, o,
                );
                Err(crate::kernels_cuda::Error::Unsupported { op: OP })
            }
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
                if !plan::head_dim_instantiated(seat.shape.head_dim)
                    && seat.shape.head_dim > 0
                    && seat.shape.head_dim <= 512
                    && !self.resolving_builtins_on()
                    && self
                        .loaded_packs()
                        .is_some_and(crate::plugins::LoadedPacks::has_attn_paged)
                {
                    // Head widths no unit is stamped at (e.g. 32, 48, 80, 96)
                    // dispatch to the scalar kernel (`pie_paged_step_prepare` +
                    // `pie_paged_attn_bf16`), which builds its own step plan on
                    // the device without a host plan.
                    self.put(*plan, StructSlot::DevicePlanned(use_decode));
                    return Ok(());
                }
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
                                if let Some(wanted) = crate::serve::diag::on().plan_trace.as_deref()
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
                ceiling: None,
                ahead: None,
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
                #[cfg(feature = "device")]
                if window.is_none() {
                    let q_rag = self.ragged_q(*q);
                    let sel_t = self.tensor(*selection);
                    let o_t = self.tensor(*o);
                    let kvh_attr = if self.is_decode_plan(*plan) {
                        0
                    } else {
                        *kv_heads
                    };
                    if sel_t.ptr != 0
                        && o_t.rows > 0
                        && q_rag.indptr.dtype == dtype::Dtype::I32
                        && q_rag.indptr.rows > 1
                        && self.try_attn_primitive(
                            "attn.selected",
                            vec![Some(*q), Some(*selection), Some(*cache)],
                            vec![Some(*o)],
                            vec![
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::U32(kvh_attr),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::Bool(*per_head),
                                poem_ir::BoundAttr::U32(o_t.rows),
                                poem_ir::BoundAttr::U32(q_rag.indptr.rows - 1),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                ragged_slot: Some(*q),
                                live_rows: o_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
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
                ceiling: None,
                ahead: None,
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
                lse,
            } => {
                let rel = attn::RelBias {
                    bias: self.tensor(*bias),
                    extent: *extent,
                    log_floor: *log_floor,
                    log_alpha: *log_alpha,
                };
                if let Some(lse) = lse {
                    // Each row's log-sum-exp beside it, for its sinks.
                    let mut lse = self.tensor(*lse);
                    return if self.is_decode_plan(*plan) {
                        attn::decode_rel_lse(
                            self.ctx(),
                            self.ragged_q(*q),
                            self.decode_plan(*plan),
                            &self.pool_absolute(*cache),
                            rel,
                            *window,
                            *head_dim,
                            *sm_scale,
                            &mut self.tensor(*o),
                            &mut lse,
                        )
                    } else {
                        attn::prefill_rel_lse(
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
                            &mut lse,
                        )
                    };
                }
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
                ceiling,
                ahead,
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
                floor,
                selected: None,
                rel: None,
            } => {
                // Tier-1 `.poem` `attn.paged` dispatch (`kernels/{cuda,rocm}/attn/attn.poem`):
                // - CUDA: dispatches BOTH decode (`decode_gqa_sm80` / FA2 Tensor Core) and
                //   prefill (SM100a tcgen05 / FA2 Tensor Core) across ALL prompt lengths
                //   (`span_rows`), BF16 & E4M3 KV pools, padded live widths, sliding window,
                //   causal & non-causal, and fire-staged custom/tree/wide masks.
                // - ROCm: a decode, up to 16 rows, a head width no host plan is cut
                //   for, and any fire that reads past its rows' own keys (`ahead`,
                //   `ceiling`), over BF16 pools.
                let mask_supported = match *mask {
                    None => true,
                    Some(m) => self.is_port_value(m),
                };
                #[cfg(feature = "rocm")]
                let use_poem_paged = {
                    let span_rows = self.window().span().rows;
                    self.is_decode_plan(*plan)
                        || self.is_device_planned(*plan)
                        || (span_rows > 0 && span_rows <= 16)
                        || ahead.is_some()
                        || ceiling.is_some()
                        || floor.is_some()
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
                        let live_rows = if !self.attends_a_row_a_lane(*q) && span.rows > 0 {
                            span.rows
                        } else {
                            q_t.rows
                        };
                        let max_lanes = self.lane_bound(self.window_bucket_rows(live_rows));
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
                        if mask_ready
                            && let Some(call) = super::pack_call::paged_call(
                                op,
                                super::pack_call::Paged {
                                    q_heads,
                                    max_lanes,
                                    k_stride,
                                    v_stride,
                                    is_decode,
                                    hnd_layout,
                                    has_mask,
                                    chunk_floor_tokens,
                                },
                            )
                        {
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
                // (the arms below know no bound ahead of a row, nor a ceiling or a
                // floor)
                if self.is_device_planned(*plan)
                    || ahead.is_some()
                    || ceiling.is_some()
                    || floor.is_some()
                {
                    return Err(crate::kernels_cuda::Error::Unsupported { op: "attn.paged" });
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
            } => {
                // The kernels read `q`, `k` and `v` cut at one window, the
                // segments counting from where its first row stands.
                let seg_base = self.segments_base(*segments, *q).map_err(|detail| {
                    crate::kernels_cuda::Error::Backend {
                        op: "attn.dense",
                        detail,
                    }
                })?;
                #[cfg(feature = "device")]
                {
                    let q_t = self.tensor(*q);
                    let seg_t = self.tensor(*segments);
                    if seg_t.dtype == dtype::Dtype::I32
                        && seg_t.rows > 1
                        && q_t.rows > 0
                        && self.try_attn_primitive(
                            "attn.dense",
                            vec![Some(*q), Some(*k), Some(*v), Some(*segments)],
                            vec![Some(*o)],
                            vec![
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::U32(q_t.rows),
                                poem_ir::BoundAttr::U32(seg_t.rows - 1),
                            ],
                            crate::plugins::PrimitiveMeta {
                                // The segments count the fire's rows; `q`'s
                                // row 0 stands at this one.
                                grid_bases: [seg_base, 0],
                                unwindowed: true,
                                live_rows: q_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    dense::bidirectional(
                        self.ctx(),
                        self.tensor(*q),
                        self.tensor(*k),
                        self.tensor(*v),
                        self.tensor(*segments),
                        seg_base,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (q, k, v, segments, head_dim, sm_scale, o, seg_base);
                    Err(crate::kernels_cuda::Error::Unsupported { op: "attn.dense" })
                }
            }
            Attn::Paged {
                ceiling: None,
                ahead,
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
                    let floor_ok = floor.is_none() || !self.ctx().tuning().compressed_replay();
                    if mask_supported
                        && floor_ok
                        && let Some(packs) = self.loaded_packs()
                        && packs.has_attn_paged()
                    {
                        let pool = self.pool_absolute(*cache);
                        let q_t = self.tensor(*q);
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
                            let live_rows = if !self.attends_a_row_a_lane(*q) && span.rows > 0 {
                                span.rows
                            } else {
                                q_t.rows
                            };
                            let max_lanes = self.lane_bound(self.window_bucket_rows(live_rows));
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
                                    ins: vec![Some(*q), Some(*cache), None, None].into(),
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
                                        ahead.map_or(
                                            poem_ir::BoundAttr::None,
                                            poem_ir::BoundAttr::U32,
                                        ),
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
                // (the arms below know no bound ahead of a row)
                if self.is_device_planned(*plan) || ahead.is_some() {
                    return Err(crate::kernels_cuda::Error::Unsupported { op: "attn.paged" });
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
                                 `fused.pool_attention_floored` reads"
                            .to_string(),
                    });
                }
                if attn::compressed::decode::quantized_rows(&self.pool(*cache)) {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: "attn.paged",
                        detail: "the cache holds compressed rows quantized on the way in, which \
                                 only the fused `fused.pool_attention` and `fused.lse_sink` read"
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
            } => {
                #[cfg(feature = "device")]
                {
                    let k_rag = self.ragged_lanes(*k);
                    let pool = self.pool(*cache);
                    let indptr_ok = !pool.has_envelopes
                        || pool.layout != 0
                        || !attn::kv::native_bf16(&pool)
                        || (k_rag.indptr.dtype == dtype::Dtype::I32 && k_rag.indptr.rows > 1);
                    if k_rag.data.rows > 0
                        && indptr_ok
                        && self.try_attn_primitive(
                            "attn.kv_append",
                            vec![
                                Some(*k),
                                Some(*v),
                                Some(*cache),
                                Some(*write_page),
                                Some(*write_offset),
                            ],
                            vec![],
                            vec![
                                poem_ir::BoundAttr::U32(k_rag.data.rows),
                                poem_ir::BoundAttr::U32(k_rag.indptr.rows.saturating_sub(1)),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                live_rows: k_rag.data.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                attn::kv_append(
                    self.ctx(),
                    self.ragged_lanes(*k),
                    self.tensor(*v),
                    &self.pool(*cache),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                )
            }
            Attn::KvAppend {
                k: plane,
                v: None,
                cache,
                write_page,
                write_offset,
            } => {
                let pool = self.pool(*cache);
                #[cfg(feature = "device")]
                {
                    let p_rag = self.ragged_lanes(*plane);
                    let indptr_ok = !pool.has_envelopes
                        || pool.layout != 0
                        || !attn::kv::native_bf16(&pool)
                        || (p_rag.indptr.dtype == dtype::Dtype::I32 && p_rag.indptr.rows > 1);
                    if p_rag.data.rows > 0
                        && indptr_ok
                        && self.try_attn_primitive(
                            "attn.kv_append",
                            vec![
                                Some(*plane),
                                None,
                                Some(*cache),
                                Some(*write_page),
                                Some(*write_offset),
                            ],
                            vec![],
                            vec![
                                poem_ir::BoundAttr::U32(p_rag.data.rows),
                                poem_ir::BoundAttr::U32(p_rag.indptr.rows.saturating_sub(1)),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                live_rows: p_rag.data.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                if attn::compressed::decode::quantized_rows(&pool) {
                    // Quantized MLA rows, quantized on the way in.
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
                        // Causal as its `attn.mla_paged` launches: by the
                        // window's regime, not by how many rows its lanes hold.
                        !self.is_step_window(),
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
            } => {
                #[cfg(feature = "device")]
                {
                    let ckv_rag = self.ragged(*kv_c);
                    if ckv_rag.data.rows > 0
                        && ckv_rag.indptr.dtype == dtype::Dtype::I32
                        && ckv_rag.indptr.rows > 1
                        && self.try_attn_primitive(
                            "attn.mla_kv_append",
                            vec![Some(*kv_c), *k_pe, Some(*cache)],
                            vec![],
                            vec![
                                poem_ir::BoundAttr::U32(ckv_rag.data.rows),
                                poem_ir::BoundAttr::U32(ckv_rag.indptr.rows - 1),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                live_rows: ckv_rag.data.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    match k_pe {
                        Some(k_pe) => mla::kv_append(
                            self.ctx(),
                            self.ragged(*kv_c),
                            self.tensor(*k_pe),
                            &self.pool(*cache),
                            self.tensor(*write_page),
                            self.tensor(*write_offset),
                        ),
                        None => index::kv_append(
                            self.ctx(),
                            self.ragged(*kv_c),
                            &self.pool(*cache),
                            self.tensor(*write_page),
                            self.tensor(*write_offset),
                        ),
                    }
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (kv_c, k_pe, cache, write_page, write_offset);
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "attn.mla_kv_append",
                    })
                }
            }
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
                #[cfg(feature = "device")]
                {
                    let q_rag = self.ragged(*q);
                    let o_t = self.tensor(*o);
                    let causal = !self.is_step_window();
                    if o_t.rows > 0
                        && q_rag.indptr.dtype == dtype::Dtype::I32
                        && q_rag.indptr.rows > 1
                        && self.try_attn_primitive(
                            "attn.mla_paged",
                            vec![Some(*q), Some(*q_pe), Some(*cache), None],
                            vec![Some(*o), *lse],
                            vec![
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*kv_lora_rank),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::Bool(causal),
                                poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                                poem_ir::BoundAttr::U32(o_t.rows),
                                poem_ir::BoundAttr::U32(q_rag.indptr.rows - 1),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                live_rows: o_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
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
                #[cfg(feature = "device")]
                {
                    let q_rag = self.ragged_lanes(*q);
                    let o_t = self.tensor(*o);
                    let pool = self.pool(*cache);
                    let q_pe_t = self.tensor(*q_pe);
                    let rope_ok = q_pe_t.width == 0
                        || (q_pe_t.ptr.is_multiple_of(16)
                            && (pool.keys.dtype == dtype::Dtype::U8
                                || pool.values.ptr.is_multiple_of(16)));
                    let aligned16 = q_rag.data.ptr.is_multiple_of(16)
                        && o_t.ptr.is_multiple_of(16)
                        && pool.keys.ptr.is_multiple_of(16)
                        && rope_ok;
                    let causal = !self.is_step_window();
                    if o_t.rows > 0
                        && q_rag.indptr.dtype == dtype::Dtype::I32
                        && q_rag.indptr.rows > 1
                        && self.try_attn_primitive(
                            "attn.mla_paged",
                            vec![Some(*q), Some(*q_pe), Some(*cache), Some(*selection)],
                            vec![Some(*o), *lse],
                            vec![
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*kv_lora_rank),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::Bool(causal),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::U32(o_t.rows),
                                poem_ir::BoundAttr::U32(q_rag.indptr.rows - 1),
                                poem_ir::BoundAttr::Bool(aligned16),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                ragged_indptr_ptr: q_rag.indptr.ptr,
                                live_rows: o_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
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
            } => {
                #[cfg(feature = "device")]
                {
                    let pos_rag = self.ragged_lanes(*positions);
                    let lanes = pos_rag.indptr.rows.saturating_sub(1);
                    let state_pool = self.recurrent_absolute(*state);
                    if lanes > 0
                        && self.try_attn_primitive(
                            "attn.replay_floor",
                            vec![Some(*positions), Some(*state)],
                            vec![Some(*floor)],
                            vec![
                                poem_ir::BoundAttr::Bool(*mark),
                                poem_ir::BoundAttr::U32(lanes),
                                poem_ir::BoundAttr::U32(1),
                                poem_ir::BoundAttr::Bool(state_pool.write_state),
                            ],
                            crate::plugins::PrimitiveMeta {
                                state_cache: Some(*state),
                                ragged_indptr_ptr: pos_rag.indptr.ptr,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::attn::kv_window::floor(
                        self.ctx(),
                        self.ragged_lanes(*positions),
                        &self.recurrent_absolute(*state),
                        *mark,
                        &mut self.tensor(*floor),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (positions, state, mark, floor);
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "attn.replay_floor",
                    })
                }
            }
            Attn::KvEnds {
                request_of_token,
                cache,
                ends,
            } => {
                // Each row's request against the whole fire's tables, as
                // the window that reads these ends does.
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables))]
                let pool = self
                    .pool_whole(*cache)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.kv_ends",
                        detail: "a cache over gathered seats".to_string(),
                    })?
                    .get();
                let req_t = self.tensor(*request_of_token);
                let ends_t = self.tensor(*ends);
                let rows = ends_t.rows.min(req_t.rows);
                if rows == 0 {
                    return Ok(());
                }
                #[cfg(feature = "device")]
                {
                    if self.try_attn_primitive(
                        "attn.kv_ends",
                        vec![Some(*request_of_token), Some(*cache)],
                        vec![Some(*ends)],
                        vec![poem_ir::BoundAttr::U32(rows)],
                        crate::plugins::PrimitiveMeta {
                            kv_cache: Some(*cache),
                            kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                            unwindowed: true,
                            live_rows: rows,
                            ..Default::default()
                        },
                    )? {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::attn::kv_window::kv_ends(
                        self.ctx(),
                        req_t,
                        &pool,
                        &mut self.tensor(*ends),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported { op: "attn.kv_ends" })
                }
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
                    })?
                    .get();
                #[cfg(feature = "device")]
                {
                    let o_t = self.tensor(*o);
                    if o_t.rows > 0
                        && self.try_attn_primitive(
                            OP,
                            vec![
                                Some(*q),
                                Some(*positions),
                                Some(*request_of_token),
                                Some(*cache),
                                Some(*sink),
                            ],
                            vec![Some(*o)],
                            vec![
                                poem_ir::BoundAttr::U32(*window),
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::U32(o_t.rows),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*cache),
                                kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                                live_rows: o_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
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
            } => {
                #[cfg(feature = "device")]
                {
                    let q_rag = self.ragged_lanes(*q);
                    let sel_t = self.tensor(*selection);
                    let aligned16 = q_rag.data.ptr.is_multiple_of(16)
                        && self.pool(*keys).keys.ptr.is_multiple_of(16);
                    if sel_t.rows > 0
                        && q_rag.indptr.dtype == dtype::Dtype::I32
                        && q_rag.indptr.rows > 1
                        && self.try_attn_primitive(
                            "attn.index_topk",
                            vec![Some(*q), *weights, Some(*keys)],
                            vec![Some(*selection)],
                            vec![
                                poem_ir::BoundAttr::Str("pooled".into()),
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::U32(*top_k),
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(sel_t.rows),
                                poem_ir::BoundAttr::U32(q_rag.indptr.rows - 1),
                                poem_ir::BoundAttr::Bool(aligned16),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*keys),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                ragged_indptr_ptr: q_rag.indptr.ptr,
                                live_rows: sel_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                index::topk(
                    self.ctx(),
                    self.ragged_lanes(*q),
                    weights.map(|w| self.tensor(w)),
                    &self.pool(*keys),
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    &mut self.tensor(*selection),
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
                #[cfg(feature = "device")]
                {
                    let q_rag = self.ragged_lanes(*q);
                    let sel_t = self.tensor(*selection);
                    if sel_t.rows > 0
                        && q_rag.indptr.dtype == dtype::Dtype::I32
                        && q_rag.indptr.rows > 1
                        && self.try_attn_primitive(
                            "attn.index_topk",
                            vec![Some(*q), None, Some(*keys)],
                            vec![Some(*selection)],
                            vec![
                                poem_ir::BoundAttr::Str("block_max".into()),
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::U32(*top_k),
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(sel_t.rows),
                                poem_ir::BoundAttr::U32(q_rag.indptr.rows - 1),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*keys),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                live_rows: sel_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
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
            Attn::IndexBlockMean {
                boundary_pos,
                boundary_req,
                keys,
                head_dim,
                ratio,
                entries,
            } => {
                // `boundary_req` names a row's lane in the fire: its entries
                // are looked up in the whole fire's tables.
                let keys_pool = self
                    .pool_whole(*keys)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.index_block_mean",
                        detail: "a pool over gathered seats".to_string(),
                    })?
                    .get();
                #[cfg(feature = "device")]
                {
                    let bp_t = self.tensor(*boundary_pos);
                    if bp_t.rows > 0
                        && self.try_attn_primitive(
                            "attn.index_block_mean",
                            vec![Some(*boundary_pos), Some(*boundary_req), Some(*keys)],
                            vec![Some(*entries)],
                            vec![
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(bp_t.rows),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*keys),
                                kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                                live_rows: bp_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                pool::block_mean(
                    self.ctx(),
                    self.tensor(*boundary_pos),
                    self.tensor(*boundary_req),
                    &keys_pool,
                    *head_dim,
                    *ratio,
                    &mut self.tensor(*entries),
                )
            }
            Attn::PoolBoundary {
                positions,
                row_valid,
                ratio,
                boundary_pos,
                boundary_req,
                boundary_rope,
            } => {
                // Each row's request is its lane in the fire, read from the
                // fire's table cut as `positions` is, wherever the window
                // starts: the readers look it up in the whole fire's tables.
                let req_of_token = self.lanes_of_rows(*positions).ok_or_else(|| {
                    crate::kernels_cuda::Error::Backend {
                        op: "attn.pool_boundary",
                        detail: "a pool's boundaries over gathered seats".to_string(),
                    }
                })?;
                #[cfg(feature = "device")]
                {
                    let is_step = self.is_step_window();
                    let bp_t = self.tensor(*boundary_pos);
                    let pos_rag = self.ragged(*positions);
                    let indptr_ok = is_step
                        || (pos_rag.indptr.dtype == dtype::Dtype::I32 && pos_rag.indptr.rows > 1);
                    if bp_t.rows > 0
                        && indptr_ok
                        && self.try_attn_primitive(
                            "attn.pool_boundary",
                            vec![Some(*positions), Some(*row_valid)],
                            vec![
                                Some(*boundary_pos),
                                Some(*boundary_req),
                                Some(*boundary_rope),
                            ],
                            vec![
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(bp_t.rows),
                                poem_ir::BoundAttr::Bool(is_step),
                                poem_ir::BoundAttr::U32(pos_rag.indptr.rows.saturating_sub(1)),
                            ],
                            crate::plugins::PrimitiveMeta {
                                unwindowed: true,
                                live_rows: bp_t.rows,
                                extra_ptr: req_of_token.ptr,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                if self.is_step_window() {
                    pool::boundary_decode(
                        self.ctx(),
                        self.tensor(*positions),
                        req_of_token,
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
                        req_of_token,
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
                // `boundary_req` names a row's lane in the fire: its entries
                // are looked up in the whole fire's tables.
                let pages_pool = self
                    .pool_whole(*pages)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.pool_gather",
                        detail: "a pool over gathered seats".to_string(),
                    })?
                    .get();
                #[cfg(feature = "device")]
                {
                    let bp_t = self.tensor(*boundary_pos);
                    let ape_t = ape.map_or(slabs.ape, |id| self.tensor(id));
                    let ape_width = if ape_t.is_absent() { 0 } else { ape_t.width };
                    if bp_t.rows > 0
                        && slabs.state_kv.dtype == dtype::Dtype::Bf16
                        && self.try_attn_primitive(
                            "attn.pool_gather",
                            vec![Some(*boundary_pos), Some(*boundary_req), Some(*pages), *ape],
                            vec![Some(*entries)],
                            vec![
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(bp_t.rows),
                                poem_ir::BoundAttr::U32(slabs.state_kv.width),
                                poem_ir::BoundAttr::U32(ape_width),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*pages),
                                kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                                kv_slab: Some((
                                    slabs.state_kv.ptr,
                                    slabs.state_score.ptr,
                                    slabs.ape.ptr,
                                    slabs.stride,
                                )),
                                live_rows: bp_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                pool::gather(
                    self.ctx(),
                    self.tensor(*boundary_pos),
                    self.tensor(*boundary_req),
                    &pages_pool,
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
                #[cfg(feature = "device")]
                {
                    let kv_t = self.tensor(*kv);
                    if kv_t.rows > 0
                        && slabs.state_score.width == slabs.state_kv.width
                        && slabs.state_kv.dtype == dtype::Dtype::Bf16
                        && self.try_attn_primitive(
                            "attn.pool_state_write",
                            vec![
                                Some(*kv),
                                Some(*score),
                                Some(*pages),
                                Some(*write_page),
                                Some(*write_offset),
                            ],
                            vec![],
                            vec![
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(kv_t.rows),
                                poem_ir::BoundAttr::U32(slabs.state_kv.width),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*pages),
                                kv_pool_mode: crate::plugins::KvPoolMode::Windowed,
                                kv_slab: Some((
                                    slabs.state_kv.ptr,
                                    slabs.state_score.ptr,
                                    slabs.ape.ptr,
                                    slabs.stride,
                                )),
                                live_rows: kv_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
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
                ratio: _,
            } => {
                // `boundary_req` names a row's lane in the fire: its entries
                // are looked up in the whole fire's tables.
                let pool = self
                    .pool_whole(*into)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.pool_kv_append",
                        detail: "a pool over gathered seats".to_string(),
                    })?
                    .get();
                #[cfg(feature = "device")]
                {
                    let ent_t = self.tensor(*entries);
                    if ent_t.rows > 0
                        && self.try_attn_primitive(
                            "attn.pool_kv_append",
                            vec![
                                Some(*entries),
                                Some(*boundary_pos),
                                Some(*boundary_req),
                                Some(*into),
                            ],
                            vec![],
                            vec![poem_ir::BoundAttr::U32(ent_t.rows)],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*into),
                                kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                                live_rows: ent_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                if attn::compressed::decode::quantized_rows(&pool) {
                    attn::compressed::kv_fp8::store_entries(
                        self.ctx(),
                        self.tensor(*entries),
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        &pool,
                    )
                } else if attn::index::fp4_keys(&pool) {
                    // DeepSeek-V4.1's FP4 index keys, quantized on the way in.
                    attn::index::store_fp4(
                        self.ctx(),
                        self.tensor(*entries),
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        &pool,
                    )
                } else {
                    pool::kv_append(
                        self.ctx(),
                        self.tensor(*entries),
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        &pool,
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
            } => {
                // Each row reads its request's entries against the whole
                // fire's tables: `request_of_token` names a row's fire lane,
                // wherever the window starts.
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables))]
                let pool = self
                    .pool_whole(*entries)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.pool_lse",
                        detail: "a pool over gathered seats".to_string(),
                    })?
                    .get();
                #[cfg(feature = "device")]
                {
                    let o_t = self.tensor(*o);
                    if o_t.rows > 0
                        && self.try_attn_primitive(
                            "attn.pool_lse",
                            vec![
                                Some(*q),
                                Some(*positions),
                                Some(*request_of_token),
                                None,
                                Some(*entries),
                            ],
                            vec![Some(*o), Some(*lse)],
                            vec![
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::U32(o_t.rows),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*entries),
                                kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                                live_rows: o_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    pool::attention_lse(
                        self.ctx(),
                        self.tensor(*q),
                        self.tensor(*positions),
                        self.tensor(*request_of_token),
                        &pool,
                        *ratio,
                        *heads,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                        &mut self.tensor(*lse),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (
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
                    );
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "attn.pool_lse",
                    })
                }
            }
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
            } => {
                // Each row reads its request's entries against the whole
                // fire's tables: `request_of_token` names a row's fire lane,
                // wherever the window starts.
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables))]
                let pool = self
                    .pool_whole(*entries)
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "attn.pool_lse",
                        detail: "a pool over gathered seats".to_string(),
                    })?
                    .get();
                #[cfg(feature = "device")]
                {
                    let o_t = self.tensor(*o);
                    if o_t.rows > 0
                        && self.try_attn_primitive(
                            "attn.pool_lse",
                            vec![
                                Some(*q),
                                Some(*positions),
                                Some(*request_of_token),
                                Some(*selection),
                                Some(*entries),
                            ],
                            vec![Some(*o), Some(*lse)],
                            vec![
                                poem_ir::BoundAttr::U32(*ratio),
                                poem_ir::BoundAttr::U32(*top_k),
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::F32(*sm_scale),
                                poem_ir::BoundAttr::U32(o_t.rows),
                            ],
                            crate::plugins::PrimitiveMeta {
                                kv_cache: Some(*entries),
                                kv_pool_mode: crate::plugins::KvPoolMode::Whole,
                                live_rows: o_t.rows,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    pool::attention_lse_selected(
                        self.ctx(),
                        self.tensor(*q),
                        self.tensor(*positions),
                        self.tensor(*request_of_token),
                        self.tensor(*selection),
                        &pool,
                        *ratio,
                        *top_k,
                        *heads,
                        *head_dim,
                        *sm_scale,
                        &mut self.tensor(*o),
                        &mut self.tensor(*lse),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (
                        q,
                        positions,
                        request_of_token,
                        selection,
                        entries,
                        ratio,
                        top_k,
                        heads,
                        head_dim,
                        sm_scale,
                        o,
                        lse,
                    );
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "attn.pool_lse",
                    })
                }
            }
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
                // Rows packed by a fire's tables are attended once, whole. A
                // clip's are cut to the window's, as its windows' bounds are
                // written: past them the plane as laid may hold a row more
                // (`scaled_span`), and in a table of bounds that is no bound.
                let clips = self.voxel_shaped(*q);
                if self.run_index() > 0 && !clips {
                    return Ok(());
                }
                let laid = |id| match clips {
                    true => self.tensor(id),
                    false => self.fire_wide(id),
                };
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
                    (
                        poem_ir::RaggedMask::RelativeBias {
                            table,
                            max_len,
                            gate,
                        },
                        None,
                    ) => crate::kernels_cuda::attn::ragged::RaggedMask::RelativeBias {
                        table: self.tensor(*table),
                        max_len: *max_len,
                        gate: gate.map(laid),
                    },
                };
                crate::kernels_cuda::attn::ragged::ragged(
                    self.ctx(),
                    laid(*q),
                    laid(*k),
                    laid(*v),
                    laid(*q_indptr),
                    laid(*kv_indptr),
                    *head_dim,
                    *sm_scale,
                    mask,
                    &mut laid(*o),
                )
            }
            // A selection, a window, a relative bias and a mask no kernel here
            // combines.
            Attn::Paged { .. } | Attn::MlaPaged { .. } | Attn::PoolLse { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: poem_ir::Operands::name(op),
                })
            }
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
        #[cfg(feature = "rocm")]
        if let Some(planes) = self.maybe_tiled_planes(w) {
            return crate::kernels_cuda::linear::affine::tiled::decoded_plane(
                self.ctx(),
                op,
                planes,
                n,
                k,
            );
        }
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
            Some((codes, scales, None)) if codes.dtype == poem_ir::Dtype::U8 => {
                crate::kernels_cuda::linear::dequant::mxfp4_plane(
                    self.ctx(),
                    op,
                    codes,
                    scales,
                    n,
                    k,
                )
            }
            #[cfg(not(feature = "rocm"))]
            Some((codes, scales, biases)) => {
                let (offset, factor) = crate::kernels_cuda::linear::affine::form_of(op, codes)?;
                crate::kernels_cuda::linear::dequant::decoded_plane(
                    self.ctx(),
                    op,
                    codes,
                    scales,
                    offset,
                    biases,
                    factor,
                    n,
                    k,
                    crate::kernels_cuda::linear::moe::GroupSeat::RESIDENT,
                )
            }
            #[cfg(feature = "rocm")]
            Some((codes, scales, biases)) => {
                let (offset, factor) = crate::kernels_cuda::linear::affine::form_of(op, codes)?;
                crate::kernels_cuda::linear::dequant::decoded_plane(
                    self.ctx(),
                    op,
                    codes,
                    scales,
                    offset,
                    biases,
                    factor,
                    n,
                    k,
                )
            }
            None => Ok(self.tensor(w)),
        }
    }
}

/// Why a lane's mask over an attention its model does not state one on
/// (`RaggedMask::Stated`) is refused.
const STATED_ONLY: &str = "a lane states an attention mask over an attention its model states \
                           none on: only an attention its text gives \
                           `mask = True` reads a lane's mask";
