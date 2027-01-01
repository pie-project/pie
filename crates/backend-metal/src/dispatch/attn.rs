use crate::kernels_metal::attn;
use poem_exec::{DispatchAttn, KernelError};
use poem_ir::{Attn, IndexScore, Operands, RaggedMask, StructKind};

use crate::run::{Run, StructSlot};

impl DispatchAttn for Run<'_> {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError> {
        let ran = self.attention(op);
        self.settled(ran).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_attn_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        meta: crate::plugins::PrimitiveMeta,
    ) -> Result<bool, crate::kernels_metal::Error> {
        let packs = crate::plugins::builtin_packs();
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
        packs
            .try_dispatch_primitive_meta(self, &call, 0, meta)
            .map_err(|e| crate::kernels_metal::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }

    /// A ragged attention's operand: a clip's voxels cut to the window's, any
    /// other the fire's whole. The token rows a clip reads are other lanes'
    /// than its window's, and their bounds count the fire's rows.
    fn attended(&self, id: poem_ir::ValueId) -> crate::run::Ran<crate::kernels_metal::Tensor> {
        if self.voxel_shaped(id) {
            self.tensor(id)
        } else {
            self.uncut(id)
        }
    }

    fn requests(&self) -> crate::run::Ran<u32> {
        Ok(u32::try_from(self.qo_indptr_host()?.len().saturating_sub(1)).unwrap_or(u32::MAX))
    }

    /// The fire's capturing lanes' rows: a score op runs only in a fire one
    /// of whose lanes captures.
    fn capture_seat(&self) -> Result<crate::run::CaptureSeat, crate::kernels_metal::Error> {
        self.bindings()
            .capture
            .ok_or_else(|| crate::kernels_metal::Error::Backend {
                op: "attn.score_capture",
                detail: "this fire runs a score capture and none of its lanes captures".to_string(),
            })
    }

    fn attention(&mut self, op: &Attn) -> Result<(), crate::kernels_metal::Error> {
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
                let seat = self.capture_seat()?;
                attn::score::capture(
                    self.ctx(),
                    self.ragged(*q)?,
                    &self.prefill_plan_over(*plan, *cache)?,
                    self.pool(*cache)?,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    *observe,
                    seat.keys,
                    *q_heads,
                    into.is_none(),
                    self.requests()?,
                    attn::score::CaptureRows {
                        rows: seat.keys_at,
                        first: self.window()?.span.lane_offset,
                    },
                )
            }
            Attn::ScorePages { .. } => {
                let seat = self.capture_seat()?;
                attn::score::pages(
                    self.ctx(),
                    seat.keys_at,
                    seat.pages_at,
                    self.window()?.span.lane_offset,
                    seat.keys,
                    seat.page_size,
                    self.requests()?,
                )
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
                let held = self.tensor(*q)?;
                let rows = attn::rel_pos::table_rows(held.rows, *chunks);
                let tables = self.distances(rows, held.width)?.ok_or_else(|| {
                    crate::kernels_metal::Error::Backend {
                        op: op.name(),
                        detail: format!(
                            "this load reserved no distance tables of {rows}x{}",
                            held.width
                        ),
                    }
                })?;
                attn::rel_pos::attention(
                    self.ctx(),
                    attn::rel_pos::Planes {
                        q: held,
                        k: self.tensor(*k)?,
                        v: self.tensor(*v)?,
                        grid: self.tensor(*grid)?,
                        rel_k: self.tensor(*rel_k)?,
                        bias_u: self.tensor(*bias_u)?,
                        bias_v: self.tensor(*bias_v)?,
                        tables,
                        o: self.tensor(*o)?,
                    },
                    *heads,
                    *sm_scale,
                    *base,
                    *chunks,
                    self.grid_base(*grid, *q)?,
                )
            }
            Attn::VoxelWindow {
                q,
                k,
                v,
                grid,
                window,
                head_dim,
                sm_scale,
                o,
            } => attn::voxel_window::attention(
                self.ctx(),
                self.tuning(),
                [self.tensor(*q)?, self.tensor(*k)?, self.tensor(*v)?],
                (self.tensor(*grid)?, self.grid_base(*grid, *q)?),
                *window,
                *head_dim,
                *sm_scale,
                self.tensor(*o)?,
            ),
            Attn::Channel {
                q,
                k,
                v,
                grid,
                head_dim,
                o,
            } => {
                let (held, clips) = (self.tensor(*q)?, self.tensor(*grid)?);
                let rows = clips.rows * held.width;
                let weights = self.channel_weights(rows, *head_dim)?.ok_or_else(|| {
                    crate::kernels_metal::Error::Backend {
                        op: op.name(),
                        detail: format!("this load reserved no weights of {rows}x{head_dim}"),
                    }
                })?;
                attn::channel::attention(
                    self.ctx(),
                    [held, self.tensor(*k)?, self.tensor(*v)?],
                    clips,
                    *head_dim,
                    weights,
                    self.tensor(*o)?,
                    self.grid_base(*grid, *q)?,
                )
            }
            Attn::Voxel {
                q,
                k,
                v,
                grid,
                segment,
                sm_scale,
                o,
            } => {
                let base = self.grid_base(*grid, *q)?;
                // The tensor-op form is the host's: a manifest knows no GPU's.
                let width = self.tensor(*q)?.width;
                if attn::ragged::nax_split(self.tuning(), width).is_none()
                    && let Some(seg_frames) = segment.code()
                    && self.try_attn_primitive(
                        "attn.voxel",
                        vec![Some(*q), Some(*k), Some(*v), Some(*grid)],
                        vec![Some(*o)],
                        vec![
                            poem_ir::BoundAttr::I32(seg_frames),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(self.tensor(*q)?.rows),
                            poem_ir::BoundAttr::U32(self.tensor(*grid)?.rows),
                            poem_ir::BoundAttr::Bool(true),
                        ],
                        crate::plugins::PrimitiveMeta {
                            grid_bases: [base, 0],
                            extra_buf: None,
                        },
                    )?
                {
                    return Ok(());
                }
                attn::voxel::attention(
                    self.ctx(),
                    self.tuning(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*v)?,
                    self.tensor(*grid)?,
                    *segment,
                    *sm_scale,
                    self.tensor(*o)?,
                    base,
                )
            }
            Attn::Plan {
                kv_indptr: _,
                kv_indices: _,
                last_page_len,
                kv_len,
                q_heads: _,
                kv_heads: _,
                head_dim: _,
                window: _,
                plan,
            } => {
                match self.declared(*plan)? {
                    StructKind::AttnPlan => {}
                    other => {
                        return Err(crate::kernels_metal::Error::Backend {
                            op: "attn.plan",
                            detail: format!("it defines a {other:?}, which is no attn plan kind"),
                        });
                    }
                }
                let fire = self.bindings();
                let (positions, t) = (fire.positions, fire.tables);
                if (self.is_step_window() && !self.plan_needs_prefill(*plan))
                    || self.plan_is_readout(*plan)
                {
                    let kv_len = self.tensor(*kv_len)?;
                    let built = attn::plan_decode(
                        self.ctx(),
                        kv_len,
                        self.cut_rows(positions)?,
                        self.cut_rows(t.request_of_token)?,
                        self.cut_rows(t.mask)?,
                        self.cut_rows(t.mask_enabled)?,
                        t.mask_stride,
                    )?;
                    self.put(*plan, StructSlot::Decode(built));
                } else {
                    let last_page_len = self.tensor(*last_page_len)?;
                    let built = attn::plan_prefill(
                        self.ctx(),
                        last_page_len,
                        self.cut_rows(positions)?,
                        self.cut_rows(t.request_of_token)?,
                        self.cut_rows(t.mask)?,
                        self.cut_rows(t.mask_enabled)?,
                        t.mask_stride,
                    )?;
                    self.put(*plan, StructSlot::Prefill(built));
                }
                Ok(())
            }
            // Rows that state their first key or their last (a picture's, an
            // encoder-decoder's). The fire's masks ride the plan, as below.
            Attn::Paged {
                ceiling,
                ahead: None,
                mask: _,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads: _,
                causal: true,
                floor,
                sm_scale,
                o,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
                lse: None,
            } if (floor.is_some() || ceiling.is_some()) && !self.reads_out(*q) => {
                let plan = if self.is_decode_plan(*plan) {
                    *self.decode_plan(*plan)?
                } else {
                    let plan = self.prefill_plan(*plan)?;
                    attn::arbiter::as_decode(plan, plan.mask)
                };
                attn::bounded(
                    self.ctx(),
                    self.tensor(*q)?,
                    &plan,
                    (
                        floor.map(|v| self.tensor(v)).transpose()?,
                        ceiling.map(|v| self.tensor(v)).transpose()?,
                    ),
                    self.pool(*cache)?,
                    *window,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o)?,
                )
            }
            Attn::Paged {
                ceiling: Some(_), ..
            } => Err(crate::kernels_metal::Error::Unsupported { op: "attn.paged" }),
            Attn::Paged {
                ceiling: None,
                ahead: None,
                // The fire's masks, as its decode plan binds them
                // (`attn.plan`): each row's word, a lane stating none reading
                // every key.
                mask: _,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                causal: true,
                floor: None,
                sm_scale,
                o,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
                lse: None,
            } if self.is_decode_plan(*plan)
                || (self.reads_out(*q) && self.attends_a_row_a_lane(*q)) =>
            {
                let q_rows = self.tensor(*q)?.rows;
                if self.is_decode_plan(*plan)
                    && !self.reads_out(*q)
                    && !(self.tuning().sdpa_split_bf16() && q_rows >= 8)
                    && !self.tuning().sdpa_mpp()
                    && self.try_attn_primitive(
                        "attn.paged",
                        vec![Some(*q), Some(*plan), Some(*cache)],
                        vec![Some(*o), None],
                        vec![
                            poem_ir::BoundAttr::U32(*head_dim),
                            poem_ir::BoundAttr::U32(*kv_heads),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                attn::arbiter::decode_with_scratch(
                    self.ctx(),
                    self.tuning(),
                    self.tensor(*q)?,
                    &if self.reads_out(*q) {
                        self.readout_plan(*plan)?
                    } else {
                        *self.decode_plan(*plan)?
                    },
                    self.pool(*cache)?,
                    *window,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o)?,
                    self.requests()?,
                    &|rows, width| self.partials_for(rows, width),
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead: None,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                mask: None,
                selection: None,
                bias: None,
                floor: None,
                causal: true,
                selected: None,
                rel: None,
                lse: None,
            } => {
                let q_rows = self.tensor(*q)?.rows;
                let reqs = self.requests()?;
                if !self.tuning().sdpa_mpp()
                    && !self.tuning().sdpa_split_bf16()
                    && self.try_attn_primitive(
                        "attn.paged",
                        vec![Some(*q), Some(*plan), Some(*cache)],
                        vec![Some(*o), None],
                        vec![
                            poem_ir::BoundAttr::U32(*head_dim),
                            poem_ir::BoundAttr::U32(*kv_heads),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(!attn::arbiter::should_tile(
                                q_rows,
                                reqs,
                                self.tuning(),
                            )),
                            poem_ir::BoundAttr::Bool(attn::arbiter::should_mma(
                                *head_dim,
                                self.tuning(),
                            )),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                attn::arbiter::prefill_with_scratch(
                    self.ctx(),
                    self.ragged(*q)?,
                    self.prefill_plan(*plan)?,
                    self.pool(*cache)?,
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    self.tensor(*o)?,
                    reqs,
                    self.tuning(),
                    &|rows, width| self.partials_for(rows, width),
                )
            }
            // Inkling's: a relative bias and log scale, the log-sum-exp
            // landed where the row's sinks read it (Inkling 2's), else not
            // (Inkling 1's).
            Attn::Paged {
                ceiling: None,
                ahead: None,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads: _,
                sm_scale,
                o,
                lse,
                floor: None,
                mask: _,
                selection: None,
                bias: Some(bias),
                causal: true,
                selected: None,
                rel: Some(rel),
            } if self.is_decode_plan(*plan) => attn::relative_lse(
                self.ctx(),
                self.tensor(*q)?,
                self.pool(*cache)?,
                &if self.reads_out(*q) {
                    self.readout_plan(*plan)?
                } else {
                    *self.decode_plan(*plan)?
                },
                *window,
                *head_dim,
                *sm_scale,
                self.tensor(*bias)?,
                *rel,
                self.tensor(*o)?,
                lse.map(|lse| self.tensor(lse)).transpose()?,
            ),
            Attn::Paged {
                ceiling: None,
                ahead: None,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                lse,
                floor: None,
                mask: None,
                selection: None,
                bias: Some(bias),
                causal: true,
                selected: None,
                rel: Some(rel),
            } => attn::arbiter::relative_prefill_lse(
                self.ctx(),
                self.ragged(*q)?,
                self.prefill_plan(*plan)?,
                self.pool(*cache)?,
                *window,
                *head_dim,
                *kv_heads,
                *sm_scale,
                self.tensor(*bias)?,
                *rel,
                self.tensor(*o)?,
                lse.map(|lse| self.tensor(lse)).transpose()?,
                self.requests()?,
                self.tuning(),
            ),
            Attn::ReplayFloor {
                positions,
                state,
                mark,
                floor,
            } => attn::pool::replay_floor(
                self.ctx(),
                self.ragged(*positions)?,
                &self.recurrent(*state)?,
                *mark,
                self.tensor(*floor)?,
            ),
            Attn::KvEnds {
                request_of_token,
                cache,
                ends,
            } => attn::kv_ends(
                self.ctx(),
                self.tensor(*request_of_token)?,
                self.pool(*cache)?,
                self.last_page_lens(*cache)?,
                self.tensor(*ends)?,
            ),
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
            } => attn::window_sink(
                self.ctx(),
                self.tensor(*q)?,
                self.tensor(*positions)?,
                self.tensor(*request_of_token)?,
                self.pool(*cache)?,
                self.tensor(*sink)?,
                *window,
                *head_dim,
                *sm_scale,
                self.tensor(*o)?,
            ),
            Attn::Paged {
                ceiling: None,
                ahead: None,
                // A selection's arm reads no per-lane mask: a lane stating
                // one on a class reading it in no other arm is refused
                // (`Fault::MaskUnread`).
                mask: _,
                q,
                plan,
                selection: Some(selection),
                cache,
                window,
                head_dim,
                kv_heads: _,
                causal: true,
                floor: None,
                sm_scale,
                o,
                bias: None,
                selected: Some(poem_ir::Blocks { ratio, per_head }),
                rel: None,
                lse: None,
            } if self.is_decode_plan(*plan) => attn::decode_selected(
                self.ctx(),
                self.tensor(*q)?,
                self.decode_plan(*plan)?,
                self.tensor(*selection)?,
                self.pool(*cache)?,
                *window,
                *head_dim,
                *sm_scale,
                *ratio,
                *per_head,
                self.tensor(*o)?,
            ),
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
                // A selection's arm reads no per-lane mask: a lane stating
                // one on a class reading it in no other arm is refused
                // (`Fault::MaskUnread`).
                mask: _,
                bias: None,
                floor: None,
                causal: true,
                selected: Some(poem_ir::Blocks { ratio, per_head }),
                rel: None,
                lse: None,
            } => attn::prefill_selected(
                self.ctx(),
                self.ragged(*q)?,
                self.prefill_plan(*plan)?,
                self.tensor(*selection)?,
                self.pool(*cache)?,
                *window,
                *head_dim,
                *kv_heads,
                *sm_scale,
                *ratio,
                *per_head,
                self.tensor(*o)?,
            ),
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
                let seg_base = self.segments_base(*segments, *q)?;
                if self.try_attn_primitive(
                    "attn.dense",
                    vec![Some(*q), Some(*k), Some(*v), Some(*segments)],
                    vec![Some(*o)],
                    vec![
                        poem_ir::BoundAttr::U32(*head_dim),
                        poem_ir::BoundAttr::F32(*sm_scale),
                        poem_ir::BoundAttr::U32(self.tensor(*q)?.rows),
                        poem_ir::BoundAttr::U32(self.tensor(*segments)?.rows.saturating_sub(1)),
                    ],
                    crate::plugins::PrimitiveMeta {
                        grid_bases: [seg_base, 0],
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                attn::dense::bidirectional(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*v)?,
                    self.tensor(*segments)?,
                    seg_base,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o)?,
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead,
                kv_heads: _,
                causal,
                q,
                plan,
                mask,
                cache,
                window,
                head_dim,
                sm_scale,
                o,
                selection: None,
                bias: None,
                floor: None,
                selected: None,
                rel: None,
                lse: None,
            } if mask.is_some() || !*causal => attn::arbiter::masked_with_scratch(
                self.ctx(),
                self.ragged(*q)?,
                self.prefill_plan(*plan)?,
                self.cut_rows(self.mask_bits(*mask)?)?,
                self.pool(*cache)?,
                *window,
                attn::Front::of(*causal, *ahead),
                *head_dim,
                *sm_scale,
                self.tensor(*o)?,
                self.requests()?,
                self.tuning(),
                &|rows, width| self.partials_for(rows, width),
            ),
            Attn::Paged {
                ceiling: None,
                ahead: None,
                // The fire's masks, as its decode plan binds them
                // (`attn.plan`): each row's word, a lane stating none reading
                // every key.
                mask: _,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                causal: true,
                floor: None,
                sm_scale,
                o,
                lse: Some(lse),
                selection: None,
                bias: None,
                selected: None,
                rel: None,
            } if self.is_decode_plan(*plan) => {
                if !self.tuning().sdpa_mpp()
                    && self.try_attn_primitive(
                        "attn.paged",
                        vec![Some(*q), Some(*plan), Some(*cache)],
                        vec![Some(*o), Some(*lse)],
                        vec![
                            poem_ir::BoundAttr::U32(*head_dim),
                            poem_ir::BoundAttr::U32(*kv_heads),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                attn::decode_lse(
                    self.ctx(),
                    self.tuning(),
                    self.tensor(*q)?,
                    self.decode_plan(*plan)?,
                    self.pool(*cache)?,
                    *window,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o)?,
                    self.tensor(*lse)?,
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead,
                kv_heads: _,
                causal,
                q,
                plan,
                mask,
                cache,
                window,
                head_dim,
                sm_scale,
                o,
                lse: Some(lse),
                selection: None,
                bias: None,
                // This backend splits no prompt's rows, so a replay floor
                // stays 0, as in the plain arms.
                floor: _,
                selected: None,
                rel: None,
            } if mask.is_some() || !*causal => attn::arbiter::masked_lse(
                self.ctx(),
                self.ragged(*q)?,
                self.prefill_plan(*plan)?,
                self.cut_rows(self.mask_bits(*mask)?)?,
                self.pool(*cache)?,
                *window,
                attn::Front::of(*causal, *ahead),
                *head_dim,
                *sm_scale,
                self.tensor(*o)?,
                self.tensor(*lse)?,
                self.requests()?,
                self.tuning(),
            ),
            Attn::Paged {
                ceiling: None,
                ahead: None,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o,
                lse: Some(lse),
                // This backend splits no prompt's rows, so a replay floor stays 0.
                floor: _,
                mask: None,
                selection: None,
                bias: None,
                causal: true,
                selected: None,
                rel: None,
            } => {
                let q_rows = self.tensor(*q)?.rows;
                let reqs = self.requests()?;
                if !self.tuning().sdpa_mpp()
                    && self.try_attn_primitive(
                        "attn.paged",
                        vec![Some(*q), Some(*plan), Some(*cache)],
                        vec![Some(*o), Some(*lse)],
                        vec![
                            poem_ir::BoundAttr::U32(*head_dim),
                            poem_ir::BoundAttr::U32(*kv_heads),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(window.unwrap_or(0)),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(!attn::arbiter::should_tile(
                                q_rows,
                                reqs,
                                self.tuning(),
                            )),
                            poem_ir::BoundAttr::Bool(attn::arbiter::should_mma(
                                *head_dim,
                                self.tuning(),
                            )),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                attn::arbiter::prefill_lse(
                    self.ctx(),
                    self.ragged(*q)?,
                    self.prefill_plan(*plan)?,
                    self.pool(*cache)?,
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    self.tensor(*o)?,
                    self.tensor(*lse)?,
                    reqs,
                    self.tuning(),
                )
            }
            Attn::KvAppend {
                k,
                v: Some(v),
                cache,
                write_page,
                write_offset,
            } => {
                if self.try_attn_primitive(
                    "attn.kv_append",
                    vec![
                        Some(*k),
                        Some(*v),
                        Some(*cache),
                        Some(*write_page),
                        Some(*write_offset),
                    ],
                    vec![],
                    vec![],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                attn::kv_append(
                    self.ctx(),
                    self.tensor(*k)?,
                    self.tensor(*v)?,
                    self.pool(*cache)?,
                    self.tensor(*write_page)?,
                    self.tensor(*write_offset)?,
                )
            }
            Attn::KvAppend {
                k: plane,
                v: None,
                cache,
                write_page,
                write_offset,
            } => {
                if self.try_attn_primitive(
                    "attn.kv_append",
                    vec![
                        Some(*plane),
                        None,
                        Some(*cache),
                        Some(*write_page),
                        Some(*write_offset),
                    ],
                    vec![],
                    vec![],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                attn::kv_append_shared(
                    self.ctx(),
                    self.tensor(*plane)?,
                    self.pool(*cache)?,
                    self.tensor(*write_page)?,
                    self.tensor(*write_offset)?,
                )
            }

            Attn::MlaPlan {
                kv_indptr,
                kv_indices,
                last_page_len,
                kv_len,
                heads: _,
                kv_lora_rank: _,
                plan,
            } => {
                let built = attn::mla::plan(
                    self.ctx(),
                    self.tensor(*kv_indptr)?,
                    self.tensor(*kv_indices)?,
                    self.tensor(*last_page_len)?,
                    self.tensor(*kv_len)?,
                )?;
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
            } => {
                let held = self.tensor(*kv_b)?.dtype;
                if held != poem_ir::Dtype::Bf16 {
                    return Err(crate::kernels_metal::Error::DtypeUnsupported {
                        op: "attn.mla_absorb_q",
                        dtype: held,
                    });
                }
                if self.try_attn_primitive(
                    "attn.mla_absorb_q",
                    vec![Some(*q_nope), Some(*kv_b)],
                    vec![Some(*q_latent)],
                    vec![
                        poem_ir::BoundAttr::U32(*heads),
                        poem_ir::BoundAttr::U32(*kv_lora_rank),
                        poem_ir::BoundAttr::U32(*nope_dim),
                        poem_ir::BoundAttr::U32(*v_head_dim),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                attn::mla::absorb_q(
                    self.ctx(),
                    self.tensor(*q_nope)?,
                    self.tensor(*kv_b)?,
                    *heads,
                    *kv_lora_rank,
                    *nope_dim,
                    *v_head_dim,
                    self.tensor(*q_latent)?,
                )
            }
            Attn::MlaAbsorbOut {
                latent,
                kv_b,
                heads,
                kv_lora_rank,
                v_head_dim,
                nope_dim,
                o,
            } => {
                let held = self.tensor(*kv_b)?.dtype;
                if held != poem_ir::Dtype::Bf16 {
                    return Err(crate::kernels_metal::Error::DtypeUnsupported {
                        op: "attn.mla_absorb_out",
                        dtype: held,
                    });
                }
                if self.try_attn_primitive(
                    "attn.mla_absorb_out",
                    vec![Some(*latent), Some(*kv_b)],
                    vec![Some(*o)],
                    vec![
                        poem_ir::BoundAttr::U32(*heads),
                        poem_ir::BoundAttr::U32(*kv_lora_rank),
                        poem_ir::BoundAttr::U32(*v_head_dim),
                        poem_ir::BoundAttr::U32(*nope_dim),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                attn::mla::absorb_out(
                    self.ctx(),
                    self.tensor(*latent)?,
                    self.tensor(*kv_b)?,
                    *heads,
                    *kv_lora_rank,
                    *v_head_dim,
                    *nope_dim,
                    self.tensor(*o)?,
                )
            }
            Attn::MlaKvAppend {
                kv_c,
                k_pe,
                cache,
                write_page,
                write_offset,
            } => {
                if self.try_attn_primitive(
                    "attn.mla_kv_append",
                    vec![
                        Some(*kv_c),
                        *k_pe,
                        Some(*cache),
                        Some(*write_page),
                        Some(*write_offset),
                    ],
                    vec![],
                    vec![],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                match k_pe {
                    Some(k_pe) => attn::mla::kv_append(
                        self.ctx(),
                        self.tensor(*kv_c)?,
                        self.tensor(*k_pe)?,
                        self.pool(*cache)?,
                        self.tensor(*write_page)?,
                        self.tensor(*write_offset)?,
                    ),
                    None => attn::index::kv_append(
                        self.ctx(),
                        self.tensor(*kv_c)?,
                        self.pool(*cache)?,
                        self.tensor(*write_page)?,
                        self.tensor(*write_offset)?,
                    ),
                }
            }
            Attn::MlaPaged {
                window: Some(_),
                selection: Some(_),
                ..
            } => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
            Attn::MlaPaged {
                q,
                plan: _,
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
                let (positions, request_of_token) = {
                    let fire = self.bindings();
                    (fire.positions, fire.tables.request_of_token)
                };
                if self.is_step_window() {
                    attn::mla::attention_decode(
                        self.ctx(),
                        self.tensor(*q)?,
                        self.tensor(*q_pe)?,
                        self.pool(*cache)?,
                        *window,
                        self.cut_rows(positions)?,
                        self.cut_rows(request_of_token)?,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o)?,
                        lse.map(|lse| self.tensor(lse)).transpose()?,
                    )
                } else {
                    attn::mla::attention_prefill(
                        self.ctx(),
                        self.ragged(*q)?,
                        self.tensor(*q_pe)?,
                        self.pool(*cache)?,
                        *window,
                        self.cut_rows(positions)?,
                        self.cut_rows(request_of_token)?,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o)?,
                        lse.map(|lse| self.tensor(lse)).transpose()?,
                    )
                }
            }
            Attn::MlaPaged {
                q,
                plan: _,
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
                let (positions, request_of_token) = {
                    let fire = self.bindings();
                    (fire.positions, fire.tables.request_of_token)
                };
                if self.is_step_window() {
                    attn::mla::attention_decode_selected(
                        self.ctx(),
                        self.tensor(*q)?,
                        self.tensor(*q_pe)?,
                        self.tensor(*selection)?,
                        self.pool(*cache)?,
                        self.cut_rows(positions)?,
                        self.cut_rows(request_of_token)?,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o)?,
                        lse.map(|lse| self.tensor(lse)).transpose()?,
                    )
                } else {
                    attn::mla::attention_prefill_selected(
                        self.ctx(),
                        self.ragged(*q)?,
                        self.tensor(*q_pe)?,
                        self.tensor(*selection)?,
                        self.pool(*cache)?,
                        self.cut_rows(positions)?,
                        self.cut_rows(request_of_token)?,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o)?,
                        lse.map(|lse| self.tensor(lse)).transpose()?,
                    )
                }
            }

            Attn::Paged {
                selection: None,
                bias: Some(_),
                lse: None,
                ..
            } => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
            Attn::Ragged {
                q,
                k,
                v,
                q_indptr,
                kv_indptr,
                head_dim,
                kv_heads,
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
                // The tensor-op form is the host's: a manifest knows no GPU's,
                // and reads its operands as laid.
                let manifest =
                    !clips && attn::ragged::nax_split(self.tuning(), *head_dim).is_none();
                let mask = match (mask, self.group_mask(*q_indptr, *kv_indptr)) {
                    (RaggedMask::Stated, Some(stated)) => attn::ragged::RaggedMask::Custom {
                        bits: stated.bits,
                        indptr: stated.indptr,
                    },
                    (RaggedMask::None | RaggedMask::GroupBlockDiagonal, Some(_)) => {
                        return Err(crate::kernels_metal::Error::Backend {
                            op: "attn.ragged",
                            detail: "a lane states an attention mask over an attention its model states \
                                     none on: only an attention its text gives \
                                     `mask = True` reads a lane's mask"
                                .to_string(),
                        });
                    }
                    (
                        RaggedMask::None | RaggedMask::GroupBlockDiagonal | RaggedMask::Stated,
                        None,
                    ) => {
                        if manifest
                            && self.try_attn_primitive(
                                "attn.ragged",
                                vec![
                                    Some(*q),
                                    Some(*k),
                                    Some(*v),
                                    Some(*q_indptr),
                                    Some(*kv_indptr),
                                    None,
                                ],
                                vec![Some(*o)],
                                vec![
                                    poem_ir::BoundAttr::U32(*head_dim),
                                    poem_ir::BoundAttr::U32(*kv_heads),
                                    poem_ir::BoundAttr::F32(*sm_scale),
                                    poem_ir::BoundAttr::Str("none".to_owned()),
                                    poem_ir::BoundAttr::U32(0),
                                    poem_ir::BoundAttr::U32(self.uncut(*q)?.rows),
                                ],
                                crate::plugins::PrimitiveMeta::default(),
                            )?
                        {
                            return Ok(());
                        }
                        attn::ragged::RaggedMask::Segments
                    }
                    (RaggedMask::RelativeBias { .. }, Some(_)) => {
                        return Err(crate::kernels_metal::Error::Backend {
                            op: "attn.ragged",
                            detail: "a lane states an attention mask over an attention the \
                                     model already biases (a relative bias); the two do not \
                                     compose"
                                .to_string(),
                        });
                    }
                    (
                        RaggedMask::RelativeBias {
                            table,
                            max_len,
                            gate,
                        },
                        None,
                    ) => {
                        if manifest
                            && gate.is_none()
                            && self.try_attn_primitive(
                                "attn.ragged",
                                vec![
                                    Some(*q),
                                    Some(*k),
                                    Some(*v),
                                    Some(*q_indptr),
                                    Some(*kv_indptr),
                                    Some(*table),
                                ],
                                vec![Some(*o)],
                                vec![
                                    poem_ir::BoundAttr::U32(*head_dim),
                                    poem_ir::BoundAttr::U32(*kv_heads),
                                    poem_ir::BoundAttr::F32(*sm_scale),
                                    poem_ir::BoundAttr::Str("bias".to_owned()),
                                    poem_ir::BoundAttr::U32(*max_len),
                                    poem_ir::BoundAttr::U32(self.uncut(*q)?.rows),
                                ],
                                crate::plugins::PrimitiveMeta::default(),
                            )?
                        {
                            return Ok(());
                        }
                        attn::ragged::RaggedMask::RelativeBias {
                            table: self.tensor(*table)?,
                            max_len: *max_len,
                            gate: gate.map(|gate| self.attended(gate)).transpose()?,
                        }
                    }
                };
                attn::ragged::forward(
                    self.ctx(),
                    self.tuning(),
                    self.attended(*q)?,
                    self.attended(*k)?,
                    self.attended(*v)?,
                    self.attended(*q_indptr)?,
                    self.attended(*kv_indptr)?,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    &mask,
                    self.attended(*o)?,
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
                score: score @ (IndexScore::Pooled | IndexScore::PooledTokens),
                selection,
            } => {
                let scores = self.index_scores(*score, *ratio)?;
                let fire = self.bindings();
                let (positions, request_of_token) = (fire.positions, fire.tables.request_of_token);
                let topk = if *score == IndexScore::PooledTokens {
                    attn::index::topk_tokens
                } else {
                    attn::index::topk
                };
                topk(
                    self.ctx(),
                    self.tensor(*q)?,
                    weights.map(|w| self.tensor(w)).transpose()?,
                    self.pool(*keys)?,
                    self.cut_rows(positions)?,
                    self.cut_rows(request_of_token)?,
                    scores,
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    self.tensor(*selection)?,
                )
            }
            Attn::IndexTopk {
                q,
                weights: None,
                keys,
                heads,
                head_dim,
                top_k,
                ratio,
                score: IndexScore::BlockMax,
                selection,
            } => {
                let scores = self.index_scores(IndexScore::BlockMax, *ratio)?;
                let fire = self.bindings();
                let (positions, request_of_token) = (fire.positions, fire.tables.request_of_token);
                attn::index::topk_block_max(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.pool(*keys)?,
                    self.cut_rows(positions)?,
                    self.cut_rows(request_of_token)?,
                    scores,
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    self.tensor(*selection)?,
                )
            }
            Attn::IndexTopk {
                score: IndexScore::BlockMax,
                ..
            } => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
            Attn::IndexBlockMean {
                boundary_pos,
                boundary_req,
                keys,
                head_dim,
                ratio,
                entries,
            } => attn::index::block_mean(
                self.ctx(),
                self.tensor(*boundary_pos)?,
                self.tensor(*boundary_req)?,
                self.pool(*keys)?,
                *head_dim,
                *ratio,
                self.tensor(*entries)?,
            ),

            Attn::PoolBoundary {
                positions,
                row_valid,
                ratio,
                boundary_pos,
                boundary_req,
                boundary_rope,
            } => {
                let req_of_token = self.cut_rows(self.bindings().tables.request_of_token)?;
                let is_step = self.is_step_window();
                let b_rows = self.tensor(*boundary_pos)?.rows;
                let reqs = self.requests()?;
                if self.try_attn_primitive(
                    "attn.pool_boundary",
                    vec![Some(*positions), Some(*row_valid)],
                    vec![
                        Some(*boundary_pos),
                        Some(*boundary_req),
                        Some(*boundary_rope),
                    ],
                    vec![
                        poem_ir::BoundAttr::U32(*ratio),
                        poem_ir::BoundAttr::U32(b_rows),
                        poem_ir::BoundAttr::Bool(is_step),
                        poem_ir::BoundAttr::U32(reqs),
                    ],
                    crate::plugins::PrimitiveMeta {
                        grid_bases: [0, 0],
                        extra_buf: Some(req_of_token.arg()),
                    },
                )? {
                    return Ok(());
                }
                if is_step {
                    attn::pool::boundary_decode(
                        self.ctx(),
                        self.tensor(*positions)?,
                        req_of_token,
                        self.tensor(*row_valid)?,
                        *ratio,
                        self.tensor(*boundary_pos)?,
                        self.tensor(*boundary_req)?,
                        self.tensor(*boundary_rope)?,
                    )
                } else {
                    attn::pool::boundary_prefill(
                        self.ctx(),
                        self.ragged(*positions)?,
                        req_of_token,
                        self.tensor(*row_valid)?,
                        *ratio,
                        self.tensor(*boundary_pos)?,
                        self.tensor(*boundary_req)?,
                        self.tensor(*boundary_rope)?,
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
                let state = self.pool_state(*pages)?;
                attn::pool::gather(
                    self.ctx(),
                    self.tensor(*boundary_pos)?,
                    self.tensor(*boundary_req)?,
                    self.pool(*pages)?,
                    *head_dim,
                    *ratio,
                    state,
                    ape.map(|id| self.tensor(id)).transpose()?,
                    self.tensor(*entries)?,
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
                let state = self.pool_state(*pages)?;
                attn::pool::state_write(
                    self.ctx(),
                    self.tensor(*kv)?,
                    self.tensor(*score)?,
                    self.pool(*pages)?,
                    self.tensor(*write_page)?,
                    self.tensor(*write_offset)?,
                    *head_dim,
                    *ratio,
                    state,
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
            } => attn::pool::kv_append(
                self.ctx(),
                self.tensor(*entries)?,
                self.tensor(*boundary_pos)?,
                self.tensor(*boundary_req)?,
                self.pool(*into)?,
                self.tensor(*write_page)?,
                self.tensor(*write_offset)?,
            ),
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
            } => attn::pool::attention_lse(
                self.ctx(),
                self.tensor(*q)?,
                self.tensor(*positions)?,
                self.tensor(*request_of_token)?,
                self.pool(*entries)?,
                *ratio,
                *heads,
                *head_dim,
                *sm_scale,
                self.tensor(*o)?,
                self.tensor(*lse)?,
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
            } => attn::pool::attention_lse_selected(
                self.ctx(),
                self.tensor(*q)?,
                self.tensor(*positions)?,
                self.tensor(*request_of_token)?,
                self.tensor(*selection)?,
                self.pool(*entries)?,
                *ratio,
                *top_k,
                *heads,
                *head_dim,
                *sm_scale,
                self.tensor(*o)?,
                self.tensor(*lse)?,
            ),
            // A selection, a window, a relative bias, a mask, a floor and a
            // ceiling no kernel here combines.
            Attn::Paged { .. } | Attn::PoolLse { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
        }
    }
}
