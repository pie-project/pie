use crate::lower::stablehlo::attn;
use poem_exec::{DispatchAttn, KernelError};
use poem_ir::{Attn, IndexScore, Operands, StructKind};

use crate::run::{Run, StructSlot};

impl DispatchAttn for Run<'_> {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        self.attention(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    /// What this fire appended to `cache`, for a prefill reading it.
    fn fresh(
        &self,
        cache: poem_ir::ValueId,
    ) -> Option<crate::lower::stablehlo::attn::flash::Appended> {
        self.appended
            .iter()
            .find(|(c, _)| *c == cache)
            .map(|&(_, a)| a)
    }

    fn requests(&self) -> u32 {
        u32::try_from(self.qo_indptr_host().len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    fn attention(&mut self, op: &Attn) -> Result<(), crate::lower::stablehlo::Error> {
        // A latent attention through a selection of every key its rows see
        // reads their causal range: the unselected walk (blocked for a
        // prompt), not a gather of each row's list.
        if let Attn::MlaPaged {
            selection: Some(s), ..
        } = op
            && self.full_selections.contains(&(*s, 1))
        {
            let mut op = op.clone();
            if let Attn::MlaPaged { selection, .. } = &mut op {
                *selection = None;
            }
            return self.attention(&op);
        }
        // So does a pooled reading through a selection of every closed entry.
        if let Attn::PoolLse {
            selection: Some(s),
            ratio,
            ..
        } = op
            && self.full_selections.contains(&(*s, *ratio))
        {
            let mut op = op.clone();
            if let Attn::PoolLse {
                selection, top_k, ..
            } = &mut op
            {
                *selection = None;
                *top_k = None;
            }
            return self.attention(&op);
        }
        // A row's first and last keys are its own to state: refused where no
        // kernel here reads them, never read as a causal row's. A readout row
        // attends by the fire's tables, which hold none a row.
        if let Attn::Paged {
            floor,
            ceiling,
            q,
            selection,
            bias,
            selected,
            rel,
            ..
        } = op
            && (floor.is_some() || ceiling.is_some())
        {
            let readout = self.reads_out(*q);
            let beside = selection.is_some() || bias.is_some() || selected.is_some();
            if readout || beside || rel.is_some() {
                return Err(crate::lower::stablehlo::Error::Backend {
                    op: "attn.paged",
                    detail: format!(
                        "a row states its first or last key (`floor`, `ceiling`) {}, which no \
                         kernel of this backend serves yet",
                        if readout {
                            "over a lane's readout row"
                        } else {
                            "beside a selection or a bias"
                        }
                    ),
                });
            }
        }
        match op {
            // A capturing lane's rows lie in its reading program's guest
            // region (`poem_ir::Dim::Capturing`); this backend lays none
            // yet, so a capturing fire is refused by name.
            Attn::ScoreCapture { .. } | Attn::ScorePages { .. } => {
                Err(crate::lower::stablehlo::Error::Backend {
                    op: "attn.score_capture",
                    detail: "this backend does not yet lay a capturing lane's score rows in its \
                         reading program's guest region"
                        .to_string(),
                })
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
            } => crate::lower::lower(self.ctx(), |l| {
                let grid_v = l.read(self.tensor(*grid))?;
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let v_v = l.read(self.tensor(*v))?;
                let rel = crate::lower::stablehlo::attn::rel_pos::Rel {
                    proj: l.read(self.tensor(*rel_k))?,
                    u: l.read(self.tensor(*bias_u))?,
                    v: l.read(self.tensor(*bias_v))?,
                    base: *base,
                };
                let o_y = self.tensor(*o);
                let v = crate::lower::stablehlo::attn::rel_pos::attention(
                    l.f(),
                    q_v,
                    k_v,
                    v_v,
                    grid_v,
                    rel,
                    *heads,
                    *sm_scale,
                    *chunks,
                    o_y.landing(),
                    self.grid_base(*grid, *q)?,
                )?;
                l.land(o_y, v)
            }),
            Attn::VoxelWindow { .. } => Err(crate::lower::stablehlo::Error::Unsupported {
                op: "attn.voxel_window",
            }),
            Attn::Channel {
                q,
                k,
                v,
                grid,
                head_dim,
                o,
            } => crate::lower::lower(self.ctx(), |l| {
                let grid_v = l.read(self.tensor(*grid))?;
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let v_v = l.read(self.tensor(*v))?;
                let o_y = self.tensor(*o);
                let v = crate::lower::stablehlo::attn::channel::attention(
                    l.f(),
                    q_v,
                    k_v,
                    v_v,
                    grid_v,
                    *head_dim,
                    o_y.landing(),
                    self.grid_base(*grid, *q)?,
                )?;
                l.land(o_y, v)
            }),
            Attn::Voxel {
                q,
                k,
                v,
                grid,
                segment: how,
                sm_scale,
                o,
            } => crate::lower::lower(self.ctx(), |l| {
                let grid_v = l.read(self.tensor(*grid))?;
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let v_v = l.read(self.tensor(*v))?;
                let o_y = self.tensor(*o);
                let v = crate::lower::stablehlo::attn::voxel::attention(
                    l.f(),
                    q_v,
                    k_v,
                    v_v,
                    grid_v,
                    *how,
                    *sm_scale,
                    o_y.landing(),
                    self.grid_base(*grid, *q)?,
                )?;
                l.land(o_y, v)
            }),
            Attn::Plan {
                kv_indptr: _,
                kv_indices: _,
                last_page_len: _,
                kv_len,
                q_heads: _,
                kv_heads: _,
                head_dim: _,
                window: _,
                plan,
            } => {
                match self.declared(*plan) {
                    StructKind::AttnPlan => {}
                    other => panic!(
                        "`attn.plan` defines a {other:?}, which is no \
                         attn plan kind"
                    ),
                }
                let kv_len = self.tensor(*kv_len);
                let fire = self.bindings();
                let (positions, t) = (fire.cache_rows, fire.tables);

                if self.is_step_window() {
                    let built = attn::plan_decode(
                        kv_len,
                        self.cut_rows(positions),
                        self.cut_rows(t.request_of_token),
                        self.cut_rows(t.mask),
                        self.cut_rows(t.mask_enabled),
                        t.mask_stride,
                    )?;
                    self.put(*plan, StructSlot::Decode(built));
                } else {
                    let built = attn::plan_prefill(
                        kv_len,
                        self.cut_rows(positions),
                        self.cut_rows(t.request_of_token),
                        self.cut_rows(t.mask),
                        self.cut_rows(t.mask_enabled),
                        t.mask_stride,
                    )?;
                    self.put(*plan, StructSlot::Prefill(built));
                }
                Ok(())
            }
            Attn::Paged {
                ceiling,
                ahead: None,
                // The decode plan holds the fire's masks, and the walk applies them.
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
            } if self.is_decode_plan(*plan)
                || (self.reads_out(*q) && self.attends_a_row_a_lane(*q)) =>
            {
                let pool = *self.pool(*cache);
                let decoded = if self.is_decode_plan(*plan) {
                    *self.decode_plan(*plan)
                } else {
                    self.readout_decode_plan(*plan)
                };
                let call = attn::decode(
                    self.tensor(*q),
                    &decoded,
                    *window,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o),
                )?
                .reading(
                    None,
                    floor.map(|first| self.tensor(first)),
                    ceiling.map(|last| self.tensor(last)),
                );
                if self.reads_out(*q) {
                    let fire = self.bindings();
                    return crate::lower::attn::attend_readouts(
                        self.ctx(),
                        call,
                        pool,
                        self.fresh(*cache),
                        self.readouts(),
                        fire.cache_rows,
                        fire.tables.request_of_token,
                    );
                }
                crate::lower::attn::attend(self.ctx(), call, pool)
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
                let pool = *self.pool(*cache);
                let call = attn::arbiter::prefill(
                    self.ragged(*q),
                    &self.prefill_plan(*plan),
                    &pool,
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    self.tensor(*o),
                    self.requests(),
                )?;
                crate::lower::attn::attend_fresh(self.ctx(), call, pool, self.fresh(*cache))
            }

            Attn::ReplayFloor {
                positions,
                state,
                mark,
                floor,
            } => crate::lower::attn::replay_floor(
                self.ctx(),
                self.ragged(*positions),
                self.recurrent(*state),
                *mark,
                self.tensor(*floor),
            ),
            Attn::KvEnds {
                request_of_token,
                cache,
                ends,
            } => {
                // The pool's last-page depths: the geometry its page table
                // was staged with.
                let pool = *self.pool(*cache);
                let last_page_len = self
                    .bindings()
                    .geometry
                    .iter()
                    .find(|g| g.indptr == Some(pool.page_indptr))
                    .and_then(|g| g.last_page_len)
                    .ok_or(crate::lower::stablehlo::Error::Unsupported { op: op.name() })?;
                crate::lower::attn::kv_ends(
                    self.ctx(),
                    self.tensor(*request_of_token),
                    &pool,
                    poem_exec::fire::reach::ByFireLane::whole(last_page_len),
                    self.tensor(*ends),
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
                let o = self.tensor(*o);
                let lse = self.temp(o.rows, o.width / (*head_dim).max(1), poem_ir::Dtype::F32);
                crate::lower::attn::window_sink(
                    self.ctx(),
                    self.tensor(*q),
                    self.tensor(*positions),
                    self.tensor(*request_of_token),
                    *self.pool(*cache),
                    self.tensor(*sink),
                    *window,
                    *head_dim,
                    *sm_scale,
                    o,
                    lse,
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead: None,
                // The decode plan holds the fire's masks, and the walk hides
                // their keys among those the selection names.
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
            } if self.is_decode_plan(*plan) => {
                let pool = *self.pool(*cache);
                let call = attn::decode_selected(
                    self.tensor(*q),
                    self.decode_plan(*plan),
                    self.tensor(*selection),
                    *window,
                    *head_dim,
                    *sm_scale,
                    *ratio,
                    *per_head,
                    self.tensor(*o),
                )?;
                crate::lower::attn::attend(self.ctx(), call, pool)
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
                mask,
                bias: None,
                floor: None,
                causal: true,
                selected: Some(poem_ir::Blocks { ratio, per_head }),
                rel: None,
                lse: None,
            } => {
                let pool = *self.pool(*cache);
                let mut plan = self.prefill_plan(*plan);
                plan.mask = self.cut_rows(self.mask_bits(*mask));
                let call = attn::prefill_selected(
                    self.ragged(*q),
                    &plan,
                    self.tensor(*selection),
                    &pool,
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    *ratio,
                    *per_head,
                    self.tensor(*o),
                )?;
                crate::lower::attn::attend(self.ctx(), call, pool)
            }
            Attn::Dense {
                q,
                k,
                v,
                segments,
                head_dim,
                sm_scale,
                o,
            } => crate::lower::attn::dense::bidirectional(
                self.ctx(),
                self.tensor(*q),
                self.tensor(*k),
                self.tensor(*v),
                (
                    self.tensor(*segments),
                    self.segments_base("attn.dense", *segments, *q)?,
                ),
                *head_dim,
                *sm_scale,
                self.tensor(*o),
            ),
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
                let stated = self.group_mask(*q_indptr, *kv_indptr);
                let mask = match (mask, stated) {
                    (poem_ir::RaggedMask::Stated, Some(stated)) => {
                        attn::ragged::RaggedMask::Custom {
                            bits: stated.bits,
                            indptr: stated.indptr,
                        }
                    }
                    (
                        poem_ir::RaggedMask::None | poem_ir::RaggedMask::GroupBlockDiagonal,
                        Some(_),
                    ) => {
                        return Err(crate::lower::stablehlo::Error::Backend {
                            op: "attn.ragged",
                            detail: "a lane states an attention mask over an attention its model states \
                                     none on: only an attention its text gives \
                                     `mask = True` reads a lane's mask"
                                .to_string(),
                        });
                    }
                    (poem_ir::RaggedMask::RelativeBias { .. }, Some(_)) => {
                        return Err(crate::lower::stablehlo::Error::Backend {
                            op: "attn.ragged",
                            detail: "a lane states an attention mask over an attention the \
                                     model already biases (a relative bias); the two do not \
                                     compose"
                                .to_string(),
                        });
                    }
                    (
                        poem_ir::RaggedMask::None
                        | poem_ir::RaggedMask::GroupBlockDiagonal
                        | poem_ir::RaggedMask::Stated,
                        None,
                    ) => attn::ragged::RaggedMask::Segments,
                    (
                        poem_ir::RaggedMask::RelativeBias {
                            table,
                            max_len,
                            gate,
                        },
                        None,
                    ) => attn::ragged::RaggedMask::RelativeBias {
                        table: self.tensor(*table),
                        max_len: *max_len,
                        gate: gate.map(|gate| self.tensor(gate)),
                    },
                };
                crate::lower::attn::ragged::forward(
                    self.ctx(),
                    self.tensor(*q),
                    self.tensor(*k),
                    self.tensor(*v),
                    (
                        self.tensor(*q_indptr),
                        self.segments_base("attn.ragged", *q_indptr, *q)?,
                    ),
                    (
                        self.tensor(*kv_indptr),
                        self.segments_base("attn.ragged", *kv_indptr, *k)?,
                    ),
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    &mask,
                    self.tensor(*o),
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead: None,
                // A lane stating a mask is refused beside a bias
                // (`Fault::MaskUnread`), so the masks state none.
                mask: _,
                q,
                plan,
                cache,
                bias: Some(bias),
                window,
                head_dim,
                kv_heads: _,
                causal: true,
                floor: None,
                sm_scale,
                o,
                selection: None,
                selected: None,
                rel:
                    Some(poem_ir::Relative {
                        extent,
                        log_floor,
                        log_alpha,
                    }),
                lse,
            } if self.is_decode_plan(*plan) => {
                let pool = *self.pool(*cache);
                let call = attn::rel::decode_rel(
                    self.tensor(*q),
                    self.decode_plan(*plan),
                    attn::rel::RelBias {
                        bias: self.tensor(*bias),
                        extent: *extent,
                        log_floor: *log_floor,
                        log_alpha: *log_alpha,
                    },
                    *window,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o),
                    lse.map(|lse| self.tensor(lse)),
                )?;
                crate::lower::attn::attend(self.ctx(), call, pool)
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
                mask: None,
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
                let pool = *self.pool(*cache);
                let call = attn::rel::prefill_rel(
                    self.ragged(*q),
                    &self.prefill_plan(*plan),
                    &pool,
                    attn::rel::RelBias {
                        bias: self.tensor(*bias),
                        extent: *extent,
                        log_floor: *log_floor,
                        log_alpha: *log_alpha,
                    },
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    self.tensor(*o),
                    lse.map(|lse| self.tensor(lse)),
                )?;
                crate::lower::attn::attend(self.ctx(), call, pool)
            }
            Attn::Paged {
                ceiling,
                ahead,
                q,
                plan,
                mask,
                cache,
                window,
                head_dim,
                kv_heads: _,
                causal,
                sm_scale,
                o,
                selection: None,
                bias: None,
                floor,
                selected: None,
                rel: None,
                lse: None,
            } if mask.is_some() || !*causal || floor.is_some() || ceiling.is_some() => {
                let pool = *self.pool(*cache);
                let call = attn::arbiter::masked(
                    self.ragged(*q),
                    &self.prefill_plan(*plan),
                    self.cut_rows(self.mask_bits(*mask)),
                    *window,
                    *causal,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o),
                    self.requests(),
                )?
                .reading(
                    *ahead,
                    floor.map(|first| self.tensor(first)),
                    ceiling.map(|last| self.tensor(last)),
                );
                crate::lower::attn::attend_fresh(self.ctx(), call, pool, self.fresh(*cache))
            }
            Attn::Paged {
                ceiling,
                ahead: None,
                // The decode plan holds the fire's masks, and the walk applies them.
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
                lse: Some(lse),
                selection: None,
                bias: None,
                selected: None,
                rel: None,
            } if self.is_decode_plan(*plan) => {
                let pool = *self.pool(*cache);
                let call = attn::decode_lse(
                    self.tensor(*q),
                    self.decode_plan(*plan),
                    *window,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o),
                    self.tensor(*lse),
                )?
                .reading(
                    None,
                    floor.map(|first| self.tensor(first)),
                    ceiling.map(|last| self.tensor(last)),
                );
                crate::lower::attn::attend(self.ctx(), call, pool)
            }
            Attn::Paged {
                ceiling,
                ahead,
                q,
                plan,
                mask,
                cache,
                window,
                head_dim,
                kv_heads: _,
                causal,
                sm_scale,
                o,
                lse: Some(lse),
                selection: None,
                bias: None,
                floor,
                selected: None,
                rel: None,
            } if mask.is_some() || !*causal || floor.is_some() || ceiling.is_some() => {
                let pool = *self.pool(*cache);
                let call = attn::arbiter::masked_lse(
                    self.ragged(*q),
                    &self.prefill_plan(*plan),
                    self.cut_rows(self.mask_bits(*mask)),
                    *window,
                    *causal,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o),
                    self.tensor(*lse),
                    self.requests(),
                )?
                .reading(
                    *ahead,
                    floor.map(|first| self.tensor(first)),
                    ceiling.map(|last| self.tensor(last)),
                );
                crate::lower::attn::attend_fresh(self.ctx(), call, pool, self.fresh(*cache))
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
                lse: Some(lse),
                floor: None,
                mask: None,
                selection: None,
                bias: None,
                causal: true,
                selected: None,
                rel: None,
            } => {
                let pool = *self.pool(*cache);
                let call = attn::arbiter::prefill_lse(
                    self.ragged(*q),
                    &self.prefill_plan(*plan),
                    &pool,
                    *window,
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    self.tensor(*o),
                    self.tensor(*lse),
                    self.requests(),
                )?;
                crate::lower::attn::attend_fresh(self.ctx(), call, pool, self.fresh(*cache))
            }
            Attn::KvAppend {
                k,
                v: Some(v),
                cache,
                write_page,
                write_offset,
            } => {
                let read = crate::lower::attn::kv_append(
                    self.ctx(),
                    self.tensor(*k),
                    self.tensor(*v),
                    self.pool(*cache),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                )?;
                self.appended.retain(|(c, _)| c != cache);
                if let Some(read) = read {
                    self.appended.push((*cache, read));
                }
                Ok(())
            }
            Attn::KvAppend {
                k: plane,
                v: None,
                cache,
                write_page,
                write_offset,
            } => crate::lower::attn::kv_append_shared(
                self.ctx(),
                self.tensor(*plane),
                self.pool(*cache),
                self.tensor(*write_page),
                self.tensor(*write_offset),
            ),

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
                    self.tensor(*kv_indptr),
                    self.tensor(*kv_indices),
                    self.tensor(*last_page_len),
                    self.tensor(*kv_len),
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
            } => crate::lower::attn::mla::absorb_q(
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
                self.tensor(*q_latent),
            ),
            Attn::MlaAbsorbOut {
                latent,
                kv_b,
                heads,
                kv_lora_rank,
                v_head_dim,
                nope_dim,
                o,
            } => crate::lower::attn::mla::absorb_out(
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
                self.tensor(*o),
            ),
            Attn::MlaKvAppend {
                kv_c,
                k_pe,
                cache,
                write_page,
                write_offset,
            } => match k_pe {
                Some(k_pe) => crate::lower::attn::mla::kv_append(
                    self.ctx(),
                    self.tensor(*kv_c),
                    self.tensor(*k_pe),
                    self.pool(*cache),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                ),
                None => crate::lower::attn::index::kv_append(
                    self.ctx(),
                    self.tensor(*kv_c),
                    self.pool(*cache),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                ),
            },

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
                    (fire.cache_rows, fire.tables.request_of_token)
                };
                let call = if self.is_step_window() {
                    attn::mla::attention_decode(
                        self.tensor(*q),
                        self.tensor(*q_pe),
                        self.cut_rows(positions),
                        self.cut_rows(request_of_token),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o),
                    )
                } else {
                    attn::mla::attention_prefill(
                        self.ragged(*q),
                        self.tensor(*q_pe),
                        self.cut_rows(positions),
                        self.cut_rows(request_of_token),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o),
                    )
                }
                .within(*window);
                // the per-head log-sum-exp a sink rescales by, where asked
                match lse {
                    Some(lse) => crate::lower::attn::mla::flash_lse(
                        self.ctx(),
                        call,
                        *self.pool(*cache),
                        self.tensor(*lse),
                    ),
                    None => crate::lower::attn::mla::flash(self.ctx(), call, *self.pool(*cache)),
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
                    (fire.cache_rows, fire.tables.request_of_token)
                };
                let call = if self.is_step_window() {
                    attn::mla::attention_decode_selected(
                        self.tensor(*q),
                        self.tensor(*q_pe),
                        self.tensor(*selection),
                        self.cut_rows(positions),
                        self.cut_rows(request_of_token),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o),
                    )
                } else {
                    attn::mla::attention_prefill_selected(
                        self.ragged(*q),
                        self.tensor(*q_pe),
                        self.tensor(*selection),
                        self.cut_rows(positions),
                        self.cut_rows(request_of_token),
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        self.tensor(*o),
                    )
                };
                // the per-head log-sum-exp a sink rescales by, where asked
                match lse {
                    Some(lse) => crate::lower::attn::mla::flash_lse(
                        self.ctx(),
                        call,
                        *self.pool(*cache),
                        self.tensor(*lse),
                    ),
                    None => crate::lower::attn::mla::flash(self.ctx(), call, *self.pool(*cache)),
                }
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
                let pool = self.pool(*keys);
                if *score == IndexScore::Pooled
                    && i64::from(pool.max_pages) * i64::from(pool.page_size)
                        / i64::from((*ratio).max(1))
                        <= i64::from(*top_k)
                {
                    self.full_selections.push((*selection, (*ratio).max(1)));
                }
                let fire = self.bindings();
                let (positions, request_of_token) = (fire.cache_rows, fire.tables.request_of_token);
                crate::lower::attn::index::topk(
                    self.ctx(),
                    self.tensor(*q),
                    weights.map(|w| self.tensor(w)),
                    self.pool(*keys),
                    self.cut_rows(positions),
                    self.cut_rows(request_of_token),
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    *score == IndexScore::PooledTokens,
                    self.tensor(*selection),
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
                let fire = self.bindings();
                let (positions, request_of_token) = (fire.cache_rows, fire.tables.request_of_token);
                crate::lower::attn::index::topk_block_max(
                    self.ctx(),
                    self.tensor(*q),
                    self.pool(*keys),
                    self.cut_rows(positions),
                    self.cut_rows(request_of_token),
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    self.tensor(*selection),
                )
            }
            Attn::IndexTopk {
                score: IndexScore::BlockMax,
                ..
            } => Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),

            Attn::IndexBlockMean {
                boundary_pos,
                boundary_req,
                keys,
                head_dim,
                ratio,
                entries,
            } => crate::lower::attn::index::block_mean(
                self.ctx(),
                self.tensor(*boundary_pos),
                self.tensor(*boundary_req),
                self.pool(*keys),
                *head_dim,
                *ratio,
                self.tensor(*entries),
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
                    crate::lower::attn::pool::boundary_decode(
                        self.ctx(),
                        self.tensor(*positions),
                        self.cut_rows(self.bindings().tables.request_of_token),
                        self.tensor(*row_valid),
                        *ratio,
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        self.tensor(*boundary_rope),
                    )
                } else {
                    crate::lower::attn::pool::boundary_prefill(
                        self.ctx(),
                        self.ragged(*positions),
                        self.cut_rows(self.bindings().tables.request_of_token),
                        self.tensor(*row_valid),
                        *ratio,
                        self.tensor(*boundary_pos),
                        self.tensor(*boundary_req),
                        self.tensor(*boundary_rope),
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
                let Some(([state_kv, state_score], state_maps)) = self.pool_state(*pages) else {
                    return Err(crate::lower::stablehlo::Error::Unsupported {
                        op: "attn.pool_gather",
                    });
                };
                crate::lower::attn::pool::gather(
                    self.ctx(),
                    self.tensor(*boundary_pos),
                    self.tensor(*boundary_req),
                    self.pool(*pages),
                    *head_dim,
                    *ratio,
                    state_kv,
                    state_score,
                    state_maps,
                    ape.map(|id| self.tensor(id)),
                    self.tensor(*entries),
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
                let Some(([state_kv, state_score], state_maps)) = self.pool_state(*pages) else {
                    return Err(crate::lower::stablehlo::Error::Unsupported {
                        op: "attn.pool_state_write",
                    });
                };
                crate::lower::attn::pool::state_write(
                    self.ctx(),
                    self.tensor(*kv),
                    self.tensor(*score),
                    self.pool(*pages),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                    *head_dim,
                    *ratio,
                    state_kv,
                    state_score,
                    state_maps,
                )
            }
            Attn::PoolKvAppend {
                entries,
                boundary_pos,
                boundary_req,
                pool: into,
                ratio,
                ..
            } => crate::lower::attn::pool::kv_append(
                self.ctx(),
                self.tensor(*entries),
                self.tensor(*boundary_pos),
                self.tensor(*boundary_req),
                self.pool(*into),
                *ratio,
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
            } => {
                let pool = *self.pool(*entries);
                let call = attn::pool::attention_lse(
                    self.tensor(*q),
                    self.tensor(*positions),
                    self.tensor(*request_of_token),
                    &pool,
                    *ratio,
                    *heads,
                    *head_dim,
                    *sm_scale,
                    self.tensor(*o),
                    self.tensor(*lse),
                )?;
                crate::lower::attn::pool::lse(self.ctx(), call, pool)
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
                let pool = *self.pool(*entries);
                let call = attn::pool::attention_lse_selected(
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
                    self.tensor(*o),
                    self.tensor(*lse),
                )?;
                crate::lower::attn::pool::lse(self.ctx(), call, pool)
            }
            // A selection, a window, a relative bias and a mask no kernel here
            // combines.
            Attn::Paged { .. } | Attn::MlaPaged { .. } | Attn::PoolLse { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
        }
    }
}

impl Run<'_> {
    /// `t`'s first rows, as many as `like` has, when it has more.
    pub(crate) fn first_rows(
        &self,
        t: crate::handle::Tensor,
        like: poem_ir::ValueId,
    ) -> crate::handle::Tensor {
        let rows = self.tensor(like).rows;
        if t.rows > rows {
            self.handles().cut(t, 0, rows)
        } else {
            t
        }
    }

    /// A weight read as a plain `[n, k]` array: its handle, or a bank
    /// decoded to bf16 into a fire temp first (backend-cuda
    /// `dense_or_decoded`).
    pub(crate) fn dense_or_decoded(
        &self,
        op: &'static str,
        w: poem_ir::ValueId,
        n: u32,
        k: u32,
    ) -> Result<crate::handle::Tensor, crate::lower::stablehlo::Error> {
        match self.banked(w) {
            Some(bank) => {
                let out = self.temp(n, k, poem_ir::Dtype::Bf16);
                crate::lower::linear::decoded_plane(self.ctx(), op, bank, out)?;
                Ok(out)
            }
            None => Ok(self.tensor(w)),
        }
    }
}
