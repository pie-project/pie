use crate::kernels_slang::attn::dense::RaggedMask;
use crate::kernels_slang::attn::sdpa;
use poem_exec::{DispatchAttn, KernelError};
use poem_ir::{Attn, Dim, IndexScore, Operands, StructKind, Ty};

use crate::backend::{GpuApi, Tactics as _};
use crate::run::{Run, StructSlot};

impl<B: GpuApi> DispatchAttn for Run<'_, B> {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError> {
        self.attention(op).map_err(crate::error::kernel)
    }
}

impl<B: GpuApi> Run<'_, B> {
    /// Every windowed layer's fold into its ring (CONTRACT-BC 19, 21), one
    /// dispatch a fire, after its walk: every attention reading a ring (its
    /// own layer's and a shared tail's, which reads its owner's) reads the
    /// ring the fire found, its early rows' windows reaching rows the fold
    /// drops. The rows each lane folds go into its ring, the fire's rows it
    /// leaves unfolded into its buffer; the fold table opens with each
    /// ring's geometry in the pools' row order (`Pools::ring_layers`), the
    /// order the cache table binds them in.
    pub fn fold_rings(&self) -> Result<(), crate::kernels_slang::Error> {
        let rows = self.cache_pools();
        let mut layers: Vec<crate::kernels_slang::KvPool> = rows
            .iter()
            .filter_map(|pool| match pool {
                crate::run::CachePool::Kv(pool) if pool.ring.is_some() => Some(*pool),
                _ => None,
            })
            .collect();
        // Then the compressors' states beside windowed rows, in their order.
        for (row, state) in self.pool_states() {
            if let (Some(_), Some(crate::run::CachePool::Kv(pool))) =
                (state.ring, rows.get(*row as usize))
            {
                layers.push(state.as_rows(pool));
            }
        }
        if layers.is_empty() {
            return Ok(());
        }
        let Some((jobs, most)) = self.bindings().ring_jobs else {
            return Err(crate::kernels_slang::Error::Backend {
                op: "attn.ring_fold",
                detail: "a fire reading a ring staged no fold table".to_string(),
            });
        };
        crate::kernels_slang::attn::ring::fold(self.ctx, &layers, jobs, most)
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn try_attn_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
    ) -> Result<bool, crate::kernels_slang::Error> {
        let is_vulkan = matches!(
            self.ctx.target(),
            crate::kernels_slang::encode::Target::Spirv
        );
        let packs = crate::plugins::builtin_packs(is_vulkan);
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
        packs.try_dispatch_primitive(self, &call, 0).map_err(|e| {
            crate::kernels_slang::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    /// The tier a dense attention runs at: the device's subgroups on WGSL,
    /// whose block kernel is stamped for them.
    fn dense_tier(&self) -> crate::kernels_slang::Tier {
        use crate::kernels_slang::Tier;
        use crate::kernels_slang::encode::Target;
        match (self.ctx.target(), self.tier()) {
            (Target::Wgsl, Tier::Subgroup) => Tier::Subgroup,
            _ => self.tuning().dense_attention(),
        }
    }

    fn prefill_tables(
        &self,
        plan: poem_ir::ValueId,
        mask: Option<crate::kernels_slang::Tensor>,
    ) -> sdpa::Tables {
        let plan = *self.prefill_plan(plan);
        sdpa::Tables {
            mask: mask.unwrap_or(plan.mask),
            ..plan
        }
    }

    /// A decode plan's tables reading `mask` (the fire's masks, per-row
    /// data: each row's entry in the plan's words, a row stating none
    /// reading no plane) where the op states it.
    fn decode_tables(
        &self,
        op: &'static str,
        plan: poem_ir::ValueId,
        mask: Option<poem_ir::ValueId>,
    ) -> Result<sdpa::Tables, crate::kernels_slang::Error> {
        let plan = *self.decode_plan(plan);
        let mask = mask.map(|mask| self.tensor(mask));
        Self::mask_is_bytes(op, mask)?;
        Ok(sdpa::Tables {
            mask: mask.unwrap_or(plan.mask),
            ..plan
        })
    }

    /// The plan's tables as a dispatch over `q` reads them. A query of the
    /// fire's token rows reads them as the plan holds them: whole, from the
    /// window's first row. A query of the fire's readouts (a head over each
    /// lane's readout row, whose rows are not the window's tokens) starts at
    /// the window's first readout, and the tables at its first token.
    fn tables_over(&self, q: poem_ir::ValueId, plan: sdpa::Tables) -> sdpa::Tables {
        let readouts = matches!(
            &self.values()[q.0 as usize].ty,
            Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Readouts)
        );
        if !readouts {
            return plan;
        }
        let (_, row0, rows) = self.rowed(q);
        if self.window().gathered.is_some() {
            return sdpa::Tables { rows, ..plan };
        }
        // Both whole, each from a row of its own: the same views whatever
        // window a fire cuts.
        sdpa::Tables {
            row0,
            table0: self.window().span.row_offset,
            rows,
            ..plan
        }
    }

    /// Refuses a mask the shader would read as something else.
    fn mask_is_bytes(
        op: &'static str,
        mask: Option<crate::kernels_slang::Tensor>,
    ) -> Result<(), crate::kernels_slang::Error> {
        match mask {
            Some(mask) if mask.dtype != poem_ir::Dtype::U8 => {
                Err(crate::kernels_slang::Error::Backend {
                    op,
                    detail: format!(
                        "the mask this op states is {:?}, and the shader reads packed u8 mask planes",
                        mask.dtype
                    ),
                })
            }
            _ => Ok(()),
        }
    }

    /// Refuses a pool whose row does not hold the stated kv heads.
    fn kv_heads_agree(
        op: &'static str,
        pool: &crate::kernels_slang::KvPool,
        kv_heads: u32,
    ) -> Result<(), crate::kernels_slang::Error> {
        if pool.head_stride == 0 || pool.seq_stride / pool.head_stride != u64::from(kv_heads) {
            return Err(crate::kernels_slang::Error::Backend {
                op,
                detail: format!(
                    "the stated kv head count {kv_heads} is not the one the pool row's strides \
                     spell ({} / {})",
                    pool.seq_stride, pool.head_stride
                ),
            });
        }
        Ok(())
    }

    /// Prefill attention: query rows tiled a workgroup of one head where a
    /// request brings enough of them (`kernel.sdpa.tile_rows_per_request`),
    /// else each row walked as a decode row.
    #[allow(clippy::too_many_arguments)]
    fn prefill_attention(
        &self,
        q: poem_ir::ValueId,
        plan: poem_ir::ValueId,
        mask: Option<crate::kernels_slang::Tensor>,
        cache: poem_ir::ValueId,
        window: Option<u32>,
        head_dim: u32,
        kv_heads: u32,
        sm_scale: f32,
        o: crate::kernels_slang::Tensor,
        lse: Option<crate::kernels_slang::Tensor>,
        bias: Option<sdpa::Bias>,
    ) -> Result<(), crate::kernels_slang::Error> {
        const OP: &str = "attn.prefill";
        let tables = self.tables_over(q, self.prefill_tables(plan, mask));
        let q = self.attended(q);
        let pool = self.pool(cache);
        Self::kv_heads_agree(OP, pool, kv_heads)?;
        Self::mask_is_bytes(OP, mask)?;
        let tactic = self.tuning().sdpa(self.tier(), head_dim);
        let (q, pool, o) = (q, *pool, o);
        let tiled = || {
            sdpa::prefill(
                self.ctx,
                tactic,
                q,
                &tables,
                &pool,
                window,
                sdpa::Reach::Causal,
                bias,
                head_dim,
                sm_scale,
                o,
                lse,
            )
        };
        let walked = || {
            sdpa::decode(
                self.ctx, tactic, q, &tables, &pool, window, bias, head_dim, sm_scale, o, lse, None,
            )
        };
        // Which of the two a fire takes is its rows a request; a naming
        // sink is told both.
        if let Some(names) = self.ctx.naming() {
            names.fork();
            tiled()?;
            names.or();
            walked()?;
            names.join();
            return Ok(());
        }
        if tables.rows / self.requests().max(1) >= self.tuning().sdpa_tile_rows_per_request() {
            self.pick(|| format!("prefill attention tiled: {tactic:?}"));
            tiled()
        } else {
            self.pick(|| format!("prefill attention walked: {tactic:?}"));
            walked()
        }
    }

    /// Attention whose rows read other keys than a causal row's (`reach`):
    /// tiled whatever the rows a request brings.
    #[allow(clippy::too_many_arguments)]
    fn wide_attention(
        &self,
        q: poem_ir::ValueId,
        plan: poem_ir::ValueId,
        mask: Option<crate::kernels_slang::Tensor>,
        cache: poem_ir::ValueId,
        window: Option<u32>,
        reach: sdpa::Reach,
        head_dim: u32,
        kv_heads: u32,
        sm_scale: f32,
        o: crate::kernels_slang::Tensor,
    ) -> Result<(), crate::kernels_slang::Error> {
        const OP: &str = "attn.paged";
        let pool = self.pool(cache);
        Self::kv_heads_agree(OP, pool, kv_heads)?;
        Self::mask_is_bytes(OP, mask)?;
        sdpa::prefill(
            self.ctx,
            self.tuning().sdpa(self.tier(), head_dim),
            self.attended(q),
            &self.tables_over(q, self.prefill_tables(plan, mask)),
            pool,
            window,
            reach,
            None,
            head_dim,
            sm_scale,
            o,
            None,
        )
    }

    /// Decode attention, split into key ranges where the rows are too few.
    #[allow(clippy::too_many_arguments)]
    fn decode_attention(
        &self,
        q: poem_ir::ValueId,
        plan: poem_ir::ValueId,
        mask: Option<poem_ir::ValueId>,
        cache: poem_ir::ValueId,
        window: Option<u32>,
        head_dim: u32,
        sm_scale: f32,
        o: poem_ir::ValueId,
        lse: Option<poem_ir::ValueId>,
        bias: Option<sdpa::Bias>,
    ) -> Result<(), crate::kernels_slang::Error> {
        sdpa::decode(
            self.ctx,
            self.tuning().sdpa(self.tier(), head_dim),
            self.attended(q),
            &self.tables_over(q, self.decode_tables("attn.decode", plan, mask)?),
            self.pool(cache),
            window,
            bias,
            head_dim,
            sm_scale,
            self.attended(o),
            lse.map(|l| self.attended(l)),
            self.split_scratch()
                .filter(|_| self.tuning().binds_split(head_dim, lse.is_some())),
        )
    }

    /// Attention over the key blocks a selection names.
    #[allow(clippy::too_many_arguments)]
    fn selected_attention(
        &self,
        op: &'static str,
        q: crate::kernels_slang::Tensor,
        tables: &sdpa::Tables,
        selection: poem_ir::ValueId,
        cache: poem_ir::ValueId,
        window: Option<u32>,
        head_dim: u32,
        sm_scale: f32,
        blocks: poem_ir::Blocks,
        o: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_slang::Error> {
        if window.is_some() {
            return Err(crate::kernels_slang::Error::Backend {
                op,
                detail: "a selection and a sliding window are two answers to which keys a row \
                         reads"
                    .to_string(),
            });
        }
        sdpa::selected(
            self.ctx,
            self.tuning().sdpa(self.tier(), head_dim),
            q,
            tables,
            self.pool(cache),
            head_dim,
            sm_scale,
            blocks,
            self.attended(selection),
            self.attended(o),
        )
    }

    /// The fire's capture table and the normalisers' room.
    fn capture_seats(
        &self,
        op: &'static str,
    ) -> Result<
        (crate::kernels_slang::Tensor, crate::kernels_slang::Tensor),
        crate::kernels_slang::Error,
    > {
        let missing = |what: &str| crate::kernels_slang::Error::Backend {
            op,
            detail: format!(
                "a capturing fire with no {what}, which the load lays where its trace captures"
            ),
        };
        let table = self
            .bindings()
            .capture
            .ok_or_else(|| missing("capture table"))?;
        let stats = self
            .score_stats()
            .ok_or_else(|| missing("normalisers' room"))?;
        Ok((table, stats))
    }

    fn requests(&self) -> u32 {
        u32::try_from(self.qo_indptr_host().len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    fn attention(&mut self, op: &Attn) -> Result<(), crate::kernels_slang::Error> {
        match op {
            // A fire's capturing lanes, compacted through its capture table:
            // their rows lie in a pair's score room whatever the
            // window, so a capture fires once a fire, in its region's first
            // launch.
            Attn::ScoreCapture {
                q,
                cache,
                head_dim,
                kv_heads,
                q_heads,
                sm_scale,
                observe,
                into,
                scores,
                ..
            } => {
                if self.run_index() != 0 {
                    return Ok(());
                }
                let capturing = self.scored().rows();
                if capturing == 0 {
                    return Ok(());
                }
                let (table, stats) = self.capture_seats("attn.score_capture")?;
                let scores = self.tensor(*scores);
                if let Some(into) = into {
                    let held = self.tensor(*into);
                    if held.buf != scores.buf {
                        return Err(crate::kernels_slang::Error::Backend {
                            op: "attn.score_capture",
                            detail: format!(
                                "the row it adds into (value {}) is not the one it writes: a \
                                 capturing lane holds one key row",
                                into.0
                            ),
                        });
                    }
                }
                crate::kernels_slang::attn::score::capture(
                    self.ctx,
                    &crate::kernels_slang::attn::score::Capture {
                        q: self.uncut(*q),
                        positions: self.bindings().positions,
                        table,
                        capturing,
                        stats,
                        scores,
                    },
                    self.pool(*cache),
                    *head_dim,
                    *kv_heads,
                    *q_heads,
                    *sm_scale,
                    *observe,
                    into.is_some(),
                    self.tuning().workgroup_bytes(),
                )
            }
            Attn::ScorePages { keys, pages } => {
                if self.run_index() != 0 || self.scored().page_rows() == 0 {
                    return Ok(());
                }
                let (table, _) = self.capture_seats("attn.score_pages")?;
                let (keys, pages) = (self.tensor(*keys), self.tensor(*pages));
                // The span lays the rows at a context of whole pages.
                let page_size = keys.width / pages.width.max(1);
                crate::kernels_slang::attn::score::pages(
                    self.ctx,
                    table,
                    self.scored().rows(),
                    keys,
                    pages,
                    page_size,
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
                use crate::kernels_slang::attn::rel_pos;
                let tq = self.placed(*q);
                let rows = rel_pos::table_rows(tq.rows, *chunks);
                let table = self.distances(rows, tq.width).ok_or_else(|| {
                    crate::kernels_slang::Error::Backend {
                        op: "attn.rel_pos",
                        detail: format!(
                            "the load reserved no room for {rows} distances of {} channels",
                            tq.width
                        ),
                    }
                })?;
                rel_pos::attention(
                    self.ctx,
                    [tq, self.placed(*k), self.placed(*v)],
                    self.placed(*grid),
                    rel_pos::Weights {
                        rel_k: self.tensor(*rel_k),
                        bias_u: self.tensor(*bias_u),
                        bias_v: self.tensor(*bias_v),
                    },
                    *heads,
                    *sm_scale,
                    *base,
                    *chunks,
                    table,
                    self.placed(*o),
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
            } => crate::kernels_slang::attn::window::attention(
                self.ctx,
                [*q, *k, *v].map(|id| self.tensor(id)),
                self.tensor(*grid),
                crate::kernels_slang::attn::window::Window {
                    cells: *window,
                    head_dim: *head_dim,
                    sm_scale: *sm_scale,
                    strip: crate::kernels_slang::attn::window::STRIP,
                },
                self.tensor(*o),
                self.grid_base(*grid, *q)?,
            ),
            Attn::Channel {
                q,
                k,
                v,
                grid,
                head_dim,
                o,
            } => {
                let (tq, table) = (self.placed(*q), self.placed(*grid));
                let weights = self
                    .channel_weights(table.rows.saturating_mul(tq.width), *head_dim)
                    .ok_or_else(|| crate::kernels_slang::Error::Backend {
                        op: "attn.channel",
                        detail: format!(
                            "the load reserved no room for the weights of {} clip(s) of {} \
                             channels in groups of {head_dim}",
                            table.rows, tq.width
                        ),
                    })?;
                crate::kernels_slang::attn::channel::attention(
                    self.ctx,
                    [tq, self.placed(*k), self.placed(*v)],
                    table,
                    *head_dim,
                    weights,
                    self.placed(*o),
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
                let self_qkv = q == k && k == v;
                if let Some(seg_frames) = segment.code()
                    && self.try_attn_primitive(
                        "attn.voxel",
                        vec![Some(*q), Some(*k), Some(*v), Some(*grid)],
                        vec![Some(*o)],
                        vec![
                            poem_ir::BoundAttr::I32(seg_frames),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::Bool(self_qkv),
                        ],
                    )?
                {
                    return Ok(());
                }
                // One value at several of the three is one tensor, so the
                // kernel can read it through one binding where the host
                // refuses overlapping views (`Encode::binds_overlap`).
                let tq = self.placed(*q);
                let tk = if k == q { tq } else { self.placed(*k) };
                let tv = if v == q {
                    tq
                } else if v == k {
                    tk
                } else {
                    self.placed(*v)
                };
                crate::kernels_slang::attn::voxel::attention(
                    self.ctx,
                    tq,
                    tk,
                    tv,
                    self.placed(*grid),
                    *segment,
                    *sm_scale,
                    self.placed(*o),
                    self.grid_base(*grid, *q)?,
                )
            }
            Attn::Plan {
                kv_indptr: _,
                kv_indices: _,
                last_page_len: _,
                kv_len: _,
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
                let fire = self.bindings();
                let t = fire.tables;
                let built = sdpa::Tables::plan(
                    "attn.plan",
                    sdpa::Tables {
                        row_table: self.attended_rows(t.row_table),
                        mask: t.mask,
                        row0: self.row0(),
                        table0: self.row0(),
                        rows: self.window_rows(),
                    },
                )?;
                let slot = if self.is_step_window() && !self.plan_needs_prefill(*plan) {
                    StructSlot::Decode(built)
                } else {
                    StructSlot::Prefill(built)
                };
                self.put(*plan, slot);
                Ok(())
            }
            Attn::Paged {
                ceiling: None,
                ahead: None,
                mask,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads: _,
                causal: true,
                floor: None,
                sm_scale,
                o,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
                lse: None,
            } if self.is_decode_plan(*plan) => self.decode_attention(
                *q, *plan, *mask, *cache, *window, *head_dim, *sm_scale, *o, None, None,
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
                // The fire's masks, per-row data: a row stating none reads
                // every key its bounds give.
                mask,
                selection: None,
                bias: None,
                // (a row with a floor reads from it: below)
                floor: None,
                causal: true,
                selected: None,
                rel: None,
                lse: None,
            } => self.prefill_attention(
                *q,
                *plan,
                mask.map(|mask| self.tensor(mask)),
                *cache,
                *window,
                *head_dim,
                *kv_heads,
                *sm_scale,
                self.attended(*o),
                None,
                None,
            ),

            Attn::ReplayFloor {
                positions,
                state,
                mark,
                floor,
            } => {
                let state = self.state_pool(*state);
                if state.bank.dtype != poem_ir::Dtype::I32 || state.bank.width != 1 {
                    return Err(crate::kernels_slang::Error::Unsupported { op: op.name() });
                }
                let ([positions, floor], span) = self.windowed([*positions, *floor]);
                let indptr = self.qo_indptr();
                crate::kernels_slang::attn::replay_floor::replay_floor(
                    self.ctx,
                    [positions, floor],
                    (indptr, indptr.rows.saturating_sub(1)),
                    &state,
                    *mark,
                    self.row0(),
                    span,
                )
            }
            Attn::KvEnds {
                request_of_token,
                cache: _,
                ends,
            } => {
                // Every page table counts alike the keys of a lane that holds any.
                let Some(kv_len) = self.bindings().geometry.first().and_then(|t| t.kv_len) else {
                    return Err(crate::kernels_slang::Error::Backend {
                        op: op.name(),
                        detail: "the fire binds no page table".into(),
                    });
                };
                let ([rows, ends], span) = self.windowed([*request_of_token, *ends]);
                crate::kernels_slang::attn::kv_ends::kv_ends(self.ctx, rows, kv_len, ends, span)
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
                let ([q, ends, request_of_token, o], span) =
                    self.windowed([*q, *positions, *request_of_token, *o]);
                sdpa::window_sink(
                    self.ctx,
                    self.tuning().sdpa(self.tier(), *head_dim),
                    q,
                    ends,
                    request_of_token,
                    self.pool(*cache),
                    self.tensor(*sink),
                    *window,
                    *head_dim,
                    *sm_scale,
                    o,
                    span,
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead: None,
                mask,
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
                selected: Some(blocks),
                rel: None,
                lse: None,
            } if self.is_decode_plan(*plan) => self.selected_attention(
                "attn.paged",
                self.attended(*q),
                &self.tables_over(*q, self.decode_tables("attn.paged", *plan, *mask)?),
                *selection,
                *cache,
                *window,
                *head_dim,
                *sm_scale,
                *blocks,
                *o,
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
                mask,
                bias: None,
                // This backend splits no prompt's rows, so a replay floor stays 0.
                floor: _,
                causal: true,
                selected: Some(blocks),
                rel: None,
                lse: None,
            } => {
                const OP: &str = "attn.paged";
                Self::kv_heads_agree(OP, self.pool(*cache), *kv_heads)?;
                let mask = mask.map(|mask| self.tensor(mask));
                Self::mask_is_bytes(OP, mask)?;
                self.selected_attention(
                    OP,
                    self.attended(*q),
                    &self.tables_over(*q, self.prefill_tables(*plan, mask)),
                    *selection,
                    *cache,
                    *window,
                    *head_dim,
                    *sm_scale,
                    *blocks,
                    *o,
                )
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
                // The kernels step to the window's rows and to its boundaries,
                // which count from where the first of those rows stands.
                let ([tq, tk, tv, to], window) = self.windowed([*q, *k, *v, *o]);
                let ([table], bounds) = self.windowed([*segments]);
                let seg_base = self.segments_base(*segments, *q).map_err(|detail| {
                    crate::kernels_slang::Error::Backend {
                        op: "attn.dense",
                        detail,
                    }
                })?;
                if self.try_attn_primitive(
                    "attn.dense",
                    vec![Some(*q), Some(*k), Some(*v), Some(*segments)],
                    vec![Some(*o)],
                    vec![
                        poem_ir::BoundAttr::U32(*head_dim),
                        poem_ir::BoundAttr::F32(*sm_scale),
                        poem_ir::BoundAttr::U32(bounds.row0),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::attn::dense::bidirectional(
                    self.ctx,
                    self.dense_tier(),
                    tq,
                    tk,
                    tv,
                    table,
                    bounds,
                    seg_base,
                    *head_dim,
                    *sm_scale,
                    to,
                    window,
                )
            }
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
                if self.run_index() > 0 {
                    return Ok(());
                }
                let mask = match (mask, self.group_mask(*q_indptr, *kv_indptr)) {
                    (poem_ir::RaggedMask::Stated, Some(stated)) => {
                        RaggedMask::Custom(crate::kernels_slang::attn::dense::CustomMask {
                            bits: stated.bits,
                            indptr: stated.indptr,
                        })
                    }
                    (
                        poem_ir::RaggedMask::None
                        | poem_ir::RaggedMask::GroupBlockDiagonal
                        | poem_ir::RaggedMask::Stated,
                        None,
                    ) => RaggedMask::Segments,
                    (
                        poem_ir::RaggedMask::None | poem_ir::RaggedMask::GroupBlockDiagonal,
                        Some(_),
                    ) => {
                        return Err(crate::kernels_slang::Error::Backend {
                            op: "attn.ragged",
                            detail: "a lane states an attention mask over an attention its model \
                                     states none on: only an attention its text gives \
                                     `mask = True` reads a lane's mask"
                                .to_string(),
                        });
                    }
                    (poem_ir::RaggedMask::RelativeBias { .. }, Some(_)) => {
                        return Err(crate::kernels_slang::Error::Backend {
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
                    ) => RaggedMask::Biased(crate::kernels_slang::attn::dense::Bias {
                        table: self.tensor(*table),
                        max_len: *max_len,
                        gate: gate.map(|gate| self.uncut(gate)),
                    }),
                };
                if matches!(mask, RaggedMask::Segments) {
                    let self_kv = self.uncut(*q_indptr) == self.uncut(*kv_indptr);
                    if self.try_attn_primitive(
                        "attn.ragged",
                        vec![
                            Some(*q),
                            Some(*k),
                            Some(*v),
                            Some(*q_indptr),
                            Some(*kv_indptr),
                        ],
                        vec![Some(*o)],
                        vec![
                            poem_ir::BoundAttr::U32(*head_dim),
                            poem_ir::BoundAttr::U32(*kv_heads),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::Bool(self_kv),
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::U32(self.uncut(*q).rows),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                crate::kernels_slang::attn::dense::ragged(
                    self.ctx,
                    self.dense_tier(),
                    self.uncut(*q),
                    self.uncut(*k),
                    self.uncut(*v),
                    self.uncut(*q_indptr),
                    self.uncut(*kv_indptr),
                    *head_dim,
                    *kv_heads,
                    *sm_scale,
                    mask,
                    self.uncut(*o),
                )
            }
            Attn::Paged {
                ceiling: None,
                ahead,
                mask,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                causal: false,
                floor: _,
                sm_scale,
                o,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
                lse: None,
            } => self.wide_attention(
                *q,
                *plan,
                mask.map(|mask| self.tensor(mask)),
                *cache,
                *window,
                sdpa::Reach::Span {
                    rows: self.attended_rows(self.bindings().tables.spans),
                    ahead: *ahead,
                },
                *head_dim,
                *kv_heads,
                *sm_scale,
                self.attended(*o),
            ),
            // A row bounded by its first key or its last, or both: the rows
            // of an encoder-decoder's tokens over the memory they hold first
            // (`attend_tokens`, `attend_memory`), a picture's to its end.
            Attn::Paged {
                ceiling,
                ahead: None,
                mask,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                causal: true,
                floor,
                sm_scale,
                o,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
                lse: None,
            } if ceiling.is_some() || floor.is_some() => self.wide_attention(
                *q,
                *plan,
                mask.map(|mask| self.tensor(mask)),
                *cache,
                *window,
                sdpa::Reach::Bounds {
                    first: floor.map(|floor| self.attended(floor)),
                    last: ceiling.map(|ceiling| self.attended(ceiling)),
                },
                *head_dim,
                *kv_heads,
                *sm_scale,
                self.attended(*o),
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
                // This backend splits no prompt's rows, so a replay floor stays 0.
                floor: _,
                mask,
                selection: None,
                bias: Some(bias),
                causal: true,
                selected: None,
                rel: Some(rel),
            } => {
                let bias = Some(sdpa::Bias {
                    rows: self.attended(*bias),
                    extent: rel.extent,
                    log_floor: rel.log_floor,
                    log_alpha: rel.log_alpha,
                });
                if self.is_decode_plan(*plan) {
                    self.decode_attention(
                        *q, *plan, *mask, *cache, *window, *head_dim, *sm_scale, *o, *lse, bias,
                    )
                } else {
                    self.prefill_attention(
                        *q,
                        *plan,
                        mask.map(|mask| self.tensor(mask)),
                        *cache,
                        *window,
                        *head_dim,
                        *kv_heads,
                        *sm_scale,
                        self.attended(*o),
                        lse.map(|lse| self.attended(lse)),
                        bias,
                    )
                }
            }
            Attn::Paged {
                selection: None,
                bias: Some(_),
                lse: None,
                ..
            } => Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),
            Attn::Paged {
                ceiling: None,
                ahead: None,
                mask,
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads: _,
                causal: true,
                floor: None,
                sm_scale,
                o,
                lse: Some(lse),
                selection: None,
                bias: None,
                selected: None,
                rel: None,
            } if self.is_decode_plan(*plan) => self.decode_attention(
                *q,
                *plan,
                *mask,
                *cache,
                *window,
                *head_dim,
                *sm_scale,
                *o,
                Some(*lse),
                None,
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
                mask,
                selection: None,
                bias: None,
                causal: true,
                selected: None,
                rel: None,
            } => self.prefill_attention(
                *q,
                *plan,
                mask.map(|mask| self.tensor(mask)),
                *cache,
                *window,
                *head_dim,
                *kv_heads,
                *sm_scale,
                self.attended(*o),
                Some(self.attended(*lse)),
                None,
            ),
            Attn::KvAppend {
                k,
                v: Some(v),
                cache,
                write_page,
                write_offset,
            } => {
                let ([tk, tv], window) = self.windowed([*k, *v]);
                let ([twp, two], tables) = self.windowed([*write_page, *write_offset]);
                if window.row0 == tables.row0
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
                        vec![poem_ir::BoundAttr::Bool(k == v || tk == tv)],
                    )?
                {
                    return Ok(());
                }
                crate::kernels_slang::attn::kv_append::kv_append(
                    self.ctx,
                    tk,
                    tv,
                    self.pool(*cache),
                    twp,
                    two,
                    crate::kernels_slang::attn::kv_append::Rows {
                        window,
                        tables: tables.row0,
                    },
                )
            }
            Attn::KvAppend {
                k: plane,
                v: None,
                cache,
                write_page,
                write_offset,
            } => {
                let ([tplane], window) = self.windowed([*plane]);
                let ([twp, two], tables) = self.windowed([*write_page, *write_offset]);
                if window.row0 == tables.row0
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
                        vec![poem_ir::BoundAttr::Bool(true)],
                    )?
                {
                    return Ok(());
                }
                crate::kernels_slang::attn::kv_append::kv_append_shared(
                    self.ctx,
                    tplane,
                    self.pool(*cache),
                    twp,
                    two,
                    crate::kernels_slang::attn::kv_append::Rows {
                        window,
                        tables: tables.row0,
                    },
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
                let built = crate::kernels_slang::attn::mla::plan(
                    self.ctx,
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
            } => {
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
                )? {
                    return Ok(());
                }
                let ([q_nope, q_latent], span) = self.windowed([*q_nope, *q_latent]);
                crate::kernels_slang::attn::mla::absorb_q(
                    self.ctx,
                    q_nope,
                    self.tensor(*kv_b),
                    *heads,
                    *kv_lora_rank,
                    *nope_dim,
                    *v_head_dim,
                    q_latent,
                    span,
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
                )? {
                    return Ok(());
                }
                let ([latent, o], span) = self.windowed([*latent, *o]);
                crate::kernels_slang::attn::mla::absorb_out(
                    self.ctx,
                    latent,
                    self.tensor(*kv_b),
                    *heads,
                    *kv_lora_rank,
                    *v_head_dim,
                    *nope_dim,
                    o,
                    span,
                )
            }
            Attn::MlaKvAppend {
                kv_c,
                k_pe,
                cache,
                write_page,
                write_offset,
            } => {
                let ([kv, pe], window) = self.windowed([*kv_c, k_pe.unwrap_or(*kv_c)]);
                let ([page, offset], tables) = self.windowed([*write_page, *write_offset]);
                let at = crate::kernels_slang::attn::kv_append::Rows {
                    window,
                    tables: tables.row0,
                };
                if window.row0 == tables.row0
                    && self.try_attn_primitive(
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
                    )?
                {
                    return Ok(());
                }
                match k_pe {
                    Some(_) => crate::kernels_slang::attn::mla::kv_append(
                        self.ctx,
                        kv,
                        pe,
                        self.pool(*cache),
                        page,
                        offset,
                        at,
                    ),
                    None => crate::kernels_slang::attn::index::kv_append(
                        self.ctx,
                        kv,
                        self.pool(*cache),
                        page,
                        offset,
                        at,
                    ),
                }
            }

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
                // The manifests' kernels land no log-sum-exp and read every
                // key.
                let from = self.rowed(*q).1;
                if lse.is_none()
                    && window.is_none()
                    && from == self.row0()
                    && self.try_attn_primitive(
                        "attn.mla_paged",
                        vec![Some(*q), Some(*q_pe), None, Some(*cache)],
                        vec![Some(*o)],
                        vec![
                            poem_ir::BoundAttr::U32(*heads),
                            poem_ir::BoundAttr::U32(*kv_lora_rank),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(0),
                        ],
                    )?
                {
                    return Ok(());
                }
                let (positions, request_of_token) = {
                    let fire = self.bindings();
                    (fire.positions, fire.tables.request_of_token)
                };
                let lse_of = lse.unwrap_or(*o);
                let ([q, q_pe, o, lse_t], span) = self.windowed([*q, *q_pe, *o, lse_of]);
                let lse = lse.map(|_| lse_t);
                let positions = self.attended_rows(positions);
                let request_of_token = self.attended_rows(request_of_token);
                let span = crate::kernels_slang::attn::kv_append::Rows {
                    window: span,
                    tables: self.row0(),
                };
                if self.is_step_window() {
                    crate::kernels_slang::attn::mla::attention_decode(
                        self.ctx,
                        q,
                        q_pe,
                        self.pool(*cache),
                        positions,
                        request_of_token,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        o,
                        lse,
                        *window,
                        span,
                    )
                } else {
                    crate::kernels_slang::attn::mla::attention_prefill(
                        self.ctx,
                        crate::kernels_slang::RaggedTensor {
                            data: q,
                            indptr: self.qo_indptr(),
                        },
                        q_pe,
                        self.pool(*cache),
                        positions,
                        request_of_token,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        o,
                        lse,
                        *window,
                        span,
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
                // The manifests' kernels land no log-sum-exp.
                let from = self.rowed(*q).1;
                if lse.is_none()
                    && from == self.row0()
                    && self.try_attn_primitive(
                        "attn.mla_paged",
                        vec![Some(*q), Some(*q_pe), Some(*selection), Some(*cache)],
                        vec![Some(*o)],
                        vec![
                            poem_ir::BoundAttr::U32(*heads),
                            poem_ir::BoundAttr::U32(*kv_lora_rank),
                            poem_ir::BoundAttr::F32(*sm_scale),
                            poem_ir::BoundAttr::U32(0),
                        ],
                    )?
                {
                    return Ok(());
                }
                let (positions, request_of_token) = {
                    let fire = self.bindings();
                    (fire.positions, fire.tables.request_of_token)
                };
                let lse_of = lse.unwrap_or(*o);
                let ([q, q_pe, o, selection, lse_t], span) =
                    self.windowed([*q, *q_pe, *o, *selection, lse_of]);
                let lse = lse.map(|_| lse_t);
                let positions = self.attended_rows(positions);
                let request_of_token = self.attended_rows(request_of_token);
                let span = crate::kernels_slang::attn::kv_append::Rows {
                    window: span,
                    tables: self.row0(),
                };
                if self.is_step_window() {
                    crate::kernels_slang::attn::mla::attention_decode_selected(
                        self.ctx,
                        q,
                        q_pe,
                        selection,
                        self.pool(*cache),
                        positions,
                        request_of_token,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        o,
                        lse,
                        span,
                    )
                } else {
                    crate::kernels_slang::attn::mla::attention_prefill_selected(
                        self.ctx,
                        crate::kernels_slang::RaggedTensor {
                            data: q,
                            indptr: self.qo_indptr(),
                        },
                        q_pe,
                        selection,
                        self.pool(*cache),
                        positions,
                        request_of_token,
                        *heads,
                        *kv_lora_rank,
                        *sm_scale,
                        o,
                        lse,
                        span,
                    )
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
                let Some(scores) = self.index_scores() else {
                    return Err(crate::kernels_slang::Error::Unsupported {
                        op: "attn.index_topk",
                    });
                };
                let fire = self.bindings();
                let (positions, request_of_token) = (fire.positions, fire.tables.request_of_token);
                let ([q, weighed, selection], span) =
                    self.windowed([*q, weights.unwrap_or(*q), *selection]);
                crate::kernels_slang::attn::index::topk(
                    self.ctx,
                    q,
                    weights.map(|_| weighed),
                    self.pool(*keys),
                    self.attended_rows(positions),
                    self.attended_rows(request_of_token),
                    scores,
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    *score == IndexScore::PooledTokens,
                    selection,
                    crate::kernels_slang::attn::kv_append::Rows {
                        window: span,
                        tables: self.row0(),
                    },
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
                let Some(scores) = self.index_scores() else {
                    return Err(crate::kernels_slang::Error::Unsupported {
                        op: "attn.index_topk",
                    });
                };
                let fire = self.bindings();
                let (positions, request_of_token) = (fire.positions, fire.tables.request_of_token);
                let ([q, selection], span) = self.windowed([*q, *selection]);
                crate::kernels_slang::attn::index::topk_block_max(
                    self.ctx,
                    q,
                    self.pool(*keys),
                    self.attended_rows(positions),
                    self.attended_rows(request_of_token),
                    scores,
                    *heads,
                    *head_dim,
                    *top_k,
                    *ratio,
                    selection,
                    crate::kernels_slang::attn::kv_append::Rows {
                        window: span,
                        tables: self.row0(),
                    },
                )
            }

            Attn::IndexTopk {
                weights: Some(_),
                score: IndexScore::BlockMax,
                ..
            } => Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),

            Attn::IndexBlockMean {
                boundary_pos,
                boundary_req,
                keys,
                head_dim,
                ratio,
                entries,
            } => {
                if self.try_attn_primitive(
                    "attn.index_block_mean",
                    vec![Some(*boundary_pos), Some(*boundary_req), Some(*keys)],
                    vec![Some(*entries)],
                    vec![
                        poem_ir::BoundAttr::U32(*head_dim),
                        poem_ir::BoundAttr::U32(*ratio),
                    ],
                )? {
                    return Ok(());
                }
                let ([pos, req, entries], window) =
                    self.windowed([*boundary_pos, *boundary_req, *entries]);
                crate::kernels_slang::attn::index::block_mean(
                    self.ctx,
                    pos,
                    req,
                    self.pool(*keys),
                    *head_dim,
                    *ratio,
                    entries,
                    window,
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
                if self.try_attn_primitive(
                    "attn.pool_boundary",
                    vec![Some(*positions), Some(*row_valid)],
                    vec![
                        Some(*boundary_pos),
                        Some(*boundary_req),
                        Some(*boundary_rope),
                    ],
                    vec![poem_ir::BoundAttr::U32(*ratio)],
                )? {
                    return Ok(());
                }
                let ([at, valid, pos, req, rope], window) = self.windowed([
                    *positions,
                    *row_valid,
                    *boundary_pos,
                    *boundary_req,
                    *boundary_rope,
                ]);
                let owner = self.beside(window, self.bindings().tables.request_of_token);
                if self.is_step_window() {
                    crate::kernels_slang::attn::pool::boundary_decode(
                        self.ctx, at, owner, valid, *ratio, pos, req, rope, window,
                    )
                } else {
                    crate::kernels_slang::attn::pool::boundary_prefill(
                        self.ctx,
                        crate::kernels_slang::RaggedTensor {
                            data: at,
                            ..self.ragged(*positions)
                        },
                        owner,
                        valid,
                        *ratio,
                        pos,
                        req,
                        rope,
                        window,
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
                let Some(state) = self.pool_state(*pages) else {
                    return Err(crate::kernels_slang::Error::Unsupported {
                        op: "attn.pool_gather",
                    });
                };
                let ([pos, req, entries], window) =
                    self.windowed([*boundary_pos, *boundary_req, *entries]);
                crate::kernels_slang::attn::pool::gather(
                    self.ctx,
                    pos,
                    req,
                    self.pool(*pages),
                    *head_dim,
                    *ratio,
                    state,
                    ape.map(|id| self.tensor(id)),
                    entries,
                    window,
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
                let Some(state) = self.pool_state(*pages) else {
                    return Err(crate::kernels_slang::Error::Unsupported {
                        op: "attn.pool_state_write",
                    });
                };
                let ([kv, score], window) = self.windowed([*kv, *score]);
                let ([page, offset], tables) = self.windowed([*write_page, *write_offset]);
                crate::kernels_slang::attn::pool::state_write(
                    self.ctx,
                    kv,
                    score,
                    self.pool(*pages),
                    page,
                    offset,
                    *head_dim,
                    *ratio,
                    state,
                    crate::kernels_slang::attn::kv_append::Rows {
                        window,
                        tables: tables.row0,
                    },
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
                let ([entries, pos, req], window) =
                    self.windowed([*entries, *boundary_pos, *boundary_req]);
                crate::kernels_slang::attn::pool::kv_append(
                    self.ctx,
                    entries,
                    pos,
                    req,
                    self.pool(*into),
                    self.tensor(*write_page),
                    self.tensor(*write_offset),
                    window,
                )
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
                let ([q, positions, owner, o, lse], window) =
                    self.windowed([*q, *positions, *request_of_token, *o, *lse]);
                crate::kernels_slang::attn::pool::attention_lse(
                    self.ctx,
                    q,
                    positions,
                    owner,
                    self.pool(*entries),
                    *ratio,
                    *heads,
                    *head_dim,
                    *sm_scale,
                    o,
                    lse,
                    window,
                )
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
                let ([q, positions, owner, selection, o, lse], window) =
                    self.windowed([*q, *positions, *request_of_token, *selection, *o, *lse]);
                crate::kernels_slang::attn::pool::attention_lse_selected(
                    self.ctx,
                    q,
                    positions,
                    owner,
                    selection,
                    self.pool(*entries),
                    *ratio,
                    *top_k,
                    *heads,
                    *head_dim,
                    *sm_scale,
                    o,
                    lse,
                    window,
                )
            }
            // A selection, a window, a relative bias and a mask no kernel here
            // combines.
            Attn::Paged { .. } | Attn::MlaPaged { .. } | Attn::PoolLse { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
        }
    }
}
