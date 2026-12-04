use crate::kernels_metal::linear;
use poem_exec::{DispatchLinear, KernelError};
use poem_ir::{Linear, Operands, ValueId};

use crate::run::{Run, TiledFold};

impl DispatchLinear for Run<'_> {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        let mut ran = self.linear(op);
        if ran.is_ok()
            && let Linear::MoeRoute {
                routes, experts, ..
            } = op
        {
            ran = self.band_routes(*routes, *experts);
        }
        self.settled(ran).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_linear_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<ValueId>>,
        outs: Vec<Option<ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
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
        packs.try_dispatch_primitive(self, &call, 0).map_err(|e| {
            crate::kernels_metal::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn matmul_swiglu_matmul(
        &mut self,
        act: ValueId,
        gate_up: ValueId,
        down: ValueId,
        intermediate: u32,
        packed: ValueId,
        h: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        // The shared expert rides along on the routed register tiles: its rows
        // are tile 0 of their down, which the gated add reads.
        if self.tiles_shared(y) {
            return Ok(());
        }
        match self
            .ane()
            .and_then(|ane| {
                let head = ane.head_rows(self.tensor(act).ok()?.rows);
                Some((ane, ane.plan(gate_up, head, self.dry())?))
            })
            .filter(|(_, plan)| self.split_fits(plan, act, h, y))
        {
            Some((ane, plan)) => {
                self.mlp_split(ane, &plan, act, (gate_up, down, intermediate), packed, h, y)
            }
            None => {
                // On the register-fed tile the swiglu runs in the gate and up's launch.
                if self.coop_swiglu(act, gate_up, intermediate, h)? {
                    return self.linear(&Linear::Matmul {
                        act: h,
                        w: down,
                        y,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                    });
                }
                self.linear(&Linear::Matmul {
                    act,
                    w: gate_up,
                    y: packed,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                })?;
                // The down on the register tile reads its input table as
                // the swiglu lays it.
                let laid = self
                    .register_counters(h, down, self.tensor(y)?.width)
                    .map(|counters| self.laid_table(h, counters))
                    .transpose()?
                    .flatten();
                match laid {
                    Some((table, counters)) => linear::mlp::swiglu_table(
                        self.ctx(),
                        self.tensor(packed)?,
                        intermediate,
                        self.tensor(h)?,
                        table,
                        counters,
                    )?,
                    None => self.glu_op(&poem_ir::GluMatch {
                        packed: Some(packed),
                        intermediate,
                        y: h,
                        gate: None,
                        weights: None,
                        limit: None,
                        act: poem_ir::GluAct::Swiglu,
                        up: None,
                    })?,
                }
                self.linear(&Linear::Matmul {
                    act: h,
                    w: down,
                    y,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                })
            }
        }
    }

    /// The gate and up of `act` and their swiglu into `h` as one launch, where
    /// the gate-up matmul takes the register-fed tile whole and runs on the GPU
    /// alone: `h` lands as the matmul and the swiglu land it, and the packed
    /// plane between them is left unwritten (nothing past the MLP reads it).
    /// False where they run as their own launches.
    pub(super) fn glu_op(
        &mut self,
        op: &poem_ir::GluMatch,
    ) -> Result<(), crate::kernels_metal::Error> {
        match op {
            // The register chain's gate-up landed its SwiGLU already.
            poem_ir::GluMatch {
                packed: Some(packed),
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } if self.tiles_swiglu(*packed, *y) => Ok(()),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => match self.chain_swiglu(*packed, *y)? {
                Some((sorted_packed, sorted_h, perm)) => linear::mlp::swiglu_sorted(
                    self.ctx(),
                    sorted_packed,
                    *intermediate,
                    perm,
                    sorted_h,
                ),
                None => match self.producer_table(*y)? {
                    Some((table, counters)) => linear::mlp::swiglu_table(
                        self.ctx(),
                        self.tensor(*packed)?,
                        *intermediate,
                        self.tensor(*y)?,
                        table,
                        counters,
                    ),
                    None => linear::mlp::swiglu(
                        self.ctx(),
                        self.tensor(*packed)?,
                        *intermediate,
                        self.tensor(*y)?,
                    ),
                },
            },
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                limit: Some(limit),
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => linear::mlp::swiglu_clamp(
                self.ctx(),
                self.tensor(*packed)?,
                *intermediate,
                *limit,
                self.tensor(*y)?,
            ),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                limit,
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => {
                let limit = limit.unwrap_or(f32::MAX);
                match self.chain_swiglu(*packed, *y)? {
                    Some((sorted_packed, sorted_h, perm)) => {
                        linear::mlp::swiglu_clamp_alpha_sorted(
                            self.ctx(),
                            sorted_packed,
                            *intermediate,
                            limit,
                            *alpha,
                            perm,
                            sorted_h,
                        )
                    }
                    None => linear::mlp::swiglu_clamp_alpha(
                        self.ctx(),
                        self.tensor(*packed)?,
                        *intermediate,
                        limit,
                        *alpha,
                        self.tensor(*y)?,
                    ),
                }
            }
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                limit,
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => linear::mlp::swiglu_clamp_split(
                self.ctx(),
                self.tensor(*gate)?,
                self.tensor(*up)?,
                limit.unwrap_or(f32::MAX),
                self.tensor(*y)?,
            ),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                limit,
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => linear::mlp::swiglu_clamp_alpha_split(
                self.ctx(),
                self.tensor(*gate)?,
                self.tensor(*up)?,
                limit.unwrap_or(f32::MAX),
                *alpha,
                self.tensor(*y)?,
            ),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                y,
                packed: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => linear::mlp::situ_split(
                self.ctx(),
                self.tensor(*gate)?,
                self.tensor(*up)?,
                *beta,
                *up_cap,
                self.tensor(*y)?,
            ),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                y,
                packed: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => linear::mlp::geglu_tanh(
                self.ctx(),
                self.tensor(*gate)?,
                self.tensor(*up)?,
                self.tensor(*y)?,
            ),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => match self.chain_swiglu(*packed, *y)? {
                Some((sorted_packed, sorted_h, perm)) => match self.chain_sums()? {
                    Some((sums, tile)) => linear::mlp::geglu_tanh_sorted_sums(
                        self.ctx(),
                        sorted_packed,
                        *intermediate,
                        perm,
                        sorted_h,
                        sums,
                        tile,
                    ),
                    None => linear::mlp::geglu_tanh_sorted(
                        self.ctx(),
                        sorted_packed,
                        *intermediate,
                        perm,
                        sorted_h,
                    ),
                },
                None => linear::mlp::geglu_tanh_packed(
                    self.ctx(),
                    self.tensor(*packed)?,
                    *intermediate,
                    self.tensor(*y)?,
                ),
            },
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => linear::mlp::situ(
                self.ctx(),
                self.tensor(*packed)?,
                *intermediate,
                *beta,
                *up_cap,
                self.tensor(*y)?,
            ),
            poem_ir::GluMatch { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: "linear.glu" })
            }
        }
    }

    fn coop_swiglu(
        &self,
        act: poem_ir::ValueId,
        gate_up: poem_ir::ValueId,
        intermediate: u32,
        h: poem_ir::ValueId,
    ) -> Result<bool, crate::kernels_metal::Error> {
        let Some(bank) = self.banked(gate_up)? else {
            return Ok(false);
        };
        let x = self.tensor(act)?;
        if self
            .ane()
            .is_some_and(|ane| ane.plan_columns(gate_up, x.rows, self.dry()).is_some())
        {
            return Ok(false);
        }
        linear::qmm::staged::coop_swiglu(
            self.ctx(),
            self.tuning(),
            x,
            bank,
            intermediate,
            self.tensor(h)?,
            self.capacity(act).min(self.capacity(h)),
        )
    }

    /// Whether the plan's rows, padded to the matmul tile, fit the planes
    /// this call writes and the precast the GPU's share needs.
    fn split_fits(
        &self,
        plan: &crate::ane::Plan,
        act: poem_ir::ValueId,
        h: poem_ir::ValueId,
        y: poem_ir::ValueId,
    ) -> bool {
        let padded = plan.rows.div_ceil(32) * 32;
        padded
            <= self
                .capacity(act)
                .min(self.capacity(h))
                .min(self.capacity(y))
            && self.precast_for(padded, plan.split.keep).is_some()
    }

    /// Whether a column plan's rows, padded to the matmul tile, fit the
    /// planes this call reads and writes.
    fn columns_fit(
        &self,
        plan: &crate::ane::Columns,
        act: poem_ir::ValueId,
        y: poem_ir::ValueId,
    ) -> bool {
        plan.rows.div_ceil(32) * 32 <= self.capacity(act).min(self.capacity(y))
    }

    /// The GPU's columns of a split projection, between the hand-off and
    /// the join: the leading `keep` landed in place, the rest the Neural
    /// Engine's.
    fn matmul_split(
        &self,
        ane: &crate::ane::Ane,
        plan: &crate::ane::Columns,
        act: poem_ir::ValueId,
        y: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        let x = self.tensor(act)?;
        let out = self.tensor(y)?;
        ane.before_columns(self.ctx(), plan, x)?;
        linear::qmm::matmul_columns(
            self.ctx(),
            self.tuning(),
            x,
            plan.view,
            out,
            plan.keep,
            linear::qmm::Scratch {
                precast: &|rows, contraction| self.precast_for(rows, contraction),
                partials: &|rows, width| self.partials_for(rows, width),
                table: None,
            },
            self.capacity(act).min(self.capacity(y)),
        )?;
        ane.after_columns(self.ctx(), plan, out)
    }

    /// The whole MLP on the GPU over the rows of `act` past the `head` the
    /// Neural Engine shares, landed in the same planes' rows while the
    /// Neural Engine runs the head.
    #[allow(clippy::too_many_arguments)]
    fn mlp_tail(
        &self,
        head: u32,
        act: poem_ir::ValueId,
        gate_up: poem_ir::ValueId,
        down: poem_ir::ValueId,
        intermediate: u32,
        packed: poem_ir::ValueId,
        h: poem_ir::ValueId,
        y: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        let (Some(gate_up), Some(down)) = (self.banked(gate_up)?, self.banked(down)?) else {
            return Err(crate::kernels_metal::Error::Unsupported {
                op: "fused.matmul_swiglu_matmul",
            });
        };
        let tail = self.tensor(act)?.rows - head;
        let at = |id: poem_ir::ValueId| self.slice(self.tensor(id)?, head, tail);
        let room = |id: poem_ir::ValueId| self.capacity(id).saturating_sub(head);
        let precast = |rows, contraction| self.precast_for(rows, contraction);
        let partials = |rows, width| self.partials_for(rows, width);
        let scratch = || linear::qmm::Scratch {
            precast: &precast,
            partials: &partials,
            table: None,
        };
        let (x, gate, hidden, out) = (at(act)?, at(packed)?, at(h)?, at(y)?);
        linear::qmm::matmul(
            self.ctx(),
            self.tuning(),
            x,
            gate_up,
            gate,
            scratch(),
            room(act).min(room(packed)),
        )?;
        linear::mlp::swiglu(self.ctx(), gate, intermediate, hidden)?;
        linear::qmm::matmul(
            self.ctx(),
            self.tuning(),
            hidden,
            down,
            out,
            scratch(),
            room(h).min(room(y)),
        )
    }

    /// The GPU's share of a split MLP, between the hand-off and the join:
    /// gate and up over its leading `keep` channels, written compactly into
    /// the packed and staging planes, swiglu, and down over those channels
    /// into `y`, which the join then adds the Neural Engine's partial to.
    /// Rows past the plan's run the whole MLP on the GPU meanwhile.
    #[allow(clippy::too_many_arguments)]
    fn mlp_split(
        &self,
        ane: &crate::ane::Ane,
        plan: &crate::ane::Plan,
        act: poem_ir::ValueId,
        (gate_up, down, intermediate): (poem_ir::ValueId, poem_ir::ValueId, u32),
        packed: poem_ir::ValueId,
        h: poem_ir::ValueId,
        y: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        let keep = plan.split.keep;
        let x = crate::kernels_metal::Tensor {
            rows: plan.rows,
            ..self.tensor(act)?
        };
        let out = crate::kernels_metal::Tensor {
            rows: plan.rows,
            ..self.tensor(y)?
        };
        let gate = crate::kernels_metal::Tensor {
            width: keep,
            rows: plan.rows,
            ..self.tensor(packed)?
        };
        let h_gpu = crate::kernels_metal::Tensor {
            width: keep,
            rows: plan.rows,
            ..self.tensor(h)?
        };
        ane.before(self.ctx(), plan, x)?;
        let precast = |rows, contraction| self.precast_for(rows, contraction);
        let partials = |rows, width| self.partials_for(rows, width);
        let scratch = || linear::qmm::Scratch {
            precast: &precast,
            partials: &partials,
            table: None,
        };
        let rows = self.capacity(act);
        linear::qmm::matmul(
            self.ctx(),
            self.tuning(),
            x,
            plan.split.gate,
            gate,
            scratch(),
            rows.min(self.capacity(packed)),
        )?;
        linear::qmm::matmul(
            self.ctx(),
            self.tuning(),
            x,
            plan.split.up,
            plan.up_rows,
            scratch(),
            rows,
        )?;
        linear::mlp::swiglu_clamp_split(self.ctx(), gate, plan.up_rows, f32::MAX, h_gpu)?;
        linear::qmm::matmul(
            self.ctx(),
            self.tuning(),
            h_gpu,
            plan.split.down,
            out,
            scratch(),
            self.capacity(h).min(self.capacity(y)),
        )?;
        if plan.rows < self.tensor(act)?.rows {
            self.mlp_tail(plan.rows, act, gate_up, down, intermediate, packed, h, y)?;
        }
        ane.after(self.ctx(), plan, out)
    }

    /// The matmuls of `act` the trace places right after the one by `w` into
    /// `y` (a GDN layer's in-projection then its gates; a query, key and
    /// value, the query's split into query and gate between the query's and
    /// the key's) in one register-tile launch with it, when every one of them
    /// runs on the register tile, all in the region the walk is in, and their
    /// outputs stand clear of each other and of `act`: each lands as its own
    /// launch would land it, bit for bit, and the later ones' nodes find it
    /// done ([`Run::landed_ahead`]). A projection whose only reader is a split
    /// of its rows in two (the GDN in-projection's convolved half and its
    /// gate) lands its halves where the split would copy them, as two
    /// segments of its bank at its own split, and the split finds them done.
    /// False where they run as their own launches.
    fn matmul_segments(
        &self,
        act: poem_ir::ValueId,
        w: poem_ir::ValueId,
        y: poem_ir::ValueId,
    ) -> Result<bool, crate::kernels_metal::Error> {
        use linear::qmm::sg::{Segment, register_split};
        use poem_ir::Operation;
        let Some((nodes, one_pass)) = self.region_nodes() else {
            return Ok(false);
        };
        let op = |at: u32| self.nodes().get(at as usize).map(|n| &n.op);
        let matmul = |at: u32| match op(at) {
            Some(Operation::Linear(Linear::Matmul {
                act: a,
                w,
                y,
                quant: None,
                logits: false,
                ..
            })) if *a == act => Some((*w, *y)),
            _ => None,
        };
        let Some(first) = self
            .readers_of(act)
            .iter()
            .copied()
            .find(|&at| matmul(at) == Some((w, y)))
        else {
            return Ok(false);
        };
        let mut members = vec![(w, y)];
        // What a node between the matmuls writes: a query's split into query
        // and gate, between the query's projection and the key's.
        let mut between: Vec<poem_ir::ValueId> = Vec::new();
        let (mut at, mut last) = (first + 1, first);
        while members.len() < 3 && nodes.contains(&at) {
            if let Some(next) = matmul(at) {
                members.push(next);
                last = at;
            } else {
                match op(at) {
                    Some(Operation::Gather(poem_ir::Gather::SplitHeads {
                        x, left, right, ..
                    })) if between.is_empty() && members.iter().any(|m| m.1 == *x) => {
                        between.extend([*left, *right]);
                    }
                    _ => break,
                }
            }
            at += 1;
        }
        if members.len() < 2 || !nodes.contains(&first) {
            return Ok(false);
        }
        let x = self.tensor(act)?;
        let (m, k) = (x.rows, x.width);
        // Where the staged rung takes the widest member and the members fill the device
        // together, the register-fed tile runs them all whole.
        let widths = members
            .iter()
            .map(|&(_, y)| Ok(self.tensor(y)?.width))
            .collect::<crate::run::Ran<Vec<u32>>>()?;
        let coop = x.dtype == poem_ir::Dtype::Bf16
            && members.iter().all(|&(w, _)| {
                self.banked(w)
                    .ok()
                    .flatten()
                    .is_some_and(|b| b.bits == 4 && b.group == 64 && b.biases.is_some())
            })
            && linear::qmm::staged::coop_segments_fit(self.tuning(), m, &widths, k);
        let mut segments = Vec::with_capacity(3);
        // The left half of the split whose halves a segment pair lands.
        let mut halves = None;
        for (i, &(w, y)) in members.iter().enumerate() {
            let out = self.tensor(y)?;
            let fits = (if coop {
                out.width.is_multiple_of(32)
            } else {
                self.register_counters(act, w, out.width).is_some()
            }) && out.rows == m
                && self
                    .ane()
                    .and_then(|ane| ane.plan_columns(w, m, self.dry()))
                    .is_none();
            let Some(bank) = self.banked(w)?.filter(|b| fits && b.ld % 256 == 0) else {
                return Ok(false);
            };
            let split = register_split(
                i32::try_from(out.width).unwrap_or(0),
                i32::try_from(k).unwrap_or(0),
                self.tuning().cores(),
            );
            // The split of this output's rows, its only reader, in this
            // region after the matmuls, into halves of whole column tiles.
            let split_rows = self
                .readers_of(y)
                .iter()
                .copied()
                .find_map(|at| match op(at) {
                    Some(Operation::Gather(poem_ir::Gather::SplitCols { x, widths, outs }))
                        if *x == y
                            && widths.len() == 2
                            && outs.len() == 2
                            && self.readers_of(y).len() == 1
                            && nodes.contains(&at)
                            && at > last
                            && widths[0] % 64 == 0
                            && widths[0] < out.width =>
                    {
                        Some((widths[0], outs[0], outs[1]))
                    }
                    _ => None,
                });
            match split_rows {
                Some((width, left, right))
                    if one_pass && halves.is_none() && members.len() < 3 && i == 0 =>
                {
                    let (l, r) = (self.tensor(left)?, self.tensor(right)?);
                    if l.width != width
                        || r.width != out.width - width
                        || l.rows != m
                        || r.rows != m
                    {
                        return Ok(false);
                    }
                    segments.push(Segment {
                        w: bank,
                        first: 0,
                        y: l,
                        split,
                    });
                    segments.push(Segment {
                        w: bank,
                        first: width,
                        y: r,
                        split,
                    });
                    halves = Some(left);
                }
                _ => segments.push(Segment {
                    w: bank,
                    first: 0,
                    y: out,
                    split,
                }),
            }
        }
        if segments.len() > 3 {
            return Ok(false);
        }
        // The narrow segments' threadgroups first, so they run in the first
        // wave rather than trail the wide ones'.
        segments.sort_by_key(|s| s.y.width);
        // Every output its own bytes, apart from each other and the activation.
        let span = |t: crate::kernels_metal::Tensor| {
            self.address(t.buf)
                .map(|(slab, at)| (slab, at, at + u64::from(t.rows) * u64::from(t.width) * 2))
        };
        let mut spans = vec![span(x)];
        spans.extend(segments.iter().map(|s| span(s.y)));
        let Some(spans) = spans.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(false);
        };
        let apart =
            |a: &(u64, u64, u64), b: &(u64, u64, u64)| a.0 != b.0 || a.2 <= b.1 || b.2 <= a.1;
        for (i, a) in spans.iter().enumerate() {
            if spans[i + 1..].iter().any(|b| !apart(a, b)) {
                return Ok(false);
            }
        }
        // ... and from what a node between them writes, which runs after the
        // launch landed the later matmuls' outputs (it reads the first's).
        let first_out = span(self.tensor(y)?);
        for &v in &between {
            let Some(b) = span(self.tensor(v)?) else {
                return Ok(false);
            };
            if spans[1..]
                .iter()
                .any(|a| Some(*a) != first_out && !apart(a, &b))
            {
                return Ok(false);
            }
        }
        if coop {
            linear::qmm::staged::coop_segments(
                self.ctx(),
                &segments,
                x,
                i32::try_from(m).unwrap_or(0),
                i32::try_from(k).unwrap_or(0),
            )?;
            self.land_ahead([
                members.get(1).map(|s| s.1),
                members.get(2).map(|s| s.1),
                halves,
            ])?;
            return Ok(true);
        }
        let (counters, floats) = linear::qmm::sg::segments_scratch(&segments, m);
        // Each split segment sums as its own launch would, or they run alone.
        let partials = if floats > 0 {
            match self.partials(1, floats)? {
                Some(partials) => Some(partials),
                None => return Ok(false),
            }
        } else {
            None
        };
        let (m, k, counters) = (
            i32::try_from(m).unwrap_or(0),
            i32::try_from(k).unwrap_or(0),
            i32::try_from(counters).unwrap_or(0),
        );
        let rows = (17 * x.width + 4 * counters.unsigned_abs()).div_ceil(2 * x.width);
        let Some((table, laid)) =
            self.register_table(act, rows, x.width, counters.unsigned_abs())?
        else {
            return Ok(false);
        };
        if !laid {
            linear::qmm::sg::register_table(self.ctx(), x, table, m, k, counters)?;
        }
        linear::qmm::sg::register_segments(self.ctx(), &segments, table, m, k, partials)?;
        self.land_ahead([
            members.get(1).map(|s| s.1),
            members.get(2).map(|s| s.1),
            halves,
        ])?;
        Ok(true)
    }

    fn linear(&mut self, op: &Linear) -> Result<(), crate::kernels_metal::Error> {
        // A routed bank whose experts the pool does not all seat has the
        // experts this fire routes to seated first: its select reads slots
        // only, never a window over the serving file.
        if let Linear::MoeSelect { bank, routes, .. } = op {
            self.fill_routed(*bank, *routes)?;
        }
        // The register expert tiles' grouping landed the riding shared
        // expert's gate.
        if let Linear::Matmul { y, .. } = op
            && self.tiles_gate(*y)
        {
            return Ok(());
        }
        match op {
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } if self.tensor(*act)?.dtype == poem_ir::Dtype::F32 && self.banked(*w)?.is_none() => {
                if self.try_linear_primitive(
                    "linear.matmul",
                    vec![Some(*act), Some(*w)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::Bool(false),
                    ],
                )? {
                    return Ok(());
                }
                let (act_t, w_t, y_t) = (self.tensor(*act)?, self.tensor(*w)?, self.tensor(*y)?);
                if w_t.dtype == poem_ir::Dtype::F32
                    && y_t.dtype == poem_ir::Dtype::F32
                    && let Some(m) = (1..=8u32)
                        .find(|&m| w_t.rows == 2 * m + m * m || w_t.rows == 2 * m || w_t.rows == m)
                {
                    crate::kernels_metal::elemwise::hc::project(self.ctx(), act_t, w_t, m, y_t)
                } else {
                    linear::lane_gemm::act_x_wt(self.ctx(), "linear.matmul", act_t, w_t, y_t)
                }
            }
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } => match self.banked(*w)? {
                Some(bank) => {
                    // A segment launch of an earlier matmul of this activation landed it.
                    if self.landed_ahead(*y) {
                        return Ok(());
                    }
                    let x = self.tensor(*act)?;
                    if self.matmul_segments(*act, *w, *y)? {
                        return Ok(());
                    }
                    if let Some((ane, plan)) = self
                        .ane()
                        .and_then(|ane| Some((ane, ane.plan_columns(*w, x.rows, self.dry())?)))
                        .filter(|(_, plan)| self.columns_fit(plan, *act, *y))
                    {
                        return self.matmul_split(ane, &plan, *act, *y);
                    }
                    let y_t = self.tensor(*y)?;
                    let use_qmv_fast = if bank.codes.dtype == poem_ir::Dtype::Ptq1_0 {
                        true
                    } else if bank.biases.is_some() {
                        let at = self
                            .tuning()
                            .qmm_at(x.rows, y_t.width, x.width, bank.bits, bank.group);
                        matches!(
                            self.tuning().qmm(&at).first().copied(),
                            Some(crate::kernels_metal::tuning::Qmm::Qmv {
                                rows_max,
                                packs,
                                crossover_tg,
                            }) if linear::qmv::rows::qmv_rows_fold(
                                i32::try_from(x.rows).unwrap_or(i32::MAX),
                                i32::try_from(y_t.width).unwrap_or(i32::MAX),
                                i32::try_from(rows_max).unwrap_or(1),
                                i32::try_from(crossover_tg).unwrap_or(i32::MAX),
                                i32::try_from(packs).unwrap_or(2),
                                i32::try_from(bank.bits).unwrap_or(0),
                            )
                            .is_none()
                        )
                    } else {
                        false
                    };
                    if use_qmv_fast
                        && self.try_linear_primitive(
                            "linear.matmul",
                            vec![Some(*act), Some(*w)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(true),
                            ],
                        )?
                    {
                        return Ok(());
                    }
                    // The matmuls of one activation (a layer's projections of
                    // its normed rows) share the register tile's input table.
                    linear::qmm::matmul(
                        self.ctx(),
                        self.tuning(),
                        x,
                        bank,
                        y_t,
                        linear::qmm::Scratch {
                            precast: &|rows, contraction| self.precast_for(rows, contraction),
                            partials: &|rows, width| self.partials_for(rows, width),
                            table: Some(&|rows, contraction, counters| {
                                self.noted(self.register_table(*act, rows, contraction, counters))
                            }),
                        },
                        self.capacity(*act).min(self.capacity(*y)),
                    )
                }
                None => {
                    let act_t = self.tensor(*act)?;
                    let y_t = self.tensor(*y)?;
                    if act_t.dtype == poem_ir::Dtype::Bf16 && act_t.rows > 0 {
                        let use_mpp =
                            linear::gemm::uses_mpp(self.tuning(), y_t.rows, y_t.width, act_t.width);
                        let few_rows = linear::gemm::uses_few_rows(
                            self.tuning(),
                            y_t.rows,
                            y_t.width,
                            act_t.width,
                        );
                        if !use_mpp {
                            linear::gemm::note_shape(
                                y_t.rows,
                                y_t.width,
                                act_t.width,
                                y_t.dtype == poem_ir::Dtype::F32,
                            );
                            if self.try_linear_primitive(
                                "linear.matmul",
                                vec![Some(*act), Some(*w)],
                                vec![Some(*y)],
                                vec![
                                    poem_ir::BoundAttr::Bool(false),
                                    poem_ir::BoundAttr::Bool(few_rows),
                                    poem_ir::BoundAttr::Bool(false),
                                    poem_ir::BoundAttr::Bool(false),
                                ],
                            )? {
                                return Ok(());
                            }
                        }
                    }
                    linear::gemm::matmul(self.ctx(), self.tuning(), act_t, self.tensor(*w)?, y_t)
                }
            },
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: true,
                ..
            } => match self.banked(*w)? {
                Some(bank) => {
                    let x = self.tensor(*act)?;
                    let y_t = self.tensor(*y)?;
                    let use_qmv_fast = if bank.codes.dtype == poem_ir::Dtype::Ptq1_0 {
                        true
                    } else if bank.biases.is_some() {
                        let at = self
                            .tuning()
                            .qmm_at(x.rows, y_t.width, x.width, bank.bits, bank.group);
                        matches!(
                            self.tuning().qmm(&at).first().copied(),
                            Some(crate::kernels_metal::tuning::Qmm::Qmv {
                                rows_max,
                                packs,
                                crossover_tg,
                            }) if linear::qmv::rows::qmv_rows_fold(
                                i32::try_from(x.rows).unwrap_or(i32::MAX),
                                i32::try_from(y_t.width).unwrap_or(i32::MAX),
                                i32::try_from(rows_max).unwrap_or(1),
                                i32::try_from(crossover_tg).unwrap_or(i32::MAX),
                                i32::try_from(packs).unwrap_or(2),
                                i32::try_from(bank.bits).unwrap_or(0),
                            )
                            .is_none()
                        )
                    } else {
                        false
                    };
                    if use_qmv_fast
                        && self.try_linear_primitive(
                            "linear.matmul",
                            vec![Some(*act), Some(*w)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::Bool(true),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(true),
                            ],
                        )?
                    {
                        return Ok(());
                    }
                    linear::qmm::lm_head(
                        self.ctx(),
                        self.tuning(),
                        x,
                        bank,
                        y_t,
                        linear::qmm::Scratch {
                            precast: &|rows, contraction| self.precast_for(rows, contraction),
                            partials: &|rows, width| self.partials_for(rows, width),
                            table: Some(&|rows, contraction, counters| {
                                self.noted(self.register_table(*act, rows, contraction, counters))
                            }),
                        },
                        self.capacity(*act).min(self.capacity(*y)),
                    )
                }
                None => {
                    let act_t = self.tensor(*act)?;
                    let y_t = self.tensor(*y)?;
                    if act_t.dtype == poem_ir::Dtype::Bf16 && act_t.rows > 0 {
                        let use_mpp =
                            linear::gemm::uses_mpp(self.tuning(), y_t.rows, y_t.width, act_t.width);
                        let few_rows = linear::gemm::uses_few_rows(
                            self.tuning(),
                            y_t.rows,
                            y_t.width,
                            act_t.width,
                        );
                        if !use_mpp {
                            linear::gemm::note_shape(
                                y_t.rows,
                                y_t.width,
                                act_t.width,
                                y_t.dtype == poem_ir::Dtype::F32,
                            );
                            if self.try_linear_primitive(
                                "linear.matmul",
                                vec![Some(*act), Some(*w)],
                                vec![Some(*y)],
                                vec![
                                    poem_ir::BoundAttr::Bool(true),
                                    poem_ir::BoundAttr::Bool(few_rows),
                                    poem_ir::BoundAttr::Bool(false),
                                    poem_ir::BoundAttr::Bool(false),
                                ],
                            )? {
                                return Ok(());
                            }
                        }
                    }
                    linear::gemm::lm_head(self.ctx(), self.tuning(), act_t, self.tensor(*w)?, y_t)
                }
            },

            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => {
                if self.try_linear_primitive(
                    "linear.rel_bias",
                    vec![Some(*x), Some(*w)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*heads),
                        poem_ir::BoundAttr::U32(*d_rel),
                        poem_ir::BoundAttr::U32(*extent),
                    ],
                )? {
                    return Ok(());
                }
                linear::rel_bias::rel_bias(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*w)?,
                    *heads,
                    *d_rel,
                    *extent,
                    self.tensor(*y)?,
                )
            }
            // A product that quantizes its activations runs only on CUDA's
            // tcgen05 GEMMs.
            // Inkling's: sink experts past the routed top-k, always taken.
            Linear::MoeRoute {
                ids: None,
                table: None,
                logits,
                bias,
                scale,
                hint: None,
                experts,
                top_k,
                score: poem_ir::RouteScore::SigmoidSink { sink, scaling },
                routes,
                weights,
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), *bias, *scale, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sigmoid_sink".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(*sink),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                linear::moe::topk_sigmoid_sink(
                    self.ctx(),
                    self.tensor(*logits)?,
                    bias.map(|b| self.tensor(b)).transpose()?,
                    scale.map(|s| self.tensor(s)).transpose()?,
                    *experts,
                    *top_k,
                    *sink,
                    *scaling,
                    self.tensor(*routes)?,
                    self.tensor(*weights)?,
                )
            }
            Linear::BatchedMatmul { .. }
            | Linear::Matmul {
                quant: Some(_),
                logits: false,
                ..
            }
            | Linear::MoeSelect {
                bias: None,
                quantized: true,
                quant: Some(_),
                ..
            }
            | Linear::MoeCombine {
                weights: None,
                shared: Some(_),
                ..
            } => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
            // The forms no builder makes.
            Linear::Matmul { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
            Linear::MoeRoute {
                logits,
                experts,
                top_k,
                routes,
                weights,
                scale: None,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), None, None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("softmax".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                linear::moe::topk_softmax(
                    self.ctx(),
                    self.tensor(*logits)?,
                    *experts,
                    *top_k,
                    self.tensor(*routes)?,
                    self.tensor(*weights)?,
                )
            }
            Linear::MoeRoute {
                logits,
                scale: Some(scale),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), None, Some(*scale), None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("softmax".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                linear::moe::topk_softmax_scaled(
                    self.ctx(),
                    self.tensor(*logits)?,
                    self.tensor(*scale)?,
                    *experts,
                    *top_k,
                    self.tensor(*routes)?,
                    self.tensor(*weights)?,
                )
            }
            Linear::MoeRoute {
                logits,
                bias,
                experts,
                top_k,
                routes,
                weights,
                hint: _,
                score:
                    poem_ir::RouteScore::Sigmoid {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), *bias, None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sigmoid".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                match bias {
                    Some(bias) => linear::moe::topk_sigmoid_biased(
                        self.ctx(),
                        self.tensor(*logits)?,
                        self.tensor(*bias)?,
                        *experts,
                        *top_k,
                        *renormalize,
                        *scaling,
                        self.tensor(*routes)?,
                        self.tensor(*weights)?,
                    ),
                    None => linear::moe::topk_sigmoid(
                        self.ctx(),
                        self.tensor(*logits)?,
                        *experts,
                        *top_k,
                        *renormalize,
                        *scaling,
                        self.tensor(*routes)?,
                        self.tensor(*weights)?,
                    ),
                }
            }
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::Predict,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), Some(*bias), None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("predict".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                linear::moe::predict_route(
                    self.ctx(),
                    self.tensor(*logits)?,
                    self.tensor(*bias)?,
                    *experts,
                    *top_k,
                    self.tensor(*routes)?,
                    self.tensor(*weights)?,
                )
            }
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                hint: _,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::SqrtSoftplus {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), Some(*bias), None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sqrt_softplus".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                linear::moe::topk_sqrt_softplus(
                    self.ctx(),
                    self.tensor(*logits)?,
                    self.tensor(*bias)?,
                    *experts,
                    *top_k,
                    *renormalize,
                    *scaling,
                    self.tensor(*routes)?,
                    self.tensor(*weights)?,
                )
            }
            Linear::MoeRoute {
                ids: Some(ids),
                table: Some(tid2eid),
                logits,
                experts: _,
                top_k,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::Hash {
                        vocab,
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), None, None, Some(*ids), Some(*tid2eid)],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("hash".to_owned()),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(*vocab),
                    ],
                )? {
                    return Ok(());
                }
                linear::moe::hash_route(
                    self.ctx(),
                    self.tensor(*ids)?,
                    self.tensor(*tid2eid)?,
                    self.tensor(*logits)?,
                    *vocab,
                    *top_k,
                    *renormalize,
                    *scaling,
                    self.tensor(*routes)?,
                    self.tensor(*weights)?,
                )
            }
            // The forms no builder makes.
            Linear::MoeRoute { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
            Linear::GroupRoutes { groups, routes } => {
                if self.try_linear_primitive(
                    "linear.group_routes",
                    vec![],
                    vec![Some(*routes)],
                    vec![poem_ir::BoundAttr::U32(*groups)],
                )? {
                    return Ok(());
                }
                linear::moe::group_routes(self.ctx(), *groups, self.tensor(*routes)?)
            }
            Linear::MatmulGrouped {
                x,
                w,
                routes,
                groups,
                y,
            } => linear::moe::matmul_grouped(
                self.ctx(),
                self.tensor(*x)?,
                match self.banked(*w)? {
                    Some(bank) => linear::moe::GroupedPlane::Bank(bank),
                    None => linear::moe::GroupedPlane::Dense(self.tensor(*w)?),
                },
                self.tensor(*routes)?,
                *groups,
                self.tensor(*y)?,
            ),
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => linear::moe::matmul_select_tabled(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*bank)?,
                self.expert_table(*bank),
                self.tensor(*routes)?,
                self.tensor(*y)?,
            ),
            Linear::MoeSelect {
                x,
                bank,
                bias: Some(bias),
                routes,
                y,
                quantized: false,
                quant: None,
                ..
            } => {
                const OP: &str = "linear.moe_select";
                let table = self.bank_table(*bank);
                self.count_bank(table, self.tensor(*routes)?)?;
                if let Some(scratch) = self.routed_rooms()? {
                    let sorted = self.chain_select(*x, *bank, *routes, *y)?;
                    if linear::moe::matmul_select_batched(
                        self.ctx(),
                        OP,
                        self.tensor(*x)?,
                        self.planes(*bank)?,
                        table,
                        Some(self.tensor(*bias)?),
                        self.tensor(*routes)?,
                        self.experts(*routes),
                        scratch,
                        self.tensor(*y)?,
                        self.tuning(),
                        sorted,
                    )? {
                        // The batched pass ran over the routed rooms, which
                        // the precast room overlaps.
                        self.knock_table();
                        return Ok(());
                    }
                    debug_assert!(
                        !sorted.input && !sorted.output,
                        "a chain starts only where the batched matmul runs"
                    );
                    self.chain_clear();
                }
                linear::moe::matmul_select_bias(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.planes(*bank)?,
                    table,
                    self.tensor(*bias)?,
                    self.tensor(*routes)?,
                    self.tensor(*y)?,
                )
            }
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: true,
                quant: None,
                ..
            } => {
                const OP: &str = "linear.moe_select";
                // A routed MLP of a verify's few tokens on the register expert tiles.
                if self.tiles_down(*x, *bank, *routes, *y)?
                    || self.tiles_start(*x, *bank, *routes, *y)?
                {
                    return Ok(());
                }
                let table = self.bank_table(*bank);
                self.count_bank(table, self.tensor(*routes)?)?;
                if let Some(scratch) = self.routed_rooms()? {
                    let sorted = self.chain_select(*x, *bank, *routes, *y)?;
                    if linear::moe::matmul_select_batched(
                        self.ctx(),
                        OP,
                        self.tensor(*x)?,
                        self.planes(*bank)?,
                        table,
                        None,
                        self.tensor(*routes)?,
                        self.experts(*routes),
                        scratch,
                        self.tensor(*y)?,
                        self.tuning(),
                        sorted,
                    )? {
                        // The batched pass ran over the routed rooms, which
                        // the precast room overlaps.
                        self.knock_table();
                        return Ok(());
                    }
                    debug_assert!(
                        !sorted.input && !sorted.output,
                        "a chain starts only where the batched matmul runs"
                    );
                    self.chain_clear();
                }
                linear::moe::matmul_select_quant(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.planes(*bank)?,
                    table,
                    self.tensor(*routes)?,
                    self.tensor(*y)?,
                )
            }
            // The forms no builder makes.
            Linear::MoeSelect { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
            Linear::LoraCorrect {
                x,
                bank_a,
                bank_b,
                routes,
                y: _,
                y_out,
            } => {
                // A bank is `[ids, rank, in]`: its tensor here is the bank's
                // address table, one an id, so the rank comes off the
                // declaration.
                let rank = self.const_dim(*bank_a, 1).unwrap_or(0);
                if self.try_linear_primitive(
                    "linear.lora_correct",
                    vec![Some(*x), Some(*bank_a), Some(*bank_b), Some(*routes)],
                    vec![Some(*y_out)],
                    vec![
                        poem_ir::BoundAttr::U32(rank),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                linear::lora::correct(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*bank_a)?,
                    self.tensor(*bank_b)?,
                    self.tensor(*routes)?,
                    self.tensor(*y_out)?,
                    rank,
                )
            }
            Linear::MoeCombine {
                routed,
                weights: Some(weights),
                y,
                shared: None,
                ..
            } => match match self.tiles_fold(*routed)? {
                // The gated add lands the register chain's sum.
                Some(TiledFold::Deferred) => return Ok(()),
                Some(TiledFold::Sorted(sorted, inv, top_k)) => Some((sorted, inv, top_k)),
                None => self.chain_combine(*routed)?,
            } {
                Some((sorted, inv, top_k)) => linear::moe::weighted_sum_sorted(
                    self.ctx(),
                    sorted,
                    inv,
                    self.tensor(*weights)?,
                    top_k,
                    self.tensor(*y)?,
                ),
                None => {
                    if self.try_linear_primitive(
                        "linear.moe_combine",
                        vec![Some(*routed), Some(*weights), None],
                        vec![Some(*y)],
                        vec![poem_ir::BoundAttr::Bool(true)],
                    )? {
                        return Ok(());
                    }
                    linear::moe::weighted_sum(
                        self.ctx(),
                        self.tensor(*routed)?,
                        self.tensor(*weights)?,
                        self.tensor(*y)?,
                    )
                }
            },
            // The forms no builder makes.
            Linear::MoeCombine { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
        }
    }
}

impl Run<'_> {
    /// The ids `value` holds, read back to the host for a ring fill, where
    /// this walk has not read the same value at the same place already
    /// (`Run::seat_once`); a dry walk only builds the readback's pipeline.
    pub(crate) fn ring_ids(
        &self,
        op: &'static str,
        value: poem_ir::ValueId,
    ) -> Result<Option<Vec<i32>>, crate::kernels_metal::Error> {
        Ok(self.ring_ids_with(op, value, None)?.map(|(ids, _)| ids))
    }

    /// [`Run::ring_ids`] of `value`, and with them the ids of `also` (as
    /// many rows), in one readback: a route's ids beside its hint's.
    pub(crate) fn ring_ids_with(
        &self,
        op: &'static str,
        value: poem_ir::ValueId,
        also: Option<poem_ir::ValueId>,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>, crate::kernels_metal::Error> {
        let t = self.tensor(value)?;
        let also = also
            .map(|v| self.tensor(v))
            .transpose()?
            .filter(|a| a.rows == t.rows);
        let width = t.width + also.map_or(0, |a| a.width);
        let count = t.rows as usize * width as usize;
        if t.rows as usize * t.width as usize == 0 {
            return Ok(None);
        }
        let parts: Vec<crate::kernels_metal::Tensor> = std::iter::once(t).chain(also).collect();
        if self.is_dry() {
            let staged = crate::kernels_metal::Tensor::new(
                self.host_staged((count * 4) as u64)?,
                t.rows,
                width,
                t.dtype,
            );
            crate::kernels_metal::gather::concat_cols(self.ctx(), &parts, staged)?;
            self.host_read_dry(staged)?;
            return Ok(None);
        }
        if self.seat_once(value) {
            return Ok(None);
        }
        let bytes = if also.is_some() {
            let staged = crate::kernels_metal::Tensor::new(
                self.host_staged((count * 4) as u64)?,
                t.rows,
                width,
                t.dtype,
            );
            crate::kernels_metal::gather::concat_cols(self.ctx(), &parts, staged)?;
            self.host_read(op, staged, count * 4)?
        } else {
            self.host_read(op, t, count * 4)?
        };
        let words: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if also.is_none() {
            return Ok(Some((words, Vec::new())));
        }
        // Row by row: the value's columns, then `also`'s.
        let (w, all) = (t.width as usize, width as usize);
        let (mut ids, mut more) = (Vec::new(), Vec::new());
        for row in words.chunks_exact(all) {
            ids.extend_from_slice(&row[..w]);
            more.extend_from_slice(&row[w..]);
        }
        Ok(Some((ids, more)))
    }

    /// A tensor-parallel rank's routes over a bank the ranks cut by its
    /// experts, rebased into the rank's band: the selects reading `routes`
    /// read a bank of fewer experts than the `experts` the routes name, the
    /// rank's even share of them, `[rank * local, (rank + 1) * local)` (as a
    /// vocab-split table's band is read, `gather::band_start`). A route to
    /// an expert another rank holds is dropped, its rows zero, so the ranks'
    /// routed rows sum to the whole; the fill seats the band's experts alone.
    fn band_routes(
        &self,
        routes: poem_ir::ValueId,
        experts: u32,
    ) -> Result<(), crate::kernels_metal::Error> {
        const OP: &str = "linear.moe_route";
        let mut local = None;
        for &at in self.readers_of(routes) {
            let Some(poem_ir::Operation::Linear(Linear::MoeSelect { bank, .. })) =
                self.nodes().get(at as usize).map(|n| &n.op)
            else {
                continue;
            };
            let held = self.const_dim(*bank, 0).unwrap_or(experts);
            match local {
                None => local = Some(held),
                Some(seen) if seen == held => {}
                Some(seen) => {
                    return Err(crate::kernels_metal::Error::Backend {
                        op: OP,
                        detail: format!(
                            "the selects over one set of routes read banks of {seen} and \
                             {held} experts"
                        ),
                    });
                }
            }
        }
        let Some(local) = local.filter(|held| *held < experts) else {
            return Ok(());
        };
        if local == 0 || experts % local != 0 || self.tp_rank() >= experts / local {
            return Err(crate::kernels_metal::Error::Backend {
                op: OP,
                detail: format!(
                    "rank {} holds {local} of {experts} experts, no even band of them",
                    self.tp_rank()
                ),
            });
        }
        linear::moe::band_routes(self.ctx(), self.tensor(routes)?, self.tp_rank() * local, local)
    }

    fn weight_param(&self, id: poem_ir::ValueId) -> Option<usize> {
        match self.values().get(id.0 as usize).map(|d| &d.def) {
            Some(poem_ir::Def::Weight(param)) => Some(*param as usize),
            _ => None,
        }
    }

    /// Seats the experts this fire's `routes` name of routed bank `bank`,
    /// where its select must have them seated first ([`crate::run::ExpertFill`]):
    /// the routes are read back to the host, every earlier part of the fire
    /// landed, so the fill reuses no slot a frame in flight reads. CUDA's
    /// staged experts read their routes the same way
    /// (`engine::chunk::routed_experts`).
    fn fill_routed(
        &self,
        bank: poem_ir::ValueId,
        routes: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        const OP: &str = "linear.moe_select";
        let Some(fill) = self.expert_fill() else {
            return Ok(());
        };
        let Some(param) = self.weight_param(bank) else {
            return Ok(());
        };
        let Some(experts) = fill.experts(param) else {
            return Ok(());
        };
        // The layer's other bank over the same routes finds its experts
        // seated with the first (a slot holds every bank of its layer).
        let hint = self.route_hint(routes);
        let Some((picked, predicted)) = self.ring_ids_with(OP, routes, hint.map(|(h, _, _)| h))?
        else {
            return Ok(());
        };
        if crate::diag::on().route_trace {
            eprintln!(
                "[hint routes={} hinted={} predicted={}]",
                routes.0,
                hint.is_some(),
                predicted.len()
            );
        }
        let named = engine::chunk::routed_experts(&picked, experts);
        if crate::diag::on().route_trace {
            eprintln!("[route p={param} of={experts} e={named:?}]");
        }
        if !named.is_empty() {
            crate::run::seat_routed(fill, param, &named)
                .map_err(|detail| crate::kernels_metal::Error::Backend { op: OP, detail })?;
        }
        // The next routed layer's predicted experts, seated while the device
        // runs this layer's select and what follows up to that layer's own.
        if let Some((_, next, whole)) = hint
            && let Some(next) = self.weight_param(next)
            && let Some(local) = fill.experts(next)
        {
            // A bank the ranks cut by its experts holds this rank's even
            // share of them (`band_routes`); the hint names them all.
            let band = if local < whole {
                (self.tp_rank() * local) as i32
            } else {
                0
            };
            let ids: Vec<i32> = predicted
                .iter()
                .filter_map(|&e| {
                    let e = e.checked_sub(band)?;
                    (e >= 0 && (e as u32) < local).then_some(e)
                })
                .collect();
            let named = engine::chunk::routed_experts(&ids, local);
            if crate::diag::on().route_trace {
                eprintln!("[prefetch p={next} of={local} e={named:?}]");
            }
            if !named.is_empty() {
                fill.prefetch(next, &named)
                    .map_err(|detail| crate::kernels_metal::Error::Backend { op: OP, detail })?;
            }
        }
        Ok(())
    }

    /// Seats the rows this fire's `ids` name of ring-filled table `table`
    /// (gathered over a vocabulary of `vocab` rows) before its gather reads
    /// them: of a tensor-parallel rank's band of a vocab-split table, the
    /// rows of its band, each id read past the band's start as the gather
    /// reads it (`gather::band_start`).
    pub(crate) fn fill_rows(
        &self,
        ids: poem_ir::ValueId,
        table: poem_ir::ValueId,
        vocab: u32,
    ) -> Result<(), crate::kernels_metal::Error> {
        const OP: &str = "gather.embed";
        let Some(fill) = self.expert_fill() else {
            return Ok(());
        };
        let Some(param) = self.weight_param(table) else {
            return Ok(());
        };
        let Some(rows) = fill.rows(param) else {
            return Ok(());
        };
        let Some(picked) = self.ring_ids(OP, ids)? else {
            return Ok(());
        };
        let start = crate::kernels_metal::gather::band_start(
            u32::try_from(rows).unwrap_or(u32::MAX),
            vocab,
            self.tp_rank(),
        );
        let picked: Vec<i32> = match i32::try_from(start) {
            Ok(0) => picked,
            Ok(start) => picked.iter().map(|id| id.saturating_sub(start)).collect(),
            // A band past what an i32 id names holds none of them.
            Err(_) => Vec::new(),
        };
        let since = std::time::Instant::now();
        let r = fill
            .fill_rows(param, &picked)
            .map_err(|detail| crate::kernels_metal::Error::Backend { op: OP, detail });
        crate::diag::clock::add(&crate::diag::clock::ROWS_NS, &crate::diag::clock::ROWS_N, since);
        r
    }
}
