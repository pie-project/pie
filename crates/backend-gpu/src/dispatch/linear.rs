use poem_exec::{DispatchLinear, KernelError};
use poem_ir::{Linear, Operands, ValueId};

use crate::backend::{GpuApi, Tactics as _};
use crate::kernels_slang::Tensor;
use crate::kernels_slang::linear::moe::select;
use crate::run::{Run, WeightRow};

impl<B: GpuApi> DispatchLinear for Run<'_, B> {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        self.linear(op).map_err(crate::error::kernel)
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn try_linear_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<ValueId>>,
        outs: Vec<Option<ValueId>>,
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

    pub(super) fn glu_op(
        &mut self,
        op: &poem_ir::GluMatch,
    ) -> Result<(), crate::kernels_slang::Error> {
        match op {
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::kernels_slang::linear::glu::swiglu(
                self.ctx,
                self.placed(*packed),
                *intermediate,
                self.placed(*y),
            ),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                limit: Some(limit),
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::kernels_slang::linear::glu::swiglu_clamp(
                self.ctx,
                self.placed(*packed),
                *intermediate,
                *limit,
                self.placed(*y),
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
            } => crate::kernels_slang::linear::glu::swiglu_clamp_alpha(
                self.ctx,
                self.placed(*packed),
                *intermediate,
                limit.unwrap_or(f32::MAX),
                *alpha,
                self.placed(*y),
            ),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                limit,
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::kernels_slang::linear::glu::swiglu_clamp_split(
                self.ctx,
                self.placed(*gate),
                self.placed(*up),
                limit.unwrap_or(f32::MAX),
                self.placed(*y),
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
            } => crate::kernels_slang::linear::glu::swiglu_clamp_alpha_split(
                self.ctx,
                self.placed(*gate),
                self.placed(*up),
                limit.unwrap_or(f32::MAX),
                *alpha,
                self.placed(*y),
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
            } => crate::kernels_slang::linear::glu::situ_split(
                self.ctx,
                self.placed(*gate),
                self.placed(*up),
                *beta,
                *up_cap,
                self.placed(*y),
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
            } => crate::kernels_slang::linear::glu::geglu_tanh(
                self.ctx,
                self.placed(*gate),
                self.placed(*up),
                self.placed(*y),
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
            } => crate::kernels_slang::linear::glu::geglu_tanh_packed(
                self.ctx,
                self.placed(*packed),
                *intermediate,
                self.placed(*y),
            ),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => crate::kernels_slang::linear::glu::situ(
                self.ctx,
                self.placed(*packed),
                *intermediate,
                *beta,
                *up_cap,
                self.placed(*y),
            ),
            poem_ir::GluMatch { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: "linear.glu" })
            }
        }
    }

    /// `bank`'s rows as the runs its columns land in: itself, or where they
    /// share words those its ladder lands and the rest (`qmm::even_columns`).
    fn column_runs(
        &self,
        first: u32,
        bank: crate::kernels_slang::Bank,
    ) -> Result<Vec<(u32, crate::kernels_slang::Bank)>, crate::kernels_slang::Error> {
        use crate::kernels_slang::{Bank, Tensor, linear::qmm};
        let rows = bank.codes.rows;
        let even = qmm::even_columns(self.ctx.target(), rows);
        let Some(even) = even.filter(|_| bank.codes.dtype != poem_ir::Dtype::U4g64tiled) else {
            return Ok(vec![(first, bank)]);
        };
        let run = |plane: Tensor, from: u32, rows: u32| {
            let row = u64::from(plane.width) * plane.dtype.bits() / 8;
            let (skip, bytes) = (u64::from(from) * row, u64::from(rows) * row);
            let cut = self.handles().cut(plane.buf, skip, bytes);
            cut.map(|buf| Tensor::new(buf, rows, plane.width, plane.dtype))
                .map_err(|fault| crate::kernels_slang::Error::Backend {
                    op: "linear.matmul",
                    detail: fault.to_string(),
                })
        };
        [(0, even), (even, rows - even)]
            .into_iter()
            .map(|(from, rows)| {
                let bank = Bank {
                    codes: run(bank.codes, from, rows)?,
                    scales: run(bank.scales, from, rows)?,
                    biases: bank.biases.map(|b| run(b, from, rows)).transpose()?,
                    ..bank
                };
                Ok((first + from, bank))
            })
            .collect()
    }

    /// The logits of a head cut by its rows (`Run::row_pieces`): each run
    /// of rows lands its columns in the logits room, then the runs take
    /// their columns of `y` side by side, by halves where its rows start
    /// inside a word.
    fn logits_by_pieces(
        &self,
        [act, w, y]: [ValueId; 3],
        pieces: &[(u32, WeightRow)],
    ) -> Result<(), crate::kernels_slang::Error> {
        const OP: &str = "linear.matmul";
        let capacity = self.capacity(act).min(self.capacity(y));
        let (rows, landing) = (self.tensor(act), self.led([y])[0]);
        let y = landing.rows;
        let backend = |detail: String| crate::kernels_slang::Error::Backend { op: OP, detail };
        let room = self.logits_scratch().ok_or_else(|| {
            backend("its columns land in runs, and the load reserved no logits room".into())
        })?;
        let capacity = capacity.min(room.rows);
        let mut runs = Vec::with_capacity(pieces.len() + 1);
        let mut skip = 0u64;
        let mut parts = Vec::with_capacity(pieces.len() + 1);
        for &(first, piece) in pieces {
            match piece {
                WeightRow::Planes(bank) => parts.extend(
                    (self.column_runs(first, bank)?.into_iter())
                        .map(|(first, bank)| (first, WeightRow::Planes(bank))),
                ),
                dense => parts.push((first, dense)),
            }
        }
        for (first, piece) in parts {
            let held = match piece {
                WeightRow::Planes(bank) => bank.codes.rows,
                WeightRow::Dense(plane) => plane.rows,
            };
            let width = held.min(y.width.saturating_sub(first));
            if width == 0 {
                continue;
            }
            let bytes = u64::from(capacity) * u64::from(width) * y.dtype.bytes_ceil();
            let run = crate::kernels_slang::Tensor::new(
                self.handles()
                    .cut(room.buf, skip, bytes)
                    .map_err(|fault| backend(fault.to_string()))?,
                y.rows,
                width,
                y.dtype,
            );
            skip += bytes.next_multiple_of(256);
            match piece {
                WeightRow::Planes(bank) => {
                    let ladder = self.qmm_ladder(rows, run, bank, capacity);
                    crate::kernels_slang::linear::qmm::lm_head(
                        self.ctx, &ladder, rows, bank, run, capacity,
                    )?;
                }
                WeightRow::Dense(plane) => self.gemm(act, w, |tactic| {
                    crate::kernels_slang::linear::gemm::lm_head(
                        self.ctx,
                        tactic,
                        rows,
                        crate::kernels_slang::Tensor {
                            rows: width,
                            ..plane
                        },
                        run,
                        crate::kernels_slang::ssm::RowSpan::whole(run),
                    )
                })?,
            }
            runs.push(run);
        }
        crate::kernels_slang::gather::rows::concat_cols(self.ctx, &runs, landing)
    }

    fn linear(&mut self, op: &Linear) -> Result<(), crate::kernels_slang::Error> {
        match op {
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } if [*act, *y]
                .map(|v| self.tensor(v).dtype)
                .contains(&poem_ir::Dtype::F32) =>
            {
                if let Some(bank) = self.banked(*w) {
                    return crate::kernels_slang::linear::qmm::lane(
                        self.ctx,
                        self.placed(*act),
                        bank,
                        self.placed(*y),
                    );
                }
                if self.try_linear_primitive(
                    "linear.matmul",
                    vec![Some(*act), Some(*w)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(false)],
                )? {
                    return Ok(());
                }
                let (act_t, w_t, y_t) = (self.tensor(*act), self.tensor(*w), self.tensor(*y));
                if [act_t, w_t, y_t]
                    .iter()
                    .all(|t| t.dtype == poem_ir::Dtype::F32)
                    && let Some(m) =
                        (1..=8u32).find(|&m| w_t.rows == 2 * m + m * m || w_t.rows == m)
                {
                    crate::kernels_slang::elemwise::hc_project::project(
                        self.ctx,
                        self.placed(*act),
                        w_t,
                        m,
                        self.placed(*y),
                    )
                } else {
                    crate::kernels_slang::linear::gemm::lane(
                        self.ctx,
                        "linear.matmul",
                        self.placed(*act),
                        w_t,
                        self.placed(*y),
                    )
                }
            }
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.matmul",
                    vec![Some(*act), Some(*w)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(false)],
                )? {
                    return Ok(());
                }
                match self.banked(*w) {
                    Some(bank) => {
                        if let Some(landed) = self.matmul_halves(*act, bank, *y) {
                            return landed;
                        }
                        let capacity = self.capacity(*act).min(self.capacity(*y));
                        let (act, y) = (self.tensor(*act), self.tensor(*y));
                        let ladder = self.qmm_ladder(act, y, bank, capacity);
                        crate::kernels_slang::linear::qmm::matmul(
                            self.ctx, &ladder, act, bank, y, capacity,
                        )
                    }

                    None => match self.maybe_stored(*w) {
                        Some(block) => crate::kernels_slang::linear::kquant::matmul(
                            self.ctx,
                            self.tuning().kquant(),
                            self.tensor(*act),
                            block,
                            self.tensor(*y),
                        ),
                        None => self.gemm(*act, *w, |tactic| {
                            let ([act, y], window) = self.windowed([*act, *y]);
                            crate::kernels_slang::linear::gemm::matmul(
                                self.ctx,
                                tactic,
                                act,
                                self.tensor(*w),
                                y,
                                window,
                            )
                        }),
                    },
                }
            }
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: true,
                ..
            } => {
                let pieces = self.row_pieces(*w);
                if !pieces.is_empty() {
                    return self.logits_by_pieces([*act, *w, *y], pieces);
                }
                if self.try_linear_primitive(
                    "linear.matmul",
                    vec![Some(*act), Some(*w)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(true)],
                )? {
                    return Ok(());
                }
                match self.banked(*w) {
                    Some(bank) => {
                        let (target, rows) = (self.ctx.target(), bank.codes.rows);
                        if crate::kernels_slang::linear::qmm::even_columns(target, rows).is_some() {
                            let whole = [(0, WeightRow::Planes(bank))];
                            return self.logits_by_pieces([*act, *w, *y], &whole);
                        }
                        if let Some(landed) = self.matmul_halves(*act, bank, *y) {
                            return landed;
                        }
                        let capacity = self.capacity(*act).min(self.capacity(*y));
                        let (act, y) = (self.tensor(*act), self.tensor(*y));
                        let ladder = self.qmm_ladder(act, y, bank, capacity);
                        crate::kernels_slang::linear::qmm::lm_head(
                            self.ctx, &ladder, act, bank, y, capacity,
                        )
                    }

                    None => match self.maybe_stored(*w) {
                        Some(block) => crate::kernels_slang::linear::kquant::lm_head(
                            self.ctx,
                            self.tuning().kquant(),
                            self.tensor(*act),
                            block,
                            self.tensor(*y),
                        ),
                        None => self.gemm(*act, *w, |tactic| {
                            let ([act, y], window) = self.windowed([*act, *y]);
                            crate::kernels_slang::linear::gemm::lm_head(
                                self.ctx,
                                tactic,
                                act,
                                self.tensor(*w),
                                y,
                                window,
                            )
                        }),
                    },
                }
            }

            Linear::BatchedMatmul {
                act,
                w,
                heads,
                k,
                n,
                w_transposed,
                y,
            } => crate::kernels_slang::linear::heads::batched_matmul(
                self.ctx,
                self.placed(*act),
                self.tensor(*w),
                *heads,
                *k,
                *n,
                *w_transposed,
                self.placed(*y),
            ),
            Linear::MixHeads {
                act,
                w,
                heads,
                n,
                d,
                w_transposed,
                y,
            } => crate::kernels_slang::linear::heads::mix_heads(
                self.ctx,
                self.placed(*act),
                self.tensor(*w),
                *heads,
                *n,
                *d,
                *w_transposed,
                self.placed(*y),
            ),
            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => crate::kernels_slang::linear::rel_bias::rel_bias(
                self.ctx,
                self.placed(*x),
                self.tensor(*w),
                *heads,
                *d_rel,
                *extent,
                self.placed(*y),
            ),
            // A product that quantizes its activations runs only on CUDA's
            // tcgen05 GEMMs: a load runs a routed one on bf16 rows
            // (`poem_exec::a16`), and holds a dense one's codes widened.
            Linear::Matmul {
                quant: Some(_),
                logits: false,
                ..
            }
            | Linear::IndexedMatmul {
                bias: None,
                quantized: true,
                quant: Some(_),
                ..
            }
            | Linear::WeightedSum {
                weights: None,
                shared: Some(_),
                ..
            } => Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),
            // The forms no builder makes.
            Linear::Matmul { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                scale: Some(gain),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::SigmoidSink { sink, scaling },
                groups: None,
                ..
            } => crate::kernels_slang::linear::moe::route::topk_sigmoid_sink(
                self.ctx,
                self.placed(*logits),
                self.tensor(*bias),
                self.tensor(*gain),
                *experts,
                *top_k,
                *sink,
                *scaling,
                self.placed(*routes),
                self.placed(*weights),
            ),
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
                        poem_ir::BoundAttr::Str("softmax".into()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::linear::moe::route::topk_softmax(
                    self.ctx,
                    self.placed(*logits),
                    *experts,
                    *top_k,
                    self.placed(*routes),
                    self.placed(*weights),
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
                        poem_ir::BoundAttr::Str("softmax".into()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::linear::moe::route::topk_softmax_scaled(
                    self.ctx,
                    self.placed(*logits),
                    self.tensor(*scale),
                    *experts,
                    *top_k,
                    self.placed(*routes),
                    self.placed(*weights),
                )
            }

            Linear::MoeRoute {
                logits,
                bias,
                experts,
                top_k,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::Sigmoid {
                        renormalize,
                        scaling,
                        ..
                    },
                groups,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), *bias, None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sigmoid".into()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(groups.map_or(0, |groups| groups.count)),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                match bias {
                    Some(bias) => crate::kernels_slang::linear::moe::route::topk_sigmoid_biased(
                        self.ctx,
                        self.placed(*logits),
                        self.tensor(*bias),
                        *experts,
                        *top_k,
                        *renormalize,
                        *scaling,
                        *groups,
                        self.placed(*routes),
                        self.placed(*weights),
                    ),
                    None => crate::kernels_slang::linear::moe::route::topk_sigmoid(
                        self.ctx,
                        self.placed(*logits),
                        *experts,
                        *top_k,
                        *renormalize,
                        *scaling,
                        *groups,
                        self.placed(*routes),
                        self.placed(*weights),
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
                score:
                    poem_ir::RouteScore::SqrtSoftplus {
                        renormalize,
                        scaling,
                        ..
                    },
                groups,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), Some(*bias), None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sqrt_softplus".into()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(groups.map_or(0, |groups| groups.count)),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::linear::moe::route::topk_sqrt_softplus(
                    self.ctx,
                    self.placed(*logits),
                    self.tensor(*bias),
                    *experts,
                    *top_k,
                    *renormalize,
                    *scaling,
                    *groups,
                    self.placed(*routes),
                    self.placed(*weights),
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
                        poem_ir::BoundAttr::Str("hash".into()),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(*vocab),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::linear::moe::route::hash_route(
                    self.ctx,
                    self.placed(*ids),
                    self.tensor(*tid2eid),
                    self.placed(*logits),
                    *vocab,
                    *top_k,
                    *renormalize,
                    *scaling,
                    self.placed(*routes),
                    self.placed(*weights),
                )
            }
            // The forms no builder makes.
            Linear::MoeRoute { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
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
                crate::kernels_slang::linear::moe::route::group_routes(
                    self.ctx,
                    *groups,
                    self.placed(*routes),
                )
            }

            Linear::MatmulGrouped {
                x,
                w,
                routes,
                groups,
                y,
            } => {
                let (bound, span) = self.windowed([*x, *routes, *y]);
                let [x, routes, y] = bound.map(|t| Tensor::new(t.buf, span.rows, t.width, t.dtype));
                let first = select::First {
                    row: span.row0,
                    route: span.row0,
                };
                select::matmul_grouped(
                    self.ctx,
                    self.tuning().routed_tier(self.tier()),
                    x,
                    match self.banked(*w) {
                        Some(bank) => select::GroupedPlane::Bank(bank),
                        None => select::GroupedPlane::Dense(self.tensor(*w)),
                    },
                    routes,
                    *groups,
                    y,
                    first,
                )
            }
            Linear::IndexedMatmul {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => {
                const OP: &str = "linear.indexed_matmul";
                let held = self.tensor(*bank).dtype;
                if held != self.tensor(*x).dtype {
                    let dtype = held;
                    return Err(crate::kernels_slang::Error::DtypeUnsupported { op: OP, dtype });
                }
                let pairs = self.route_pairs(*routes);
                let bound = self.routed_rows(*x, *routes, *y);
                let routes = bound.cut;
                for pass in 1..self.expert_passes(Some(*bank), None, pairs) {
                    let Some((table, routes)) =
                        self.expert_table(OP, Some(*bank), None, routes, (pairs, pass))?
                    else {
                        break;
                    };
                    let (routes, first) = bound.reading(routes);
                    select::matmul_select_tabled(
                        self.ctx,
                        self.tuning().routed_tier(self.tier()),
                        bound.x,
                        &table,
                        routes,
                        bound.y,
                        first,
                    )?;
                }
                match self.expert_table(OP, Some(*bank), None, routes, (pairs, 0))? {
                    Some((table, routes)) => {
                        let (routes, first) = bound.reading(routes);
                        crate::kernels_slang::linear::moe::select::matmul_select_tabled(
                            self.ctx,
                            self.tuning().routed_tier(self.tier()),
                            bound.x,
                            &table,
                            routes,
                            bound.y,
                            first,
                        )
                    }
                    None => {
                        let bank_t = if self.is_adapter_bank(*bank) {
                            // A page an adapter, or one an expert of it.
                            let t = self.tensor(*bank);
                            let experts = (t.rows / bound.y.width.max(1)).max(1);
                            crate::kernels_slang::Tensor::new(
                                t.buf,
                                self.adapter_seats().saturating_mul(experts),
                                t.rows.saturating_mul(t.width) / experts,
                                t.dtype,
                            )
                        } else {
                            self.tensor(*bank)
                        };
                        let (routes, first) = bound.reading(routes);
                        crate::kernels_slang::linear::moe::select::matmul_select(
                            self.ctx,
                            self.tuning().routed_tier(self.tier()),
                            bound.x,
                            bank_t,
                            routes,
                            bound.y,
                            first,
                        )
                    }
                }
            }

            Linear::IndexedMatmul {
                x,
                bank,
                bias,
                routes,
                y,
                quantized,
                quant: None,
                ..
            } if bias.is_some() != *quantized => {
                const OP: &str = "linear.indexed_matmul";
                let bound = self.routed_rows(*x, *routes, *y);
                let routed = bound.cut;
                let pairs = self.route_pairs(*routes);
                let passes = self.expert_passes(Some(*bank), *bias, pairs);
                for pass in 0..passes {
                    let Some((table, routed)) =
                        self.expert_table(OP, Some(*bank), *bias, routed, (pairs, pass))?
                    else {
                        break;
                    };
                    let (routed, first) = bound.reading(routed);
                    let scheme = self.scheme(*bank);
                    let experts = self.experts(*routes);
                    let capacity = self.capacity(*y);
                    let (x, y) = (bound.x, bound.y);
                    self.routed(
                        capacity,
                        y.rows,
                        experts,
                        |scratch, batch| {
                            select::matmul_select_batched_tabled(
                                self.ctx,
                                OP,
                                x,
                                scheme,
                                bias.is_some(),
                                &table,
                                routed,
                                experts,
                                scratch,
                                y,
                                first,
                                batch,
                                pass > 0,
                            )
                        },
                        || {
                            select::matmul_select_quant_tabled(
                                self.ctx,
                                self.tuning().routed_tier(self.tier()),
                                x,
                                scheme,
                                bias.is_some(),
                                &table,
                                routed,
                                y,
                                first,
                            )
                        },
                    )?;
                    if pass + 1 == passes {
                        return Ok(());
                    }
                }
                let planes = self.planes(*bank);
                let bias_plane = bias.map(|b| self.tensor(b));
                let experts = self.experts(*routes);
                let capacity = self.capacity(*y);
                let (x, y) = (bound.x, bound.y);
                let (routed, first) = bound.reading(routed);
                self.routed(
                    capacity,
                    y.rows,
                    experts,
                    |scratch, batch| {
                        select::matmul_select_batched(
                            self.ctx, OP, x, planes, bias_plane, routed, experts, scratch, y,
                            first, batch,
                        )
                    },
                    || match bias_plane {
                        Some(bias_plane) => select::matmul_select_bias(
                            self.ctx,
                            self.tuning().routed_tier(self.tier()),
                            x,
                            planes,
                            bias_plane,
                            routed,
                            y,
                            first,
                        ),
                        None => select::matmul_select_quant(
                            self.ctx,
                            self.tuning().routed_tier(self.tier()),
                            x,
                            planes,
                            routed,
                            y,
                            first,
                        ),
                    },
                )
            }

            // The forms no builder makes.
            Linear::IndexedMatmul { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
            Linear::WeightedSum {
                routed,
                weights: Some(weights),
                y,
                shared: None,
                ..
            } => {
                let bound = self.routed_rows(*y, *weights, *routed);
                let (weights, first) = bound.reading(bound.cut);
                crate::kernels_slang::linear::moe::combine::weighted_sum(
                    self.ctx, bound.y, weights, bound.x, first.row,
                )
            }

            // The forms no builder makes.
            Linear::WeightedSum { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
        }
    }
}

impl<B: GpuApi> Run<'_, B> {
    /// A dense matmul from `act` by the weight `w` at its plane's tactic at
    /// the rows ([`crate::dense`]). A naming sink is told every way it goes: `matmul`
    /// at each tactic some fire of up to the load's most rows takes, each
    /// naming the vector kernels besides its tiled ones.
    pub(crate) fn gemm(
        &self,
        act: ValueId,
        w: ValueId,
        matmul: impl Fn(
            crate::kernels_slang::linear::gemm::Tactic,
        ) -> Result<(), crate::kernels_slang::Error>,
    ) -> Result<(), crate::kernels_slang::Error> {
        let Some(names) = self.ctx.naming() else {
            let (rows, plane) = (self.tactic_rows(act), self.tensor(w));
            let tactic = self.dense().at(rows, plane.rows, plane.width);
            self.pick(|| {
                format!(
                    "dense at {rows} rows of a {}x{} plane: {}",
                    plane.rows,
                    plane.width,
                    crate::dense::name(&tactic)
                )
            });
            return matmul(tactic);
        };
        // The walk fires at one rung; a fire of the load brings up to the
        // most rows its rungs hold.
        let rows = names.most_rows().max(self.tensor(act).rows);
        names.fork();
        for (way, tactic) in self
            .tuning()
            .gemm_tactics(self.tier(), rows)
            .into_iter()
            .enumerate()
        {
            if way > 0 {
                names.or();
            }
            matmul(tactic)?;
        }
        names.join();
        Ok(())
    }

    /// A bank's product whose rows share words on this target, over the
    /// planes whole; `None` where they do not.
    fn matmul_halves(
        &self,
        act: poem_ir::ValueId,
        bank: crate::kernels_slang::Bank,
        y: poem_ir::ValueId,
    ) -> Option<Result<(), crate::kernels_slang::Error>> {
        use crate::kernels_slang::linear::qmm;
        let ([act, y], span) = self.windowed([act, y]);
        qmm::shares_words(self.ctx.target(), y.width)
            .then(|| qmm::halves(self.ctx, act, bank, y, span))
    }

    /// The `kernel.qmm` rungs a matmul tries, in order, at its rows; to a
    /// naming sink every rung a batch of up to the load's most rows reaches.
    fn qmm_ladder(
        &self,
        act: crate::kernels_slang::Tensor,
        y: crate::kernels_slang::Tensor,
        bank: crate::kernels_slang::Bank,
        capacity: u32,
    ) -> Vec<crate::kernels_slang::linear::qmm::Qmm> {
        match self.ctx.naming() {
            Some(names) => {
                self.tuning()
                    .qmm_rungs(names.most_rows().max(capacity), y.width, act.width, bank)
            }
            None => self.tuning().qmm_ladder(act.rows, y.width, act.width, bank),
        }
    }

    /// The rows a matmul of `act` picks its kernel by: its own where they
    /// are its commands' constants, else the power of two that holds them
    /// (within what `act` holds), so every fire of a body whose rows vary
    /// between those picks the same kernel.
    fn tactic_rows(&self, act: poem_ir::ValueId) -> u32 {
        let rows = self.tensor(act).rows;
        if self.ctx.fixed_rows() {
            rows
        } else {
            rows.next_power_of_two().min(self.capacity(act).max(rows))
        }
    }
}

/// A routed op's operands in the window: `x` a row a token (or a route), `y` a
/// row a route, `routes` a row a token, each plane bound whole and its tensor
/// counting the window's rows, the first of them token row `row0`.
struct RoutedRows {
    x: Tensor,
    y: Tensor,
    routes: Tensor,
    /// The window's cut of the routes, which the host reads back and an
    /// expert table is asked for.
    cut: Tensor,
    row0: u32,
}

impl RoutedRows {
    /// The routes a launch reads where it was answered `asked`, the window's
    /// cut or a pass's own ([`Run::expert_table`]), and where its rows start.
    fn reading(&self, asked: Tensor) -> (Tensor, select::First) {
        let (routes, route) = if asked.buf == self.cut.buf {
            (self.routes, self.row0)
        } else {
            (asked, 0)
        };
        let row = self.row0;
        (routes, select::First { row, route })
    }
}

impl<B: GpuApi> Run<'_, B> {
    /// A routed op's operands ([`RoutedRows`]); each cut to the window, from
    /// row 0, where they do not start at one token row.
    fn routed_rows(&self, x: ValueId, routes: ValueId, y: ValueId) -> RoutedRows {
        let cut = self.tensor(routes);
        let [(tx, x0), (tr, row0), (ty, y0)] = [x, routes, y].map(|id| {
            let (whole, first, rows) = self.rowed(id);
            let held = Tensor::new(whole.buf, rows, whole.width, whole.dtype);
            (held, first)
        });
        let x_starts = if tx.rows == tr.rows { row0 } else { y0 };
        if y0 == row0 * tr.width && x0 == x_starts {
            return RoutedRows {
                x: tx,
                y: ty,
                routes: tr,
                cut,
                row0,
            };
        }
        RoutedRows {
            x: self.tensor(x),
            y: self.tensor(y),
            routes: cut,
            cut,
            row0: 0,
        }
    }

    /// The most pairs a fire of this walk's commands routes
    /// ([`Self::tactic_rows`]).
    fn route_pairs(&self, routes: poem_ir::ValueId) -> u32 {
        self.tactic_rows(routes)
            .saturating_mul(self.tensor(routes).width)
    }

    /// A routed matmul of `pairs` pairs: `batched` over sorted expert tiles
    /// at the device's tile rows, sort width and tier where the load
    /// reserved the routed scratch and the shape serves it (it answers
    /// whether it fired), else `select`, a pair a row. A naming sink is told
    /// every way a route of up to `capacity` pairs goes: `batched` at each
    /// tile some count of them sorts into, over the fewest rows it sorts,
    /// and `select`.
    fn routed(
        &self,
        capacity: u32,
        pairs: u32,
        experts: u32,
        batched: impl Fn(
            select::RoutedScratch,
            select::Batch,
        ) -> Result<bool, crate::kernels_slang::Error>,
        select: impl FnOnce() -> Result<(), crate::kernels_slang::Error>,
    ) -> Result<(), crate::kernels_slang::Error> {
        let Some(scratch) = self.routed_scratch() else {
            return select();
        };
        let batch = self.tuning().batch(pairs, experts);
        let Some(names) = self.ctx.naming() else {
            if batched(scratch, batch)? {
                return Ok(());
            }
            return select();
        };
        names.fork();
        for tile in self.tuning().moe_tiles(capacity, experts) {
            batched(
                scratch,
                select::Batch {
                    tile,
                    padded: tile,
                    ..batch
                },
            )?;
            names.or();
        }
        select()?;
        names.join();
        Ok(())
    }
}
