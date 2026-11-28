use poem_exec::{DispatchFused, KernelError};
use poem_ir::{Fused, Operands};

use crate::run::Run;

/// The fused ops this backend's dispatch turns away: every one but the two
/// it fires. Its rules form none of them
/// (`every_fused_op_its_rules_form_is_one_dispatch_fires`).
pub(crate) fn refuses(op: &Fused) -> bool {
    !matches!(
        op,
        Fused::MatmulSwigluMatmul { .. } | Fused::ResidualAddRmsnorm { .. }
    )
}

impl DispatchFused for Run<'_> {
    fn dispatch(&mut self, op: &Fused) -> Result<(), KernelError> {
        let ran = match op {
            _ if refuses(op) => Err(kernels_metal::Error::Unsupported { op: op.name() }),
            Fused::MatmulSwigluMatmul { .. } => self.fused_linear(op),
            _ => self.fused_elemwise(op),
        };
        self.settled(ran).map_err(crate::error::kernel)
    }

    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        use poem_ir::{Elemwise, GluAct, Linear, NormAxis, NormWeight, Operation};
        let nodes = &trace.nodes[cover.span.start as usize..cover.span.end as usize];
        // ResidualAddRmsnorm: [ResidualAdd, Rmsnorm]
        if let [
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::ResidualAdd {
                        x,
                        gate: None,
                        y,
                        y_out,
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Rmsnorm {
                        x: nx,
                        weight: NormWeight::Scale(w) | NormWeight::PlusOne(w),
                        axis: NormAxis::Row,
                        eps,
                        y: out,
                    }),
                ..
            },
        ] = nodes
            && nx == y_out
        {
            let plus_one = matches!(
                nodes[1].op,
                Operation::Elemwise(Elemwise::Rmsnorm {
                    weight: NormWeight::PlusOne(_),
                    ..
                })
            );
            let op = Fused::ResidualAddRmsnorm {
                x: *x,
                y: *y,
                y_out: *y_out,
                weight: *w,
                plus_one,
                eps: *eps,
                out: *out,
            };
            self.settled(self.fused_elemwise(&op))
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MatmulSwigluMatmul: [Matmul(gate_up), Glu(Swiglu), Matmul(down)]
        if let [
            poem_ir::Node {
                op:
                    Operation::Linear(Linear::Matmul {
                        act,
                        w: gate_up,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                        y: packed,
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Linear(Linear::Glu {
                        packed: Some(p),
                        gate: None,
                        up: None,
                        weights: None,
                        intermediate,
                        act: GluAct::Swiglu,
                        limit: None,
                        y: h,
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Linear(Linear::Matmul {
                        act: down_act,
                        w: down,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                        y,
                    }),
                ..
            },
        ] = nodes
            && p == packed
            && down_act == h
        {
            let op = Fused::MatmulSwigluMatmul {
                act: *act,
                gate_up: *gate_up,
                down: *down,
                intermediate: *intermediate,
                packed: *packed,
                h: *h,
                y: *y,
            };
            self.settled(self.fused_linear(&op))
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        Ok(false)
    }
}

impl poem_exec::DispatchConv for Run<'_> {
    fn dispatch(&mut self, op: &poem_ir::Conv) -> Result<(), KernelError> {
        self.spatial(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn spatial(&mut self, op: &poem_ir::Conv) -> Result<(), kernels_metal::Error> {
        use kernels_metal::conv;
        use poem_ir::Conv;
        match op {
            Conv::Grid { grid, rule, y } => conv::rule::derive_grid(
                self.ctx(),
                self.tensor(*grid)?,
                match *rule {
                    poem_ir::GridRule::Conv {
                        k,
                        stride,
                        pad,
                        pad_back,
                        causal_t,
                    } => conv::rule::GridRule::Conv {
                        k,
                        stride,
                        pad,
                        pad_back,
                        causal_t,
                    },
                    poem_ir::GridRule::Upsample {
                        factor,
                        keep_first_frame,
                    } => conv::rule::GridRule::Upsample {
                        factor,
                        keep_first_frame,
                    },
                    poem_ir::GridRule::Shuffle { r, trim_t } => {
                        conv::rule::GridRule::Shuffle { r, trim_t }
                    }
                    poem_ir::GridRule::Unshuffle { r } => conv::rule::GridRule::Unshuffle { r },
                    poem_ir::GridRule::AvgDown { factor } => {
                        conv::rule::GridRule::AvgDown { factor }
                    }
                },
                self.tensor(*y)?,
            ),
            Conv::Conv3d {
                x,
                grid,
                w,
                bias,
                k,
                stride,
                pad,
                pad_back,
                causal_t,
                time_pad,
                dilation,
                depthwise,
                cache,
                y_grid,
                y,
            } => {
                if cache.is_some() {
                    return Err(kernels_metal::Error::Unsupported {
                        op: "conv.conv3d (with a frame cache)",
                    });
                }
                conv::conv3d::conv3d(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    self.tensor(*w)?,
                    bias.map(|bias| self.tensor(bias)).transpose()?,
                    None,
                    conv::conv3d::Conv3d {
                        k: *k,
                        stride: *stride,
                        pad: *pad,
                        pad_back: *pad_back,
                        causal_t: *causal_t,
                        time_pad: match time_pad {
                            poem_ir::TimePad::Zero => conv::conv3d::TimePad::Zero,
                            poem_ir::TimePad::Replicate => conv::conv3d::TimePad::Replicate,
                        },
                        dilation: *dilation,
                        depthwise: *depthwise,
                    },
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
                )
            }
            Conv::GroupNorm {
                x,
                grid,
                groups,
                weight,
                bias,
                eps,
                silu,
                y,
            } => {
                let clips = self.tensor(*grid)?.rows;
                let (partials, stats) = self.spatial_moments(clips, *groups)?.ok_or_else(|| {
                    kernels_metal::Error::Backend {
                        op: "conv.group_norm",
                        detail: format!(
                            "this load reserved no moment plane for {clips} clip(s) at \
                             {groups} group(s)"
                        ),
                    }
                })?;
                conv::group_norm::group_norm(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *groups,
                    self.tensor(*weight)?,
                    self.tensor(*bias)?,
                    *eps,
                    *silu,
                    partials,
                    stats,
                    self.tensor(*y)?,
                    self.grid_base(*grid, *x)?,
                )
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => conv::resample::upsample_nearest(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *factor,
                *keep_first_frame,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => conv::resample::pixel_shuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *r,
                *trim_t,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => conv::resample::pixel_unshuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *r,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::AvgDown {
                x,
                grid,
                factor,
                group,
                y_grid,
                y,
            } => conv::resample::avg_down(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *factor,
                *group,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::CacheStore {
                x,
                grid,
                frames,
                cache,
                x_out: _,
            } => {
                let base = self.grid_base(*grid, *x);
                let x = self.tensor(*x)?;
                let grid = self.tensor(*grid)?;
                let pool = self.recurrent(*cache)?;
                let slots = self.clip_slots()?.ok_or(kernels_metal::Error::Backend {
                    op: "conv.cache_store",
                    detail: "a frame-cache store needs the fire's clip slot table, which no \
                             lane of it staged"
                        .to_string(),
                })?;
                conv::resample::cache_store(
                    self.ctx(),
                    x,
                    x,
                    slots,
                    pool.segments,
                    grid,
                    *frames,
                    pool.state,
                    base?,
                )
            }
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => conv::resample::pixel_unshuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *p,
                self.tensor(*tgrid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*tgrid, *y)?],
            ),
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => conv::resample::pixel_shuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*tgrid)?,
                *p,
                0,
                self.tensor(*grid)?,
                self.tensor(*y)?,
                [self.grid_base(*tgrid, *x)?, self.grid_base(*grid, *y)?],
            ),
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => conv::rule::cells(
                self.ctx(),
                self.tensor(*tgrid)?,
                self.tensor(*positions)?,
                *axis,
                self.tensor(*y)?,
                self.grid_base(*tgrid, *y)?,
            ),
        }
    }
}

impl poem_exec::DispatchProbe for Run<'_> {
    fn probe(&mut self, node: &poem_ir::Node) {
        use poem_ir::Operands as _;
        if !crate::diag::on().nan_check {
            return;
        }
        let Some(flags) = self.bindings().nan_flags else {
            return;
        };
        let mut outs: Vec<poem_ir::ValueId> = Vec::new();
        node.op.outputs(&mut outs);
        for id in outs {
            if !self.resolvable(id) {
                continue;
            }
            let Ok(t) = self.tensor(id) else {
                continue;
            };
            if !matches!(
                t.dtype,
                poem_ir::Dtype::F32 | poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16
            ) {
                continue;
            }
            let _ = kernels_metal::runtime::nan_check::nan_check(
                self.ctx(),
                t,
                flags,
                id.0,
                crate::diag::on().nan_limit,
            );
        }
    }
}
