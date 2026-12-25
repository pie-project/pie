use crate::kernels_cuda::conv;
use crate::kernels_cuda::tensor::Tensor;
use poem_exec::{DispatchConv, KernelError};
use poem_ir::{Conv, GridRule};

use crate::run::Run;

/// The slab a causal convolution gathers the frames it carries over into.
use crate::kernels_cuda::conv::FRAME_CACHE;

/// The bytes a causal convolution over `rows` rows of `width` bf16 channels
/// asks for the `frames` frames it carries over: `frames` rows a row of
/// its input, as a fire whose clips are each a frame long carries. What
/// its dispatch asks, so what a size-only walk lays and a voxel fit counts
/// ([`stated_scratch`]).
#[must_use]
pub(crate) fn frame_cache_bytes(rows: u32, frames: u32, width: u32) -> u64 {
    u64::from(rows) * u64::from(frames) * u64::from(width) * 2
}

/// The named scratch slabs a convolution's dispatch asks, each slab's
/// bytes, at the rows (`rows`) and widths (`width`) of its values: none
/// where it asks none.
pub(crate) fn stated_scratch(
    op: &Conv,
    rows: &dyn Fn(poem_ir::ValueId) -> u32,
    width: &dyn Fn(poem_ir::ValueId) -> u32,
) -> Vec<(&'static str, u64)> {
    match op {
        Conv::Conv3d {
            x,
            pad,
            cache: Some(_),
            ..
        } => vec![(FRAME_CACHE, frame_cache_bytes(rows(*x), pad[0], width(*x)))],
        _ => Vec::new(),
    }
}

impl DispatchConv for Run<'_> {
    fn dispatch(&mut self, op: &Conv) -> Result<(), KernelError> {
        self.conv(op).map_err(crate::error::kernel)
    }
}

#[cfg(feature = "rocm")]
fn rule(rule: GridRule) -> crate::kernels_cuda::elemwise::posenc::GridRule {
    match rule {
        GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        } => crate::kernels_cuda::elemwise::posenc::GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        },
        GridRule::Upsample {
            factor,
            keep_first_frame,
        } => crate::kernels_cuda::elemwise::posenc::GridRule::Upsample {
            factor,
            keep_first_frame,
        },
        GridRule::Shuffle { r, trim_t } => {
            crate::kernels_cuda::elemwise::posenc::GridRule::Shuffle { r, trim_t }
        }
        GridRule::Unshuffle { r } => {
            crate::kernels_cuda::elemwise::posenc::GridRule::Unshuffle { r }
        }
        GridRule::AvgDown { factor } => {
            crate::kernels_cuda::elemwise::posenc::GridRule::AvgDown { factor }
        }
    }
}

impl Run<'_> {
    /// `call`, a voxel op with no device path but its kernel pack's, run
    /// there; refused by name where no pack states it or its configure
    /// declines.
    fn voxel_primitive(
        &mut self,
        call: &poem_ir::BoundCall,
        bases: [u32; 2],
        op: &'static str,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let Some(packs) = self.loaded_packs() else {
            return Err(crate::kernels_cuda::Error::Unsupported { op });
        };
        if !packs.has_primitive(op) {
            return Err(crate::kernels_cuda::Error::Unsupported { op });
        }
        match packs.try_dispatch_primitive(
            self,
            call,
            crate::plugins::PrimitiveMeta {
                grid_bases: bases,
                unwindowed: true,
                ..Default::default()
            },
        ) {
            Ok(true) => Ok(()),
            Ok(false) => {
                let shape = |v: &Option<poem_ir::ValueId>| {
                    v.map_or_else(
                        || "none".to_string(),
                        |v| {
                            let t = self.tensor(v);
                            format!("{} x {} {}", t.rows, t.width, t.dtype)
                        },
                    )
                };
                let shapes = |vs: &[Option<poem_ir::ValueId>]| {
                    vs.iter().map(shape).collect::<Vec<_>>().join(", ")
                };
                Err(crate::kernels_cuda::Error::Backend {
                    op,
                    detail: format!(
                        "its kernels take no call of ({}) into ({})",
                        shapes(&call.ins),
                        shapes(&call.outs)
                    ),
                })
            }
            Err(e) => Err(crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{e}"),
            }),
        }
    }

    fn conv(&mut self, op: &Conv) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Conv::Grid { grid, rule: how, y } => {
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.grid")
                {
                    let (kind, a, b, c, d, flag): (
                        u32,
                        [u32; 3],
                        [u32; 3],
                        [u32; 3],
                        [u32; 3],
                        u32,
                    ) = match *how {
                        GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        } => (0, k, stride, pad, pad_back, u32::from(causal_t)),
                        GridRule::Upsample {
                            factor,
                            keep_first_frame,
                        } => (
                            1,
                            factor,
                            [0; 3],
                            [0; 3],
                            [0; 3],
                            u32::from(keep_first_frame),
                        ),
                        GridRule::Shuffle { r, trim_t } => (2, r, [0; 3], [0; 3], [0; 3], trim_t),
                        GridRule::Unshuffle { r } => (3, r, [0; 3], [0; 3], [0; 3], 0),
                        GridRule::AvgDown { factor } => (4, factor, [0; 3], [0; 3], [0; 3], 0),
                    };
                    let call = poem_ir::BoundCall {
                        symbol: "conv.grid".to_owned(),
                        alt: 0,
                        ins: vec![Some(*grid)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(kind),
                            poem_ir::BoundAttr::U32(a[0]),
                            poem_ir::BoundAttr::U32(a[1]),
                            poem_ir::BoundAttr::U32(a[2]),
                            poem_ir::BoundAttr::U32(b[0]),
                            poem_ir::BoundAttr::U32(b[1]),
                            poem_ir::BoundAttr::U32(b[2]),
                            poem_ir::BoundAttr::U32(c[0]),
                            poem_ir::BoundAttr::U32(c[1]),
                            poem_ir::BoundAttr::U32(c[2]),
                            poem_ir::BoundAttr::U32(d[0]),
                            poem_ir::BoundAttr::U32(d[1]),
                            poem_ir::BoundAttr::U32(d[2]),
                            poem_ir::BoundAttr::U32(flag),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.grid",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::elemwise::posenc::derive_grid(
                        self.ctx(),
                        self.tensor(*grid),
                        rule(*how),
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported { op: "conv.grid" })
                }
            }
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
                pad_mode,
                dilation,
                depthwise,
                cache,
                y_grid,
                y,
            } => {
                #[cfg(feature = "rocm")]
                if *dilation != [1, 1, 1] || *depthwise {
                    return Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.conv3d (dilated or depthwise)",
                    });
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                if cache.is_none()
                    && let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.conv3d")
                {
                    let xt = self.tensor(*x);
                    let wt = self.tensor(*w);
                    let yt = self.tensor(*y);
                    let aligned16 = (xt.ptr & 15) == 0
                        && (wt.ptr & 15) == 0
                        && (!yt.width.is_multiple_of(8) || (yt.ptr & 15) == 0);
                    let call = poem_ir::BoundCall {
                        symbol: "conv.conv3d".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*grid), Some(*w), *bias, None, Some(*y_grid)]
                            .into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(k[0]),
                            poem_ir::BoundAttr::U32(k[1]),
                            poem_ir::BoundAttr::U32(k[2]),
                            poem_ir::BoundAttr::U32(stride[0]),
                            poem_ir::BoundAttr::U32(stride[1]),
                            poem_ir::BoundAttr::U32(stride[2]),
                            poem_ir::BoundAttr::U32(pad[0]),
                            poem_ir::BoundAttr::U32(pad[1]),
                            poem_ir::BoundAttr::U32(pad[2]),
                            poem_ir::BoundAttr::Bool(*causal_t),
                            poem_ir::BoundAttr::U32(poem_ir::PadMode::replicating(*pad_mode)),
                            poem_ir::BoundAttr::U32(poem_ir::PadMode::reflecting(*pad_mode)),
                            poem_ir::BoundAttr::U32(dilation[0]),
                            poem_ir::BoundAttr::U32(dilation[1]),
                            poem_ir::BoundAttr::U32(dilation[2]),
                            poem_ir::BoundAttr::Bool(*depthwise),
                            poem_ir::BoundAttr::Bool(aligned16),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.conv3d",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                let conv = conv::Conv3d {
                    k: *k,
                    stride: *stride,
                    pad: *pad,
                    pad_back: *pad_back,
                    causal_t: *causal_t,
                    pad_mode: *pad_mode,
                    #[cfg(not(feature = "rocm"))]
                    dilation: *dilation,
                    #[cfg(not(feature = "rocm"))]
                    depthwise: *depthwise,
                };
                let x = self.tensor(*x);
                let grid = self.tensor(*grid);
                let bias = bias.map(|b| self.tensor(b));
                let Some(state) = cache else {
                    return conv::conv3d(
                        self.ctx(),
                        x,
                        grid,
                        self.tensor(*w),
                        bias,
                        conv,
                        None,
                        &mut self.tensor(*y),
                        self.tensor(*y_grid),
                        bases,
                    );
                };
                let frames = conv.pad[0];
                let pool = self.recurrent(*state);
                let (clip_lanes, lane_base) =
                    self.clip_lanes()
                        .ok_or_else(|| {
                            crate::kernels_cuda::Error::Backend {
                        op: "conv.conv3d",
                        detail:
                            "a causal convolution with a frame cache needs the fire's clip lane \
                             table, which no lane of it staged"
                                .to_string(),
                    }
                        })?;
                let rows = x.rows.saturating_mul(frames);
                let bytes = frame_cache_bytes(x.rows, frames, x.width);
                let scratch =
                    conv::frame_cache(self.ctx(), usize::try_from(bytes).unwrap_or(usize::MAX))?
                        as u64;
                let mut frame_cache = Tensor::new(scratch, rows, x.width, x.dtype);
                conv::cache_gather(
                    self.ctx(),
                    &pool,
                    clip_lanes,
                    lane_base,
                    grid,
                    frames,
                    &mut frame_cache,
                )?;
                conv::conv3d(
                    self.ctx(),
                    x,
                    grid,
                    self.tensor(*w),
                    bias,
                    conv,
                    Some(frame_cache),
                    &mut self.tensor(*y),
                    self.tensor(*y_grid),
                    bases,
                )?;
                conv::cache_store(
                    self.ctx(),
                    x,
                    frame_cache,
                    &pool,
                    clip_lanes,
                    lane_base,
                    grid,
                    frames,
                    bases[0],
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
                if self.tensor(*grid).rows == 0 || self.tensor(*y).rows == 0 {
                    return Ok(());
                }
                let base = self.grid_base(*grid, *x);
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.group_norm")
                {
                    let call = super::pack_call::conv_call(op, &|v| self.tensor(v).rows)
                        .expect("a group norm binds a pack call");
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: [base, 0],
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.group_norm",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::elemwise::norm::group_norm(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*grid),
                        *groups,
                        self.tensor(*weight),
                        self.tensor(*bias),
                        *eps,
                        *silu,
                        &mut self.tensor(*y),
                        base,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (groups, weight, bias, eps, silu);
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.group_norm",
                    })
                }
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*y_grid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.upsample")
                {
                    let call = super::pack_call::conv_call(op, &|v| self.tensor(v).rows)
                        .expect("an upsample binds a pack call");
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.upsample",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    conv::upsample_nearest(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*grid),
                        *factor,
                        *keep_first_frame,
                        &mut self.tensor(*y),
                        self.tensor(*y_grid),
                        bases,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    let _ = (factor, keep_first_frame);
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.upsample",
                    })
                }
            }
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*y_grid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.pixel_shuffle")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "conv.pixel_shuffle".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*grid), Some(*y_grid)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(r[0]),
                            poem_ir::BoundAttr::U32(r[1]),
                            poem_ir::BoundAttr::U32(r[2]),
                            poem_ir::BoundAttr::U32(*trim_t),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.pixel_shuffle",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    conv::pixel_shuffle(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*grid),
                        *r,
                        *trim_t,
                        &mut self.tensor(*y),
                        self.tensor(*y_grid),
                        bases,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.pixel_shuffle",
                    })
                }
            }
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*y_grid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.pixel_unshuffle")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "conv.pixel_unshuffle".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*grid), Some(*y_grid)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(r[0]),
                            poem_ir::BoundAttr::U32(r[1]),
                            poem_ir::BoundAttr::U32(r[2]),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.pixel_unshuffle",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    conv::pixel_unshuffle(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*grid),
                        *r,
                        &mut self.tensor(*y),
                        self.tensor(*y_grid),
                        bases,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.pixel_unshuffle",
                    })
                }
            }
            Conv::AvgDown {
                x,
                grid,
                factor,
                group,
                y_grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*y_grid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.avg_down")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "conv.avg_down".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*grid), Some(*y_grid)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(factor[0]),
                            poem_ir::BoundAttr::U32(factor[1]),
                            poem_ir::BoundAttr::U32(factor[2]),
                            poem_ir::BoundAttr::U32(*group),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.avg_down",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    conv::avg_down(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*grid),
                        *factor,
                        *group,
                        &mut self.tensor(*y),
                        self.tensor(*y_grid),
                        bases,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.avg_down",
                    })
                }
            }
            Conv::ResizeBilinear {
                x,
                grid,
                align_corners,
                y_grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*y_grid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                let call = poem_ir::BoundCall {
                    symbol: "conv.resize_bilinear".to_owned(),
                    alt: 0,
                    ins: vec![Some(*x), Some(*grid), Some(*y_grid)].into(),
                    outs: vec![Some(*y)].into(),
                    attrs: vec![poem_ir::BoundAttr::Bool(*align_corners)].into(),
                };
                self.voxel_primitive(&call, bases, "conv.resize_bilinear")
            }
            Conv::MaxDown {
                x,
                grid,
                factor,
                y_grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*y_grid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                let call = poem_ir::BoundCall {
                    symbol: "conv.max_down".to_owned(),
                    alt: 0,
                    ins: vec![Some(*x), Some(*grid), Some(*y_grid)].into(),
                    outs: vec![Some(*y)].into(),
                    attrs: vec![
                        poem_ir::BoundAttr::U32(factor[0]),
                        poem_ir::BoundAttr::U32(factor[1]),
                        poem_ir::BoundAttr::U32(factor[2]),
                    ]
                    .into(),
                };
                self.voxel_primitive(&call, bases, "conv.max_down")
            }
            Conv::Windows {
                x,
                grid,
                tiling,
                y,
                indptr,
            } => {
                if self.tensor(*grid).rows == 0 || self.tensor(*y).rows == 0 {
                    return Ok(());
                }
                // (window-major rows start at the first clip's: a cut of them is no window of
                // a fire-wide grid's)
                if self.grid_base(*grid, *y) != 0 || self.grid_base(*grid, *indptr) != 0 {
                    return Err(crate::kernels_cuda::Error::Unsupported { op: "conv.windows" });
                }
                let call = poem_ir::BoundCall {
                    symbol: "conv.windows".to_owned(),
                    alt: 0,
                    ins: vec![Some(*x), Some(*grid)].into(),
                    outs: vec![Some(*y), Some(*indptr)].into(),
                    attrs: vec![
                        poem_ir::BoundAttr::U32(tiling.size[0]),
                        poem_ir::BoundAttr::U32(tiling.size[1]),
                    ]
                    .into(),
                };
                let bases = [self.grid_base(*grid, *x), 0];
                self.voxel_primitive(&call, bases, "conv.windows")
            }
            Conv::Unwindows { x, grid, tiling, y } => {
                if self.tensor(*grid).rows == 0 || self.tensor(*y).rows == 0 {
                    return Ok(());
                }
                if self.grid_base(*grid, *x) != 0 {
                    return Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.unwindows",
                    });
                }
                let call = poem_ir::BoundCall {
                    symbol: "conv.unwindows".to_owned(),
                    alt: 0,
                    ins: vec![Some(*x), Some(*grid)].into(),
                    outs: vec![Some(*y)].into(),
                    attrs: vec![
                        poem_ir::BoundAttr::U32(tiling.size[0]),
                        poem_ir::BoundAttr::U32(tiling.size[1]),
                    ]
                    .into(),
                };
                let bases = [0, self.grid_base(*grid, *y)];
                self.voxel_primitive(&call, bases, "conv.unwindows")
            }
            Conv::CacheStore {
                x,
                grid,
                frames,
                cache,
                x_out,
            } => {
                let base = self.grid_base(*grid, *x);
                let x_t = self.tensor(*x);
                let grid_t = self.tensor(*grid);
                let pool = self.recurrent(*cache);
                let (clip_lanes, lane_base) = self
                    .clip_lanes()
                    .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                        op: "conv.cache_store",
                        detail:
                            "a frame-cache store needs the fire's clip lane table, which no lane                              of it staged"
                                .to_string(),
                    })?;
                if pool.slab.dtype == dtype::Dtype::Bf16
                    && clip_lanes.dtype == dtype::Dtype::I32
                    && clip_lanes.elements() >= u64::from(grid_t.rows)
                    && let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.cache_store")
                {
                    let atoms = pool.slab.width.div_ceil(x_t.width.max(1));
                    let call = poem_ir::BoundCall {
                        symbol: "conv.cache_store".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*x), Some(*cache), Some(*grid)].into(),
                        outs: vec![Some(*x_out)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(*frames),
                            poem_ir::BoundAttr::U32(atoms),
                            poem_ir::BoundAttr::U32(pool.slab.width),
                            poem_ir::BoundAttr::U32(clip_lanes.ptr as u32),
                            poem_ir::BoundAttr::U32((clip_lanes.ptr >> 32) as u32),
                            poem_ir::BoundAttr::U32(lane_base),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            state_cache: Some(*cache),
                            grid_bases: [base, 0],
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.cache_store",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                conv::cache_store(
                    self.ctx(),
                    x_t,
                    x_t,
                    &pool,
                    clip_lanes,
                    lane_base,
                    grid_t,
                    *frames,
                    base,
                )
            }
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*tgrid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*grid, *x), self.grid_base(*tgrid, *y)];
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.patchify")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "conv.patchify".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*grid), Some(*tgrid)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(p[0]),
                            poem_ir::BoundAttr::U32(p[1]),
                            poem_ir::BoundAttr::U32(p[2]),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.patchify",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    conv::patchify(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*grid),
                        *p,
                        &mut self.tensor(*y),
                        self.tensor(*tgrid),
                        bases,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.patchify",
                    })
                }
            }
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => {
                if self.tensor(*grid).rows == 0
                    || self.tensor(*tgrid).rows == 0
                    || self.tensor(*y).rows == 0
                {
                    return Ok(());
                }
                let bases = [self.grid_base(*tgrid, *x), self.grid_base(*grid, *y)];
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.unpatchify")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "conv.unpatchify".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x), Some(*tgrid), Some(*grid)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(p[0]),
                            poem_ir::BoundAttr::U32(p[1]),
                            poem_ir::BoundAttr::U32(p[2]),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: bases,
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.unpatchify",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    conv::unpatchify(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*tgrid),
                        *p,
                        &mut self.tensor(*y),
                        self.tensor(*grid),
                        bases,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "conv.unpatchify",
                    })
                }
            }
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => {
                let base = self.grid_base(*tgrid, *y);
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("conv.cells")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "conv.cells".to_owned(),
                        alt: 0,
                        ins: vec![Some(*tgrid), Some(*positions)].into(),
                        outs: vec![Some(*y)].into(),
                        attrs: vec![poem_ir::BoundAttr::U32(*axis)].into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            grid_bases: [base, 0],
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "conv.cells",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::elemwise::posenc::cells(
                        self.ctx(),
                        self.tensor(*tgrid),
                        self.tensor(*positions),
                        *axis,
                        &mut self.tensor(*y),
                        base,
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported { op: "conv.cells" })
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use poem::star::{Knobs, Program, Source};
    use poem_ir::{Conv, Operation};

    /// Wan 2.1's causal VAE states the frame cache each of its causal
    /// convolutions gathers into: its carried frames' rows a row of its
    /// input at the input's width, bf16, under the slab's own name; a
    /// convolution carrying nothing states none.
    #[test]
    fn a_causal_convolution_states_its_frame_cache() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let args = poem::Args::parse(["size=t2v_1p3b"]).unwrap();
        let trace = Program::open_with_args(&Source::dir(&models), "wan2.poem", &args)
            .unwrap()
            .trace("wan2.poem", poem::Platform::Cuda, &Knobs::default())
            .unwrap();
        let width = |value: poem_ir::ValueId| {
            trace.values[value.0 as usize]
                .ty
                .row_shape()
                .map_or(0, |(_, width)| u32::try_from(width).unwrap())
        };
        let (mut cached, mut plain) = (0, 0);
        for node in &trace.nodes {
            let Operation::Conv(op @ Conv::Conv3d { x, pad, cache, .. }) = &node.op else {
                continue;
            };
            let stated = super::stated_scratch(op, &|_| 1000, &width);
            if cache.is_some() {
                cached += 1;
                let bytes = 1000 * u64::from(pad[0]) * u64::from(width(*x)) * 2;
                assert!(bytes > 0);
                assert_eq!(stated, [(super::FRAME_CACHE, bytes)]);
                assert_eq!(super::frame_cache_bytes(1000, pad[0], width(*x)), bytes);
            } else {
                plain += 1;
                assert!(stated.is_empty());
            }
        }
        assert!(cached > 0 && plain > 0, "{cached} cached, {plain} plain");
    }
}
