//! Every convolution of spread taps a sound decoder states, a weight of its
//! width: read as if `k` were the extent the taps span, each was refused as
//! it fired.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::conv::Conv3d;
use backend_xla::lower::stablehlo::conv::conv3d::conv3d;
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::{Conv, Def, Dim, InputAxis, Operation, Ty};

const C: u32 = 4;
const FRAMES: u32 = 70;

struct Alone {
    w: Weight,
    shape: ConvShape,
}

impl ForwardHybrid for Alone {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, C, None);
        let (y, to) = conv::conv3d(&x, &grid, &self.w, None, self.shape, None);
        poem::output("y", &y, Some(&to));
    }
}

/// The distinct shapes of `name`'s dilated convolutions, each held to the
/// width of the weight it reads.
fn dilated(name: &str) -> Vec<Conv3d> {
    let trace = poem_compiler::testing::deployment(name).trace(Platform::Xla);
    let mut shapes: Vec<Conv3d> = Vec::new();
    for node in &trace.nodes {
        let Operation::Conv(Conv::Conv3d {
            x,
            w,
            k,
            stride,
            pad,
            pad_back,
            causal_t,
            pad_mode,
            dilation,
            depthwise,
            ..
        }) = &node.op
        else {
            continue;
        };
        let conv = Conv3d {
            k: *k,
            stride: *stride,
            pad: *pad,
            pad_back: *pad_back,
            causal_t: *causal_t,
            pad_mode: *pad_mode,
            dilation: *dilation,
            depthwise: *depthwise,
        };
        if conv.dilation == [1; 3] || shapes.contains(&conv) {
            continue;
        }
        let Def::Weight(row) = trace.values[w.0 as usize].def else {
            panic!("{name}: a convolution's weight is a weight");
        };
        let read = if conv.depthwise {
            1
        } else {
            match &trace.values[x.0 as usize].ty {
                Ty::Tensor { shape, .. } => match shape[1] {
                    Dim::Const(width) => width,
                    dim => panic!("{name}: rows {dim:?} wide"),
                },
                ty => panic!("{name}: a convolution reads {ty:?}"),
            }
        };
        assert_eq!(
            u64::from(conv.taps()) * read,
            trace.params[row as usize].shape[1],
            "{name}: {conv:?}"
        );
        shapes.push(conv);
    }
    assert!(!shapes.is_empty(), "{name} spreads no convolution's taps");
    shapes
}

#[test]
fn a_dilated_convolution_answers_the_host() {
    for name in ["stable_audio-bf16-kv-bf16", "kokoro-bf16-kv-bf16"] {
        for conv in dilated(name) {
            let read = if conv.depthwise { 1 } else { C };
            let (rows, width) = (C as usize, (conv.taps() * read) as usize);
            let value = |i: usize, by: usize| round_bf16(((i * by) % 61) as f32 / 40.0 - 0.7);
            let w: Vec<f32> = (0..rows * width).map(|i| value(i, 23)).collect();
            // The host lays a release's weight, a channel's taps together,
            // taps major; the kernel reads it so laid.
            let (read, taps) = (read as usize, conv.taps() as usize);
            let laid: Vec<f32> = (0..rows * width)
                .map(|i| {
                    let (row, at) = (i / width, i % width);
                    w[row * width + at % read * taps + at / read]
                })
                .collect();
            let x: Vec<f32> = (0..(FRAMES * C) as usize).map(|i| value(i, 17)).collect();

            let alone = Alone {
                w: Weight::sym("w", [rows as u64, width as u64], Dtype::Bf16),
                shape: ConvShape {
                    k: conv.k,
                    stride: conv.stride,
                    pad: conv.pad,
                    pad_back: conv.pad_back,
                    causal_t: conv.causal_t,
                    pad_mode: conv.pad_mode,
                    dilation: conv.dilation,
                    depthwise: conv.depthwise,
                },
            };
            let trace = poem::trace_hybrid("a convolution", &alone, Platform::Xla);
            let outs = Forward::new(trace, None, &|_: &str, _: usize| w.clone())
                .unwrap()
                .stream(&StreamStep {
                    lanes: vec![StreamLane {
                        word: 0,
                        rows: FRAMES as usize,
                        clip: Some([FRAMES, 1, 1]),
                    }],
                    inputs: vec![("x", x.clone())],
                    tokens: Vec::new(),
                })
                .unwrap();
            let Values::F32(want) = &outs[0].values else {
                panic!("the rows are floats");
            };

            let [t, h, w_out] = conv.out_extent([FRAMES, 1, 1]).unwrap();
            let y_rows = t * h * w_out;
            assert_eq!(want.len(), (y_rows * C) as usize, "{name}: {conv:?}");
            let mut b = Bench::new();
            let xt = b.bf16(FRAMES, C, &x);
            let wt = b.bf16(C, width as u32, &laid);
            let grid = b.i32(1, 4, &[FRAMES as i32, 1, 1, 0]);
            let y_grid = b.i32(1, 4, &[t as i32, h as i32, w_out as i32, 0]);
            let y = b.zeros(Dtype::Bf16, y_rows, C);
            if !b
                .run(|ctx| {
                    backend_xla::lower::lower(ctx, |l| {
                        let (x, grid, w) = (l.read(xt)?, l.read(grid)?, l.read(wt)?);
                        let y_grid = l.read(y_grid)?;
                        let v = conv3d(
                            l.f(),
                            x,
                            grid,
                            w,
                            None,
                            conv,
                            None,
                            y.landing(),
                            y_grid,
                            [0, 0],
                        )?;
                        l.land(y, v)
                    })
                })
                .unwrap()
            {
                return;
            }
            println!("{name}: {:?} by {:?}", conv.k, conv.dilation);
            let want: Vec<f32> = want.iter().map(|v| round_bf16(*v)).collect();
            assert_close(&b.read_f32(y), &want, 2e-2, 1e-2);
        }
    }
}
