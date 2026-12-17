//! Hiera's windowed attention over voxel rows, on the host: a frame tiled
//! into windows (`conv.windows`), padded with zero rows at its bottom and
//! right to whole windows, its queries max-pooled 2 x 2 (`conv.max_down`)
//! and tiled again at half the window, each pooled window attending its
//! whole window's rows (the padding's too), then put back on the pooled
//! grid (`conv.unwindows`), its padding cropped. Two clips of different
//! boxes, one padded and one not, answer the direct computation.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::{attn, conv};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::{InputAxis, RaggedMask};

const C: usize = 8;
const WINDOW: usize = 4;
/// `[1, 6, 6]` pads to `[1, 8, 8]` at a 4 x 4 window, 16/9 of its rows;
/// `[1, 4, 8]` to itself. Pooled, `[1, 3, 3]` pads to `[1, 4, 4]` at 2 x 2.
const BOXES: [[usize; 3]; 2] = [[1, 6, 6], [1, 4, 8]];
const SHARE: [u32; 2] = [16, 9];

struct Windowed {
    pool: bool,
}

impl ForwardHybrid for Windowed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let w = WINDOW as u32;
        let scale = 1.0 / (C as f32).sqrt();
        let (xw, kv) = conv::windows(&x, &g, [w, w], SHARE);
        if !self.pool {
            let o = attn::dense(&xw, &xw, &xw, &kv, C as u32, scale);
            poem::output("y", &conv::unwindows(&o, &g, [w, w], SHARE), Some(&g));
            return;
        }
        let (q, pg) = conv::max_down(&conv::unwindows(&xw, &g, [w, w], SHARE), &g, [1, 2, 2]);
        let (qw, qp) = conv::windows(&q, &pg, [w / 2, w / 2], SHARE);
        let o = attn::ragged(&qw, &xw, &xw, &qp, &kv, C as u32, scale, RaggedMask::None).unwrap();
        poem::output(
            "y",
            &conv::unwindows(&o, &pg, [w / 2, w / 2], SHARE),
            Some(&pg),
        );
    }
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// A clip's `[h, w]` voxels of `C` values each, drawn exact in bf16.
fn drawn(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            bf16(((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        })
        .collect()
}

/// The direct computation: each output voxel (pooled or not) attends the
/// `WINDOW x WINDOW` rows of its window, zero past the clip.
fn reference(x: &[f32], [_, h, w]: [usize; 3], pool: bool) -> Vec<f32> {
    let at = |y: usize, x_: usize| -> &[f32] {
        if y < h && x_ < w {
            &x[(y * w + x_) * C..(y * w + x_ + 1) * C]
        } else {
            &[0.0; C]
        }
    };
    let f = if pool { 2 } else { 1 };
    let (oh, ow) = (h / f, w / f);
    let mut out = Vec::with_capacity(oh * ow * C);
    for oy in 0..oh {
        for ox in 0..ow {
            let q: Vec<f32> = (0..C)
                .map(|c| {
                    (0..f * f)
                        .map(|k| at(oy * f + k / f, ox * f + k % f)[c])
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect();
            let (wy, wx) = (oy * f / WINDOW * WINDOW, ox * f / WINDOW * WINDOW);
            let keys: Vec<&[f32]> = (0..WINDOW * WINDOW)
                .map(|k| at(wy + k / WINDOW, wx + k % WINDOW))
                .collect();
            let scores: Vec<f64> = keys
                .iter()
                .map(|k| {
                    q.iter().zip(*k).map(|(a, b)| f64::from(a * b)).sum::<f64>() / (C as f64).sqrt()
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..C {
                let v: f64 = keys.iter().zip(&e).map(|(k, e)| f64::from(k[c]) * e).sum();
                out.push((v / sum) as f32);
            }
        }
    }
    out
}

#[test]
fn a_windowed_attention_pools_its_queries() {
    for pool in [false, true] {
        let trace = poem::trace_hybrid("windowed", &Windowed { pool }, Platform::Cuda);
        let mut forward =
            Forward::new(trace, None, &|_: &str, _: usize| Vec::new()).expect("no weights to load");
        let clips: Vec<Vec<f32>> = (BOXES.iter().enumerate())
            .map(|(i, b)| drawn(i as u64 + 7, b[1] * b[2] * C))
            .collect();
        let step = StreamStep {
            lanes: BOXES
                .iter()
                .map(|b| StreamLane {
                    word: 0,
                    rows: b[1] * b[2],
                    clip: Some([b[0] as u32, b[1] as u32, b[2] as u32]),
                })
                .collect(),
            inputs: vec![("voxels", clips.concat())],
            tokens: Vec::new(),
        };
        let outs = forward.stream(&step).expect("the step runs");
        let y = outs
            .iter()
            .find(|o| o.name == "y")
            .expect("the step reads out y");
        let Values::F32(got) = &y.values else {
            panic!("a float output")
        };
        let want: Vec<f32> = (clips.iter().zip(BOXES))
            .flat_map(|(x, b)| reference(x, b, pool))
            .collect();
        assert_eq!(
            got.len(),
            want.len(),
            "pool {pool}: each clip's rows, cropped"
        );
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // (bf16 rows: the attention's output rounds)
        assert!(worst < 1e-2, "pool {pool}: max |delta| {worst}");
    }
}
