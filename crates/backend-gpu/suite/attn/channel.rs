//! `attn.channel` on the first device against an f64 host reference: two
//! clips of different sizes side by side, whole and cut to the second clip's
//! window of the fire's rows, groups of 32 and of 128 channels.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::channel;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const C: usize = 256;
/// Each clip's rows.
const CLIPS: [usize; 2] = [24 * 24, 5 * 7];

/// Each clip's rows of `o`, clip after clip.
fn reference(q: &[f32], k: &[f32], v: &[f32], dim: usize) -> Vec<f64> {
    let at = |x: &[f32], r: usize, c: usize| f64::from(x[r * C + c]);
    let mut out = Vec::new();
    let mut first = 0;
    for n in CLIPS {
        let rows = first..first + n;
        let weights: Vec<Vec<f64>> = (0..C)
            .map(|i| {
                let scores: Vec<f64> = (0..dim)
                    .map(|j| i / dim * dim + j)
                    .map(|j| rows.clone().map(|r| at(q, r, i) * at(k, r, j)).sum::<f64>())
                    .map(|s| s / (n as f64).sqrt())
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                scores.iter().map(|s| (s - top).exp() / sum).collect()
            })
            .collect();
        for r in rows {
            for (i, weights) in weights.iter().enumerate() {
                let group = i / dim * dim;
                out.push((0..dim).map(|j| weights[j] * at(v, r, group + j)).sum());
            }
        }
        first += n;
    }
    out
}

#[test]
fn a_channel_attention_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let rows: usize = CLIPS.iter().sum();
    let boxes = gpu.up_i32(&[1, 24, 24, 0, 1, 5, 7, CLIPS[0] as i32]);
    for dim in [32usize, 128] {
        let mut plane = |seed: u64| gpu.up(&noise(seed, rows * C));
        let ((q, qr), (k, kr), (v, vr)) = (plane(1), plane(2), plane(3));
        let want = reference(&qr, &kr, &vr, dim);
        // Both clips in one window, then the second alone, its rows and its
        // clip behind the first's.
        for (clip, first) in [(0usize, 0usize), (1, CLIPS[0])] {
            let (n, clips) = ((rows - first) * C, CLIPS.len() - clip);
            let t = |b: u32| -> Placed {
                let rows = Tensor::new(b, (rows - first) as u32, C as u32, Dtype::Bf16);
                (rows, (first * C) as u32).into()
            };
            let o = gpu.zeros(rows * C);
            let weights = gpu.up_f32(&vec![0.0; clips * C * dim]);
            let table = Tensor::new(boxes, clips as u32, 4, Dtype::I32);
            let weights = Tensor::new(weights, (clips * C) as u32, dim as u32, Dtype::F32);
            gpu.run(|c| {
                channel::attention(
                    c,
                    [q, k, v].map(t),
                    (table, 4 * clip as u32).into(),
                    dim as u32,
                    weights,
                    t(o),
                    first as u32,
                )
            });
            let label = format!("channels in groups of {dim}, from row {first}");
            let got = gpu.down(o, rows * C);
            assert!(
                got[..first * C].iter().all(|v| *v == 0.0),
                "{label}: a row before it"
            );
            close(&got[first * C..][..n], &want[first * C..], &label);
        }
    }
}
