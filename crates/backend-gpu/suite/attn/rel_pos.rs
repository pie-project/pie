//! `attn.rel_pos` on the first device against an f64 host reference: two
//! clips of different sizes side by side, whole and cut to the second clip's
//! window of the fire's rows, over each whole clip and over chunks of it.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::rel_pos::{Weights, attention, table_rows};
use poem_ir::{Chunks, Dtype};

use crate::gpu::{Gpu, close, noise};

const C: usize = 128;
const HEADS: usize = 2;
const D: usize = C / HEADS;
/// Each clip's rows: more keys than a workgroup scores at once, and few.
const CLIPS: [usize; 2] = [150, 9];
const SCALE: f64 = 0.125;
const BASE: f64 = 10000.0;

struct Host {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    rel_k: Vec<f32>,
    u: Vec<f32>,
    w: Vec<f32>,
}

impl Host {
    /// Each clip's rows of `o`, clip after clip.
    fn answer(&self, chunks: Option<Chunks>) -> Vec<f64> {
        let at = |x: &[f32], i: usize| f64::from(x[i]);
        // `rel_k * P(r)` for each distance `r` of the longer clip.
        let far = CLIPS[0] as i64 - 1;
        let table: Vec<Vec<f64>> = (-far..=far)
            .map(|r| {
                let wave: Vec<f64> = (0..C)
                    .map(|i| {
                        let angle = r as f64 / BASE.powf((i / 2 * 2) as f64 / C as f64);
                        if i % 2 == 0 { angle.sin() } else { angle.cos() }
                    })
                    .collect();
                (0..C)
                    .map(|o| (0..C).map(|i| at(&self.rel_k, o * C + i) * wave[i]).sum())
                    .collect()
            })
            .collect();
        let mut out = Vec::new();
        let mut first = 0;
        for n in CLIPS {
            for i in 0..n {
                let (lo, hi) = Chunks::bounds(chunks, n as u32, i as u32);
                for h in 0..HEADS {
                    let cell = |row: usize, e: usize| (first + row) * C + h * D + e;
                    let keys = lo as usize..hi as usize;
                    let scores: Vec<f64> = keys
                        .clone()
                        .map(|j| {
                            let rel = &table[(i as i64 - j as i64 + far) as usize];
                            let dot: f64 = (0..D)
                                .map(|e| {
                                    let q = at(&self.q, cell(i, e));
                                    (q + at(&self.u, h * D + e)) * at(&self.k, cell(j, e))
                                        + (q + at(&self.w, h * D + e)) * rel[h * D + e]
                                })
                                .sum();
                            dot * SCALE
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                    out.extend((0..D).map(|e| {
                        let read = keys.clone().zip(&scores);
                        read.map(|(j, s)| (s - top).exp() / sum * at(&self.v, cell(j, e)))
                            .sum::<f64>()
                    }));
                }
            }
            first += n;
        }
        out
    }
}

#[test]
fn a_relative_position_attention_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let rows: usize = CLIPS.iter().sum();
    let boxes = gpu.up_i32(&[150, 1, 1, 0, 9, 1, 1, CLIPS[0] as i32]);
    let second = gpu.up_i32(&[9, 1, 1, CLIPS[0] as i32]);
    let mut plane = |seed: u64| {
        let values = noise(seed, rows * C);
        let (whole, held) = gpu.up(&values);
        let (cut, _) = gpu.up(&values[CLIPS[0] * C..]);
        (whole, cut, held)
    };
    let ((q, qc, qr), (k, kc, kr), (v, vc, vr)) = (plane(1), plane(2), plane(3));
    let (kb, rel_k) = gpu.up(&noise(4, C * C));
    let (u, w) = (noise(5, C), noise(6, C));
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let weights = Weights {
        rel_k: t(kb, C, C, Dtype::Bf16),
        bias_u: t(gpu.up_f32(&u), HEADS, D, Dtype::F32),
        bias_v: t(gpu.up_f32(&w), HEADS, D, Dtype::F32),
    };
    let host = Host {
        q: qr,
        k: kr,
        v: vr,
        rel_k,
        u,
        w,
    };
    for chunks in [None, Some(Chunks { size: 8, left: 2 })] {
        let want = host.answer(chunks);
        for (planes, grid, clips, first) in [
            ([q, k, v], boxes, 2usize, 0usize),
            ([qc, kc, vc], second, 1, CLIPS[0]),
        ] {
            let n = rows - first;
            let o = gpu.zeros(n * C);
            let reach = table_rows(n as u32, chunks) as usize;
            let table = t(gpu.up_f32(&vec![0.0; reach * C]), reach, C, Dtype::F32);
            gpu.run(|c| {
                attention(
                    c,
                    planes.map(|b| t(b, n, C, Dtype::Bf16)),
                    t(grid, clips, 4, Dtype::I32),
                    weights,
                    HEADS as u32,
                    SCALE as f32,
                    BASE as f32,
                    chunks,
                    table,
                    t(o, n, C, Dtype::Bf16),
                    first as u32,
                )
            });
            let label = format!("rel_pos, {chunks:?}, from row {first}");
            close(&gpu.down(o, n * C), &want[first * C..], &label);
        }
    }
}
