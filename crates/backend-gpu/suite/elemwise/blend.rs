//! The residual blend over candidates in buffers of their own against an f64
//! host reference: two to nine of them, so one dispatch, one that is full and
//! several.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::elemwise::blend;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const ROWS: usize = 3;
const HIDDEN: usize = 600;

#[test]
fn a_blend_of_scattered_candidates_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t =
        |b: u32, rows: usize, width: usize, dtype| Tensor::new(b, rows as u32, width as u32, dtype);
    let (weight, w) = gpu.up(&noise(50, HIDDEN));
    let (proj, p) = gpu.up(&noise(51, HIDDEN));
    let eps = 1e-5f32;
    for count in [2usize, 4, 5, 9] {
        let held: Vec<(u32, Vec<f32>)> = (0..count)
            .map(|at| gpu.up(&noise(at as u64, ROWS * HIDDEN)))
            .collect();
        let mut want = Vec::new();
        for row in 0..ROWS {
            let cands: Vec<Vec<f64>> = (held.iter())
                .map(|(_, x)| {
                    x[row * HIDDEN..][..HIDDEN]
                        .iter()
                        .map(|v| f64::from(*v))
                        .collect()
                })
                .collect();
            let logits: Vec<f64> = (cands.iter())
                .map(|x| {
                    let mean = x.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64;
                    let inv = (mean + f64::from(eps)).sqrt().recip();
                    (x.iter().zip(w.iter().zip(&p)))
                        .map(|(x, (w, p))| x * inv * f64::from(*w) * f64::from(*p))
                        .sum()
                })
                .collect();
            let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = logits.iter().map(|l| (l - top).exp()).sum();
            want.extend((0..HIDDEN).map(|c| {
                (cands.iter().zip(&logits))
                    .map(|(x, l)| (l - top).exp() / sum * x[c])
                    .sum::<f64>()
            }));
        }
        let run = gpu.up_f32(&vec![0.0; ROWS * (HIDDEN + 2)]);
        let y = gpu.zeros(ROWS * HIDDEN);
        let cands: Vec<_> = (held.iter())
            .map(|&(b, _)| t(b, ROWS, HIDDEN, Dtype::Bf16).into())
            .collect();
        gpu.run(|c| {
            blend::scattered(
                c,
                &cands,
                t(weight, 1, HIDDEN, Dtype::Bf16),
                eps,
                t(proj, 1, HIDDEN, Dtype::Bf16),
                t(run, ROWS, HIDDEN + 2, Dtype::F32),
                t(y, ROWS, HIDDEN, Dtype::Bf16).into(),
            )
        });
        close(
            &gpu.down(y, ROWS * HIDDEN),
            &want,
            &format!("a blend of {count}"),
        );
    }
}
