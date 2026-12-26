//! `sampling.top_k` against a host reference, exact.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::sampling::topk::top_k;
use poem_ir::Dtype;

use super::{read_i32, windowed};
use crate::gpu::{Gpu, noise};

/// A row's `k` largest values and their columns, best first: NaNs are no
/// values, the earlier of two equal comes first, a slot past them is 0 at 0.
pub fn reference(row: &[f32], k: usize) -> Vec<(f32, i32)> {
    let mut held: Vec<(f32, i32)> = (0..)
        .zip(row)
        .filter(|(_, v)| !v.is_nan())
        .map(|(c, &v)| (v, c))
        .collect();
    held.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    held.resize(held.len().max(k), (0.0, 0));
    held.truncate(k);
    held
}

#[test]
fn top_k_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let rows = 5usize;
    for (width, k) in [(5usize, 8usize), (1001, 1), (1001, 16), (5000, 3)] {
        let mut v = noise(width as u64, rows * width);
        // Row 0 ties its largest at three columns; row 1 hides values behind
        // NaNs; row 2 is NaN alone; row 3 is -inf but for one value.
        for c in [1, width / 2, width - 1] {
            v[c] = 9.0;
        }
        for c in [0, 3, width - 1] {
            v[width + c] = f32::NAN;
        }
        v[2 * width..3 * width].fill(f32::NAN);
        v[3 * width..4 * width].fill(f32::NEG_INFINITY);
        v[3 * width + 2] = -1.5;
        for dtype in [Dtype::Bf16, Dtype::F32] {
            for ahead in [0, 3 * width] {
                let case = format!("{dtype} {width} wide, k {k}, {ahead} values ahead");
                let (_, x, held) = windowed(&mut gpu, &v, width, ahead, dtype);
                let n = rows * k;
                let values = gpu.up_f32(&vec![-5.0; n + 1]);
                let indices = gpu.up_i32(&vec![-5; n + 1]);
                let plane = |buf, dtype| Tensor::new(buf, rows as u32, k as u32, dtype);
                gpu.run_windowed(|c| {
                    let (values, indices) = (plane(values, Dtype::F32), plane(indices, Dtype::I32));
                    top_k(c, x, k as u32, values, indices)
                });
                let got: Vec<(u32, i32)> = gpu
                    .down_u32(values, n + 1)
                    .into_iter()
                    .zip(read_i32(&gpu, indices, n + 1))
                    .collect();
                let mut want: Vec<(u32, i32)> = held
                    .chunks(width)
                    .flat_map(|row| reference(row, k))
                    .map(|(v, c)| (v.to_bits(), c))
                    .collect();
                want.push(((-5.0f32).to_bits(), -5));
                assert_eq!(got, want, "{case}");
            }
        }
    }
}
