//! The relative-position bias on the first device, against an f64 host
//! reference: an extent past one workgroup, and rows of several heads.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::{Gpu, landed, noise};

#[test]
fn a_relative_bias_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (rows, heads, d_rel, extent) = (3usize, 4usize, 16usize, 200usize);
    let (xb, x) = gpu.up(&noise(1, rows * heads * d_rel));
    let (wb, w) = gpu.up(&noise(2, d_rel * extent));
    let mut want = vec![0.0; rows * heads * extent];
    for at in 0..rows * heads {
        for d in 0..extent {
            want[at * extent + d] = (0..d_rel)
                .map(|j| f64::from(x[at * d_rel + j]) * f64::from(w[j * extent + d]))
                .sum();
        }
    }
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    landed(
        &mut gpu,
        "rel_bias",
        &|g| vec![(g.up_f32(&vec![0.0; want.len()]), want.len(), true)],
        std::slice::from_ref(&want),
        &|g, o| {
            // The first row alone, then the rest behind it.
            for (first, rows) in [(0, 1), (1, rows - 1)] {
                let from = |buf: u32, wide: usize, d: Dtype| -> Placed {
                    (t(buf, rows, wide, d), (first * wide) as u32).into()
                };
                g.run(|c| {
                    backend_gpu::kernels_slang::linear::rel_bias::rel_bias(
                        c,
                        from(xb, heads * d_rel, Dtype::Bf16),
                        t(wb, d_rel, extent, Dtype::Bf16),
                        heads as u32,
                        d_rel as u32,
                        extent as u32,
                        from(o[0].0, heads * extent, Dtype::F32),
                    )
                });
            }
        },
    );
}
