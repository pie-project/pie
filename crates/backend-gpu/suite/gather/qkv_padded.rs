//! `gather.split_qkv_padded` on the first device: each head's columns where
//! the packed row holds them, zeros past its width.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::{Gpu, noise};

#[test]
fn a_packed_row_is_cut_into_padded_heads() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (rows, heads, widths, dim) = (3usize, [6usize, 2], [48usize, 32], 64usize);
    let runs = [
        (heads[0], widths[0]),
        (heads[1], widths[0]),
        (heads[1], widths[1]),
    ];
    let width: usize = runs.iter().map(|(h, w)| h * w).sum();
    let (packed, held) = gpu.up(&noise(1, rows * width));
    // What each plane holds before: no zero may be one the cut left out.
    let planes = runs.map(|(h, _)| gpu.up(&vec![7.0; rows * h * dim]).0);
    // The first row alone, then the rest behind it.
    for (first, held) in [(0, 1), (1, rows - 1)] {
        let t = |b: u32, w: usize| -> Placed {
            let own = Tensor::new(b, held as u32, w as u32, Dtype::Bf16);
            (own, (first * w) as u32).into()
        };
        gpu.run(|c| {
            backend_gpu::kernels_slang::gather::qkv_padded::split_qkv_padded(
                c,
                t(packed, width),
                heads.map(|h| h as u32),
                widths.map(|w| w as u32),
                dim as u32,
                [0, 1, 2].map(|at| t(planes[at], runs[at].0 * dim)),
            )
        });
    }
    let mut from = 0;
    for (at, (h, w)) in runs.into_iter().enumerate() {
        let want: Vec<f32> = (0..rows * h * dim)
            .map(|i| {
                let (row, head, e) = (i / (h * dim), i / dim % h, i % dim);
                if e < w {
                    held[row * width + from + head * w + e]
                } else {
                    0.0
                }
            })
            .collect();
        assert_eq!(gpu.down(planes[at], want.len()), want, "plane {at}");
        from += h * w;
    }
}
