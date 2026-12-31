//! Products over an attention's heads on the first device against the host's
//! sums: within each head and across them, `w` stored either way, at one row
//! and several. Where `y` ends mid-word, the word's other half is kept.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::linear::heads::{batched_matmul, mix_heads};
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::{Gpu, noise};

const REST: u32 = 0xdead_beef;

/// `linear.batched_matmul` (`mix` false) or `linear.mix_heads` over `heads`
/// heads of `inner`, `n` out, held to the sum of its terms.
fn answers(gpu: &mut Gpu, mix: bool, [rows, heads, inner, n]: [usize; 4], transposed: bool) {
    let (terms, width, weight) = if mix {
        (heads, n * inner, n * heads)
    } else {
        (inner, heads * n, heads * n * inner)
    };
    let (a, act) = gpu.up(&noise(11, rows * heads * inner));
    let (b, w) = gpu.up(&noise(12, weight));
    let y = gpu.up_u32(&vec![REST; (rows * width).div_ceil(2)]);
    let t =
        |b: u32, rows: usize, width: usize| Tensor::new(b, rows as u32, width as u32, Dtype::Bf16);
    let wt = t(b, weight / terms, terms);
    let [h, i, o] = [heads as u32, inner as u32, n as u32];
    // The first rows, then the rest behind them: of an odd width, from the
    // middle of a word.
    let cut = rows.div_ceil(2);
    for (first, held) in [(0, cut), (cut, rows - cut)] {
        let from =
            |b: u32, width: usize| -> Placed { (t(b, held, width), (first * width) as u32).into() };
        let (at, yt) = (from(a, heads * inner), from(y, width));
        gpu.run(|c| {
            if mix {
                mix_heads(c, at, wt, h, o, i, transposed, yt)
            } else {
                batched_matmul(c, at, wt, h, i, o, transposed, yt)
            }
        });
    }
    let got = gpu.down_u32(y, (rows * width).div_ceil(2));
    let half = |at: usize| got[at / 2] >> (16 * (at % 2)) & 0xffff;
    for at in 0..rows * width {
        let (row, col) = (at / width, at % width);
        let (mut want, mut size) = (0.0f64, 0.0f64);
        for term in 0..terms {
            let (from, by) = if mix {
                let (out, col) = (col / inner, col % inner);
                (term * inner + col, [out * heads + term, term * n + out])
            } else {
                let (head, out) = (col / n, col % n);
                let plane = head * n * inner;
                (
                    head * inner + term,
                    [plane + out * inner + term, plane + term * n + out],
                )
            };
            let by = by[usize::from(!transposed)];
            let product = f64::from(act[row * heads * inner + from]) * f64::from(w[by]);
            want += product;
            size += product.abs();
        }
        let got = f64::from(f32::from_bits(half(at) << 16));
        assert!(
            (got - want).abs() <= want.abs() / 256.0 + size * 1e-6,
            "mix {mix}, {rows} rows, {heads} heads of {inner} to {n}, transposed {transposed}: \
             element {at} is {got}, the host's {want}"
        );
    }
    if rows * width % 2 == 1 {
        assert_eq!(half(rows * width), REST >> 16, "the half past the tensor");
    }
}

#[test]
fn products_over_the_heads_answer_the_host() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for shape in [
        [1, 3, 5, 7],
        [3, 3, 5, 7],
        [2, 3, 5, 7],
        [33, 16, 128, 32],
        [2, 8, 24, 1],
    ] {
        for transposed in [true, false] {
            for mix in [false, true] {
                answers(&mut gpu, mix, shape, transposed);
            }
        }
    }
}
