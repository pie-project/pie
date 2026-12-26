//! `elemwise.add_bias` over bf16 rows, a bf16 bias or an f32 one: each value
//! takes its own column's, rows of odd width (which start or end mid-word)
//! among them, and the value past an odd output's last is kept.

use crate::gpu::{Gpu, close, noise};
use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::elemwise::pointwise::add_bias;
use poem_ir::Dtype;

#[test]
fn a_bias_lands_on_its_own_column() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for (width, wide) in [1usize, 3, 15, 64]
        .into_iter()
        .flat_map(|w| [(w, false), (w, true)])
    {
        let values = noise(7, width.next_multiple_of(2));
        let (bias, columns, of) = if wide {
            let words: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
            (gpu.up_u32(&words), values, Dtype::F32)
        } else {
            let (bias, columns) = gpu.up(&values);
            (bias, columns, Dtype::Bf16)
        };
        for rows in [1usize, 2, 3, 33] {
            let n = rows * width;
            let (out, held) = gpu.up(&noise(11, (n + 1).next_multiple_of(2)));
            let at = |b, r: usize, of| Tensor::new(b, r as u32, width as u32, of);
            gpu.run(|c| add_bias(c, at(bias, 1, of), at(out, rows, Dtype::Bf16)));
            let got = gpu.down(out, n + 1);
            let want: Vec<f64> = (0..n)
                .map(|i| f64::from(held[i]) + f64::from(columns[i % width]))
                .collect();
            close(
                &got[..n],
                &want,
                &format!("{rows} rows of {width}, bias {of:?}"),
            );
            assert_eq!(got[n], held[n], "past {rows} rows of {width}");
        }
    }
}

/// Rows from an odd one of a one-column value start inside a word, which no
/// binding of words names: refused, where the kernel would have written the
/// row before them.
#[test]
fn rows_from_inside_a_word_are_refused() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (bias, _) = gpu.up(&noise(7, 2));
    let (out, held) = gpu.up(&noise(11, 8));
    let rows = Tensor::new(gpu.window(out, 1, 4), 4, 1, Dtype::Bf16);
    let refused = gpu
        .fires(|c| add_bias(c, Tensor::new(bias, 1, 1, Dtype::Bf16), rows))
        .expect_err("half a word in");
    assert!(refused.to_string().contains("4-byte elements"), "{refused}");
    assert_eq!(gpu.down(out, 8), held);
}
