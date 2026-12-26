//! `elemwise.add_bias` over bf16 rows, a bf16 bias or an f32 one: each value
//! takes its own column's, rows of odd width (which start or end mid-word)
//! among them, and the value past an odd output's last is kept.

use crate::gpu::{Gpu, close, noise};
use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::elemwise::pointwise::add_bias;
use backend_gpu::kernels_slang::gather::rows::copy_halves;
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
            gpu.run(|c| add_bias(c, at(bias, 1, of), at(out, rows, Dtype::Bf16), 0));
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

/// Rows of odd width from an odd one start inside a word: bound from the word
/// below, they take their bias in place, or land beside the rows they were
/// read from, and the values about them are kept.
#[test]
fn rows_from_inside_a_word_take_their_bias() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    // (from the value's first byte: past it a device may take a kernel's
    // second form, which a load alone builds)
    let window = |gpu: &mut Gpu, buf, lead: usize, rows: usize, width: usize| {
        let held = gpu.window(buf, 0, lead + rows * width);
        let rows = Tensor::new(held, rows as u32, width as u32, Dtype::Bf16);
        (rows, lead as u32)
    };
    for (width, lead, rows) in [1usize, 3, 9]
        .into_iter()
        .flat_map(|w| [0usize, 1].map(|lead| (w, lead)))
        .flat_map(|(w, lead)| [1usize, 2, 5, 34].map(|rows| (w, lead, rows)))
    {
        let (bias, columns) = gpu.up(&noise(7, width.next_multiple_of(2)));
        let bias = Tensor::new(bias, 1, width as u32, Dtype::Bf16);
        let n = rows * width;
        let size = (n + 4).next_multiple_of(2);
        let (source, read) = gpu.up(&noise(13, size));
        for beside in [false, true] {
            let (out, held) = gpu.up(&noise(11, size));
            let y = window(&mut gpu, out, lead, rows, width);
            // (from the other half of a word, so that the two leads differ)
            let from = 1 - lead;
            let x = window(&mut gpu, source, from, rows, width);
            if beside {
                gpu.run(|c| copy_halves(c, x, y));
            }
            gpu.run(|c| add_bias(c, bias, y.0, y.1));
            let got = gpu.down(out, size);
            assert!(got.iter().all(|v| v.is_finite()));
            let ours = lead..lead + n;
            let want: Vec<f64> = (0..n)
                .map(|i| {
                    let took = match beside {
                        true => read[from + i],
                        false => held[ours.start + i],
                    };
                    f64::from(took) + f64::from(columns[i % width])
                })
                .collect();
            let what = format!("{rows} rows of {width} {lead} halves in, beside: {beside}");
            close(&got[ours.clone()], &want, &what);
            assert_eq!(got[..ours.start], held[..ours.start], "before {what}");
            assert_eq!(got[ours.end..], held[ours.end..], "past {what}");
        }
    }
}
