//! `gather.concat_cols` at bf16 widths that are not whole words: a row of
//! odd width starts or ends mid-word, so two neighbouring rows, or two
//! parts, share one. Each lands bit for bit where the host lays it (each
//! row's parts side by side), the value past an odd output's last kept,
//! at output widths 1, 3, 15 and 14,965, parts of odd widths at odd
//! columns, and 1, 2, 3 and 33 rows; and parts all one input (a fan) of
//! odd width alike. And each part taken back out of the row: by a slice,
//! and where there are two by a split.

use crate::gpu::{Gpu, noise};
use backend_gpu::kernels_slang::Tensor;
use poem_ir::Dtype;

/// Each output's parts' widths: an output of width 1, 3, 15 and 14,965.
const PARTS: [&[u32]; 6] = [
    &[1],
    &[1, 2],
    &[2, 1],
    &[3, 5, 7],
    &[4987, 4989, 4989],
    &[2, 4],
];

/// A value the kernel never writes, where it keeps one.
const KEPT: f32 = 1234.0;

#[test]
fn a_concat_at_odd_bf16_widths_lands_each_value_where_the_host_lays_it() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for parts in PARTS {
        let width: u32 = parts.iter().sum();
        for rows in [1u32, 2, 3, 33] {
            let n = (rows * width) as usize;
            // Each part's rows, flat, as bf16; a buffer of whole words.
            let mut inputs = Vec::new();
            for (k, &w) in parts.iter().enumerate() {
                let len = (rows * w) as usize;
                let mut values = noise(17 * k as u64 + u64::from(rows), len);
                values.resize(len.next_multiple_of(2), 0.0);
                let (buf, held) = gpu.up(&values);
                inputs.push((Tensor::new(buf, rows, w, Dtype::Bf16), held[..len].to_vec()));
            }
            let (out, kept) = gpu.up(&vec![KEPT; (n + 1).next_multiple_of(2)]);
            let y = Tensor::new(out, rows, width, Dtype::Bf16);
            let xs: Vec<Tensor> = inputs.iter().map(|(t, _)| *t).collect();
            gpu.run(|c| backend_gpu::kernels_slang::gather::rows::concat_cols(c, &xs, y));
            let got = gpu.down(out, n + 1);
            let mut want = Vec::with_capacity(n + 1);
            for r in 0..rows as usize {
                for ((_, held), &w) in inputs.iter().zip(parts) {
                    want.extend_from_slice(&held[r * w as usize..][..w as usize]);
                }
            }
            want.push(kept[n]);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "parts {parts:?}, {rows} rows");

            use backend_gpu::kernels_slang::gather::rows::{slice, split_rows};
            let fresh: Vec<Tensor> = (parts.iter().chain(parts))
                .map(|&w| {
                    let len = (rows * w + 1).next_multiple_of(2) as usize;
                    Tensor::new(gpu.up(&vec![KEPT; len]).0, rows, w, Dtype::Bf16)
                })
                .collect();
            let (sliced, split) = fresh.split_at(parts.len());
            gpu.run(|c| {
                let mut at = 0;
                for &part in sliced {
                    slice(c, y, at, part.width, part)?;
                    at += part.width;
                }
                match split {
                    [left, right] => split_rows(c, y, left.width, *left, *right),
                    _ => Ok(()),
                }
            });
            for (which, taken) in [("slice", sliced), ("split", split)] {
                if which == "split" && parts.len() != 2 {
                    continue;
                }
                for (part, (_, held)) in taken.iter().zip(&inputs) {
                    let got = gpu.down(part.buf, held.len() + held.len() % 2);
                    let mut want = held.clone();
                    want.resize(got.len(), kept[n]);
                    assert_eq!(bits(&got), bits(&want), "{which} of {parts:?}, {rows} rows");
                }
            }
        }
    }
    // A fan: every part one input of odd width, as a stream expansion
    // concatenates a row with itself.
    for rows in [1u32, 3, 33] {
        let (buf, held) = gpu.up(&noise(91, (rows as usize).next_multiple_of(2)));
        let x = Tensor::new(buf, rows, 1, Dtype::Bf16);
        let n = (rows * 3) as usize;
        let (out, _) = gpu.up(&vec![KEPT; (n + 1).next_multiple_of(2)]);
        let y = Tensor::new(out, rows, 3, Dtype::Bf16);
        gpu.run(|c| backend_gpu::kernels_slang::gather::rows::concat_cols(c, &[x, x, x], y));
        let got = gpu.down(out, n);
        let want: Vec<f32> = (0..rows as usize).flat_map(|r| [held[r]; 3]).collect();
        assert_eq!(got, want, "a fan of three, {rows} rows");
    }
}

/// More words than 65535 workgroups along x carry: the halves' grid spills
/// into y (`flat_grid`), every value landed where the host lays it, narrow
/// rows many enough to pass it.
#[test]
fn a_concat_past_one_axis_of_workgroups_lands_every_value() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let most = 65_535u64 * 256;
    let rows = (2 * most / 3 + 1) as u32;
    let n = rows as usize * 3;
    assert!(
        (n as u64).div_ceil(2) > most,
        "{n} values pass one axis of workgroups"
    );
    let mut inputs = Vec::new();
    for (k, w) in [1u32, 2].into_iter().enumerate() {
        let len = (rows * w) as usize;
        let mut values = noise(5 + k as u64, len);
        values.resize(len.next_multiple_of(2), 0.0);
        let (buf, held) = gpu.up(&values);
        inputs.push((
            Tensor::new(buf, rows, w, Dtype::Bf16),
            held[..len].to_vec(),
            w as usize,
        ));
    }
    let (out, _) = gpu.up(&vec![0.0; n.next_multiple_of(2)]);
    let y = Tensor::new(out, rows, 3, Dtype::Bf16);
    let xs: Vec<Tensor> = inputs.iter().map(|(t, _, _)| *t).collect();
    gpu.run(|c| backend_gpu::kernels_slang::gather::rows::concat_cols(c, &xs, y));
    let got = gpu.down(out, n);
    let at = |r: usize, c: usize| {
        let (_, held, w) = if c == 0 { &inputs[0] } else { &inputs[1] };
        held[r * w + if c == 0 { 0 } else { c - 1 }]
    };
    let first = (0..n).position(|i| got[i].to_bits() != at(i / 3, i % 3).to_bits());
    assert!(first.is_none(), "{rows} rows: value {first:?} differs");
}
