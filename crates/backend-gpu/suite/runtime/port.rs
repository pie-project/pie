//! The port cast on the first device against an exact host
//! reference: f32 cells cast into bf16 seats of one store, seats starting
//! and ending mid-word and sharing words with their neighbours, all in one
//! frame, the store's other elements left as they were.

use poem_ir::Dtype;

use crate::gpu::{Gpu, bf16, noise, widen};

const STORE: usize = 64;

/// (first element, values): odd and even starts and ends, a seat of one,
/// neighbours sharing a word (10 and 11), a seat ending the store. Each cell
/// lies among others' values, as many ahead of it as its seat's first element.
const SEATS: [(usize, usize); 6] = [(0, 6), (3, 7), (10, 1), (11, 4), (20, 9), (50, 14)];

#[test]
fn the_port_cast_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    // Seats that overlap ((0, 6) and (3, 7)) run in two frames, in order.
    for frames in [&SEATS[..1], &SEATS[1..]] {
        let (store, mut want) = gpu.up(&noise(1, STORE));
        let cells: Vec<(u32, usize, Vec<f32>)> = frames
            .iter()
            .map(|&(at, n)| {
                let lies = noise(at as u64 + 9, at + n + 3);
                (gpu.up_f32(&lies), at, lies[at..at + n].to_vec())
            })
            .collect();
        for (_, at, v) in &cells {
            for (i, x) in v.iter().enumerate() {
                want[at + i] = widen(bf16(*x));
            }
        }
        gpu.run(|c| {
            for (cell, at, v) in &cells {
                backend_gpu::kernels_slang::runtime::port::cast(
                    c,
                    backend_gpu::kernels_slang::Tensor::new(
                        *cell,
                        1,
                        (at + v.len() + 3) as u32,
                        Dtype::F32,
                    ),
                    (*at as u32, v.len() as u32),
                    backend_gpu::kernels_slang::Tensor::new(store, 1, STORE as u32, Dtype::Bf16),
                    *at as u32,
                )?;
            }
            Ok(())
        });
        let got = gpu.down(store, STORE);
        assert_eq!(got, want, "port cast {frames:?}");
        eprintln!("port cast {frames:?}: exact");
    }
}

/// A cell of more words than one dimension of workgroups holds (65,535 of
/// 256): the words past it ride the grid's second, and the store's elements
/// at both ends of the seat stand.
#[test]
fn a_port_cast_past_one_dimension_lands_every_value() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    // (a cell of them lies in 128 MiB, the least a WebGPU device binds)
    let (at, n) = (3, 65_535 * 256 * 2 + 77);
    // (each value a small whole one, told from its neighbours' and from its
    // like a row of the grid on)
    let value = |i: usize| ((i % 251) + 1) as f32;
    let cell: Vec<f32> = (0..n).map(value).collect();
    let (store, _) = gpu.up(&vec![0.0; at + n + 3]);
    let x = gpu.up_f32(&cell);
    gpu.run(|c| {
        backend_gpu::kernels_slang::runtime::port::cast(
            c,
            backend_gpu::kernels_slang::Tensor::new(x, 1, n as u32, Dtype::F32),
            (0, n as u32),
            backend_gpu::kernels_slang::Tensor::new(store, 1, (at + n + 3) as u32, Dtype::Bf16),
            at as u32,
        )
    });
    let got = gpu.down(store, at + n + 3);
    let wrong = (got.iter().enumerate()).find(|&(i, &got)| {
        let want = i.checked_sub(at).filter(|&i| i < n).map_or(0.0, value);
        got != want
    });
    assert_eq!(wrong, None);
}
