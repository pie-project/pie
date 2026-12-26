#![cfg(target_vendor = "apple")]

//! `gather.transpose`: each row's axes permuted, its elements' bits
//! unchanged, as the host's reference (`backend-cpu`) lands them.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{Tensor, gather};
use poem_ir::Dtype;

const CASES: [(&[u32], &[u8]); 7] = [
    (&[64, 10], &[1, 0]),
    (&[64, 49], &[1, 0]),
    (&[59, 64], &[1, 0]),
    (&[15, 3, 64], &[1, 0, 2]),
    (&[2, 768], &[1, 0]),
    (&[3, 5], &[1, 0]),
    (&[2, 3, 4, 5], &[3, 1, 0, 2]),
];

/// Where in `x`'s row element `i` of `y`'s comes from.
fn source(dims: &[u32], perm: &[u8], i: u32) -> u32 {
    let (mut left, mut from) = (i, 0);
    for &axis in perm.iter().rev() {
        let axis = usize::from(axis);
        from += left % dims[axis] * dims[axis + 1..].iter().product::<u32>();
        left /= dims[axis];
    }
    from
}

#[test]
fn a_transpose_answers_the_host_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    for (dims, perm) in CASES {
        let width: u32 = dims.iter().product();
        for (dtype, size) in [(Dtype::F32, 4usize), (Dtype::Bf16, 2)] {
            for rows in [1u32, 3, 33] {
                let len = (rows * width) as usize;
                let mut seed = u64::from(width * rows);
                let bits: Vec<u8> = (0..len * size)
                    .map(|_| {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        (seed >> 33) as u8
                    })
                    .collect();
                let mut x = Buffer::zeroed(&device, bits.len() as u64).expect("x");
                x.write(0, &bits).expect("its bits");
                let y = Buffer::zeroed(&device, bits.len() as u64).expect("y");
                let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
                let (from, to) = (bind(&x), bind(&y));
                let frame = device.frame().expect("a frame");
                gather::transpose(
                    &Sink::new(&device, &frame, &pipelines, &handles),
                    Tensor::new(from, rows, width, dtype),
                    dims,
                    perm,
                    Tensor::new(to, rows, width, dtype),
                )
                .expect("encodes");
                frame.commit().expect("the commit");
                let want: Vec<u8> = (0..rows)
                    .flat_map(|row| {
                        (0..width).map(move |i| (row * width + source(dims, perm, i)) as usize)
                    })
                    .flat_map(|at| bits[at * size..][..size].iter().copied())
                    .collect();
                let got = handles.read(to, bits.len() as u64).expect("y reads");
                assert!(got == want, "{dims:?} by {perm:?}, {dtype:?}, {rows} rows");
            }
        }
    }

    let frame = device.frame().expect("a frame");
    let sink = Sink::new(&device, &frame, &pipelines, &handles);
    let cell = Buffer::zeroed(&device, 128).expect("a cell");
    let cell = Tensor::new(
        handles.bind(&cell, 0, 128).expect("bound"),
        1,
        32,
        Dtype::F32,
    );
    for (dims, perm) in [
        (&[2u32, 2, 2, 2, 2][..], &[4u8, 3, 2, 1, 0][..]),
        (&[4, 8], &[1, 1]),
        (&[4, 4], &[1, 0]),
    ] {
        let refused = gather::transpose(&sink, cell, dims, perm, cell).expect_err("refused");
        assert!(
            refused.to_string().contains("gather.transpose"),
            "{refused}"
        );
    }
}
