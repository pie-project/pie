//! `gather.transpose` on the first device against the CPU engine's rule,
//! bit for bit: the contract's cases, f32 and bf16, at 1, 3 and 33 rows. A
//! bf16 row of odd width ends mid-word, and the last word's half past the
//! tensor is kept.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::gather::rows::transpose;
use poem_ir::Dtype;

use crate::gpu::Gpu;

/// Each row of `x` (`dims`) permuted by `perm`, as backend-cpu reads it.
fn reference(x: &[u32], rows: usize, dims: &[u32], perm: &[u8]) -> Vec<u32> {
    let rank = dims.len();
    let mut strides = vec![1usize; rank];
    for a in (0..rank - 1).rev() {
        strides[a] = strides[a + 1] * dims[a + 1] as usize;
    }
    let out_dims: Vec<usize> = perm
        .iter()
        .map(|&p| dims[usize::from(p)] as usize)
        .collect();
    let out_strides: Vec<usize> = perm.iter().map(|&p| strides[usize::from(p)]).collect();
    let width: usize = dims.iter().map(|&d| d as usize).product();
    let mut out = Vec::with_capacity(rows * width);
    for t in 0..rows {
        for i in 0..width {
            let (mut rem, mut at) = (i, 0usize);
            for a in (0..rank).rev() {
                at += rem % out_dims[a] * out_strides[a];
                rem /= out_dims[a];
            }
            out.push(x[t * width + at]);
        }
    }
    out
}

fn seeded(seed: u64, n: usize, mask: u32) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32 & mask
        })
        .collect()
}

/// Elements as the words a buffer holds them in: two 16-bit ones a word,
/// the last word's high half `rest` where they are odd.
fn words(elems: &[u32], half: bool, rest: u32) -> Vec<u32> {
    if !half {
        return elems.to_vec();
    }
    elems
        .chunks(2)
        .map(|pair| pair[0] | pair.get(1).map_or(rest & 0xffff_0000, |hi| hi << 16))
        .collect()
}

#[test]
fn a_transpose_moves_each_row_s_axes_as_the_cpu_engine() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let cases: [(&[u32], &[u8]); 7] = [
        (&[64, 10], &[1, 0]),
        (&[64, 49], &[1, 0]),
        (&[59, 64], &[1, 0]),
        (&[15, 3, 64], &[1, 0, 2]),
        (&[2, 768], &[1, 0]),
        (&[3, 5], &[1, 0]),
        (&[2, 3, 4, 5], &[3, 1, 0, 2]),
    ];
    const REST: u32 = 0xdead_beef;
    for (dims, perm) in cases {
        let width: usize = dims.iter().map(|&d| d as usize).product();
        for (dtype, half, mask) in [(Dtype::F32, false, u32::MAX), (Dtype::Bf16, true, 0xffff)] {
            for rows in [1usize, 3, 33] {
                let x = seeded(width as u64 + rows as u64, rows * width, mask);
                let want = words(&reference(&x, rows, dims, perm), half, REST);
                let xb = gpu.up_u32(&words(&x, half, 0));
                let yb = gpu.up_u32(&vec![REST; want.len()]);
                let t = |b: u32| Tensor::new(b, rows as u32, width as u32, dtype);
                gpu.run(|c| transpose(c, t(xb), dims, perm, t(yb)));
                assert_eq!(
                    gpu.down_u32(yb, want.len()),
                    want,
                    "{dtype:?} rows of {dims:?} permuted by {perm:?}, {rows} rows"
                );
            }
        }
    }
}

/// More lanes than 65535 workgroups along x carry: the grid spills into y
/// (`flat_grid`) and each lane reads its place over both, f32 (a lane an
/// element) and bf16 (a lane a word), narrow rows many enough to pass it.
#[test]
fn a_transpose_past_one_axis_of_workgroups_moves_every_row() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (dims, perm): (&[u32], &[u8]) = (&[3, 5], &[1, 0]);
    let width = 15usize;
    let most = 65_535 * 256;
    const REST: u32 = 0xdead_beef;
    for (dtype, half, mask, rows) in [
        (Dtype::F32, false, u32::MAX, most / width + 1),
        (Dtype::Bf16, true, 0xffff, 2 * most / width + 1),
    ] {
        let lanes = if half {
            (rows * width).div_ceil(2)
        } else {
            rows * width
        };
        assert!(lanes > most, "{lanes} lanes pass one axis of workgroups");
        let x = seeded(rows as u64, rows * width, mask);
        let want = words(&reference(&x, rows, dims, perm), half, REST);
        let xb = gpu.up_u32(&words(&x, half, 0));
        let yb = gpu.up_u32(&vec![REST; want.len()]);
        let t = |b: u32| Tensor::new(b, rows as u32, width as u32, dtype);
        gpu.run(|c| transpose(c, t(xb), dims, perm, t(yb)));
        let got = gpu.down_u32(yb, want.len());
        let first = got.iter().zip(&want).position(|(g, w)| g != w);
        assert!(
            first.is_none(),
            "{dtype:?}, {rows} rows: word {first:?} differs"
        );
    }
}
