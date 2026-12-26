#![cfg(feature = "device")]
//! An attention over groups, at a head width the tiled kernel does not stamp
//! (the general kernel's) and at one it does, unbiased, under a relative bias
//! and under one its rows gate, answers its groups' rows and writes no other:
//! the rows of no group are another lane's, whose memory the carve may give
//! it. A group with no keys lands zero.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::kernels_cuda::Tensor;
use backend_cuda::kernels_cuda::attn::ragged::{RaggedMask, ragged};
use poem::Dtype;

/// Rows 0..2 and 9..12 are another class's; rows 2..6 read keys 0..5, rows
/// 6..9 a group of no keys.
const ROWS: usize = 12;
const KEYS: usize = 5;
const Q_INDPTR: [i32; 3] = [2, 6, 9];
const KV_INDPTR: [i32; 3] = [0, 5, 5];
const HEADS: usize = 2;
/// Distances past 2 read the bias table's last column.
const MAX_LEN: usize = 3;
const SPAN: usize = 2 * MAX_LEN - 1;
/// What the other class's rows hold before the op, byte for byte.
const HELD: u8 = 0xa5;

fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn f32_of(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn values(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8;
            bf16((h % 2001) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn on_device(device: &Context, head_dim: usize, biased: bool, gated: bool) {
    let (qw, kw) = (HEADS * head_dim, head_dim);
    let (q, k, v) = (
        values(ROWS * qw, 1),
        values(KEYS * kw, 2),
        values(KEYS * kw, 3),
    );
    let upload = |data: &[u8]| {
        let mut buf = Buffer::zeroed(data.len()).expect("a buffer");
        buf.write(0, data).expect("it lands");
        buf
    };
    let ints = |v: &[i32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
    let (d_q, d_k, d_v) = (upload(&bytes(&q)), upload(&bytes(&k)), upload(&bytes(&v)));
    let (d_qi, d_ki) = (upload(&ints(&Q_INDPTR)), upload(&ints(&KV_INDPTR)));
    let d_o = upload(&vec![HELD; ROWS * qw * 2]);
    let t = |buf: &Buffer, rows: usize, width: usize, dtype| {
        Tensor::new(buf.ptr(), rows as u32, width as u32, dtype)
    };
    let drawn = |n, seed| {
        values(n, seed)
            .into_iter()
            .map(f32_of)
            .collect::<Vec<f32>>()
    };
    let (table, gate) = (drawn(HEADS * SPAN, 4), drawn(ROWS * HEADS, 5));
    let floats = |v: &[f32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
    let (d_table, d_gate) = (upload(&floats(&table)), upload(&floats(&gate)));
    let mask = if biased {
        RaggedMask::RelativeBias {
            table: t(&d_table, HEADS, SPAN, Dtype::F32),
            max_len: MAX_LEN as u32,
            gate: gated.then(|| t(&d_gate, ROWS, HEADS, Dtype::F32)),
        }
    } else {
        RaggedMask::None
    };
    let bias = |r: usize, h: usize, j: usize| {
        let at = (j + MAX_LEN - 1).saturating_sub(r - 2).min(SPAN - 1);
        let by = if gated { gate[r * HEADS + h] } else { 1.0 };
        if biased {
            table[h * SPAN + at] * by
        } else {
            0.0
        }
    };
    let sm_scale = 1.0 / (head_dim as f32).sqrt();
    let fire = || {
        ragged(
            device.ctx(),
            t(&d_q, ROWS, qw, Dtype::Bf16),
            t(&d_k, KEYS, kw, Dtype::Bf16),
            t(&d_v, KEYS, kw, Dtype::Bf16),
            t(&d_qi, Q_INDPTR.len(), 1, Dtype::I32),
            t(&d_ki, KV_INDPTR.len(), 1, Dtype::I32),
            head_dim as u32,
            sm_scale,
            mask,
            &mut t(&d_o, ROWS, qw, Dtype::Bf16),
        )
        .unwrap_or_else(|why| panic!("head {head_dim}: it launches: {why}"));
    };
    // The tiled kernel's schedule is laid ahead by a size-only walk.
    let _scratch = backend_cuda::sizing::laid(fire).expect("the scratch is laid");
    fire();
    device.synchronize().expect("the stream drains");
    let mut raw = vec![0u8; ROWS * qw * 2];
    d_o.read(0, &mut raw).expect("it reads back");
    let row = |r: usize| &raw[r * qw * 2..(r + 1) * qw * 2];

    for r in (0..2).chain(9..ROWS) {
        assert!(
            row(r).iter().all(|b| *b == HELD),
            "head {head_dim}: row {r}, of no group, was written"
        );
    }
    for r in 6..9 {
        assert!(
            row(r).iter().all(|b| *b == 0),
            "head {head_dim}: row {r}, of a group of no keys, is not zero"
        );
    }
    for r in 2..6 {
        let got: Vec<f32> = (row(r).chunks(2))
            .map(|b| f32_of(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        for h in 0..HEADS {
            let qr = &q[r * qw + h * head_dim..][..head_dim];
            let scores: Vec<f32> = (0..KEYS)
                .map(|j| {
                    let kr = &k[j * kw..][..head_dim];
                    let dot: f32 = (qr.iter().zip(kr))
                        .map(|(a, b)| f32_of(*a) * f32_of(*b))
                        .sum();
                    dot * sm_scale + bias(r, h, j)
                })
                .collect();
            let top = scores.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f32 = e.iter().sum();
            for d in 0..head_dim {
                let want: f32 = (0..KEYS)
                    .map(|j| e[j] / total * f32_of(v[j * kw + d]))
                    .sum::<f32>();
                let have = got[h * head_dim + d];
                assert!(
                    (have - want).abs() <= 2e-2,
                    "head {head_dim}: row {r} head {h} [{d}] is {have}, the host's {want}"
                );
            }
        }
    }
}

#[test]
fn a_ragged_attention_leaves_the_rows_of_no_group_alone() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("the device binds");
    for head_dim in [36, 48, 64] {
        for (biased, gated) in [(false, false), (true, false), (true, true)] {
            on_device(&device, head_dim, biased, gated);
        }
    }
}
