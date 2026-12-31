#![cfg(feature = "device")]
//! An attention over groups answers its groups' rows as the host does, at the
//! head widths each kernel stamps and between them, whole and grouped key
//! heads, unbiased, under a relative bias and under one its rows gate; and
//! writes no other row: the rows of no group are another lane's, whose memory
//! the carve may give it. A group with no keys lands zero.

use crate::common::card::{read, tensor, upload};
use crate::common::{bf16, bf16_bytes, bf16s, f32_bytes, i32_bytes};
use backend_cuda::device::Context;
use backend_cuda::kernels_cuda::attn::ragged::{RaggedMask, ragged};
use poem::Dtype;

/// The groups' rows and keys, and the heads of each.
struct Groups {
    rows: usize,
    q: &'static [i32],
    kv: &'static [i32],
    heads: usize,
    kv_heads: usize,
}

/// Groups of unequal length, one of a single row, one past a tile.
const UNEQUAL: Groups = Groups {
    rows: 136,
    q: &[0, 1, 6, 136],
    kv: &[0, 3, 4, 204],
    heads: 4,
    kv_heads: 2,
};
/// Rows before the first group and after the last, and a group of no keys.
const APART: Groups = Groups {
    rows: 12,
    q: &[2, 6, 9],
    kv: &[0, 5, 5],
    heads: 2,
    kv_heads: 1,
};
/// Distances past 2 read the bias table's last column.
const MAX_LEN: usize = 3;
const SPAN: usize = 2 * MAX_LEN - 1;
/// What a row of no group held, byte for byte.
const HELD: u8 = 0xa5;

fn values(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8;
            bf16((h % 2001) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn answers(device: &Context, groups: &Groups, head_dim: usize, biased: bool, gated: bool) {
    let Groups {
        rows,
        heads,
        kv_heads,
        ..
    } = *groups;
    let keys = groups.kv[groups.kv.len() - 1] as usize;
    let (qw, kw) = (heads * head_dim, kv_heads * head_dim);
    let (q, k, v) = (
        values(rows * qw, 1),
        values(keys * kw, 2),
        values(keys * kw, 3),
    );
    let (table, gate) = (values(heads * SPAN, 4), values(rows * heads, 5));
    let [d_q, d_k, d_v] = [&q, &k, &v].map(|x| upload(&bf16_bytes(x)));
    let [d_table, d_gate] = [&table, &gate].map(|x| upload(&f32_bytes(x)));
    let [d_qi, d_ki] = [groups.q, groups.kv].map(|x| upload(&i32_bytes(x)));
    let d_o = upload(&vec![HELD; rows * qw * 2]);
    let mask = if biased {
        RaggedMask::RelativeBias {
            table: tensor(&d_table, heads, SPAN, Dtype::F32),
            max_len: MAX_LEN as u32,
            gate: gated.then(|| tensor(&d_gate, rows, heads, Dtype::F32)),
        }
    } else {
        RaggedMask::None
    };
    let sm_scale = 1.0 / (head_dim as f32).sqrt();
    let fire = || {
        ragged(
            device.ctx(),
            tensor(&d_q, rows, qw, Dtype::Bf16),
            tensor(&d_k, keys, kw, Dtype::Bf16),
            tensor(&d_v, keys, kw, Dtype::Bf16),
            tensor(&d_qi, groups.q.len(), 1, Dtype::I32),
            tensor(&d_ki, groups.kv.len(), 1, Dtype::I32),
            head_dim as u32,
            sm_scale,
            mask,
            &mut tensor(&d_o, rows, qw, Dtype::Bf16),
        )
        .unwrap_or_else(|why| panic!("head {head_dim}: it launches: {why}"));
    };
    let _scratch = backend_cuda::sizing::laid(fire).expect("the scratch is laid");
    fire();
    device.synchronize().expect("the stream drains");

    let raw = read(&d_o, rows * qw * 2);
    for (r, row) in raw.chunks(qw * 2).enumerate() {
        let group = (groups.q.windows(2)).position(|g| (g[0]..g[1]).contains(&(r as i32)));
        let Some(group) = group else {
            let kept = row.iter().all(|b| *b == HELD);
            assert!(kept, "head {head_dim}: row {r}, of no group, was written");
            continue;
        };
        let from = groups.q[group] as usize;
        let [first, end] = [group, group + 1].map(|at| groups.kv[at] as usize);
        for (at, have) in bf16s(row).into_iter().enumerate() {
            let (h, d) = (at / head_dim, at % head_dim);
            let key = |j: usize| (j * kv_heads + h * kv_heads / heads) * head_dim;
            let q = &q[r * qw + h * head_dim..][..head_dim];
            let scores: Vec<f32> = (first..end)
                .map(|j| {
                    let dot: f32 = q.iter().zip(&k[key(j)..]).map(|(a, b)| a * b).sum();
                    let away = (j - first + MAX_LEN - 1).saturating_sub(r - from);
                    let by = if gated { gate[r * heads + h] } else { 1.0 };
                    let bias = table[h * SPAN + away.min(SPAN - 1)] * by;
                    dot * sm_scale + if biased { bias } else { 0.0 }
                })
                .collect();
            let top = scores.iter().copied().fold(f32::MIN, f32::max);
            let total: f32 = scores.iter().map(|s| (s - top).exp()).sum();
            let want: f32 = (first..end)
                .zip(&scores)
                .map(|(j, s)| (s - top).exp() / total * v[key(j) + d])
                .sum();
            let within = if first == end { 0.0 } else { 2e-2 };
            assert!(
                (have - want).abs() <= within,
                "head {head_dim}, biased {biased}, gated {gated}: row {r} head {h} [{d}] is \
                 {have}, the host's {want}"
            );
        }
    }
}

#[test]
fn a_ragged_attention_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let device = Context::bind(0, None).expect("the device binds");
    for head_dim in [40, 72, 80, 160] {
        answers(&device, &UNEQUAL, head_dim, false, false);
    }
    for head_dim in [36, 48, 64] {
        for (biased, gated) in [(false, false), (true, false), (true, true)] {
            answers(&device, &APART, head_dim, biased, gated);
        }
    }
}
