#![cfg(target_vendor = "apple")]

//! DSpark's Markov walk (`sampling.markov_walk`) against a host walk: each
//! readout of a drafted block biased by its predecessor's pick, a lone
//! readout walked as a block's first, one outside its block untouched.

use crate::common::{bf16_bytes, bf16_round};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::sampling;
use poem_ir::Dtype;

const RANK: usize = 256;
const VOCAB: usize = 4096 + 37;
const BLOCK: i32 = 5;

fn unit(at: u64) -> f32 {
    let mut x = at.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0BAD_5EED_1234_5678;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((x >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|i| i.to_le_bytes()).collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn bf16s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
        .collect()
}

fn depth(positions: &[i32], ends: &[i32], r: usize) -> i32 {
    let raw = |r: usize| {
        let d = positions[r] - (ends[r] - BLOCK + 1);
        if (0..BLOCK).contains(&d) { d } else { -1 }
    };
    let d = raw(r);
    if d > 0 && (r == 0 || raw(r - 1) != d - 1 || ends[r - 1] != ends[r]) {
        0
    } else {
        d
    }
}

#[test]
fn the_markov_walk_picks_the_reference_walk() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let buffer = |bytes: &[u8]| {
        let mut b = Buffer::zeroed(&device, bytes.len().max(4) as u64).expect("a buffer");
        b.write(0, bytes).expect("write");
        let h = handles.bind(&b, 0, b.bytes()).expect("a handle");
        (b, h)
    };

    // Lane 0: a drafted block of five readouts (keys end at 104). Lane 1: one
    // readout at its last key (walked as a block's first). Lane 2: a readout
    // before its block (left as it is).
    let positions = vec![100, 101, 102, 103, 104, 57, 10];
    let ends = vec![104, 104, 104, 104, 104, 57, 40];
    let tokens = vec![7, 4000, 3, 9, 11, 2048, 5];
    let rows = positions.len();

    let logits: Vec<f32> = (0..(rows * VOCAB) as u64)
        .map(|at| bf16_round(2.0 * unit(at)))
        .collect();
    let embed: Vec<f32> = (0..(VOCAB * RANK) as u64)
        .map(|at| bf16_round(0.25 * unit((at + 1) << 40)))
        .collect();
    let head: Vec<f32> = (0..(VOCAB * RANK) as u64)
        .map(|at| bf16_round(0.25 * unit((at + 2) << 40)))
        .collect();

    // The host walk, a depth at a time.
    let mut want_biased = logits.clone();
    let mut want_picks = vec![-1i32; rows];
    for s in 0..BLOCK {
        for r in 0..rows {
            if depth(&positions, &ends, r) != s {
                continue;
            }
            let t = if s == 0 { tokens[r] } else { want_picks[r - 1] } as usize;
            let e = &embed[t * RANK..(t + 1) * RANK];
            let mut best = (f32::NEG_INFINITY, usize::MAX);
            for v in 0..VOCAB {
                let h = &head[v * RANK..(v + 1) * RANK];
                let bias: f32 = h.iter().zip(e).map(|(a, b)| a * b).sum();
                let b = bf16_round(logits[r * VOCAB + v] + bias);
                want_biased[r * VOCAB + v] = b;
                if b > best.0 {
                    best = (b, v);
                }
            }
            want_picks[r] = best.1 as i32;
        }
    }

    let (_l, hl) = buffer(&bf16_bytes(&logits));
    let (_t, ht) = buffer(&i32_bytes(&tokens));
    let (_p, hp) = buffer(&i32_bytes(&positions));
    let (_e, he) = buffer(&i32_bytes(&ends));
    let (_m, hm) = buffer(&bf16_bytes(&embed));
    let (_h, hh) = buffer(&bf16_bytes(&head));
    let (_b, hb) = buffer(&vec![0u8; rows * VOCAB * 2]);
    let (_k, hk) = buffer(&vec![0u8; rows * 4]);
    let n = rows as u32;
    let frame = device.frame().expect("a frame");
    let sink = Sink::new(&device, &frame, &pipelines, &handles);
    sampling::markov_walk(
        &sink,
        Tensor::new(hl, n, VOCAB as u32, Dtype::Bf16),
        Tensor::new(ht, n, 1, Dtype::I32),
        Tensor::new(hp, n, 1, Dtype::I32),
        Tensor::new(he, n, 1, Dtype::I32),
        Tensor::new(hm, VOCAB as u32, RANK as u32, Dtype::Bf16),
        Tensor::new(hh, VOCAB as u32, RANK as u32, Dtype::Bf16),
        BLOCK as u32,
        Tensor::new(hb, n, VOCAB as u32, Dtype::Bf16),
        Tensor::new(hk, n, 1, Dtype::I32),
    )
    .expect("the walk launches");
    frame.commit().expect("the commit");

    let picks = i32s(&handles.read(hk, rows as u64 * 4).expect("read"));
    let biased = bf16s(&handles.read(hb, (rows * VOCAB * 2) as u64).expect("read"));
    assert_eq!(picks, want_picks, "each readout's pick is the host walk's");
    let worst = biased
        .iter()
        .zip(&want_biased)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= 0.0625,
        "the biased rows are the host's to a bf16 ulp near 4: off by {worst}"
    );
}
