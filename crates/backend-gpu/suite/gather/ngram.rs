//! The n-gram hasher against the host's arithmetic.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::gather::ngram::{ngram_ids, ngram_ids_chunked};
use backend_gpu::kernels_slang::ssm::StatePool;
use poem_ir::Dtype;

use crate::gpu::Gpu;

const MULTS: [u64; 3] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
];
const PRIMES: [u64; 4] = [1_000_003, 999_983, 1_000_033, 999_979];
const OFFSETS: [u64; 4] = [0, 1_000_003, 2_000_000, 3_000_000];
const HEADS: usize = PRIMES.len();
const EOS: u32 = 1;
const SLOTS: usize = 3;
/// Each slot's window as held: `id + 1`, 0 for none yet.
const BANK: [i32; SLOTS * 2] = [0, 8, 12, 5, 3, 9];

/// The table rows of `token` after `before` (the ids nearest first): the
/// window cut at its first end of sequence, then each id read through `map`.
fn hashed(token: i32, before: [i32; 2], map: &[i64]) -> Vec<u32> {
    let mut window = [token, before[0], before[1]];
    if window[1] == EOS as i32 {
        window[2] = EOS as i32;
    }
    let ids = window.map(|id| map[id as usize] as u64);
    let mut out = Vec::new();
    for order in 2..=3 {
        let mixed = (0..order).fold(0u64, |mixed, p| mixed ^ ids[p].wrapping_mul(MULTS[p]));
        for head in 2 * (order - 2)..2 * (order - 1) {
            out.push((mixed % PRIMES[head] + OFFSETS[head]) as u32);
        }
    }
    out
}

/// A window's ids are read through the map after it is cut (Engram's
/// compressed ids), and the state keeps them as they came.
#[test]
fn a_mapped_window_hashes_as_the_host_does() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let words: Vec<u32> = MULTS
        .iter()
        .chain(&PRIMES)
        .chain(&OFFSETS)
        .flat_map(|&v| [v as u32, (v >> 32) as u32])
        .collect();
    let hash = Tensor::new(gpu.up_u32(&words), words.len() as u32 / 2, 1, Dtype::U64);
    let map: Vec<i64> = (0..64).map(|id| (id * 37 + 11) % 41).collect();
    let halves: Vec<u32> = map.iter().flat_map(|&v| [v as u32, 0]).collect();
    let table = Tensor::new(gpu.up_u32(&halves), map.len() as u32, 1, Dtype::I64);
    // One request of four tokens on slot 1, which holds 11 then 4.
    let ids = [6, EOS as i32, 13, 40];
    let bank = gpu.up_i32(&BANK);
    let pool = StatePool::bank(
        Tensor::new(bank, SLOTS as u32, 2, Dtype::I32),
        Tensor::new(gpu.up_u32(&[1; 4]), 4, 1, Dtype::U32),
    );
    let id = Tensor::new(gpu.up_i32(&ids), 4, 1, Dtype::I32);
    let indptr = Tensor::new(gpu.up_i32(&[0, 4]), 2, 1, Dtype::I32);
    let out = gpu.up_i32(&[0; 4 * HEADS]);
    let landed = Tensor::new(out, 4, HEADS as u32, Dtype::I32);
    gpu.run(|c| {
        ngram_ids_chunked(
            c,
            id,
            indptr,
            &pool,
            hash,
            EOS,
            &MULTS,
            &PRIMES,
            &OFFSETS,
            2,
            Some(table),
            landed,
            0,
            backend_gpu::kernels_slang::ssm::RowSpan::whole(id),
        )
    });
    let want = [
        hashed(6, [4, 11], &map),
        hashed(EOS as i32, [6, 4], &map),
        hashed(13, [EOS as i32, 6], &map),
        hashed(40, [13, EOS as i32], &map),
    ];
    assert_eq!(gpu.down_u32(out, 4 * HEADS), want.concat());
    // A decoded token on that slot.
    let token = Tensor::new(gpu.up_i32(&[22]), 1, 1, Dtype::I32);
    let out = gpu.up_i32(&[0; HEADS]);
    let landed = Tensor::new(out, 1, HEADS as u32, Dtype::I32);
    gpu.run(|c| {
        ngram_ids(
            c,
            token,
            &pool,
            hash,
            EOS,
            &MULTS,
            &PRIMES,
            &OFFSETS,
            2,
            Some(table),
            landed,
            0,
            backend_gpu::kernels_slang::ssm::RowSpan::whole(token),
        )
    });
    assert_eq!(gpu.down_u32(out, HEADS), hashed(22, [40, 13], &map));
    assert_eq!(gpu.down_u32(bank, 6), [0, 8, 41, 23, 3, 9]);
}
