//! `attn::score::{gather, scatter}` on ROCm: the capturing lanes' key rows
//! pack into the `[lanes, context]` staging buffer at their lane's row, a
//! lane that captures nothing stages zeros and is never written back, and a
//! lane offset moves only the lanes it names.
#![allow(unsafe_code)]

use backend_cuda::device::alloc::{copy_d2h, raw_alloc, stage_raw};
use backend_cuda::kernels_cuda::attn::score::{self, CaptureRows};
use backend_cuda::kernels_cuda::jit::Ctx;

const LANES: u32 = 3;
/// Not a multiple of the 256-thread block, so the strided loops' tails run.
const CONTEXT: u32 = 300;
const SENTINEL: f32 = -7.0;

fn put_f32(at: u64, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    stage_raw(core::ptr::null_mut(), at, &bytes).expect("stage f32s");
}

fn put_u64(at: u64, values: &[u64]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    stage_raw(core::ptr::null_mut(), at, &bytes).expect("stage u64s");
}

fn get_f32(at: u64, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    copy_d2h(at, &mut bytes).expect("read f32s");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

fn alloc(bytes: usize) -> u64 {
    raw_alloc(bytes).expect("device allocation")
}

fn key(lane: u32, i: u32) -> f32 {
    (lane * 1000 + i) as f32
}

#[test]
fn score_rows_gather_and_scatter_on_rocm() {
    backend_cuda::device::ctx::bind_thread(0).expect("bind device 0");
    let row = CONTEXT as usize;
    // Lanes 0 and 2 capture; lane 1 captures nothing (a 0 row address).
    let rows: Vec<u64> = (0..LANES).map(|_| alloc(row * 4)).collect();
    for lane in [0u32, 2] {
        put_f32(
            rows[lane as usize],
            &(0..CONTEXT).map(|i| key(lane, i)).collect::<Vec<_>>(),
        );
    }
    put_f32(rows[1], &vec![SENTINEL; row]);
    let keys_at = alloc(LANES as usize * 8);
    put_u64(keys_at, &[rows[0], 0, rows[2]]);
    let capture = CaptureRows {
        keys: keys_at,
        pages: 0,
        lanes: LANES,
        context: CONTEXT,
        page_size: 16,
    };
    let staged = alloc(LANES as usize * row * 4);
    put_f32(staged, &vec![SENTINEL; LANES as usize * row]);
    // SAFETY: the default stream lives for the whole process.
    let ctx = unsafe { Ctx::on(core::ptr::null_mut()) };

    // Gather every lane: each capturing lane's row lands at its lane's row,
    // the non-capturing lane's row is zeroed.
    score::gather(&ctx, capture, staged, 0, LANES).expect("gather");
    let got = get_f32(staged, LANES as usize * row);
    for i in 0..row {
        assert_eq!(got[i], key(0, i as u32), "lane 0 staged key {i}");
        assert_eq!(got[row + i], 0.0, "lane 1 (not capturing) staged key {i}");
        assert_eq!(got[2 * row + i], key(2, i as u32), "lane 2 staged key {i}");
    }

    // Scatter lanes 1..3 back from fresh staged rows: lane 2's row takes its
    // staged row, lane 1 (no row) is skipped, lane 0 (outside the offset) is
    // untouched.
    let fresh: Vec<f32> = (0..LANES * CONTEXT).map(|i| 0.5 + i as f32).collect();
    put_f32(staged, &fresh);
    score::scatter(&ctx, capture, staged, 1, 2).expect("scatter");
    let lane0 = get_f32(rows[0], row);
    let lane1 = get_f32(rows[1], row);
    let lane2 = get_f32(rows[2], row);
    for i in 0..row {
        assert_eq!(
            lane0[i],
            key(0, i as u32),
            "lane 0 outside the offset, key {i}"
        );
        assert_eq!(lane1[i], SENTINEL, "lane 1 has no row to write, key {i}");
        assert_eq!(lane2[i], fresh[2 * row + i], "lane 2 scattered key {i}");
    }

    // A range past the row tables is refused.
    assert!(
        score::gather(&ctx, capture, staged, 2, 2).is_err(),
        "lanes past the tables refused"
    );
}
