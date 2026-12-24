//! A load carves its vocab-wide readout plane for the most rows one lane
//! reads out by itself, a float lane reading out every row it carries. A
//! speech prompt's encoder rows spliced into a decoder's sequence are a kv
//! lane's: it reads out its readout rows, not every row, so the `most` its
//! input states does not grow the plane. An encoder's own rows (a float
//! lane's) still do.

use poem::Platform;
use poem_compiler::arena::{lane_readouts, plane_readouts};

fn plane(name: &str) -> (u32, u64, u64) {
    let row = poem_compiler::catalog::deployment(name)
        .unwrap_or_else(|| panic!("the catalog lists {name}"));
    let trace = row.trace(Platform::Cuda);
    let lane = lane_readouts(&trace);
    let mut budget = poem_compiler::Budget::new(8, 65_536);
    budget.buckets = (0..17).map(|i| 1 << i).collect();
    let plain = plane_readouts(&trace, &budget);
    budget.lane_readouts = lane;
    (lane, plain, plane_readouts(&trace, &budget))
}

#[test]
fn a_kv_lanes_stated_rows_do_not_grow_the_readout_plane() {
    // qwen3_asr states its spliced audio rows `most(15600)`: none read out.
    let (lane, plain, carved) = plane("qwen3_asr(size=0p6b)-bf16-kv-bf16");
    assert_eq!(lane, 0);
    assert_eq!(
        carved, plain,
        "the logits plane stays at the lanes' readouts"
    );
    // Whisper's encoder window is a float lane's: its 1500 rows are read
    // out, and the plane is carved for them.
    let (lane, plain, carved) = plane("whisper(size=base)-bf16-kv-bf16");
    assert_eq!(lane, 1500);
    assert!(
        carved >= 1500 && carved > plain,
        "{carved} rows, {plain} without"
    );
}
