//! A lane that keeps no state states a mask over its group: where no attention
//! of the program reads one, the lane is refused by name.

use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, Budgets, DeviceProfile, compile_axes};
use poem_exec::feeds::Feeds;
use poem_exec::fire::LaneRow;
use poem_ir::RaggedMask;

const WIDE: u32 = 64;

/// An attention of each lane's group, under `mask`, on the group's bounds or
/// on each lane's own.
struct Encoder {
    mask: RaggedMask,
    grouped: bool,
}

impl ForwardHybrid for Encoder {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let table = Weight::sym("table", [16, u64::from(WIDE)], Dtype::Bf16);
        let x = gather::embed(&inputs.tokens(), &table, 16);
        let bounds = match self.grouped {
            true => inputs.group_indptr(),
            false => inputs.lane_indptr(),
        };
        let perm = inputs.row_permutation();
        let packed = gather::pack_rows(&x, &perm);
        let y = attn::ragged(
            &packed, &packed, &packed, &bounds, &bounds, WIDE, 0.125, self.mask,
        )
        .expect("the heads group");
        poem::output("encoded", &gather::unpack_rows(&y, &perm), None);
    }
}

/// The lane refused of three, of which lane 1 alone states a mask.
fn refused(mask: RaggedMask, grouped: bool) -> Option<u32> {
    let trace = trace_hybrid("encoder", &Encoder { mask, grouped }, Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 64));
    let compiled =
        compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("the encoder compiles");
    let feeds = Feeds::of(&trace, &compiled);
    // (a fire seats its lanes in its own order)
    let lanes = [2, 0, 1].map(|source| LaneRow {
        source,
        rows: 4,
        ..LaneRow::default()
    });
    let why = feeds.check_group_masks(&lanes, |lane| lane == 1).err()?;
    assert!(why.to_string().contains("lane 1 "), "{why}");
    assert_eq!(feeds.check_group_masks(&lanes, |_| false), Ok(()));
    why.lane()
}

#[test]
fn a_mask_no_attention_reads_refuses_its_lane() {
    assert_eq!(refused(RaggedMask::GroupBlockDiagonal, true), Some(1));
    assert_eq!(refused(RaggedMask::Stated, false), Some(1));
    assert_eq!(refused(RaggedMask::Stated, true), None);
}
