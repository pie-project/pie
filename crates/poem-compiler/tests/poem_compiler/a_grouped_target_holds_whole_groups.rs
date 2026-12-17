//! A grouped target (`u4g64`: 64 codes a group along the contracted axis)
//! holds each weight it quantizes in whole groups. A program with a weight
//! contracting over less (ESM-2 35M's projections, 480 wide) is offered no
//! such target, named by the weight, and keeps its others.

use poem::Dtype;
use poem_compiler::catalog::{one_rank, target};

const ENTRY: &str = "esm2(size=esm2_t12_35m)";

#[test]
fn a_grouped_target_holds_whole_groups() {
    let why = target(ENTRY, one_rank(Dtype::U4g64, Dtype::Bf16))
        .err()
        .unwrap_or_else(|| panic!("{ENTRY} is offered a u4g64 target"));
    assert!(
        why.0.contains("`layers.0.attn.q.w` contracts over 480"),
        "the refusal names the first weight of no whole groups: {}",
        why.0
    );
    let bf16 = target(ENTRY, one_rank(Dtype::Bf16, Dtype::Bf16))
        .unwrap_or_else(|why| panic!("{ENTRY} at bf16: {}", why.0));
    let _ = bf16.trace(poem::Platform::Cuda);
}
