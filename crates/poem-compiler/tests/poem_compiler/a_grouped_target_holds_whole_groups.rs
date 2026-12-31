//! A grouped target (`u4g64`: 64 codes a group along the contracted axis)
//! holds each weight it quantizes in whole groups. A program with a weight
//! contracting over less (ESM-2 35M's projections, 480 wide) keeps that one
//! plain and codes the rest.

use poem::Dtype;
use poem_compiler::catalog::{one_rank, target};

const ENTRY: &str = "esm2(size=t12_35m)";

#[test]
fn a_grouped_target_holds_whole_groups() {
    let coded = target(ENTRY, one_rank(Dtype::U4g64, Dtype::Bf16))
        .unwrap_or_else(|why| panic!("{ENTRY} at u4g64: {}", why.0));
    let at = |path: &str| coded.served.knobs.precisions.get(path).map(|p| p.dtype);
    assert_eq!(
        at("layers.0.attn.q.w"),
        None,
        "480 is no whole number of 64"
    );
    assert_eq!(at("layers.0.fc2.w"), Some(Dtype::U4g64), "1920 is");
    let _ = coded.trace(poem::Platform::Cuda);
    let bf16 = target(ENTRY, one_rank(Dtype::Bf16, Dtype::Bf16))
        .unwrap_or_else(|why| panic!("{ENTRY} at bf16: {}", why.0));
    let _ = bf16.trace(poem::Platform::Cuda);
}
