//! A norm over each `d`-wide run of a row under a `[G, d]` gain (an Engram's
//! key and query norms over DeepSeek-V4.1's four streams) binds
//! `fused.rmsnorm` as `grouped`, each group read under its own gain row,
//! and a norm under one `d`-wide gain shared by every head binds as
//! `per_head`. The two trace alike: only the gain's shape tells them apart,
//! and a `per_head` launch reads a `[G, d]` gain's first row for every group.

use std::collections::BTreeMap;

use poem::ops::elemwise;
use poem::pattern::template;
use poem_ir::{BoundAttr, Trace};

fn rmsnorm_calls(trace: Trace) -> Vec<poem_ir::BoundCall> {
    let catalog = poem_compiler::kernels::catalog_for_symbols(&["fused.rmsnorm"]);
    let fused = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
    fused
        .covers
        .iter()
        .flat_map(|cover| cover.candidates.iter())
        .filter_map(|cand| cand.call.clone())
        .filter(|call| call.symbol == "fused.rmsnorm")
        .collect()
}

#[test]
fn a_grouped_norm_binds_each_groups_own_gain() {
    let grouped = template(|p| {
        let streams = p.rows("streams", 4 * 64);
        elemwise::rmsnorm_per_head_plus_one(&streams, &p.weight("gain", [4, 64]), 64, 1e-6);
    })
    .trace;
    let calls = rmsnorm_calls(grouped);
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].attr(2), &BoundAttr::Str("grouped".into()));
    assert_eq!(calls[0].attr(3), &BoundAttr::U32(64));

    let per_head = template(|p| {
        let heads = p.rows("heads", 4 * 64);
        elemwise::rmsnorm_per_head_plus_one(&heads, &p.weight("gain", [64]), 64, 1e-6);
    })
    .trace;
    let calls = rmsnorm_calls(per_head);
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].attr(2), &BoundAttr::Str("per_head".into()));
    assert_eq!(calls[0].attr(3), &BoundAttr::U32(64));
}
