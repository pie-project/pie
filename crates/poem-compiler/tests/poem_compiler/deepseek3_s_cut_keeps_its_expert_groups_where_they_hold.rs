//! DeepSeek V3 picks from the best 4 of 8 groups of its experts. A cut to
//! fewer experts keeps the groups where each still holds two or more, and
//! picks among them all where it cannot (8 experts: one a group).

use poem::star::Knobs;
use poem_ir::{Linear, Operation, Platform, RouteGroups};

fn groups(entry: &str) -> Vec<Option<RouteGroups>> {
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    trace
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Operation::Linear(Linear::MoeRoute { groups, .. }) => Some(*groups),
            _ => None,
        })
        .collect()
}

#[test]
fn deepseek3_s_cut_keeps_its_expert_groups_where_they_hold() {
    let held = groups("deepseek3(experts=16,layers=4,size=v3)");
    assert!(!held.is_empty(), "the cut routes");
    assert!(
        held.iter()
            .all(|g| *g == Some(RouteGroups { count: 8, kept: 4 })),
        "16 experts hold 8 groups of 2: {held:?}"
    );
    let all = groups("deepseek3(experts=8,layers=4,size=v3)");
    assert!(!all.is_empty(), "the cut routes");
    assert!(
        all.iter().all(Option::is_none),
        "8 experts cannot hold 8 groups of 2: {all:?}"
    );
}
