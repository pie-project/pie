//! A gathered copy numbers its seats itself, so a region holding an op
//! that looks a row's request up by its lane in the fire
//! (`attn.pool_gather`'s `boundary_req`) is not carried, though every
//! operand of it is one a copy carries; the same region without the op is.

use poem::ops::{attn, elemwise};
use poem::pattern::concrete_trace;
use poem_compiler::copy::{Carries, carried};
use poem_ir::{Dtype, Operation};

#[test]
fn a_gathered_copy_carries_no_op_that_reads_fire_lanes() {
    let trace = concrete_trace(|p| {
        let pos = p.indices("boundary_pos");
        let req = p.indices("boundary_req");
        let pages = p.cache("pages");
        let entries = attn::pool_gather(&pos, &req, pages, None, 64, 4, Dtype::Bf16);
        let _ = elemwise::silu(&entries);
    });
    let gather = trace
        .nodes
        .iter()
        .position(|node| matches!(node.op, Operation::Attn(poem_ir::Attn::PoolGather { .. })))
        .expect("the trace holds its gather") as u32;
    let all = 0..trace.nodes.len() as u32;
    let rest = gather + 1..trace.nodes.len() as u32;
    assert!(!rest.is_empty(), "the gather has a reader beside it");
    assert!(
        !carried(&trace, all, Carries::ANY),
        "a region with `attn.pool_gather` is not carried"
    );
    assert!(
        carried(&trace, rest, Carries::ANY),
        "the same region without it is"
    );
}
