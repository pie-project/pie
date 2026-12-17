//! Metal's `fused.hadamard` turns every row it is handed, so the butterfly a
//! Bonsai turn is traced as (~130 f32 elementwise ops a turn) never runs, and
//! none of its values may hold arena rows. Held, they made a 27B Bonsai
//! forward's arena 6.6 MB a forward token (54 GB at 8192 tokens, against
//! 3 GB for the plain qwen36-27b), and the load narrowed its fires to fit.

use std::collections::BTreeMap;

use poem::{Dtype, Platform};
use poem_compiler::catalog::trace_of;
use poem_compiler::fuse::select::annotate_specs;
use poem_compiler::{DeviceProfile, Placement, compile_axes};
use poem_ir::Operands as _;

use crate::common::budgets_of;

#[test]
fn the_metal_hadamard_turn_holds_no_arena_rows() {
    let trace = trace_of(
        "qwen36-27b-bonsai-mini",
        Dtype::U2g128,
        Dtype::Bf16,
        Platform::Metal,
    );
    let catalog = poem_compiler::kernels::builtin_catalog("metal");
    let covered = annotate_specs(trace, &catalog, &BTreeMap::new());
    let compiled =
        compile_axes(&covered, &budgets_of(&covered), &DeviceProfile::default()).expect("bakes");
    let (mut turns, mut held) = (0, Vec::new());
    for cover in &covered.covers {
        let turn = cover
            .candidates
            .first()
            .and_then(|cand| cand.call.as_ref())
            .is_some_and(|call| call.symbol == "fused.hadamard");
        if !turn {
            continue;
        }
        turns += 1;
        let mut outs = Vec::new();
        for at in cover.span.start..cover.span.end {
            outs.clear();
            covered.nodes[at as usize].op.outputs(&mut outs);
            for value in &outs {
                let placement = &compiled.arena.placements[value.0 as usize];
                if !cover.outs.contains(value) && placement.bytes() > 0 {
                    held.push((at, *value, placement.bytes()));
                }
            }
        }
    }
    assert_eq!(
        turns, 20,
        "the 4-layer trunk's 20 turns are each one `fused.hadamard`"
    );
    assert!(
        held.is_empty(),
        "{} values inside a `fused.hadamard` hold arena rows (node, value, bytes): {:?}",
        held.len(),
        &held[..held.len().min(4)]
    );
    assert!(
        compiled
            .arena
            .placements
            .iter()
            .any(|p| matches!(p, Placement::Elided)),
        "the turns' insides are elided"
    );
}
