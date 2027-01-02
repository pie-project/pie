//! Physical lowering sees one rank's computation and immutable compilation inputs.
use crate::{Compiler, Constraints, Error};
use program::Program;
use spec_macros::{sketch, spec};
use std::sync::Arc;
use target::Target;

#[spec(
    "Rank only legal candidates. Compare native, generated, fused and whole-program choices. Losing a hint cannot change meaning. Ignore inadmissible revisions even on a hit.",
    "Plan layouts, copies and scratch with the actual implementations. Reuse storage only after every last reader, including concurrent queues. Preserve observable old versions and check donation across the entire allocation.",
    "Separate read permission from score visibility and result selection. Never require a full quadratic allocation as a fallback for every input. Tile only under the graph's numerical rules.",
    "For dynamic transfers choose accessible buffers, declared indirect backing, explicit copies or an internal program. Bound simultaneous reads with a cold cache. A fixed partition preserves mask, order, accumulation, duplicate routes, local IDs and companion factors."
)]
pub(super) fn lower(
    compiler: &Compiler,
    graph: &tensor_ir::Graph,
    weights: &[(tensor_ir::Value, tensor::parameter::Projection)],
    routes: &[(u32, topology::Route)],
    target: &Target,
    constraints: Constraints,
) -> Result<Arc<Program>, Error> {
    let tuning = compiler.tuning(target);
    match &target.architecture {
        #[cfg(feature = "xla")]
        target::Architecture::Xla(_) => {
            let p = compiler_xla::translate(
                target,
                graph,
                weights,
                tuning,
                constraints.workspace_bytes,
                &compiler.options.excluded,
            )
            .map_err(|e| match e {
                compiler_xla::Error::Unsupported {
                    operation,
                    inputs,
                    outputs,
                } => Error::Unsupported {
                    operation,
                    inputs,
                    outputs,
                    target: "XLA".into(),
                },
                compiler_xla::Error::WorkspaceLimit => Error::WorkspaceLimit,
                compiler_xla::Error::Invalid(s) => Error::Invalid(s),
                compiler_xla::Error::Emission(s) => Error::Emission(s),
            })?;
            return Ok(Arc::new(Program::Xla(p)));
        }
        #[cfg(feature = "cerebras")]
        target::Architecture::Cerebras(_) => {
            let p = compiler_cerebras::translate(
                target,
                graph,
                weights,
                tuning,
                constraints.workspace_bytes,
                &compiler.options.excluded,
            )
            .map_err(|e| match e {
                compiler_cerebras::Error::Unsupported {
                    operation,
                    inputs,
                    outputs,
                } => Error::Unsupported {
                    operation,
                    inputs,
                    outputs,
                    target: "Cerebras".into(),
                },
                compiler_cerebras::Error::WorkspaceLimit => Error::WorkspaceLimit,
                compiler_cerebras::Error::Invalid(s) => Error::Invalid(s),
                compiler_cerebras::Error::Emission(s) => Error::Emission(s),
            })?;
            return Ok(Arc::new(Program::Cerebras(p)));
        }
        #[cfg(not(feature = "xla"))]
        target::Architecture::Xla(_) => {
            return Err(Error::Emission("XLA translator disabled".into()));
        }
        #[cfg(not(feature = "cerebras"))]
        target::Architecture::Cerebras(_) => {
            return Err(Error::Emission("Cerebras translator disabled".into()));
        }
        _ => (),
    }
    sketch! { r#"
        Enumerate subgraphs and their externally observed values and effects. Check native matches and portable fusion candidates under the same rules. Try smaller covers on a static decline.
        Consider every alternative returned by a lowering. Use portable::propose with the same optional tuning for accepted tile algorithms. Keep an untuned path for every supported signature.
        Enforce explicit exclusions, ordered reductions, rounding points and shared choices across fused and plain paths before ranking. Reject a missing live result even if timing favors that candidate.
        Estimate compatible fragments with cost::estimate. Score complete alternatives before emission. Report unsupported if none is legal. Pass nonempty, stable summaries and constraints to cost::choose. Keep distinct boundary layouts. Express multi-launch split-K, partial buffers, reduction and bounded dynamic routing as fragments.
        On paths with submission time limits use independently safe segments. Prove allowed splits, masks, state carry and ordering, or report unsupported. Timing can never prove safety.
        Budget every permitted branch before a read. Preserve peer order, boundary layouts and shared revisions regardless of local preferences. Never substitute another dtype or target.
        Compose command fragments by remapping slots, local KernelIds and command edges. Preserve origin information for independent checking.
        Select compatible lossless layouts and expose host observations and their dependencies.
        Keep counts and original token IDs distinct from derived table indices.
        Resolve each logical version to ordered accesses before emission. A whole program can cover all operations.
        Bound hidden and explicit storage from target guarantees. Report an unsupported signature when no safe implementation exists. Emit the target variant with its interface.
    "# }
}

#[spec(
    "Check the proposed implementation independently against the supplied rank graph, including all live outputs, ordered effects, state ranges and declared numerical guarantees. Never run a package or trust its own statements.",
    "Derive accesses from actions and trusted revisions. Check placement, layouts, ABI, alignment, aliases, indirect backing, controls and scratch. Bound every overlapping use and prove every read initialized. A write bound alone proves no initialization.",
    "Verify indexed-copy producers, active prefixes, incoming bounds, exact peer order and partition coverage. Padding must not discard row zero. Repeated reads share bytes only for equal selections, versions and layouts."
)]
pub(super) fn check(
    compiler: &Compiler,
    graph: &tensor_ir::Graph,
    weights: &[(tensor_ir::Value, tensor::parameter::Projection)],
    routes: &[(u32, topology::Route)],
    target: &Target,
    constraints: Constraints,
    program: &Program,
) -> Result<(), Error> {
    if !program.compatible(target, &compiler.installed) {
        return Err(Error::Invalid("incompatible program".into()));
    }
    if !constraints.permits(&program.interface().bounds) {
        return Err(Error::WorkspaceLimit);
    }
    if program
        .entries()
        .any(|entry| compiler.options.excluded.contains(&entry.id))
    {
        return Err(Error::Invalid("excluded implementation".into()));
    }
    if !covers_weights(&program.interface().weights, weights) {
        return Err(Error::InvalidProjection);
    }
    sketch! { r#"
        Check each route against the projected rank and its exact peer contract. Account for every graph value and effect, including transfers without a user-visible result.
        Check exact coverage and correspondence of weights, layouts, access rights and resource lifetimes.
        Replay trusted rules against the actual body. Bind checks to this graph, code revision and assumptions.
        Check all permitted bindings. Match ordered peer contributions and every effect count result. Check dependencies, communication, cold-cache bounds and storage lifetimes. For a whole program verify the exposed signature, updates, placements and worst-case hidden cost without inventing launches.
    "# }
}

#[spec("Dispatch reads one row of stride integers per expert, in expert order.")]
#[requires(
    "Each row has at least two entries and room for the count and all copies. Positions fit in i32."
)]
#[ensures("Each row holds a count, positions in ascending order, then zero padding.")]
pub fn dispatch_table(held: &[u32], experts: u32, stride: u32) -> Vec<i32> {
    sketch! { r#"
            Start with zeroed rows.
            Walk held once. Append each position to its expert's row and update the count.
        "# }
}

/// Compare both directions. One value may require several different layouts.
fn covers_weights(
    images: &[program::Weight],
    expected: &[(tensor_ir::Value, tensor::parameter::Projection)],
) -> bool {
    let mut slots = std::collections::HashSet::new();
    let mut needed = std::collections::HashMap::new();
    for (v, p) in expected {
        if needed.insert(v.0, p).is_some() {
            return false;
        }
    }
    let mut seen = std::collections::HashSet::new();
    for w in images {
        if !slots.insert(w.slot) || !needed.get(&w.value).is_some_and(|p| w.image.realizes(p)) {
            return false;
        }
        seen.insert(w.value);
    }
    seen.len() == needed.len()
}

#[test]
fn images_must_cover_each_projected_value_without_reusing_slots() {
    use tensor::{
        Layout, Slice, Storage, TensorType,
        parameter::{Assembly, Part, Piece, Projection},
    };
    let tensor = TensorType {
        element: "f32".parse().unwrap(),
        shape: vec![1],
    };
    let destination = Slice {
        origin: vec![0],
        extent: vec![1],
    };
    let expected = [(
        tensor_ir::Value(4),
        Projection {
            tensor: tensor.clone(),
            pieces: vec![Part::Zero {
                destination: destination.clone(),
            }],
        },
    )];
    let image = |slot| program::Weight {
        value: 4,
        slot: command::Slot(slot),
        image: Assembly {
            tensor: tensor.clone(),
            layout: Layout {
                alignment_bytes: 4,
                storage: Storage::Planes(vec![]),
            },
            pieces: vec![Piece::Zero {
                destination: destination.clone(),
            }],
        },
    };
    assert!(covers_weights(&[image(0), image(1)], &expected));
    assert!(!covers_weights(&[], &expected));
    assert!(!covers_weights(&[image(0), image(0)], &expected));
    let mut stale = image(0);
    stale.image.pieces.clear();
    assert!(!covers_weights(&[stale], &expected));
}
