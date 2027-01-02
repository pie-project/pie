//! Compiler extension. Analyze the rank graph without a serving batch.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};
use target::Target;
use tensor_ir::Graph;

pub struct Requirements {
    pub inputs: Vec<program::Port>,
    pub outputs: Vec<program::Port>,
    pub weights: Vec<program::Weight>,
    pub entry: program::Entry,
}

pub enum Error {
    Unsupported {
        operation: String,
        inputs: Vec<tensor::TensorType>,
        outputs: Vec<tensor::TensorType>,
    },
    WorkspaceLimit,
    Invalid(String),
    Emission(String),
}

#[spec(
    "Plan the resident program and its weight layouts together before the shard requests a slice."
)]
#[ensures(
    "The contract enumerates exposed inputs, results, private state operations and fixed program limits."
)]
#[requires(
    "Use the declared wafer geometry, per-PE storage, queue and routing bounds. Treat code size regressions as estimates. Require final build validation."
)]
pub fn analyze(
    target: &Target,
    graph: &Graph,
    weights: &[(tensor_ir::Value, tensor::parameter::Projection)],
    workspace_bytes: u64,
    excluded: &[target::Revision],
) -> Result<Requirements, Error> {
    sketch!(
        "Check supported signatures, layouts, private state and boundary effects. Expose final placement needs for the logical slices without selecting callers or changing types."
    )
}

#[spec(
    "Use local cost estimates only inside the declared interface. Honor the workspace ceiling. Missing, stale or invalid fits use the deterministic default. Never probe, time or change process-global settings.",
    "Emit an inert program for this exact path and rank graph. Preserve all live results, reads and effects. Declare the ABI for the device to confirm at build time."
)]
fn lower(
    target: &Target,
    graph: &Graph,
    expected: &Requirements,
    tuning: Option<&profile::Profile>,
    workspace_bytes: u64,
) -> Result<program::CerebrasProgram, Error> {
    sketch!(
        "Derive placement within the gross authorized rectangle. Account for origin, routing and memcpy margins exactly once. Express required group loads and invocations in fixed order. Rebind after replacement. Permit separate guest graphs only on exposed results."
    )
}

#[spec(
    "Preserve the checked logical projection, entry and all program obligations in the returned image. Require static upper bounds before any native build."
)]
pub fn translate(
    target: &Target,
    graph: &Graph,
    weights: &[(tensor_ir::Value, tensor::parameter::Projection)],
    tuning: Option<&profile::Profile>,
    workspace_bytes: u64,
    excluded: &[target::Revision],
) -> Result<program::CerebrasProgram, Error> {
    let expected = analyze(target, graph, weights, workspace_bytes, excluded)?;
    let tuning = tuning.and_then(|p| p.for_target(target));
    let image = lower(target, graph, &expected, tuning, workspace_bytes)?;
    if image.interface.bounds.temporary_bytes > workspace_bytes {
        return Err(Error::WorkspaceLimit);
    }
    if excluded.contains(&image.entry.id)
        || expected.entry != image.entry
        || expected.weights != image.interface.weights
        || expected.inputs != image.interface.inputs
        || expected.outputs != image.interface.outputs
    {
        return Err(Error::Invalid(
            "program changed its declared interface".into(),
        ));
    }
    Ok(image)
}
