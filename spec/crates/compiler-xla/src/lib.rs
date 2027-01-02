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
    "Declare shape families, pinned parameters and logical updates for the specialized rank graph. Keep native input and output alias constraints in the XLA program."
)]
#[ensures(
    "An unseen supported shape may need compilation. An unsupported signature is an explicit error."
)]
#[requires(
    "Match the verified PJRT platform. Choose a specialized tile only with proven geometry. Unknown VMEM or generation cannot justify a generation-specific lowering."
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
) -> Result<program::XlaProgram, Error> {
    sketch!(
        "Translate this graph to StableHLO. Preserve element types and effects. Allow selection inside the program with accessible inputs and bounded staging. Expose host reads only for IDs available outside the invocation. Leave executable ownership with the XLA device."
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
) -> Result<program::XlaProgram, Error> {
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
