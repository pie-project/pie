use crate::{Contract, Environment, Error, Schedule, Schema, VerifiedPlan, validate};
use spec_macros::{sketch, spec};

#[spec(
    "Plan for one destination rank using declarations alone. Preserve canonical encodings and all factor associations. Never insert numerical conversion. Return only an independently verified schedule."
)]
/// A planner has no payload capability.
///
/// ```compile_fail,E0599
/// fn fetch(schema: &dyn weights::Schema, key: &weights::SourceId) {
///     let _ = schema.read(key, 0..1);
/// }
/// ```
pub fn plan(
    schema: &dyn Schema,
    contract: &Contract,
    environment: &Environment,
) -> Result<VerifiedPlan, Error> {
    contract.check_preservation()?;
    build(schema, contract, environment)
}

#[spec(
    "Only standalone clients and importers request numerical expressions. Each conversion must be explicit. A requested layout or available kernel never implies a cast. A byte reinterpretation that changes a typed value needs an explicit checked conversion rule."
)]
pub fn plan_conversion(
    schema: &dyn Schema,
    contract: &Contract,
    environment: &Environment,
) -> Result<VerifiedPlan, Error> {
    build(schema, contract, environment)
}

fn build(
    schema: &dyn Schema,
    contract: &Contract,
    environment: &Environment,
) -> Result<VerifiedPlan, Error> {
    validate::check_outputs(contract, environment)?;
    let candidate = lower(schema, contract, environment)?;
    validate::validate(candidate, schema, contract, environment)
}

#[spec(
    "Type every definition before lowering. Resolve indexed members, including exceptions, by exact key. Preserve output identity, logical segment order, factor roles, origins and source versions through rewrites.",
    "Propagate required regions backwards from every output. Include all side inputs, reduction axes and complete target groups even for a partial result. Select one reachable consistent source per required occurrence. A missing region fails. Constants need no source.",
    "For a trainer refit, match global coordinates across staged rank pieces. Recover only demanded coordinates with a supported lossless mapping. Never invert quantization. Already quantized staged input has its own declared type. The caller handles transport.",
    "Push legal coordinate changes through all coupled planes. Decode legs with independent scale grids separately. Compute new scales over the full target domain after joining. Pack a joined tile once with trailing padding only."
)]
fn lower(
    schema: &dyn Schema,
    contract: &Contract,
    environment: &Environment,
) -> Result<Schedule, Error> {
    sketch! { r#"
        Fold regular runs into byte extents. Retain static gathers, broadcasts and cyclic expert windows without expanding the whole tensor.
        Lower fills and exact contiguous subranges to shared commands. Use static runs or a checked kernel for strided moves and gathers. Dynamic indices require a bounded IndexedCopy over a logical block range. Use a concrete input for each issued batch. Keep irregular file reads in the verified host schedule.
        Match transforms by trusted command ABI and weight rule. Check the caller's supported subset. Split oversized tiles only at legal group boundaries or refuse. Preserve provenance through the final command, including repacks and merged transfers.
        Bank compatible row shards. Order free outputs by file offset, coalesce proven contiguous transfers and respect fixed windows and sink order.
        Share repeated layer or expert bodies with static binding rows. Emit exceptional members separately.
        Color scratch through the final reader of every view. Include codec costs, workspace and in-flight staging. Respect the bound or refuse.
    "# }
}
