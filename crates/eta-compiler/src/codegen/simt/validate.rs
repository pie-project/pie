use crate::codegen::error::{EmitError, RegionForm};
use crate::codegen::wellformed::{ops_valid, region_ranges_valid, value_types_valid};

use crate::plan::{CompiledStage, LibraryOp, Region, RegionKind, library_op_for_tag};

pub fn validate_generated_region(stage: &CompiledStage, region: &Region) -> Result<(), EmitError> {
    if region.nodes.is_empty() {
        return Err(EmitError::FusedRequiresGeneratedRegion);
    }
    if let RegionKind::Library(claimed) = region.kind {
        let honest = if claimed == LibraryOp::LaneCut {
            region.nodes.len() == 1 && region.inputs.len() == 2 && region.outputs.len() == 1
        } else if matches!(claimed, LibraryOp::NucleusSample | LibraryOp::RankSample) {
            // The f32 chain (13 nodes), or the bf16 draw (9; its constant
            // temperature, once or twice, an input beside the three).
            (region.nodes.len() == 13 && region.inputs.len() == 3
                || region.nodes.len() == 9 && (4..=5).contains(&region.inputs.len()))
                && region.outputs.len() == 1
        } else {
            region.nodes.len() == 1
                && library_op_for_tag(stage.normalized.ops[region.nodes[0].index()].tag())
                    == Some(claimed)
        };
        if !honest {
            return Err(EmitError::FusedRequiresGeneratedRegion);
        }
    }
    value_types_valid(stage)?;
    ops_valid(stage)?;
    region_ranges_valid(stage, region, RegionForm::Fused)?;
    for &node in &region.nodes {
        let op = &stage.normalized.ops[node.index()];
        if let Some(library) = library_op_for_tag(op.tag()) {
            return Err(EmitError::GeneratedRegionHasBoundary {
                library_op: library.name(),
            });
        }
    }
    Ok(())
}
