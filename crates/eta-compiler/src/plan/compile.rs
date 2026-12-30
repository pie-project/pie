use alloc::vec::Vec;

use eta_ir::Fnv1a;
use eta_ir::registry::Stage;
use eta_ir::validate::BoundTrace;

mod canonical;
mod fold;
mod normalize;
mod nucleus;
mod region;
pub use region::{is_row_vector, same_rows, value_rows};
mod signature;
mod symbolic;

pub use normalize::*;
use nucleus::recognize_library_dataflows;
pub use region::*;
pub use signature::*;
pub use symbolic::*;

pub const COMPILER_VERSION: u16 = 3;
pub const REGION_PLAN_VERSION: u16 = 10;

#[derive(Clone, Debug, PartialEq)]
pub struct CompiledStage {
    pub normalized: NormalizedStage,
    pub signature: StageSignature,
    pub singleton: RegionPartition,
    pub fused: RegionPartition,
}

pub use eta_ir::artifact::LibraryForms;

pub fn compile_bound(bound: &BoundTrace) -> Vec<CompiledStage> {
    compile_bound_with(bound, LibraryForms::ALL)
}

/// [`compile_bound`] forming library regions of `forms` only.
pub fn compile_bound_with(bound: &BoundTrace, forms: LibraryForms) -> Vec<CompiledStage> {
    (0..bound.container.stages.len())
        .map(|stage_index| compile_stage_with(bound, stage_index, forms))
        .collect()
}

pub fn compile_stage(bound: &BoundTrace, stage: Stage) -> Option<CompiledStage> {
    let stage_index = bound
        .container
        .stages
        .iter()
        .position(|program| program.stage == stage)?;
    Some(compile_stage_at(bound, stage_index))
}

pub fn compile_stage_at(bound: &BoundTrace, stage_index: usize) -> CompiledStage {
    compile_stage_with(bound, stage_index, LibraryForms::ALL)
}

fn compile_stage_with(
    bound: &BoundTrace,
    stage_index: usize,
    forms: LibraryForms,
) -> CompiledStage {
    let mut normalized = normalize_stage(bound, stage_index);
    localize_stage(bound, &mut normalized);
    let signature = stage_signature(bound, &normalized);
    let index = StageIndex::of(&normalized);
    let singleton = singleton_partition(&normalized, &index);
    let matches = recognize_library_dataflows(&normalized, &index, forms);
    let fused = fused_partition(&normalized, &index, &matches);
    CompiledStage {
        normalized,
        signature,
        singleton,
        fused,
    }
}

pub fn stage_identity(stage: &CompiledStage) -> u64 {
    let mut hash = Fnv1a::new();
    hash.byte(stage.normalized.stage as u8);
    hash.u32_le(stage.signature.canonical_bytes.len() as u32);
    hash.bytes(&stage.signature.canonical_bytes);
    hash.byte(stage.fused.kind as u8);
    hash.byte(u8::from(stage.fused.whole_stage_fallback));
    hash.u32_le(stage.fused.regions.len() as u32);
    for region in &stage.fused.regions {
        hash.byte(region.schedule as u8);
        let (library, library_op) = match region.kind {
            RegionKind::Generated => (0u8, 0u8),
            RegionKind::Library(op) => (1u8, op as u8),
        };
        hash.byte(library);
        hash.byte(library_op);
        hash.u32_le(region.nodes.len() as u32);
        for &node in &region.nodes {
            hash.u32_le(node.get());
        }
        hash.u32_le(region.inputs.len() as u32);
        for &input in &region.inputs {
            hash.u32_le(input);
        }
        hash.u32_le(region.outputs.len() as u32);
        for &output in &region.outputs {
            hash.u32_le(output);
        }
        hash.u32_le(region.sinks.len() as u32);
        for sink in &region.sinks {
            hash.u32_le(sink.channel_slot.get());
            hash.u32_le(sink.value);
        }
    }
    let hash = hash.finish();
    if hash == 0 { 1 } else { hash }
}

#[cfg(test)]
mod tests;
