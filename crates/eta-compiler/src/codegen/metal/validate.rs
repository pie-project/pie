use crate::codegen::error::EmitError;

use crate::plan::{CompiledStage, Dimension, LibraryOp, Region, RegionKind, ScheduleTemplate};
use eta_ir::op::tags;
use eta_ir::types::Dtype;

use crate::codegen::op_view::OpView;

pub(crate) fn library_op_byte(region: &Region) -> u8 {
    match region.kind {
        RegionKind::Library(op) => op as u8,
        RegionKind::Generated => 0,
    }
}

pub(crate) fn is_library(region: &Region) -> bool {
    matches!(region.kind, RegionKind::Library(_))
}

/// Metal reads an output as f32 or i32.
pub fn outputs_bindable(ops: &[OpView], region: &Region) -> Result<(), EmitError> {
    for &node in &region.nodes {
        let Some(op) = ops.get(node.index()) else {
            continue;
        };
        if op.tag == tags::OUTPUT
            && op.dtype != eta_ir::types::wire_dtype(eta_ir::Dtype::F32)
            && op.dtype != eta_ir::types::wire_dtype(eta_ir::Dtype::I32)
        {
            return Err(EmitError::UnbindableOutput {
                name_index: op.name_idx,
            });
        }
    }
    Ok(())
}

pub fn nucleus_library_region_valid(stage: &CompiledStage, region: &Region) -> bool {
    let value_types = &stage.normalized.value_types;
    if !is_library(region)
        || library_op_byte(region) != LibraryOp::NucleusSample as u8
        || region.schedule != ScheduleTemplate::Library
        || region.nodes.len() != 13
        || region.inputs.len() != 3
        || region.outputs.len() != 1
        || !region.sinks.is_empty()
        || region
            .inputs
            .iter()
            .any(|value| *value as usize >= value_types.len())
        || region.outputs[0] as usize >= value_types.len()
    {
        return false;
    }
    let logits_type = &value_types[region.inputs[0] as usize];
    let top_p_type = &value_types[region.inputs[1] as usize];
    let state_type = &value_types[region.inputs[2] as usize];
    let output_type = &value_types[region.outputs[0] as usize];
    if logits_type.dtype != Dtype::F32 || logits_type.dims.is_empty() || logits_type.dims.len() > 2
    {
        return false;
    }
    let row_dims = &logits_type.dims[..logits_type.dims.len() - 1];
    top_p_type.dtype == Dtype::F32
        && (top_p_type.dims.is_empty() || top_p_type.dims.len() == row_dims.len())
        && state_type.dtype == Dtype::U32
        && state_type.dims.len() == 1
        && state_type.dims[0] == Dimension::Static(2)
        && output_type.dtype == Dtype::I32
        && output_type.dims == row_dims
}

pub fn library_region_valid(stage: &CompiledStage, region: &Region) -> bool {
    if !is_library(region) {
        return true;
    }
    if library_op_byte(region) == LibraryOp::NucleusSample as u8 {
        return nucleus_library_region_valid(stage, region);
    }
    // A top-k sampler is the nucleus chain with a rank cut: Metal runs its
    // thirteen nodes as a generated region.
    if library_op_byte(region) == LibraryOp::LaneCut as u8 {
        return region.nodes.len() == 1 && region.outputs.len() == 1 && region.sinks.is_empty();
    }
    if library_op_byte(region) == LibraryOp::RankSample as u8 {
        return region.nodes.len() == 13 && region.outputs.len() == 1 && region.sinks.is_empty();
    }
    let ops = &stage.normalized.ops;
    if region.nodes.len() != 1 || region.nodes[0].index() >= ops.len() {
        return false;
    }
    let tag = ops[region.nodes[0].index()].tag();
    match region.kind {
        RegionKind::Library(LibraryOp::TopK) => tag == tags::TOP_K,
        RegionKind::Library(LibraryOp::Sort) => tag == tags::SORT_DESC,
        RegionKind::Library(LibraryOp::Scan) => tag == tags::CUMSUM || tag == tags::CUMPROD,
        RegionKind::Library(LibraryOp::MatMul) => tag == tags::MATMUL,
        RegionKind::Library(LibraryOp::SecondParty) => {
            tag == tags::KERNEL_CALL || tag == tags::SINK_CALL
        }
        _ => false,
    }
}

pub fn used_channel_slots(ops: &[OpView]) -> usize {
    let mut count = 0usize;
    for op in ops {
        if op.chan >= 0 {
            count = count.max(op.chan as usize + 1);
        }
    }
    count
}
