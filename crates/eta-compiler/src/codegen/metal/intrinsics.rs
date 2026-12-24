use crate::codegen::op_view::{OpView, output_slot, reads_readout_plane, result_bases};
use crate::plan::CompiledStage;

pub const M2_LOGITS_BUFFER: usize = 6;

pub const M2_INTRINSIC_TOP_BUFFER: usize = 30;

/// The single-lane form's output table: one `M1OutputSeat` a slot, [`eta_ir::op::output_pitch`] of them.
pub const M2_INTRINSIC_TABLE_BUFFER: usize = M2_INTRINSIC_TOP_BUFFER - 3;

/// The grouped and streamed forms' output tables, one an instance, by dispatch lane.
pub const M3_INTRINSIC_TABLE_BUFFER: usize = 12;

/// Whether output op `op` (its result at `base`) reads the readout plane the
/// logits argument binds: the first output whose readout rows `stage` reads.
/// Another's rows are read through its own seat of the table.
pub(super) fn reads_bound_plane(stage: &CompiledStage, op: &OpView, base: u32) -> bool {
    let ops = OpView::of_all(&stage.normalized.ops);
    let first = (ops.iter().zip(result_bases(&ops)))
        .find(|(op, base)| reads_readout_plane(stage, op, *base))
        .map(|(op, _)| output_slot(stage, op));
    reads_readout_plane(stage, op, base) && first == Some(output_slot(stage, op))
}

/// The address-table slot of output op `op` (its result at `base`); `None`
/// for the readout rows read through the logits argument.
#[must_use]
pub fn addressed_slot(stage: &CompiledStage, op: &OpView, base: u32) -> Option<u32> {
    (!reads_bound_plane(stage, op, base)).then(|| u32::from(output_slot(stage, op)))
}

/// The argument output op `op` (its result at `base`) is read through.
#[must_use]
pub fn m2_output_buffer(stage: &CompiledStage, op: &OpView, base: u32) -> usize {
    if reads_bound_plane(stage, op, base) {
        M2_LOGITS_BUFFER
    } else {
        M2_INTRINSIC_TABLE_BUFFER
    }
}

/// The intrinsic argument indices a region binds sit above the channels.
#[must_use]
pub fn fused_channel_ceiling(used: &[usize]) -> usize {
    let lowest = used
        .iter()
        .copied()
        .filter(|&at| at > M2_LOGITS_BUFFER)
        .min();
    match lowest {
        Some(lowest) => lowest.saturating_sub(7) / 2,
        None => super::METAL_M2_MAX_FUSED_CHANNELS,
    }
}
