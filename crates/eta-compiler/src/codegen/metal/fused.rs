use crate::codegen::error::{EmitError, EmitterKind, RegionForm};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;
use eta_ir::op::tags;

use crate::plan::{CompiledStage, Region};

use super::METAL_M2_MAX_FUSED_CHANNELS;
use super::intrinsics::{
    M2_INTRINSIC_TABLE_BUFFER, M2_LOGITS_BUFFER, M3_INTRINSIC_TABLE_BUFFER, addressed_slot,
    fused_channel_ceiling, m2_output_buffer,
};
use super::preamble::{RUNTIME_TEMPLATE, grouped_preamble};
use super::validate::{library_region_valid, outputs_bindable, used_channel_slots};
use crate::codegen::fault::{FUSED_GEOMETRY_MISMATCH, M3_THREADS_EXCEEDED};
use crate::codegen::lane_scratch::LANE_SCRATCH;
use crate::codegen::op_view::{OpView, result_bases};
use crate::codegen::slots::Slots;

fn value_ptr(value: u32) -> String {
    format!("scratch + offsets[{value}]")
}

fn argument_name(at: usize) -> String {
    match at {
        M2_LOGITS_BUFFER => "logits".to_string(),
        M2_INTRINSIC_TABLE_BUFFER => "intrinsic_at".to_string(),
        _ => format!("intrinsic_{at}"),
    }
}

fn extra_intrinsics(
    stage: &CompiledStage,
    ops: &[OpView],
    bases: &[u32],
    region: &Region,
) -> Vec<usize> {
    let mut used = BTreeSet::new();
    for &node in &region.nodes {
        let Some(op) = ops.get(node.index()) else {
            continue;
        };
        if op.tag == tags::OUTPUT {
            let at = m2_output_buffer(stage, op, bases[node.index()]);
            if at != M2_LOGITS_BUFFER {
                used.insert(at);
            }
        }
    }
    used.into_iter().collect()
}

pub(super) fn emit_intrinsic_table(source: &mut String, stage: &CompiledStage) {
    let _ = writeln!(
        source,
        "  const device M1OutputSeat* intrinsic_at = all_intrinsic_at + \
         dispatch_lane * {}u;",
        eta_ir::op::output_pitch(&stage.normalized.ops)
    );
}

pub const METAL_M3_REGION_THREADS: u32 = 512;

/// `m1_reduce_*_part` keeps at most two word planes for one input row at a
/// time. The plain argmax and select use registers or threadgroup memory.
pub fn fused_temporary_needs(
    plan: &crate::codegen::launch::LaunchStagePlan,
    region: usize,
) -> impl Iterator<Item = crate::codegen::temporary::TemporaryNeed> + '_ {
    use crate::codegen::temporary::{TemporaryNeed, ValueTemporary};

    plan.fused
        .get(region)
        .into_iter()
        .flat_map(|region| &region.nodes)
        .filter_map(|&node| plan.ops.get(node as usize))
        .filter(|op| {
            matches!(
                op.tag,
                tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN
            )
        })
        .filter_map(|op| op.args.first())
        .map(|&input| TemporaryNeed::for_value(input, ValueTemporary::Last(8)))
}

const BARRIER: &str =
    "  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n";

pub fn emit_fused_region(
    function_name: &str,
    stage: &CompiledStage,
    region: &Region,
) -> Result<String, EmitError> {
    if !library_region_valid(stage, region) {
        return Err(EmitError::LibraryRegionAbiInvalid(RegionForm::Unnamed));
    }
    let channel_bindings = &stage.normalized.channel_bindings;
    if channel_bindings.len() > METAL_M2_MAX_FUSED_CHANNELS {
        return Err(EmitError::ChannelLimitExceeded {
            emitter: EmitterKind::MetalFused,
            limit: METAL_M2_MAX_FUSED_CHANNELS,
        });
    }
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    outputs_bindable(&ops, region)?;
    let bases = result_bases(&ops);

    let extra = extra_intrinsics(stage, &ops, &bases, region);
    let ceiling = fused_channel_ceiling(&extra);
    if channel_bindings.len() > ceiling {
        return Err(EmitError::ChannelLimitExceeded {
            emitter: EmitterKind::MetalFused,
            limit: ceiling,
        });
    }

    let mut source = String::new();
    source.push_str(RUNTIME_TEMPLATE);
    source.push('\n');
    let _ = writeln!(source, "kernel void {function_name}(");
    source.push_str("    device M1Status* status [[buffer(0)]],\n");
    source.push_str("    const device M1ValueDesc* descriptors [[buffer(1)]],\n");
    source.push_str("    const device M1OpParams* params [[buffer(2)]],\n");
    source.push_str("    const device uint* offsets [[buffer(3)]],\n");
    source.push_str("    device uchar* scratch [[buffer(4)]],\n");
    source.push_str("    device uchar* temporary [[buffer(5)]],\n");
    source.push_str("    const device uchar* logits [[buffer(6)]]");
    for channel in 0..channel_bindings.len() {
        let _ = write!(
            source,
            ",\n    const device uchar* committed_{channel} [[buffer({})]],\n\
             \x20   device uchar* pending_{channel} [[buffer({})]]",
            7 + channel * 2,
            8 + channel * 2
        );
    }
    for &at in &extra {
        let ty = if at == M2_INTRINSIC_TABLE_BUFFER {
            "M1OutputSeat"
        } else {
            "uchar"
        };
        let _ = write!(
            source,
            ",\n    const device {ty}* {} [[buffer({at})]]",
            argument_name(at)
        );
    }
    source.push_str(",\n    uint gid [[thread_position_in_grid]]) {\n");
    source.push_str("  if (gid != 0 || status->state != 1) return;\n");
    for channel in 0..channel_bindings.len() {
        let _ = writeln!(
            source,
            "  const device uchar* current_{channel} = committed_{channel};"
        );
    }
    for &node in &region.nodes {
        let node = node.index();
        let Some(op) = ops.get(node) else {
            return Err(EmitError::RegionNodeOutOfRange(RegionForm::Fused));
        };
        let mut slots = Slots::of(op, bases[node], value_ptr);
        if op.tag == tags::GUMBEL_ARGMAX
            && let Some(&state) = op.args.get(3)
        {
            // The rng state, the fourth operand, rides in `o1`.
            slots.o1 = value_ptr(state);
        }
        if op.tag == tags::CHAN_TAKE || op.tag == tags::CHAN_READ {
            if op.chan < 0 || op.chan as usize >= channel_bindings.len() {
                return Err(EmitError::ChannelRootBindingOutOfRange);
            }
            slots.a0 = format!("current_{}", op.chan);
        } else if op.tag == tags::CHAN_PUT {
            if op.chan < 0 || op.chan as usize >= channel_bindings.len() {
                return Err(EmitError::ChannelSinkBindingOutOfRange);
            }
            slots.o0 = format!("pending_{}", op.chan);
        } else if op.tag == tags::OUTPUT {
            if let Some(slot) = addressed_slot(stage, op, bases[node]) {
                emit_addressed_gather(&mut source, op, bases[node], slot, &slots.o0, "0u", "1u");
                continue;
            }
            slots.a0 = argument_name(M2_LOGITS_BUFFER);
        }
        let _ = writeln!(
            source,
            "  ptir_m1_execute({}u, status, descriptors, params + {node}, {}, {}, {}, {}, {}, temporary);",
            op.tag, slots.a0, slots.a1, slots.a2, slots.o0, slots.o1
        );
        source.push_str("  if (status->state != 1) return;\n");
        if op.tag == tags::CHAN_PUT {
            let _ = writeln!(source, "  current_{} = pending_{};", op.chan, op.chan);
        }
    }
    source.push_str("}\n");
    Ok(source)
}

pub fn emit_grouped_fused_region(
    function_name: &str,
    stage: &CompiledStage,
    region: &Region,
) -> Result<String, EmitError> {
    if !library_region_valid(stage, region) {
        return Err(EmitError::LibraryRegionAbiInvalid(RegionForm::GroupedFused));
    }
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    outputs_bindable(&ops, region)?;
    let bases = result_bases(&ops);
    let channel_count = used_channel_slots(&ops);

    let mut source = String::new();
    source.push_str(RUNTIME_TEMPLATE);
    source.push('\n');
    source.push_str(grouped_preamble());
    let _ = writeln!(source, "kernel void {function_name}(");
    source.push_str("    const device uchar* lane_bytes [[buffer(0)]],\n");
    source.push_str("    const device M1ValueDesc* all_descriptors [[buffer(1)]],\n");
    source.push_str("    const device M1OpParams* params [[buffer(2)]],\n");
    source.push_str("    const device uint* offsets [[buffer(3)]],\n");
    let _ = writeln!(
        source,
        "    const device ulong* {} [[buffer({})]],",
        LANE_SCRATCH.name, LANE_SCRATCH.metal_buffer
    );
    source.push_str("    const device M3GroupLayout* layout [[buffer(5)]],\n");
    source.push_str("    const device uint* channel_bindings [[buffer(6)]],\n");
    source.push_str("    device uchar* pending_flags [[buffer(7)]],\n");
    source.push_str("    const device uint* lane_indices [[buffer(8)]],\n");
    source.push_str("    const device M3RowMeta* all_row_meta [[buffer(9)]],\n");
    source.push_str("    const device uint* row_indices [[buffer(10)]],\n");
    let _ = writeln!(
        source,
        "    const device M1OutputSeat* all_intrinsic_at [[buffer({M3_INTRINSIC_TABLE_BUFFER})]],"
    );
    source.push_str("    uint dispatch_lane [[threadgroup_position_in_grid]],\n");
    source.push_str("    uint m3_tid [[thread_position_in_threadgroup]],\n");
    source.push_str("    uint m3_threads [[threads_per_threadgroup]]) {\n");
    let _ = writeln!(
        source,
        "  threadgroup M1ArgmaxCandidate m3_tgbuf[{METAL_M3_REGION_THREADS}];"
    );
    source.push_str("  if (dispatch_lane >= layout->lane_count) return;\n");
    source.push_str("  const uint lane_index = lane_indices[dispatch_lane];\n");
    source.push_str(
        "  const device M3LaneHeader* header = \
         reinterpret_cast<const device M3LaneHeader*>(lane_bytes);\n",
    );
    source.push_str(
        "  const device M3LaneRecord* lanes = \
         reinterpret_cast<const device M3LaneRecord*>(lane_bytes + sizeof(M3LaneHeader));\n",
    );
    source.push_str(
        "  const device M3LaneChannelSlot* slots = \
         reinterpret_cast<const device M3LaneChannelSlot*>(lane_bytes + \
         sizeof(M3LaneHeader) + header->lane_count * sizeof(M3LaneRecord));\n",
    );
    source.push_str("  const M3LaneRecord lane = lanes[lane_index];\n");
    source.push_str("  const M3RowMeta row_meta = all_row_meta[lane_index];\n");
    source.push_str(
        "  device M1Status* status = \
         reinterpret_cast<device M1Status*>(lane.commit_slot);\n",
    );
    source.push_str("  if (status->state != 1) return;\n");
    let _ = writeln!(
        source,
        "  if (m3_threads > {METAL_M3_REGION_THREADS}u) {{ \
         if (m3_tid == 0) m1_fault(status, {M3_THREADS_EXCEEDED:#X}u); return; }}"
    );
    source.push_str(
        "  const device M1ValueDesc* descriptors = all_descriptors + \
         dispatch_lane * layout->value_count;\n",
    );
    source.push_str(
        "  const device M1OpParams* lane_params = params + \
         dispatch_lane * layout->reserved2;\n",
    );
    source.push_str(
        "  device uchar* scratch = reinterpret_cast<device uchar*>(lane_scratch[dispatch_lane]);\n",
    );
    source.push_str("  device uchar* temporary = scratch + layout->temporary_offset;\n");
    source.push_str(
        "  const device bfloat* logits = \
         reinterpret_cast<const device bfloat*>(lane.logits_base);\n",
    );
    emit_intrinsic_table(&mut source, stage);
    for channel in 0..channel_count {
        let _ = writeln!(
            source,
            "  const uint dense_{channel} = channel_bindings[dispatch_lane * layout->reserved0 + {channel}];"
        );
        let _ = writeln!(
            source,
            "  const M3LaneChannelSlot channel_{channel} = slots[lane.channel_slot_offset + dense_{channel}];"
        );
        let _ = writeln!(
            source,
            "  const uint pending_index_{channel} = lane.channel_slot_offset + dense_{channel};"
        );
        let _ = writeln!(
            source,
            "  const device uchar* current_{channel} = reinterpret_cast<const device uchar*>(\
             pending_flags[pending_index_{channel}] != 0 ? channel_{channel}.pending_cell : \
             channel_{channel}.committed_cell);"
        );
        let _ = writeln!(
            source,
            "  device uchar* pending_{channel} = reinterpret_cast<device uchar*>(\
             channel_{channel}.pending_cell);"
        );
    }
    let escapes = crate::codegen::alias::escaping_values(region);
    let value_types = &stage.normalized.value_types;
    let covers =
        |source: u32, result: u32| crate::codegen::alias::covers(value_types, source, result);

    let is_view_reshape = |node: usize| -> bool {
        let Some(op) = ops.get(node) else {
            return false;
        };
        op.tag == tags::RESHAPE
            && op.results == 1
            && op.args.len() == 1
            && !escapes.contains(&bases[node])
            && covers(op.args[0], bases[node])
    };
    let mut alias = crate::codegen::alias::AliasTable::new();
    for &node in &region.nodes {
        let node = node.index();
        if is_view_reshape(node) {
            let arg = ops[node].args[0];
            alias.elide(bases[node], arg);
        }
    }

    let mut consumers: BTreeMap<u32, usize> = BTreeMap::new();
    for &node in &region.nodes {
        if is_view_reshape(node.index()) {
            continue;
        }
        if let Some(op) = ops.get(node.index()) {
            for arg in op.reads() {
                *consumers.entry(alias.resolve(arg)).or_insert(0) += 1;
            }
        }
    }
    let mut fused_argmax: BTreeMap<usize, usize> = BTreeMap::new();
    let mut elided_gather: BTreeSet<usize> = BTreeSet::new();
    for &node in &region.nodes {
        let node = node.index();
        let Some(op) = ops.get(node) else { continue };
        if op.tag != tags::REDUCE_ARGMAX || op.args.len() != 1 {
            continue;
        }
        let source_value = alias.resolve(op.args[0]);
        if consumers.get(&source_value).copied().unwrap_or(0) != 1
            || escapes.contains(&source_value)
        {
            continue;
        }
        let producer = region.nodes.iter().map(|n| n.index()).find(|&n| {
            bases[n] == source_value
                && ops.get(n).is_some_and(|p| {
                    addressed_slot(stage, p, bases[n]).is_none() && p.tag == tags::OUTPUT
                })
        });
        if let Some(producer) = producer {
            fused_argmax.insert(node, producer);
            elided_gather.insert(producer);
        }
    }

    for &node in &region.nodes {
        let node = node.index();
        let Some(op) = ops.get(node) else {
            return Err(EmitError::RegionNodeOutOfRange(RegionForm::GroupedFused));
        };
        let base = bases[node];
        if elided_gather.contains(&node) {
            continue;
        }
        if let Some(&producer) = fused_argmax.get(&node) {
            let slots = Slots::of(op, base, |value| value_ptr(alias.resolve(value)));
            emit_logits_argmax(&mut source, bases[producer], &slots.o0);
            source.push_str(BARRIER);
            source.push_str("  if (status->state != 1) return;\n");
            continue;
        }
        if is_view_reshape(node) {
            continue;
        }
        let mut slots = Slots::of(op, base, |value| value_ptr(alias.resolve(value)));
        if op.tag == tags::GUMBEL_ARGMAX
            && let Some(&state) = op.args.get(3)
        {
            // The rng state, the fourth operand, rides in `o1`.
            slots.o1 = value_ptr(alias.resolve(state));
        }
        if op.tag == tags::OUTPUT
            && let Some(slot) = addressed_slot(stage, op, base)
        {
            emit_addressed_gather(
                &mut source,
                op,
                base,
                slot,
                &slots.o0,
                "m3_tid",
                "m3_threads",
            );
            source.push_str(BARRIER);
            continue;
        }
        if op.tag == tags::OUTPUT {
            emit_logits_gather(&mut source, base, &slots.o0, "m3_tid", "m3_threads");
            source.push_str(BARRIER);
            continue;
        }
        if op.tag == tags::CHAN_TAKE || op.tag == tags::CHAN_READ {
            slots.a0 = format!("current_{}", op.chan);
        } else if op.tag == tags::CHAN_PUT {
            slots.o0 = format!("pending_{}", op.chan);
        }
        let _ = writeln!(
            source,
            "  ptir_m1_execute_mt({}u, status, descriptors, lane_params + {node}, {}, {}, {}, {}, {}, temporary, m3_tid, m3_threads, m3_tgbuf);",
            op.tag, slots.a0, slots.a1, slots.a2, slots.o0, slots.o1
        );
        source.push_str(BARRIER);
        source.push_str("  if (status->state != 1) return;\n");
        if op.tag == tags::CHAN_PUT {
            let _ = writeln!(source, "  current_{} = pending_{};", op.chan, op.chan);
            let _ = writeln!(
                source,
                "  if (m3_tid == 0) pending_flags[pending_index_{}] = 1;",
                op.chan
            );
            source.push_str(BARRIER);
        }
    }
    source.push_str("}\n");
    Ok(source)
}

pub(super) fn emit_logits_argmax(source: &mut String, in_base: u32, o0: &str) {
    source.push_str("  {\n");
    let _ = writeln!(
        source,
        "    const M1ValueDesc am_in = descriptors[{in_base}];"
    );
    source.push_str("    const uint am_row_base = row_meta.offset;\n");
    source.push_str("    const uint am_vocab = layout->vocab;\n");
    source.push_str("    const uint am_width = am_in.last == 0u ? am_vocab : am_in.last;\n");
    let _ = writeln!(
        source,
        "    if (am_vocab == 0u || am_width == 0u || am_width > am_vocab || \
         am_in.rows > row_meta.count) \
         {{ m1_fault(status, {FUSED_GEOMETRY_MISMATCH:#X}u); return; }}"
    );
    let _ = writeln!(
        source,
        "    device int* am_out = reinterpret_cast<device int*>({o0});"
    );
    source.push_str("    for (uint am_r = 0u; am_r < am_in.rows; ++am_r) {\n");
    source.push_str(
        "      const device bfloat* am_src = logits + ulong(row_indices[am_row_base + am_r]);\n",
    );
    source.push_str("      M1ArgmaxCandidate am_best = {-INFINITY, 0u, 0u, 0u};\n");
    source.push_str("      M1ArgmaxCandidate am_b1 = am_best, am_b2 = am_best, am_b3 = am_best;\n");
    source.push_str("      const uint am_w = m3_threads;\n");
    source.push_str("      uint am_c = m3_tid;\n");
    source.push_str("      for (; am_c + 3u * am_w < am_width; am_c += 4u * am_w) {\n");
    source.push_str("        const float v0 = float(am_src[am_c]);\n");
    source.push_str("        const float v1 = float(am_src[am_c + am_w]);\n");
    source.push_str("        const float v2 = float(am_src[am_c + 2u * am_w]);\n");
    source.push_str("        const float v3 = float(am_src[am_c + 3u * am_w]);\n");
    source.push_str("        am_best = m1_argmax_combine(am_best, M1ArgmaxCandidate{v0, am_c, isnan(v0) ? 0u : 1u, 0u});\n");
    source.push_str("        am_b1 = m1_argmax_combine(am_b1, M1ArgmaxCandidate{v1, am_c + am_w, isnan(v1) ? 0u : 1u, 0u});\n");
    source.push_str("        am_b2 = m1_argmax_combine(am_b2, M1ArgmaxCandidate{v2, am_c + 2u * am_w, isnan(v2) ? 0u : 1u, 0u});\n");
    source.push_str("        am_b3 = m1_argmax_combine(am_b3, M1ArgmaxCandidate{v3, am_c + 3u * am_w, isnan(v3) ? 0u : 1u, 0u});\n");
    source.push_str("      }\n");
    source.push_str("      for (; am_c < am_width; am_c += am_w) {\n");
    source.push_str("        const float am_v = float(am_src[am_c]);\n");
    source.push_str("        am_best = m1_argmax_combine(am_best, M1ArgmaxCandidate{am_v, am_c, isnan(am_v) ? 0u : 1u, 0u});\n");
    source.push_str("      }\n");
    source.push_str("      am_best = m1_argmax_combine(m1_argmax_combine(am_best, am_b1), m1_argmax_combine(am_b2, am_b3));\n");
    source.push_str("      m3_tgbuf[m3_tid] = am_best;\n");
    source.push_str("      threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    source.push_str("      for (uint am_s = 1u; am_s < m3_threads; am_s <<= 1) {\n");
    source.push_str(
        "        if ((m3_tid % (2u * am_s)) == 0u && m3_tid + am_s < m3_threads) m3_tgbuf[m3_tid] = m1_argmax_combine(m3_tgbuf[m3_tid], m3_tgbuf[m3_tid + am_s]);\n",
    );
    source.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    source.push_str("      }\n");
    source.push_str("      if (m3_tid == 0) am_out[am_r] = int(m3_tgbuf[0].index);\n");
    source.push_str("      threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    source.push_str("    }\n");
    source.push_str("  }\n");
}

/// Each lane's slot holds its first row on its class's plane, as stored.
pub(super) fn emit_addressed_gather(
    source: &mut String,
    op: &OpView,
    base: u32,
    slot: u32,
    o0: &str,
    begin: &str,
    step: &str,
) {
    let ints = op.dtype == eta_ir::types::wire_dtype(eta_ir::Dtype::I32);
    source.push_str("  {\n");
    let _ = writeln!(source, "    const uint addressed_begin = {begin};");
    let _ = writeln!(source, "    const uint addressed_step = {step};");
    let _ = writeln!(
        source,
        "    const M1ValueDesc addressed_desc = descriptors[{base}];"
    );
    let _ = writeln!(
        source,
        "    const M1OutputSeat addressed_seat = intrinsic_at[{slot}];"
    );
    source.push_str(
        "    const uint addressed_width = \
         addressed_desc.last == 0u ? addressed_desc.len : addressed_desc.last;\n",
    );
    source.push_str(
        "    const uint addressed_stride = \
         addressed_seat.stride == 0u ? addressed_width : addressed_seat.stride;\n",
    );
    // Ids read an i32 seat (2); floats any other: f32 (0), bf16 (1), or a
    // table of row addresses whose rows are bf16 (3) or f32 (4), a lane-0
    // read's rows seated at the instance's lanes.
    let storage = if ints { "!= 2u" } else { "== 2u" };
    let _ = writeln!(
        source,
        "    if (addressed_seat.at == 0ul || addressed_stride < addressed_width || \
         addressed_seat.storage {storage}) \
         {{ m1_fault(status, {FUSED_GEOMETRY_MISMATCH:#X}u); return; }}"
    );
    // Defence in depth: the binder refuses a read past the rows the seat's
    // lane holds; a read that reaches past them anyway faults here, never
    // reading another request's rows.
    let _ = writeln!(
        source,
        "    if ((addressed_desc.len + addressed_width - 1u) / addressed_width > addressed_seat.rows) \
         {{ m1_fault(status, {FUSED_GEOMETRY_MISMATCH:#X}u); return; }}"
    );
    source.push_str(
        "    for (uint i = addressed_begin; i < addressed_desc.len; i += addressed_step) {\n",
    );
    source.push_str(
        "      const ulong from = \
         ulong(i / addressed_width) * addressed_stride + i % addressed_width;\n",
    );
    if ints {
        let _ = writeln!(
            source,
            "      reinterpret_cast<device int*>({o0})[i] = \
             reinterpret_cast<const device int*>(addressed_seat.at)[from];"
        );
    } else {
        let _ = writeln!(
            source,
            "      m1_store_fd({o0}, i, addressed_seat.storage >= 3u \
             ? (addressed_seat.storage == 4u \
                ? reinterpret_cast<const device float*>(reinterpret_cast<const device ulong*>(\
                    addressed_seat.at)[i / addressed_width])[i % addressed_width] \
                : float(reinterpret_cast<const device bfloat*>(reinterpret_cast<const device ulong*>(\
                    addressed_seat.at)[i / addressed_width])[i % addressed_width])) \
             : addressed_seat.storage == 0u \
             ? reinterpret_cast<const device float*>(addressed_seat.at)[from] \
             : float(reinterpret_cast<const device bfloat*>(addressed_seat.at)[from]), \
             addressed_desc.dtype);"
        );
    }
    source.push_str("    }\n");
    source.push_str("  }\n");
}

pub(super) fn emit_logits_gather(
    source: &mut String,
    base: u32,
    o0: &str,
    begin: &str,
    step: &str,
) {
    source.push_str("  {\n");
    let _ = writeln!(source, "    const uint gather_begin = {begin};");
    let _ = writeln!(source, "    const uint gather_step = {step};");
    let _ = writeln!(
        source,
        "    const M1ValueDesc intrinsic_desc = descriptors[{base}];"
    );
    source.push_str("    const uint intrinsic_row_base = 0u;\n");
    let _ = writeln!(source, "    const uint gather_stride = layout->vocab;");
    let _ = writeln!(
        source,
        "    const uint gather_width = \
         intrinsic_desc.last == 0u ? gather_stride : intrinsic_desc.last;"
    );
    let _ = writeln!(
        source,
        "    if (gather_stride == 0u || gather_width == 0u || \
         gather_stride < gather_width || \
         intrinsic_desc.len % gather_width != 0u || \
         intrinsic_row_base > row_meta.count || \
         intrinsic_desc.len / gather_width > row_meta.count - intrinsic_row_base) \
         {{ m1_fault(status, {FUSED_GEOMETRY_MISMATCH:#X}u); return; }}"
    );
    let _ = writeln!(source, "    device uchar* intrinsic_out = {o0};");
    source.push_str("    const uint gather_rows = intrinsic_desc.len / gather_width;\n");
    source.push_str("    const uint gather_row_base = row_meta.offset + intrinsic_row_base;\n");
    source.push_str("    for (uint gr = 0u; gr < gather_rows; ++gr) {\n");
    source.push_str(
        "      const device bfloat* gather_src = logits + ulong(row_indices[gather_row_base + gr]);\n",
    );
    source.push_str("      const uint gather_dst = gr * gather_width;\n");
    source.push_str(
        "      for (uint column = gather_begin; column < gather_width; \
         column += gather_step) {\n",
    );
    // Stored at the intrinsic's dtype: a bf16 output keeps the plane's
    // element exactly.
    source.push_str(
        "        m1_store_fd(intrinsic_out, gather_dst + column, float(gather_src[column]), intrinsic_desc.dtype);\n",
    );
    source.push_str("      }\n");
    source.push_str("    }\n");
    source.push_str("  }\n");
}
