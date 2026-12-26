use eta_ir::container::{ChanDType, PortSource};
use eta_ir::op::tags;
use eta_ir::types::{Dtype, RngKind, ValueType, from_wire};
use eta_ir::validate::BoundTrace;

use crate::plan::{
    CompiledStage, Dimension, NodeIndex, Region, RegionPartition, SymbolicExtent, SymbolicType,
    stage_identity,
};

use crate::codegen::op_view::OpView;

pub use eta_ir::artifact::{
    LaunchChannel, LaunchChannelRule, LaunchOp, LaunchPackage, LaunchPlanValue, LaunchPort,
    LaunchPut, LaunchRegion, LaunchStage, LaunchStagePlan, LaunchValue, NO_BF16, REDUCE_CHUNK,
    StageNeeds, ValueOrigin, generated_temporary_bytes, reduction_chunks, reduction_floats,
};

pub fn build(bound: &BoundTrace, stages: &[CompiledStage]) -> LaunchPackage {
    LaunchPackage {
        values: lower_values(bound),
        channels: lower_channels(bound),
        ports: lower_ports(bound),
        inputs: bound.container.inputs.clone(),
        names: bound.container.names.clone(),
        stages: lower_stages(bound),
        plans: stages.iter().map(lower_plan).collect(),
        fault_classes: crate::codegen::fault::classes(),
    }
}

fn lower_values(bound: &BoundTrace) -> Vec<LaunchValue> {
    let mut values = Vec::new();
    let mut base = 0u32;
    for (stage_index, program) in bound.container.stages.iter().enumerate() {
        let types = &bound.stage_types[stage_index];
        let mut local = 0u32;
        let mut push = |local: u32, mut value: LaunchValue| {
            let value_type = types
                .get(local as usize)
                .copied()
                .unwrap_or(ValueType::scalar(Dtype::F32));
            value.id = base + local;
            value.dtype = value_type.dtype;
            value.shape = value_type.shape.dims().to_vec();
            values.push(value);
        };
        for op in &program.ops {
            let view = OpView::of(op);
            match view.tag {
                tags::CHAN_TAKE | tags::CHAN_READ => {
                    push(
                        local,
                        LaunchValue {
                            source: if view.tag == tags::CHAN_TAKE {
                                ValueOrigin::ChannelTake
                            } else {
                                ValueOrigin::ChannelRead
                            },
                            channel: view.chan as u32,
                            ..LaunchValue::default()
                        },
                    );
                    local += 1;
                }
                tags::CONST => {
                    push(
                        local,
                        LaunchValue {
                            source: ValueOrigin::Const,
                            literal_bits: view.lit_bits,
                            ..LaunchValue::default()
                        },
                    );
                    local += 1;
                }
                tags::OUTPUT => {
                    push(
                        local,
                        LaunchValue {
                            source: ValueOrigin::Output,
                            output: bound
                                .container
                                .names
                                .get(usize::from(view.name_idx))
                                .cloned(),
                            lane: view.imm,
                            ..LaunchValue::default()
                        },
                    );
                    local += 1;
                }
                tags::CHAN_PUT | tags::SINK_CALL => {}
                _ => {
                    for result in 0..view.results {
                        push(
                            local + result,
                            LaunchValue {
                                source: ValueOrigin::OpResult,
                                ..LaunchValue::default()
                            },
                        );
                    }
                    local += view.results;
                }
            }
        }
        base += types.len() as u32;
    }
    values
}

fn lower_channels(bound: &BoundTrace) -> Vec<LaunchChannel> {
    bound
        .container
        .channels
        .iter()
        .enumerate()
        .map(|(index, decl)| {
            let extern_decl = bound
                .container
                .externs
                .iter()
                .find(|entry| entry.chan as usize == index);
            let readiness = bound
                .readiness
                .iter()
                .find(|entry| entry.chan as usize == index)
                .map(|entry| entry.dir);
            LaunchChannel {
                id: index as u32,
                capacity: decl.capacity,
                dtype: ChanDType::Concrete(bound.channel_types[index].dtype),
                seeded: decl.seeded,
                host_role: decl.host_role,
                extern_dir: extern_decl.map(|entry| entry.dir),
                readiness,
                shape: decl.shape.dims().to_vec(),
                extern_name: extern_decl
                    .and_then(|entry| bound.container.names.get(entry.name as usize))
                    .map(|name| name.as_bytes().to_vec())
                    .unwrap_or_default(),
            }
        })
        .collect()
}

fn lower_ports(bound: &BoundTrace) -> Vec<LaunchPort> {
    bound
        .container
        .ports
        .iter()
        .map(|binding| match binding.source {
            PortSource::Channel(chan) => LaunchPort {
                port: binding.port,
                is_const: false,
                channel: chan,
                ..LaunchPort::default()
            },
            PortSource::Const {
                dtype,
                ref shape,
                ref data,
            } => LaunchPort {
                port: binding.port,
                is_const: true,
                const_dtype: dtype,
                const_shape: shape.dims().to_vec(),
                const_data: data.clone(),
                ..LaunchPort::default()
            },
        })
        .collect()
}

fn lower_stages(bound: &BoundTrace) -> Vec<LaunchStage> {
    let mut stages = Vec::new();
    let mut base = 0u32;
    for (stage_index, program) in bound.container.stages.iter().enumerate() {
        let types = &bound.stage_types[stage_index];
        let global = |local: u32| base + local;
        let result_type = |local: u32| {
            types
                .get(local as usize)
                .copied()
                .unwrap_or(ValueType::scalar(Dtype::F32))
        };

        let mut stage = LaunchStage {
            stage: program.stage,
            ..LaunchStage::default()
        };
        let mut local = 0u32;
        for op in &program.ops {
            let view = OpView::of(op);
            match view.tag {
                tags::CHAN_TAKE | tags::CHAN_READ => {
                    if view.tag == tags::CHAN_TAKE {
                        stage.takes.push(view.chan as u32);
                    } else {
                        stage.reads.push(view.chan as u32);
                    }
                    local += 1;
                }
                tags::CONST | tags::OUTPUT => local += 1,
                tags::CHAN_PUT => stage.puts.push(LaunchPut {
                    channel: view.chan as u32,
                    value: global(view.args[0]),
                }),
                _ => {
                    let value_type = result_type(local);
                    stage.ops.push(LaunchOp {
                        tag: view.tag,
                        result_count: view.results as u16,
                        result_id: global(local),
                        lit_dtype: dtype(view.lit_dtype),
                        dtype: value_type.dtype,
                        pred_tag: view.pred_tag,
                        rng_kind: rng(view.kind),
                        lit_bits: view.lit_bits,
                        pred_payload: global(view.pred_payload),
                        channel: None,
                        name_index: u32::from(view.name_idx),
                        imm: view.imm,
                        imm2: view.imm2,
                        imm3: view.imm3,
                        args: view.args.iter().map(|arg| global(*arg)).collect(),
                        shape: value_type.shape.dims().to_vec(),
                    });
                    local += view.results;
                }
            }
        }
        stages.push(stage);
        base += types.len() as u32;
    }
    stages
}

fn lower_plan(stage: &CompiledStage) -> LaunchStagePlan {
    let normalized = &stage.normalized;
    let ops: Vec<OpView> = OpView::of_all(&normalized.ops);
    let grouped = GroupedPlan::derive(
        &ops,
        &normalized.value_types,
        &normalized.names,
        normalized.channel_bindings.len(),
    );

    LaunchStagePlan {
        signature_hash: stage.signature.hash,
        identity: stage_identity(stage),
        needs: grouped.needs,
        output_slots: eta_ir::op::output_table(&normalized.ops).0,
        output_pitch: eta_ir::op::output_pitch(&normalized.ops),
        ops: ops.iter().map(lower_plan_op).collect(),
        source_ops: normalized.source_ops.clone(),
        value_map: normalized.value_map.clone(),
        value_types: normalized
            .value_types
            .iter()
            .map(lower_plan_value)
            .collect(),
        channel_bindings: normalized.channel_bindings.clone(),
        names: normalized.names.clone(),
        // Engines read only how many singleton regions there are.
        singleton: vec![LaunchRegion::default(); stage.singleton.regions.len()],
        fused: lower_partition(stage, &stage.fused),
        used_extents: grouped.used_extents,
        channel_rules: grouped.channel_rules,
        error: grouped.error,
    }
}

fn lower_plan_op(view: &OpView) -> LaunchOp {
    LaunchOp {
        tag: view.tag,
        result_count: view.results as u16,
        result_id: 0,
        lit_dtype: dtype(view.lit_dtype),
        dtype: dtype(view.dtype),
        pred_tag: view.pred_tag,
        rng_kind: rng(view.kind),
        lit_bits: view.lit_bits,
        pred_payload: view.pred_payload,
        channel: u32::try_from(view.chan).ok(),
        name_index: u32::from(view.name_idx),
        imm: view.imm,
        imm2: view.imm2,
        imm3: view.imm3,
        args: view.args.clone(),
        shape: view.shape.clone(),
    }
}

fn lower_plan_value(value_type: &SymbolicType) -> LaunchPlanValue {
    LaunchPlanValue {
        dtype: value_type.dtype,
        axes: value_type.dims.clone(),
    }
}

fn dtype(byte: u8) -> Dtype {
    from_wire(byte).unwrap_or(Dtype::F32)
}

fn rng(byte: u8) -> RngKind {
    if byte == RngKind::Gumbel as u8 {
        RngKind::Gumbel
    } else if byte == RngKind::Normal as u8 {
        RngKind::Normal
    } else {
        RngKind::Uniform
    }
}

fn lower_partition(stage: &CompiledStage, partition: &RegionPartition) -> Vec<LaunchRegion> {
    let rows = crate::codegen::cuda::rows::Rows::of(stage);
    partition
        .regions
        .iter()
        .map(|region| lower_region(stage, region, &rows))
        .collect()
}

fn lower_region(
    stage: &CompiledStage,
    region: &Region,
    rows: &crate::codegen::cuda::rows::Rows,
) -> LaunchRegion {
    LaunchRegion {
        spent: crate::codegen::cuda::spent_values(stage, region, rows),
        order: crate::codegen::cuda::emitted_order(stage, region),
        splits_rows: crate::codegen::cuda::fused::splits_rows(stage, region),
        phases: crate::codegen::cuda::fused::split_phases(stage, region),
        holds: rows.holds(stage, region),
        folds: crate::codegen::cuda::folded_reductions(stage, region),
        kind: region.kind,
        schedule: region.schedule as u8,
        nodes: region.nodes.iter().copied().map(NodeIndex::get).collect(),
        inputs: region.inputs.clone(),
        outputs: region.outputs.clone(),
        row_value: region.row_value,
        row_alias: region.row_alias.map(|(_, count)| count),
        sinks: region
            .sinks
            .iter()
            .map(|sink| LaunchPut {
                channel: sink.channel_slot.get(),
                value: sink.value,
            })
            .collect(),
    }
}

#[derive(Default)]
struct GroupedPlan {
    needs: StageNeeds,
    used_extents: Vec<SymbolicExtent>,
    channel_rules: Vec<LaunchChannelRule>,
    error: String,
}

impl GroupedPlan {
    fn derive(
        ops: &[OpView],
        value_types: &[SymbolicType],
        names: &[String],
        channel_count: usize,
    ) -> Self {
        let mut plan = GroupedPlan {
            needs: StageNeeds {
                grouped_valid: true,
                ..StageNeeds::default()
            },
            ..GroupedPlan::default()
        };
        let mut seen = [false; SymbolicExtent::ALL.len()];
        for value_type in value_types {
            for dimension in &value_type.dims {
                let Dimension::Symbolic(extent) = *dimension else {
                    continue;
                };
                if !seen[extent as usize] {
                    seen[extent as usize] = true;
                    plan.used_extents.push(extent);
                }
            }
        }

        let mut value_bases = Vec::with_capacity(ops.len());
        let mut next_value = 0u32;
        for op in ops {
            value_bases.push(next_value);
            next_value += op.results;
        }

        for (node, op) in ops.iter().enumerate() {
            if op.tag == tags::KERNEL_CALL {
                plan.needs.kernel_call = true;
                continue;
            }
            if op.tag == tags::SINK_CALL {
                if names.get(op.name_idx as usize).map(String::as_str) == Some("lora") {
                    plan.needs.lora = true;
                } else {
                    plan.needs.page_mask = true;
                }
            }
            if !grouped_supported_tag(op.tag) {
                return plan.invalid("stage contains an unsupported grouped op");
            }
            let value = match op.tag {
                tags::CHAN_TAKE | tags::CHAN_READ => value_bases[node],
                tags::CHAN_PUT if !op.args.is_empty() => op.args[0],
                _ => continue,
            };
            if value as usize >= value_types.len()
                || op.chan < 0
                || op.chan as usize >= channel_count
            {
                return plan.invalid("channel value is outside the grouped plan");
            }
            plan.channel_rules.push(LaunchChannelRule {
                value,
                local: op.chan as u32,
            });
        }
        plan
    }

    fn invalid(mut self, reason: &str) -> Self {
        self.needs.grouped_valid = false;
        self.error = reason.to_string();
        self
    }
}

fn grouped_supported_tag(tag: u8) -> bool {
    eta_ir::op::spec(tag).is_some()
}
