use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use eta_compiler::eval::interp::Value;
use eta_compiler::eval::pareval::{EvalBlocker, fold_stage};
use eta_ir::container::PortSource;
use eta_ir::op::Op;
use eta_ir::registry::Stage;
use eta_ir::validate::BoundTrace;

use crate::pipeline::channel::{BoundCells, staged_put_bytes};
use crate::pipeline::instance::ChannelSeed;

#[derive(Debug, Clone)]
pub enum Phase {
    Fold(Stage),
    Unknown(Vec<u32>),
}

#[derive(Debug, Default)]
pub struct ShadowPlan {
    taken_per_pass: BTreeSet<u32>,
    phases: Vec<Phase>,
    needed_channels: BTreeSet<u32>,
}

impl ShadowPlan {
    pub fn needs_channel(&self, chan: u32) -> bool {
        self.needed_channels.contains(&chan)
    }

    pub fn derive(bound: &BoundTrace) -> ShadowPlan {
        let mut taken_per_pass = BTreeSet::new();
        for program in &bound.container.stages {
            for op in &program.ops {
                if let Op::ChanTake(chan) = op {
                    taken_per_pass.insert(*chan);
                }
            }
        }
        for binding in &bound.container.ports {
            if let PortSource::Channel(chan) = binding.source
                && binding.port.consumes()
            {
                taken_per_pass.insert(chan);
            }
        }

        let device_decided = eta_compiler::eval::pareval::geometry_taint(bound).device_decided;
        let phase_of = |stage: Stage| -> Option<Phase> {
            let mut puts: Vec<u32> = Vec::new();
            let mut all_tainted = true;
            for program in bound
                .container
                .stages
                .iter()
                .filter(|program| program.stage == stage)
            {
                for (chan, tainted) in
                    eta_compiler::eval::pareval::stage_put_taint(&program.ops, &device_decided)
                {
                    puts.push(chan);
                    all_tainted &= tainted;
                }
            }
            if puts.is_empty() {
                return None;
            }
            if all_tainted {
                puts.sort_unstable();
                puts.dedup();
                return Some(Phase::Unknown(puts));
            }
            Some(Phase::Fold(stage))
        };
        let phases: Vec<Phase> = [Stage::Prologue, Stage::Epilogue]
            .into_iter()
            .filter_map(phase_of)
            .collect();

        // Only channels read by descriptor ports or transitively feeding a
        // `ChanPut` in a host-folded stage (`Prologue` / `Phase::Fold`) are
        // ever queried on `HostShadow`. Skipping unreachable seeded channels
        // (e.g. multi-megabyte LoRA weight planes read only by `Op::SinkCall`)
        // avoids pointless CPU deserialization on every `bind_instance`.
        let mut needed_channels = BTreeSet::new();
        for binding in &bound.container.ports {
            if let PortSource::Channel(chan) = binding.source {
                needed_channels.insert(chan);
            }
        }
        for (idx, program) in bound.container.stages.iter().enumerate() {
            let folded = program.stage == Stage::Prologue
                || phases
                    .iter()
                    .any(|p| matches!(p, Phase::Fold(s) if *s == program.stage));
            if folded {
                let n_vals = bound.stage_types.get(idx).map_or(0, Vec::len);
                needed_channels.extend(eta_compiler::eval::pareval::stage_reachable_channels(
                    &program.ops,
                    n_vals,
                ));
            }
        }

        let plan = ShadowPlan {
            taken_per_pass,
            phases,
            needed_channels,
        };
        tracing::info!(
            "shadow plan: {} phase(s): {:?}",
            plan.phases.len(),
            plan.phases
        );
        plan
    }
}

#[derive(Debug, Default)]
pub struct HostShadow {
    queues: BTreeMap<u32, VecDeque<Option<Value>>>,
    plan: Arc<ShadowPlan>,
}

impl HostShadow {
    pub fn new(bound: &BoundTrace, plan: Arc<ShadowPlan>, seeds: &[ChannelSeed]) -> HostShadow {
        let mut queues: BTreeMap<u32, VecDeque<Option<Value>>> = BTreeMap::new();
        for seed in seeds {
            if !plan.needs_channel(seed.channel) {
                continue;
            }
            let dtype = match bound
                .container
                .channels
                .get(seed.channel as usize)
                .map(|decl| decl.dtype)
            {
                Some(eta_ir::container::ChanDType::Concrete(dtype)) => dtype,
                _ => continue,
            };
            let value = Value::from_le_bytes(dtype, &seed.data);
            queues.entry(seed.channel).or_default().push_back(value);
        }
        HostShadow { queues, plan }
    }

    fn front(&self, chan: u32) -> Option<Value> {
        self.queues
            .get(&chan)
            .and_then(|queue| queue.front().cloned())
            .flatten()
    }

    pub fn fire_value(&self, bound: &BoundTrace, cells: &BoundCells, chan: u32) -> Option<Value> {
        if let Some(cell) = cells.get(chan as usize)
            && let Some(bytes) = staged_put_bytes(cell)
        {
            let dtype = match bound.container.channels.get(chan as usize)?.dtype {
                eta_ir::container::ChanDType::Concrete(dtype) => dtype,
                _ => return None,
            };
            return Value::from_le_bytes(dtype, &bytes);
        }
        if let Some(cell) = cells.get(chan as usize)
            && let Some(bytes) = cell.lock().unwrap().front_override()
        {
            let dtype = match bound.container.channels.get(chan as usize)?.dtype {
                eta_ir::container::ChanDType::Concrete(dtype) => dtype,
                _ => return None,
            };
            return Value::from_le_bytes(dtype, &bytes);
        }
        self.front(chan)
    }

    pub fn advance(&mut self, bound: &BoundTrace, cells: &BoundCells) {
        let mut pending: BTreeMap<u32, Result<Value, EvalBlocker>> = BTreeMap::new();
        let plan = Arc::clone(&self.plan);
        for phase in &plan.phases {
            let stage = match phase {
                Phase::Unknown(chans) => {
                    for &chan in chans {
                        pending.insert(chan, Err(EvalBlocker::UnknownChannel(chan)));
                    }
                    continue;
                }
                Phase::Fold(stage) => *stage,
            };
            let fold = {
                let mut known = |chan: u32| match pending.get(&chan) {
                    Some(Ok(value)) => Some(value.clone()),
                    Some(Err(_)) => None,
                    None => self.fire_value(bound, cells, chan),
                };
                fold_stage(bound, stage, &mut known)
            };
            match fold {
                Ok(fold) => pending.extend(fold.puts),
                Err(blocker) => {
                    for program in bound
                        .container
                        .stages
                        .iter()
                        .filter(|program| program.stage == stage)
                    {
                        for op in &program.ops {
                            if let Op::ChanPut { chan, .. } = op {
                                pending.insert(*chan, Err(blocker.clone()));
                            }
                        }
                    }
                }
            }
        }
        for &chan in &plan.taken_per_pass {
            if let Some(queue) = self.queues.get_mut(&chan) {
                queue.pop_front();
            }
            if let Some(cell) = cells.get(chan as usize) {
                crate::pipeline::channel::consume_writer_host_copy(cell);
            }
        }
        for (chan, slot) in pending {
            self.queues.entry(chan).or_default().push_back(slot.ok());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eta_ir::container::{
        ChanDType, ChannelDecl, HostRole, PortBinding, PortSource, StageProgram, TraceContainer,
    };
    use eta_ir::op::Op;
    use eta_ir::registry::{Axis, EngineCaps, OutputDecl, Port, Stage};
    use eta_ir::types::{Dtype, Shape};

    fn channel(shape: Shape, dtype: Dtype) -> ChannelDecl {
        ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(dtype),
            capacity: 1,
            host_role: HostRole::None,
            seeded: true,
        }
    }

    fn trace(epilogue: Vec<Op>) -> eta_ir::validate::BoundTrace {
        let container = TraceContainer {
            names: vec!["logits".into()],
            externs: vec![],
            inputs: Vec::new(),
            channels: vec![
                channel(Shape::vector(1), Dtype::I32),
                channel(Shape::vector(1), Dtype::U32),
                channel(Shape::matrix(1, 4), Dtype::Bool),
            ],
            ports: vec![
                PortBinding {
                    port: Port::EmbedTokens,
                    source: PortSource::Channel(0),
                },
                PortBinding {
                    port: Port::EmbedIndptr,
                    source: PortSource::Const {
                        dtype: Dtype::U32,
                        shape: Shape::vector(2),
                        data: [0u32, 1].into_iter().flat_map(u32::to_le_bytes).collect(),
                    },
                },
                PortBinding {
                    port: Port::Positions,
                    source: PortSource::Const {
                        dtype: Dtype::U32,
                        shape: Shape::vector(1),
                        data: 0u32.to_le_bytes().to_vec(),
                    },
                },
                PortBinding {
                    port: Port::KvLen,
                    source: PortSource::Channel(1),
                },
                PortBinding {
                    port: Port::AttnMask,
                    source: PortSource::Channel(2),
                },
            ],
            stages: vec![StageProgram {
                stage: Stage::Epilogue,
                ops: epilogue,
            }],
        };
        let logits = OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: 4,
            dtype: Dtype::F32,
            layers: 0,
            readout: true,
        };
        eta_ir::validate::bind(container, vec![vec![logits]], EngineCaps::default()).unwrap()
    }

    fn device_put_trace() -> eta_ir::validate::BoundTrace {
        trace(vec![
            Op::Output {
                index: 0,
                lane: 0,
                shape: Shape::matrix(1, 4),
                dtype: Dtype::F32,
            },
            Op::Eq(0, 0),
            Op::ChanTake(2),
            Op::ChanPut { chan: 2, value: 1 },
        ])
    }

    #[test]
    fn shadow_every_case() {
        seeded_mask_becomes_device_derived_after_epilogue_put();
        a_host_derivable_put_is_still_folded();
    }

    fn seeded_mask_becomes_device_derived_after_epilogue_put() {
        let bound = device_put_trace();
        let seeds = vec![
            ChannelSeed {
                channel: 0,
                data: 7i32.to_le_bytes().to_vec(),
            },
            ChannelSeed {
                channel: 1,
                data: 1u32.to_le_bytes().to_vec(),
            },
            ChannelSeed {
                channel: 2,
                data: vec![1, 0, 1, 0],
            },
        ];
        let cells = BoundCells::new();
        let mut shadow = HostShadow::new(&bound, Arc::new(ShadowPlan::derive(&bound)), &seeds);

        let first = {
            let mut known = |chan| shadow.fire_value(&bound, &cells, chan);
            crate::pipeline::fire::geometry::evaluate_attn_mask(&bound, &mut known, &[0, 1])
                .unwrap()
        };
        assert!(matches!(
            first,
            crate::pipeline::fire::geometry::FireAttnMask::Host { .. }
        ));

        shadow.advance(&bound, &cells);
        let second = {
            let mut known = |chan| shadow.fire_value(&bound, &cells, chan);
            crate::pipeline::fire::geometry::evaluate_attn_mask(&bound, &mut known, &[0, 1])
                .unwrap()
        };
        assert_eq!(
            second,
            crate::pipeline::fire::geometry::FireAttnMask::Device
        );
    }

    fn a_host_derivable_put_is_still_folded() {
        let bound = trace(vec![Op::ChanTake(2), Op::ChanPut { chan: 2, value: 0 }]);
        let plan = ShadowPlan::derive(&bound);
        assert!(
            matches!(plan.phases.as_slice(), [Phase::Fold(Stage::Epilogue)]),
            "host-derivable epilogue must still fold, got {:?}",
            plan.phases
        );

        let seeds = vec![ChannelSeed {
            channel: 2,
            data: vec![1, 0, 1, 0],
        }];
        let cells = BoundCells::new();
        let mut shadow = HostShadow::new(&bound, Arc::new(plan), &seeds);
        shadow.advance(&bound, &cells);
        assert_eq!(
            shadow.fire_value(&bound, &cells, 2),
            Some(Value::Bool(vec![true, false, true, false])),
            "a folded copy must carry the value forward"
        );
    }

    #[test]
    fn sink_only_channel_is_skipped_by_shadow_plan() {
        let mut container = TraceContainer {
            names: vec!["lora".into()],
            channels: vec![
                channel(Shape::vector(1), Dtype::I32),
                channel(Shape::vector(2), Dtype::U32),
                channel(Shape::matrix(2, 4), Dtype::F32),
                channel(Shape::matrix(4, 2), Dtype::F32),
            ],
            ports: vec![
                PortBinding {
                    port: Port::EmbedTokens,
                    source: PortSource::Channel(0),
                },
                PortBinding {
                    port: Port::EmbedIndptr,
                    source: PortSource::Channel(1),
                },
            ],
            stages: vec![StageProgram {
                stage: Stage::Prologue,
                ops: vec![
                    Op::ChanRead(2),
                    Op::ChanRead(3),
                    Op::Const(eta_ir::types::Literal::U32(1)),
                    Op::SinkCall {
                        name: 0,
                        args: vec![0, 1, 2],
                    },
                ],
            }],
            ..TraceContainer::default()
        };
        for c in &mut container.channels {
            c.seeded = true;
        }
        let bound = eta_ir::validate::bind(
            container,
            vec![vec![]],
            EngineCaps {
                lora: true,
                attn_page_mask: false,
            },
        )
        .expect("valid trace");
        let plan = Arc::new(ShadowPlan::derive(&bound));
        assert!(plan.needs_channel(0));
        assert!(plan.needs_channel(1));
        assert!(!plan.needs_channel(2), "sink-only plane A not needed by shadow");
        assert!(!plan.needs_channel(3), "sink-only plane B not needed by shadow");

        let seeds = vec![
            ChannelSeed {
                channel: 0,
                data: 7i32.to_le_bytes().to_vec(),
            },
            ChannelSeed {
                channel: 2,
                data: vec![0u8; 32],
            },
            ChannelSeed {
                channel: 3,
                data: vec![0u8; 32],
            },
        ];
        let shadow = HostShadow::new(&bound, plan, &seeds);
        assert!(shadow.queues.contains_key(&0));
        assert!(!shadow.queues.contains_key(&2));
        assert!(!shadow.queues.contains_key(&3));
    }
}
