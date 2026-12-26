use std::collections::{BTreeSet, HashMap};

use eta_compiler::codegen::launch::{LaunchPackage, LaunchStage, ValueOrigin};
use eta_ir::Dtype;
use eta_ir::op::{Op, tags};
use eta_ir::registry::{Port, Stage};
use eta_ir::types::{Shape, ValueType};
use eta_ir::validate::Direction;

use super::value::{Value, decode_wire};
use crate::{Error, Result, shape_numel};

#[must_use]
pub fn port_consumes(port: Port) -> bool {
    port.consumes()
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConstPortValue {
    pub port: Port,

    pub value: Value,
}

#[derive(Clone, Debug, Default)]
pub struct StagePlan {
    pub stage_index: usize,

    pub value_ids: Vec<u32>,

    pub op_by_result: HashMap<u32, usize>,

    /// The stage's ops as the interpreter evaluates them (eta-compiler's
    /// `eval_op`), by their index among the package stage's ops; empty in a
    /// plan that is not executable.
    pub ops: Vec<Op>,
}

#[derive(Clone, Debug)]
pub struct ExecPlan {
    pub package: LaunchPackage,

    pub stages: Vec<StagePlan>,

    pub const_ports: Vec<ConstPortValue>,

    /// Every value's type, by its id in the package; empty in a plan that
    /// is not executable.
    pub types: Vec<ValueType>,

    pub executable: bool,

    pub reject_reason: Option<String>,
}

impl ExecPlan {
    /// A prologue that takes or puts a channel runs and commits on its own.
    #[must_use]
    pub fn prologue_runs(&self) -> bool {
        self.package
            .stages
            .iter()
            .any(|s| s.stage == Stage::Prologue && (!s.takes.is_empty() || !s.puts.is_empty()))
    }

    /// [`Stage::Prologue`] runs before the forward, every other stage after it.
    #[must_use]
    pub fn runs_at(&self, index: usize, at: Stage) -> bool {
        let early = self
            .package
            .stages
            .get(index)
            .is_some_and(|s| s.stage == Stage::Prologue)
            && self.prologue_runs();
        early == (at == Stage::Prologue)
    }

    fn stages_at(&self, at: Stage) -> impl Iterator<Item = &LaunchStage> + '_ {
        self.package
            .stages
            .iter()
            .enumerate()
            .filter(move |(index, _)| self.runs_at(*index, at))
            .map(|(_, stage)| stage)
    }

    fn after_forward(at: Stage) -> bool {
        at != Stage::Prologue
    }

    #[must_use]
    pub fn takes_channel(&self, c: u32, at: Stage) -> bool {
        self.stages_at(at).any(|s| s.takes.contains(&c))
            || (Self::after_forward(at)
                && self
                    .package
                    .ports
                    .iter()
                    .any(|p| !p.is_const && p.channel == c && port_consumes(p.port)))
    }

    #[must_use]
    pub fn reads_channel(&self, c: u32, at: Stage) -> bool {
        self.stages_at(at).any(|s| s.reads.contains(&c))
            || (Self::after_forward(at)
                && (self.package.inputs.contains(&c)
                    || self
                        .package
                        .ports
                        .iter()
                        .any(|p| !p.is_const && p.channel == c && !port_consumes(p.port))))
    }

    /// Whether an op of any stage takes or reads channel `c`: one that only
    /// ports and inputs name has no reader among the program's kernels.
    #[must_use]
    pub fn ops_read_channel(&self, c: u32) -> bool {
        self.package
            .stages
            .iter()
            .any(|s| s.takes.contains(&c) || s.reads.contains(&c))
    }

    #[must_use]
    pub fn puts_channel(&self, c: u32, at: Stage) -> bool {
        self.stages_at(at)
            .any(|s| s.puts.iter().any(|put| put.channel == c))
    }

    #[must_use]
    pub fn readiness(&self, c: u32, at: Stage) -> Option<Direction> {
        let early = self.prologue_runs()
            && self.package.stages.iter().any(|s| {
                s.stage == Stage::Prologue
                    && (s.takes.contains(&c)
                        || s.reads.contains(&c)
                        || s.puts.iter().any(|put| put.channel == c))
            });
        if early != (at == Stage::Prologue) {
            return None;
        }
        self.package.channels.get(c as usize)?.readiness
    }

    #[must_use]
    pub fn requires_channel_input(&self, c: u32, at: Stage) -> bool {
        self.readiness(c, at) == Some(Direction::NeedsFull)
    }

    /// The outputs the program reads, by name and the lane reading each.
    #[must_use]
    pub fn outputs(&self) -> Vec<(&str, u32)> {
        let mut reads: Vec<(&str, u32)> = self
            .package
            .values
            .iter()
            .filter_map(|value| Some((value.output.as_deref()?, value.lane)))
            .collect();
        reads.sort_unstable();
        reads.dedup();
        reads
    }
}

#[must_use]
pub fn const_port_value(port: &eta_compiler::codegen::launch::LaunchPort) -> Value {
    let count = shape_numel(&port.const_shape).max(1) as usize;
    let dtype = port.const_dtype;
    if dtype == Dtype::Bool {
        let mut values: Vec<bool> = port
            .const_data
            .iter()
            .take(count)
            .map(|&b| b != 0)
            .collect();
        values.resize(count, false);
        return Value::Bool(values);
    }
    decode_wire(&port.const_data, dtype, count).unwrap_or_else(|| Value::zeros(dtype, count))
}

fn rebuild_stage_indexes(package: &LaunchPackage) -> Vec<StagePlan> {
    let values_len = package.values.len() as u32;
    let mut plans = Vec::with_capacity(package.stages.len());

    for (stage_index, stage) in package.stages.iter().enumerate() {
        let mut op_by_result = HashMap::new();
        let mut producer: HashMap<u32, usize> = HashMap::new();
        for (op_idx, op) in stage.ops.iter().enumerate() {
            op_by_result.insert(op.result_id, op_idx);
            for r in 0..op.result_count {
                producer.insert(op.result_id + u32::from(r), op_idx);
            }
        }

        let mut ids: BTreeSet<u32> = BTreeSet::new();
        let mark = |value: u32, ids: &mut BTreeSet<u32>| {
            let mut stack = vec![value];
            while let Some(v) = stack.pop() {
                if v >= values_len {
                    continue;
                }
                if let Some(&op_idx) = producer.get(&v) {
                    let op = &stage.ops[op_idx];
                    ids.insert(op.result_id);
                    for &arg in &op.args {
                        stack.push(arg);
                    }
                } else {
                    ids.insert(v);
                }
            }
        };

        for op in &stage.ops {
            ids.insert(op.result_id);
            for arg in op.reads() {
                mark(arg, &mut ids);
            }
        }
        for put in &stage.puts {
            mark(put.value, &mut ids);
        }
        // The stage's own takes and reads: another stage taking or reading
        // the same channel (a sampler's prologue and epilogue on its latent)
        // roots a value of its own, which this stage neither stages nor
        // resolves.
        for (v, root) in package.values.iter().enumerate() {
            let taken =
                root.source == ValueOrigin::ChannelTake && stage.takes.contains(&root.channel);
            let peeked =
                root.source == ValueOrigin::ChannelRead && stage.reads.contains(&root.channel);
            let own = matches!(package.plan_local(v as u32), Some((at, _)) if at == stage_index);
            if (taken || peeked) && own {
                ids.insert(v as u32);
            }
        }

        plans.push(StagePlan {
            stage_index,
            value_ids: ids.into_iter().collect(),
            op_by_result,
            ops: Vec::new(),
        });
    }
    plans
}

pub fn classify_exec_plan(plan: &mut ExecPlan) {
    plan.executable = true;
    plan.reject_reason = None;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundaries {
    pub kernel_calls: &'static [&'static str],

    pub sink_calls: &'static [&'static str],
}

impl Boundaries {
    pub const METAL: Self = Self {
        kernel_calls: &["metal.identity"],
        sink_calls: &["metal.discard", "lora"],
    };

    pub const CUDA: Self = Self {
        kernel_calls: &[],
        sink_calls: &["lora", "attn_page_mask"],
    };

    fn admits(self, code: u8, name: &str) -> bool {
        let vocabulary = if code == tags::KERNEL_CALL {
            self.kernel_calls
        } else {
            self.sink_calls
        };
        vocabulary.contains(&name)
    }

    fn describe(self) -> String {
        let mut all: Vec<&str> = self.kernel_calls.to_vec();
        all.extend_from_slice(self.sink_calls);
        all.join(", ")
    }
}

pub fn adopt_launch_package(package: LaunchPackage) -> Result<ExecPlan> {
    adopt_launch_package_with(package, Boundaries::METAL)
}

pub fn adopt_launch_package_with(
    package: LaunchPackage,
    boundaries: Boundaries,
) -> Result<ExecPlan> {
    if package.plans.len() != package.stages.len() {
        return Err(Error {
            message: "launch package plan/stage count mismatch".to_owned(),
        });
    }

    let stages = rebuild_stage_indexes(&package);
    let const_ports = package
        .ports
        .iter()
        .filter(|p| p.is_const)
        .map(|p| ConstPortValue {
            port: p.port,
            value: const_port_value(p),
        })
        .collect();

    let mut plan = ExecPlan {
        package,
        stages,
        const_ports,
        types: Vec::new(),
        executable: false,
        reject_reason: None,
    };
    classify_exec_plan(&mut plan);
    match interpreted(&plan.package) {
        Ok((ops, types)) => {
            for (stage, ops) in plan.stages.iter_mut().zip(ops) {
                stage.ops = ops;
            }
            plan.types = types;
        }
        Err(why) => {
            plan.executable = false;
            plan.reject_reason = Some(why);
        }
    }

    for stage in &plan.package.stages {
        for op in &stage.ops {
            let boundary = op.tag == tags::KERNEL_CALL || op.tag == tags::SINK_CALL;
            if !boundary {
                continue;
            }
            let name = plan
                .package
                .names
                .get(op.name_index as usize)
                .map_or("<unnamed>", String::as_str);
            let named = boundaries.admits(op.tag, name);

            let shaped = op.tag != tags::KERNEL_CALL || op.args.len() == 1;
            if !(named && shaped) {
                plan.executable = false;
                plan.reject_reason = Some(format!(
                    "program requests the semantic library boundary `{name}`, \
                     which this backend does not implement (it has: {})",
                    boundaries.describe()
                ));
            }
        }
    }

    Ok(plan)
}

/// Each stage's ops as the interpreter evaluates them, and every value's
/// type: what eta-compiler's `eval_op` reads. A launch op or value type the
/// wire does not decode is named.
fn interpreted(
    package: &LaunchPackage,
) -> std::result::Result<(Vec<Vec<Op>>, Vec<ValueType>), String> {
    let ops = package
        .stages
        .iter()
        .enumerate()
        .map(|(at, stage)| {
            stage
                .ops
                .iter()
                .map(|op| {
                    op.to_op().ok_or_else(|| {
                        format!(
                            "stage {at}: launch op `{}` (value {}) does not decode to an op",
                            eta_ir::op::spec(op.tag).map_or("?", |row| row.name),
                            op.result_id
                        )
                    })
                })
                .collect()
        })
        .collect::<std::result::Result<_, String>>()?;
    let types = package
        .values
        .iter()
        .enumerate()
        .map(|(id, value)| {
            Shape::new(&value.shape)
                .map(|shape| ValueType::new(shape, value.dtype))
                .ok_or_else(|| format!("value {id}'s shape {:?} is not a shape", value.shape))
        })
        .collect::<std::result::Result<_, String>>()?;
    Ok((ops, types))
}
