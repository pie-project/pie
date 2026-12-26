use std::collections::BTreeMap;

use eta_ir::registry::Stage;
use eta_ir::validate::Direction;

use eta_compiler::codegen::launch::{LaunchValue, ValueOrigin};
use eta_compiler::eval::interp::{Evaled, eval_op};

use super::channel::InterpInstance;
use super::plan::{ExecPlan, StagePlan, port_consumes};
use super::value::Value;
use crate::{Error, Result, shape_numel};

#[derive(Clone, Copy, Debug)]
pub struct PassInputs<'a> {
    /// What each output reads as, by its name and the lane reading it.
    pub outputs: &'a [(String, u32, Value)],
}

impl PassInputs<'_> {
    #[must_use]
    pub fn none() -> Self {
        PassInputs { outputs: &[] }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    Committed,

    Blocked(u32),

    Faulted(String),
}

struct Overlay {
    pending: BTreeMap<u32, Value>,

    taken: Vec<bool>,

    put: Vec<bool>,
}

impl Overlay {
    fn new(channels: usize) -> Overlay {
        Overlay {
            pending: BTreeMap::new(),
            taken: vec![false; channels],
            put: vec![false; channels],
        }
    }

    fn resolve(&self, inst: &InterpInstance, chan: u32) -> Value {
        if let Some(v) = self.pending.get(&chan) {
            return v.clone();
        }
        inst.channels[chan as usize].current()
    }

    fn take(&mut self, inst: &InterpInstance, chan: u32) -> Value {
        self.taken[chan as usize] = true;
        self.resolve(inst, chan)
    }
}

/// The first `numel` values lane `lane` reads of output `name`.
fn bind_output(root: &LaunchValue, inputs: &PassInputs) -> Result<Value> {
    let name = root.output.as_deref().unwrap_or("");
    let unbound = |why: &str| Error {
        message: format!("output `{name}` of lane {}: {why}", root.lane),
    };
    let (_, _, value) = inputs
        .outputs
        .iter()
        .find(|(named, lane, _)| named == name && *lane == root.lane)
        .ok_or_else(|| unbound("unbound"))?;
    let want = shape_numel(&root.shape).max(1) as usize;
    match value {
        Value::F32(values) if values.len() >= want => Ok(Value::F32(values[..want].to_vec())),
        Value::I32(values) if values.len() >= want => Ok(Value::I32(values[..want].to_vec())),
        _ => Err(unbound("holds fewer values than the program reads")),
    }
}

pub trait StageRunner {
    fn run(
        &mut self,
        plan: &ExecPlan,
        sp: &StagePlan,
        roots: &[u32],
        wanted: &[u32],
        vals: &mut [Value],
    ) -> Result<()>;

    /// Whether the runner binds the output `root` reads itself.
    fn binds(&self, _root: &LaunchValue) -> bool {
        false
    }

    /// Whether the runner keeps `channel`'s cell itself between fires: a
    /// take of it hands the runner an empty value rather than the ring's
    /// cell, and a put of an empty value leaves the ring's bytes as they are.
    fn keeps(&self, _channel: u32) -> bool {
        false
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Interpreted;

impl StageRunner for Interpreted {
    fn run(
        &mut self,
        plan: &ExecPlan,
        sp: &StagePlan,
        _roots: &[u32],
        _wanted: &[u32],
        vals: &mut [Value],
    ) -> Result<()> {
        let no_outputs = eta_compiler::eval::interp::PassInputs::default();
        let ty_of = |id: u32| plan.types[id as usize];
        for &id in &sp.value_ids {
            let Some(&op_idx) = sp.op_by_result.get(&id) else {
                continue;
            };
            let Some(op) = sp.ops.get(op_idx) else {
                return Err(Error {
                    message: format!(
                        "value {id}'s op is not one the interpreter evaluates (the plan is \
                         not executable)"
                    ),
                });
            };
            // A stage's ops read their outputs, constants and channels as
            // roots and put through the stage's puts: what is left is
            // compute, the plane's kernel boundary and its sinks.
            let evaled =
                eval_op(op, vals, &ty_of, &no_outputs, &plan.package.names).map_err(|fault| {
                    Error {
                        message: fault.to_string(),
                    }
                })?;
            let result = id as usize;
            match evaled {
                Evaled::One(value) => vals[result] = value,
                Evaled::Two(first, second) => {
                    vals[result] = first;
                    vals[result + 1] = second;
                }
                // The one kernel a plan admits (`Boundaries`) is the
                // identity over its one argument.
                Evaled::Kernel { args, .. } => match args[..] {
                    [arg] => vals[result] = vals[arg as usize].clone(),
                    _ => {
                        return Err(Error {
                            message: format!("value {id}: the identity boundary takes one value"),
                        });
                    }
                },
                Evaled::Sink { .. } => {}
                Evaled::Chan(_) => {
                    return Err(Error {
                        message: format!("value {id}: a channel op among a stage's ops"),
                    });
                }
            }
        }
        Ok(())
    }
}

fn exec_stage(
    inst: &InterpInstance,
    plan: &ExecPlan,
    sp: &StagePlan,
    inputs: &PassInputs,
    overlay: &mut Overlay,
    vals: &mut [Value],
    runner: &mut dyn StageRunner,
) -> Result<()> {
    let roots = prepare_stage(
        inst,
        plan,
        sp,
        inputs,
        overlay,
        vals,
        &|root| match root.source {
            ValueOrigin::ChannelTake | ValueOrigin::ChannelRead => runner.keeps(root.channel),
            ValueOrigin::Output => runner.binds(root),
            _ => false,
        },
    )?;
    let wanted = wanted_of(plan, sp);
    runner.run(plan, sp, &roots, &wanted, vals)?;
    finish_stage(plan, sp, overlay, vals);
    Ok(())
}

/// Resolves the stage's roots into `vals` (constants, channel reads and
/// takes through the overlay, intrinsics from `inputs`; a root the runner
/// `held` itself is left empty) and returns their ids.
fn prepare_stage(
    inst: &InterpInstance,
    plan: &ExecPlan,
    sp: &StagePlan,
    inputs: &PassInputs,
    overlay: &mut Overlay,
    vals: &mut [Value],
    held: &dyn Fn(&LaunchValue) -> bool,
) -> Result<Vec<u32>> {
    let mut roots = Vec::new();
    for &id in &sp.value_ids {
        if sp.op_by_result.contains_key(&id) {
            continue;
        }
        let root = &plan.package.values[id as usize];
        let cell = match root.source {
            ValueOrigin::Const => const_root_value(root),
            ValueOrigin::ChannelTake if held(root) => {
                overlay.taken[root.channel as usize] = true;
                Value::F32(Vec::new())
            }
            ValueOrigin::ChannelTake => overlay.take(inst, root.channel),
            // A read of a cell the runner keeps on the device is the
            // runner's to restore, as a take of one is: the host ring holds
            // no cell a pass put there.
            ValueOrigin::ChannelRead if held(root) => Value::F32(Vec::new()),
            ValueOrigin::ChannelRead => overlay.resolve(inst, root.channel),
            ValueOrigin::Output if held(root) => Value::F32(Vec::new()),
            ValueOrigin::Output => bind_output(root, inputs)?,
            ValueOrigin::OpResult => {
                return Err(Error {
                    message: "unresolved value root (output/host input) reached execution"
                        .to_owned(),
                });
            }
        };
        vals[id as usize] = cell;
        roots.push(id);
    }
    Ok(roots)
}

fn wanted_of(plan: &ExecPlan, sp: &StagePlan) -> Vec<u32> {
    plan.package.stages[sp.stage_index]
        .puts
        .iter()
        .map(|put| put.value)
        .collect()
}

/// Records the stage's puts in the overlay (they land at commit).
fn finish_stage(plan: &ExecPlan, sp: &StagePlan, overlay: &mut Overlay, vals: &[Value]) {
    for put in &plan.package.stages[sp.stage_index].puts {
        overlay
            .pending
            .insert(put.channel, vals[put.value as usize].clone());
        overlay.put[put.channel as usize] = true;
    }
}

fn const_root_value(root: &LaunchValue) -> Value {
    match root.dtype {
        eta_ir::Dtype::I32 => Value::I32(vec![root.literal_bits as i32]),
        eta_ir::Dtype::U32 => Value::U32(vec![root.literal_bits]),
        eta_ir::Dtype::Bool => Value::Bool(vec![root.literal_bits != 0]),
        eta_ir::Dtype::F32 => Value::F32(vec![f32::from_bits(root.literal_bits)]),
        // No literal is bf16 (`eta_ir::types`): a constant is an f32.
        other => crate::value::no_lane(other),
    }
}

#[must_use]
pub fn step(inst: &mut InterpInstance, plan: &ExecPlan, inputs: &PassInputs) -> StepOutcome {
    if plan.prologue_runs() {
        let outcome = step_with(inst, plan, inputs, &mut Interpreted, Stage::Prologue);
        if outcome != StepOutcome::Committed {
            return outcome;
        }
    }
    step_with(inst, plan, inputs, &mut Interpreted, Stage::Epilogue)
}

/// The stages that run at `at`, gated and committed on their own.
#[must_use]
pub fn step_with(
    inst: &mut InterpInstance,
    plan: &ExecPlan,
    inputs: &PassInputs,
    runner: &mut dyn StageRunner,
    at: Stage,
) -> StepOutcome {
    if inst.poisoned {
        return StepOutcome::Faulted("instance is poisoned".to_string());
    }
    if let Some(channel) = blocked(inst, plan, at) {
        return StepOutcome::Blocked(channel);
    }

    let mut overlay = Overlay::new(inst.channels.len());
    let mut vals = vec![Value::F32(vec![]); plan.package.values.len()];

    if let Err(reason) = run_kind(
        inst,
        plan,
        Stage::Prologue,
        at,
        inputs,
        &mut overlay,
        &mut vals,
        runner,
    ) {
        inst.poisoned = true;
        return StepOutcome::Faulted(reason.to_string());
    }

    if at != Stage::Prologue {
        for port in &plan.package.ports {
            if port.is_const {
                continue;
            }
            if port_consumes(port.port) {
                let _ = overlay.take(inst, port.channel);
            }
        }
    }

    if let Err(reason) = run_kind(
        inst,
        plan,
        Stage::Epilogue,
        at,
        inputs,
        &mut overlay,
        &mut vals,
        runner,
    ) {
        inst.poisoned = true;
        return StepOutcome::Faulted(reason.to_string());
    }

    commit(inst, &overlay)
}

fn blocked(inst: &InterpInstance, plan: &ExecPlan, at: Stage) -> Option<u32> {
    inst.channels
        .iter()
        .enumerate()
        .find_map(|(channel, ring)| {
            let ready = match plan.readiness(channel as u32, at) {
                Some(Direction::NeedsFull) => !ring.is_empty(),
                Some(Direction::NeedsEmpty) => !ring.is_full(),
                None => true,
            };
            (!ready).then_some(channel as u32)
        })
}

#[allow(clippy::too_many_arguments)]
fn run_kind(
    inst: &InterpInstance,
    plan: &ExecPlan,
    kind: Stage,
    at: Stage,
    inputs: &PassInputs,
    overlay: &mut Overlay,
    vals: &mut [Value],
    runner: &mut dyn StageRunner,
) -> Result<()> {
    for sp in &plan.stages {
        if plan.package.stages[sp.stage_index].stage != kind || !plan.runs_at(sp.stage_index, at) {
            continue;
        }
        exec_stage(inst, plan, sp, inputs, overlay, vals, runner)?;
    }
    Ok(())
}

fn commit(inst: &mut InterpInstance, overlay: &Overlay) -> StepOutcome {
    match stage_commit(inst, overlay) {
        Ok(words) => apply_commit(inst, overlay, &words),
        Err(outcome) => outcome,
    }
}

/// Each channel's head and tail as the step read them, and as it leaves them.
struct CommitWords {
    old_heads: Vec<u64>,
    old_tails: Vec<u64>,
    new_heads: Vec<u64>,
    new_tails: Vec<u64>,
}

fn stage_commit(
    inst: &mut InterpInstance,
    overlay: &Overlay,
) -> std::result::Result<CommitWords, StepOutcome> {
    let n = inst.channels.len();
    let mut words = CommitWords {
        old_heads: vec![0u64; n],
        old_tails: vec![0u64; n],
        new_heads: vec![0u64; n],
        new_tails: vec![0u64; n],
    };

    for (ci, ring) in inst.channels.iter().enumerate() {
        let head = ring.head();
        let tail = ring.tail();
        if tail < head {
            inst.poisoned = true;
            return Err(StepOutcome::Faulted(format!(
                "channel {ci}: tail precedes head at commit"
            )));
        }
        let mut next_head = head;
        let mut next_tail = tail;
        let mut used = tail - head;
        if overlay.taken[ci] && used != 0 {
            next_head += 1;
            used -= 1;
        }
        if overlay.put[ci] {
            if used >= ring.capacity() as u64 {
                inst.poisoned = true;
                return Err(StepOutcome::Faulted(format!(
                    "channel {ci}: put overflows capacity {} at commit",
                    ring.capacity()
                )));
            }
            next_tail += 1;
        }
        words.old_heads[ci] = head;
        words.old_tails[ci] = tail;
        words.new_heads[ci] = next_head;
        words.new_tails[ci] = next_tail;
    }
    Ok(words)
}

/// Writes only the words this step moved: the host takes a reader ring's
/// head and puts a writer ring's tail while a step runs, so storing a word
/// the step merely read would undo the host's move.
fn apply_commit(inst: &InterpInstance, overlay: &Overlay, words: &CommitWords) -> StepOutcome {
    for (ci, ring) in inst.channels.iter().enumerate() {
        if overlay.put[ci] {
            ring.encode_sequence(words.old_tails[ci], &overlay.pending[&(ci as u32)]);
        }
    }
    for (ci, ring) in inst.channels.iter().enumerate() {
        if words.new_heads[ci] != words.old_heads[ci] {
            ring.store_head(words.new_heads[ci]);
        }
        if words.new_tails[ci] != words.old_tails[ci] {
            ring.store_tail(words.new_tails[ci]);
        }
    }

    StepOutcome::Committed
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
    use eta_ir::op::Op;
    use eta_ir::registry::{EngineCaps, Stage};
    use eta_ir::types::{Dtype, Shape};

    use super::*;
    use crate::channel::ChannelState;
    use crate::{HostOp, Value, adopt_launch_package, host_put, host_take, make_host_instance};

    /// A program whose prologue takes (or reads) the channel its epilogue
    /// takes: each stage's ids are its own values only, and over three
    /// steps each take consumes one cell once, the prologue's the first of
    /// a step and the epilogue's the next (a read the step's first, left
    /// for the epilogue's take).
    #[test]
    fn stages_on_one_channel_root_their_own_values_and_take_each_cell_once() {
        for reads in [false, true] {
            let decl = |host_role: HostRole| ChannelDecl {
                shape: Shape::vector(1),
                dtype: ChanDType::Concrete(Dtype::F32),
                capacity: 4,
                host_role,
                seeded: false,
            };
            let first = if reads {
                Op::ChanRead(0)
            } else {
                Op::ChanTake(0)
            };
            let container = TraceContainer {
                names: Vec::new(),
                channels: vec![
                    decl(HostRole::Writer),
                    decl(HostRole::Reader),
                    decl(HostRole::Reader),
                ],
                ports: Vec::new(),
                stages: vec![
                    StageProgram {
                        stage: Stage::Prologue,
                        ops: vec![first, Op::ChanPut { chan: 1, value: 0 }],
                    },
                    StageProgram {
                        stage: Stage::Epilogue,
                        ops: vec![
                            Op::ChanTake(0),
                            Op::Neg(0),
                            Op::ChanPut { chan: 2, value: 1 },
                        ],
                    },
                ],
                externs: Vec::new(),
                inputs: Vec::new(),
            };
            let bound = eta_ir::validate::bind(container, vec![Vec::new()], EngineCaps::default())
                .expect("the stages bind");
            let stages = eta_compiler::plan::compile_bound(&bound);
            let plan = adopt_launch_package(eta_compiler::codegen::launch::build(&bound, &stages))
                .expect("the package adopts");
            assert!(plan.executable, "{:?}", plan.reject_reason);
            // Global 0 the prologue's take or read, 1 the epilogue's take, 2
            // its negation.
            let ids: Vec<&[u32]> = plan
                .stages
                .iter()
                .map(|sp| sp.value_ids.as_slice())
                .collect();
            assert_eq!(
                ids,
                [&[0][..], &[1, 2][..]],
                "reads {reads}: each stage's own"
            );
            for sp in &plan.stages {
                for &id in &sp.value_ids {
                    assert_eq!(
                        plan.package.plan_local(id).map(|(at, _)| at),
                        Some(sp.stage_index),
                        "reads {reads}: value {id} is stage {}'s",
                        sp.stage_index
                    );
                }
            }
            let mut inst = make_host_instance(&plan, &BTreeMap::new(), &BTreeMap::new());
            for k in 0..3u8 {
                let cells = if reads { 1 } else { 2 };
                for c in 0..cells {
                    let cell = Value::F32(vec![f32::from(10 * k + c)]);
                    assert_eq!(host_put(&inst, &plan, 0, &cell), HostOp::Ok);
                }
                assert_eq!(
                    step(&mut inst, &plan, &PassInputs::none()),
                    StepOutcome::Committed,
                    "reads {reads}, step {k}"
                );
                let (_, prologue) = host_take(&inst, &plan, 1);
                let (_, epilogue) = host_take(&inst, &plan, 2);
                let taken = f32::from(10 * k + u8::from(!reads));
                assert_eq!(
                    (prologue, epilogue),
                    (
                        Some(Value::F32(vec![f32::from(10 * k)])),
                        Some(Value::F32(vec![-taken]))
                    ),
                    "reads {reads}, step {k}: each cell once"
                );
                assert_eq!(
                    host_take(&inst, &plan, 1).1,
                    None,
                    "reads {reads}, step {k}: one cell put a step"
                );
            }
        }
    }

    /// Integers scan in their own dtype, wrapping, through the plane's
    /// interpreter (eta-compiler's `eval_op`): an i32 cumsum past
    /// `i32::MAX` and a u32 cumprod past `u32::MAX` wrap, and each comes
    /// back in its dtype, not as f32.
    #[test]
    fn an_integer_scan_wraps_in_its_dtype() {
        let decl = |dtype: Dtype, host_role: HostRole| ChannelDecl {
            shape: Shape::matrix(1, 4),
            dtype: ChanDType::Concrete(dtype),
            capacity: 1,
            host_role,
            seeded: false,
        };
        let container = TraceContainer {
            names: Vec::new(),
            channels: vec![
                decl(Dtype::I32, HostRole::Writer),
                decl(Dtype::I32, HostRole::Reader),
                decl(Dtype::U32, HostRole::Writer),
                decl(Dtype::U32, HostRole::Reader),
            ],
            ports: Vec::new(),
            stages: vec![StageProgram {
                stage: Stage::Epilogue,
                ops: vec![
                    Op::ChanTake(0),
                    Op::CumSum(0),
                    Op::ChanPut { chan: 1, value: 1 },
                    Op::ChanTake(2),
                    Op::CumProd(2),
                    Op::ChanPut { chan: 3, value: 3 },
                ],
            }],
            externs: Vec::new(),
            inputs: Vec::new(),
        };
        let bound = eta_ir::validate::bind(container, vec![Vec::new()], EngineCaps::default())
            .expect("the scans bind");
        let stages = eta_compiler::plan::compile_bound(&bound);
        let plan = adopt_launch_package(eta_compiler::codegen::launch::build(&bound, &stages))
            .expect("the package adopts");
        assert!(plan.executable, "{:?}", plan.reject_reason);
        let mut inst = make_host_instance(&plan, &BTreeMap::new(), &BTreeMap::new());

        let ints = [i32::MAX, 1, -5, 7];
        let words = [0x1_0000u32, 0x1_0000, 3, 2];
        assert_eq!(
            host_put(&inst, &plan, 0, &Value::I32(ints.to_vec())),
            HostOp::Ok
        );
        assert_eq!(
            host_put(&inst, &plan, 2, &Value::U32(words.to_vec())),
            HostOp::Ok
        );
        assert_eq!(
            step(&mut inst, &plan, &PassInputs::none()),
            StepOutcome::Committed
        );

        let mut sum = 0i32;
        let sums: Vec<i32> = ints
            .iter()
            .map(|&x| {
                sum = sum.wrapping_add(x);
                sum
            })
            .collect();
        let mut product = 1u32;
        let products: Vec<u32> = words
            .iter()
            .map(|&x| {
                product = product.wrapping_mul(x);
                product
            })
            .collect();
        assert_eq!(
            host_take(&inst, &plan, 1),
            (HostOp::Ok, Some(Value::I32(sums)))
        );
        assert_eq!(
            host_take(&inst, &plan, 3),
            (HostOp::Ok, Some(Value::U32(products)))
        );
    }

    #[test]
    fn a_host_take_during_a_step_survives_its_commit() {
        // The epilogue puts a token on a reader ring while the host takes the
        // one before it: the commit must not write back the head it read.
        let ring = Arc::new(ChannelState::host(eta_ir::Dtype::I32, 1, 4));
        assert!(ring.push(&Value::zeros(eta_ir::Dtype::I32, 1)));
        let mut inst = InterpInstance {
            channels: vec![Arc::clone(&ring)],
            poisoned: false,
        };
        let mut overlay = Overlay::new(1);
        overlay.put[0] = true;
        overlay
            .pending
            .insert(0, Value::zeros(eta_ir::Dtype::I32, 1));

        let Ok(words) = stage_commit(&mut inst, &overlay) else {
            panic!("the commit stages");
        };
        assert!(ring.pop().is_some(), "the host takes mid-step");
        assert!(matches!(
            apply_commit(&inst, &overlay, &words),
            StepOutcome::Committed
        ));
        assert_eq!((ring.head(), ring.tail()), (1, 2));
    }

    #[test]
    fn a_host_put_during_a_step_survives_its_commit() {
        // The step takes from a writer ring while the host puts the next cell.
        let ring = Arc::new(ChannelState::host(eta_ir::Dtype::I32, 1, 4));
        assert!(ring.push(&Value::zeros(eta_ir::Dtype::I32, 1)));
        let mut inst = InterpInstance {
            channels: vec![Arc::clone(&ring)],
            poisoned: false,
        };
        let mut overlay = Overlay::new(1);
        overlay.taken[0] = true;

        let Ok(words) = stage_commit(&mut inst, &overlay) else {
            panic!("the commit stages");
        };
        assert!(ring.push(&Value::zeros(eta_ir::Dtype::I32, 1)));
        assert!(matches!(
            apply_commit(&inst, &overlay, &words),
            StepOutcome::Committed
        ));
        assert_eq!((ring.head(), ring.tail()), (1, 2));
    }
}
