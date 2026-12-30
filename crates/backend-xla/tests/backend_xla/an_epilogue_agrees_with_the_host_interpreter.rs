//! Every guest stage the device runs answers what the host interpreter
//! (`eta_exec::step`) answers on the same inputs: bit for bit where the
//! interpreter is exact (integers, orderings, masks, argmax,
//! the uniform draw), within rounding for float math.
//!
//! Each program is stepped twice from the same seeds: once by the
//! interpreter over a host logits plane, once with every stage lowered to
//! StableHLO and run on the device against the same plane uploaded as the
//! fire's readout. A group of instances of one program also steps as one
//! batched executable and must answer, lane by lane, what each instance
//! answers alone.

use std::collections::BTreeMap;

use backend_xla::device::Device;
use backend_xla::guest::run::{Bound, Member, OnDevice, Stages, step_group};
use backend_xla::readout::{Kept, Plane, Seat};
use eta_compiler::plan::compile_bound;
use eta_exec::{ExecPlan, InterpInstance, PassInputs, StepOutcome, Value};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{EngineCaps, Stage};
use eta_ir::types::{Dtype, Literal, Predicate, RngKind, Shape};

// ------------------------------------------------------------------ builder

struct Program {
    ops: Vec<Op>,
    next: u32,
    channels: Vec<ChannelDecl>,
}

impl Program {
    fn new() -> Program {
        Program {
            ops: Vec::new(),
            next: 0,
            channels: Vec::new(),
        }
    }

    fn op(&mut self, op: Op) -> u32 {
        let id = self.next;
        self.next += op.result_count();
        self.ops.push(op);
        id
    }

    fn input(&mut self, shape: Shape, dtype: Dtype) -> (u32, u32) {
        let chan = self.channels.len() as u32;
        self.channels.push(ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(dtype),
            capacity: 1,
            host_role: HostRole::Writer,
            seeded: true,
        });
        (chan, self.op(Op::ChanTake(chan)))
    }

    fn output(&mut self, shape: Shape, dtype: Dtype, value: u32) -> u32 {
        let chan = self.channels.len() as u32;
        self.channels.push(ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(dtype),
            capacity: 2,
            host_role: HostRole::Reader,
            seeded: false,
        });
        self.op(Op::ChanPut { chan, value });
        chan
    }

    fn f(&mut self, x: f32) -> u32 {
        self.op(Op::Const(Literal::F32(x)))
    }

    fn container(self) -> TraceContainer {
        TraceContainer {
            names: vec!["logits".to_string()],
            channels: self.channels,
            ports: Vec::new(),
            stages: vec![StageProgram {
                stage: Stage::Epilogue,
                ops: self.ops,
            }],
            externs: Vec::new(),
            inputs: Vec::new(),
        }
    }
}

fn plan_of(container: TraceContainer, vocab: u32) -> ExecPlan {
    plan_over(container, vocab, 1)
}

/// The program bound over `lanes` lanes, each returning its logits.
fn plan_over(container: TraceContainer, vocab: u32, lanes: usize) -> ExecPlan {
    let logits = eta_ir::registry::OutputDecl {
        name: "logits".to_string(),
        axis: eta_ir::registry::Axis::Row,
        width: vocab,
        dtype: eta_ir::types::Dtype::F32,
        layers: 0,
        readout: true,
    };
    let bound = eta_ir::validate::bind(
        container,
        vec![vec![logits]; lanes],
        EngineCaps {
            lora: true,
            attn_page_mask: true,
        },
    )
    .expect("the program binds");
    let stages = compile_bound(&bound);
    let launch = eta_compiler::codegen::launch::build(&bound, &stages);
    let plan = eta_exec::adopt_launch_package(launch).expect("the package adopts");
    assert!(plan.executable, "{:?}", plan.reject_reason);
    if let Err(why) = backend_xla::guest::admits(&plan.package) {
        panic!("the program has no device form: {why}");
    }
    plan
}

fn key_of(plan: &ExecPlan) -> [u8; 32] {
    *blake3::hash(format!("{:?}", plan.package).as_bytes()).as_bytes()
}

fn instance(plan: &ExecPlan, seeds: &[(u32, Value)]) -> InterpInstance {
    let seeds: BTreeMap<u32, Value> = seeds.iter().cloned().collect();
    eta_exec::make_host_instance(plan, &BTreeMap::new(), &seeds)
}

fn take_all(plan: &ExecPlan, inst: &InterpInstance, channels: &[u32]) -> Vec<Value> {
    channels
        .iter()
        .map(|&c| match eta_exec::host_take(inst, plan, c) {
            (eta_exec::HostOp::Ok, Some(v)) => v,
            other => panic!("channel {c} holds nothing: {other:?}"),
        })
        .collect()
}

/// The interpreter's answer for one lane reading `logits` (`rows` rows).
fn host(
    plan: &ExecPlan,
    seeds: &[(u32, Value)],
    logits: &[f32],
    _rows: u32,
    channels: &[u32],
) -> Vec<Value> {
    let mut inst = instance(plan, seeds);
    let outputs: Vec<(String, u32, Value)> = if logits.is_empty() {
        Vec::new()
    } else {
        vec![("logits".to_string(), 0, Value::F32(logits.to_vec()))]
    };
    let inputs = PassInputs { outputs: &outputs };
    let outcome = eta_exec::step(&mut inst, plan, &inputs);
    assert_eq!(outcome, StepOutcome::Committed, "the interpreter commits");
    take_all(plan, &inst, channels)
}

struct Dev {
    device: Device,
    _lock: backend_xla::bench::DeviceLock,
}

fn device() -> Option<Dev> {
    if std::env::var_os("PIE_XLA_PLUGIN").is_none()
        && std::env::var_os("TPU_LIBRARY_PATH").is_none()
    {
        backend_xla::bench::skipped("none is named");
        return None;
    }
    let lock = backend_xla::bench::lock_device();
    match Device::open(None, 0) {
        Ok(device) => Some(Dev {
            device,
            _lock: lock,
        }),
        Err(e) => {
            backend_xla::bench::skipped(&e.to_string());
            None
        }
    }
}

fn kept(device: &Device, plane: &[f32], rows: u32, layout: Vec<(u32, u32)>) -> Kept {
    let width = plane.len() as u32 / rows.max(1);
    let bytes: Vec<u8> = plane.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buffer = device
        .upload(Dtype::F32, rows, width, &bytes)
        .expect("the plane uploads");
    let plane = Plane::new(
        "logits".to_string(),
        poem_ir::InputAxis::Row,
        true,
        std::sync::Arc::new(buffer),
        rows,
        width,
        0,
        Dtype::F32,
    );
    Kept {
        planes: vec![plane],
        seats: (layout.iter())
            .map(|&(first, count)| vec![Some(Seat { first, count })])
            .collect(),
        readback: vec![None; layout.len()],
        pixels: (String::new(), Vec::new()),
        host: Vec::new(),
    }
}

/// Where the program reads its outputs for the fire's lane `lane`,
/// attached over that one lane.
fn bound(plan: &ExecPlan, kept: &Kept, lane: usize) -> Vec<Bound> {
    backend_xla::guest::run::bound(plan, Some(kept), lane as u32, 1)
        .expect("the program reads its own lane")
        .expect("the lane binds")
}

/// The device's answer for one lane reading its outputs where `bound` says.
fn on_device(
    device: &Device,
    stages: &mut Stages,
    plan: &ExecPlan,
    seeds: &[(u32, Value)],
    kept: Option<&Kept>,
    bound: Vec<Bound>,
    channels: &[u32],
) -> Vec<Value> {
    let mut inst = instance(plan, seeds);
    let mut runner = OnDevice::new(device, stages, key_of(plan), kept, bound);
    let outcome = eta_exec::step_with(
        &mut inst,
        plan,
        &PassInputs::none(),
        &mut runner,
        eta_ir::registry::Stage::Epilogue,
    );
    assert_eq!(outcome, StepOutcome::Committed, "the device pass commits");
    assert!(runner.ran() > 0, "a stage ran on the device");
    take_all(plan, &inst, channels)
}

fn close(got: &Value, want: &Value, tol: f32, what: &str) {
    match (got, want) {
        (Value::F32(g), Value::F32(w)) => {
            assert_eq!(g.len(), w.len(), "{what}: lengths");
            for (i, (x, y)) in g.iter().zip(w).enumerate() {
                let same = (x.is_nan() && y.is_nan()) || x == y;
                assert!(
                    same || (x - y).abs() <= tol * (1.0 + y.abs()),
                    "{what}[{i}]: device {x} vs interpreter {y}"
                );
            }
        }
        _ => panic!("{what}: {got:?} vs {want:?} are not both f32"),
    }
}

fn exact(got: &Value, want: &Value, what: &str) {
    if let (Value::F32(g), Value::F32(w)) = (got, want) {
        let gb: Vec<u32> = g.iter().map(|x| x.to_bits()).collect();
        let wb: Vec<u32> = w.iter().map(|x| x.to_bits()).collect();
        assert_eq!(gb, wb, "{what}: bits");
        return;
    }
    assert_eq!(got, want, "{what}");
}

fn noise(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 11) as f64 / (1u64 << 53) as f64) as f32;
            lo + (hi - lo) * u
        })
        .collect()
}

fn logits_plane(rows: u32, vocab: u32, seed: u64) -> Vec<f32> {
    let mut plane = noise(seed, (rows * vocab) as usize, -4.0, 4.0);
    for row in 0..rows as usize {
        for c in 0..vocab as usize {
            plane[row * vocab as usize + c] += (c % 7) as f32 * 0.01;
        }
        plane[row * vocab as usize + (row * 97 + 5) % vocab as usize] = 9.0 + row as f32;
    }
    plane
}

// --------------------------------------------------------------- programs

const VOCAB: u32 = 4096;

/// The compat sampler over one row: penalties over a carried histogram, a
/// grammar mask (bools and packed words), temperature, top-k, top-p and a
/// keyed Gumbel draw; plus the greedy token and the next histogram.
fn sampler(vocab: u32) -> (TraceContainer, Vec<u32>, [u32; 5]) {
    let v = Shape::vector(vocab);
    let mut p = Program::new();
    let (c_rng, r) = p.input(Shape::vector(2), Dtype::U32);
    let (c_counts, counts) = p.input(v, Dtype::F32);
    let (c_present, present) = p.input(v, Dtype::F32);
    let (c_mask, mask) = p.input(v, Dtype::Bool);
    let (c_words, words) = p.input(Shape::vector(vocab.div_ceil(32)), Dtype::U32);
    let raw = p.op(Op::Output {
        index: 0,
        lane: 0,
        shape: Shape::matrix(1, vocab),
        dtype: Dtype::F32,
    });
    let logits = p.op(Op::Reshape {
        value: raw,
        shape: v,
    });
    let zero = p.f(0.0);
    let zb = p.op(Op::Broadcast {
        value: zero,
        shape: v,
    });
    let seen_out = p.op(Op::Gt(counts, zb));
    let half = p.f(0.5);
    let hb = p.op(Op::Broadcast {
        value: half,
        shape: v,
    });
    let seen_prompt = p.op(Op::Gt(present, hb));
    let seen = p.op(Op::Or(seen_out, seen_prompt));
    let rp = p.f(1.3);
    let rpb = p.op(Op::Broadcast {
        value: rp,
        shape: v,
    });
    let positive = p.op(Op::Gt(logits, zb));
    let shrunk = p.op(Op::Div(logits, rpb));
    let grown = p.op(Op::Mul(logits, rpb));
    let rep = p.op(Op::Select {
        cond: positive,
        a: shrunk,
        b: grown,
    });
    let logits = p.op(Op::Select {
        cond: seen,
        a: rep,
        b: logits,
    });
    let fp = p.f(0.2);
    let fpb = p.op(Op::Broadcast {
        value: fp,
        shape: v,
    });
    let freq = p.op(Op::Mul(fpb, counts));
    let logits = p.op(Op::Sub(logits, freq));
    let pp = p.f(0.4);
    let ppb = p.op(Op::Broadcast {
        value: pp,
        shape: v,
    });
    let so = p.op(Op::Cast {
        value: seen_out,
        dtype: Dtype::F32,
    });
    let pres = p.op(Op::Mul(ppb, so));
    let logits = p.op(Op::Sub(logits, pres));
    let ninf = p.f(f32::NEG_INFINITY);
    let logits = p.op(Op::Select {
        cond: mask,
        a: logits,
        b: ninf,
    });
    let logits = p.op(Op::MaskApply {
        logits,
        mask: words,
    });
    let greedy = p.op(Op::ReduceArgmax(logits));
    let temp = p.f(0.7);
    let scaled = p.op(Op::Div(logits, temp));
    let m = p.op(Op::ReduceMax(scaled));
    let mb = p.op(Op::Broadcast { value: m, shape: v });
    let c = p.op(Op::Sub(scaled, mb));
    let e = p.op(Op::Exp(c));
    let s = p.op(Op::ReduceSum(e));
    let sb = p.op(Op::Broadcast { value: s, shape: v });
    let probs = p.op(Op::Div(e, sb));
    let k = p.op(Op::Const(Literal::U32(40)));
    let keep_k = p.op(Op::PivotThreshold {
        input: probs,
        predicate: Predicate::RankLe(k),
    });
    let top_p = p.f(0.9);
    let keep_p = p.op(Op::PivotThreshold {
        input: probs,
        predicate: Predicate::CummassLe(top_p),
    });
    let keep = p.op(Op::And(keep_k, keep_p));
    let truncated = p.op(Op::Select {
        cond: keep,
        a: scaled,
        b: ninf,
    });
    let drawn = p.op(Op::RngKeyed {
        state: r,
        shape: v,
        kind: RngKind::Gumbel,
    });
    let perturbed = p.op(Op::Add(truncated, drawn));
    let token = p.op(Op::ReduceArgmax(perturbed));
    let token1 = p.op(Op::Reshape {
        value: token,
        shape: Shape::vector(1),
    });
    let greedy1 = p.op(Op::Reshape {
        value: greedy,
        shape: Shape::vector(1),
    });
    let one = p.f(1.0);
    let next = p.op(Op::ScatterAdd {
        base: counts,
        idx: token,
        vals: one,
    });
    let step = p.op(Op::Iota { len: 2 });
    let r_next = p.op(Op::Add(r, step));
    let outs = vec![
        p.output(Shape::vector(1), Dtype::I32, token1),
        p.output(Shape::vector(1), Dtype::I32, greedy1),
        p.output(v, Dtype::F32, next),
        p.output(Shape::vector(2), Dtype::U32, r_next),
        p.output(v, Dtype::Bool, keep_k),
        p.output(v, Dtype::Bool, keep_p),
        p.output(v, Dtype::F32, probs),
        p.output(v, Dtype::F32, drawn),
    ];
    (
        p.container(),
        outs,
        [c_rng, c_counts, c_present, c_mask, c_words],
    )
}

fn sampler_seeds(vocab: u32, seed: u64) -> Vec<(u32, Value)> {
    let n = vocab as usize;
    let mut counts = vec![0.0f32; n];
    let mut present = vec![0.0f32; n];
    let mut mask = vec![true; n];
    let mut words = vec![u32::MAX; n.div_ceil(32)];
    for (i, u) in noise(seed ^ 0x55, 64, 0.0, n as f32)
        .into_iter()
        .enumerate()
    {
        let at = (u as usize).min(n - 1);
        match i % 4 {
            0 => counts[at] += 1.0,
            1 => present[at] = 1.0,
            2 => mask[at] = false,
            _ => words[at / 32] &= !(1 << (at % 32)),
        }
    }
    vec![
        (
            0,
            Value::U32(vec![0x7ce1 ^ seed as u32, 5 + (seed as u32 & 7)]),
        ),
        (1, Value::F32(counts)),
        (2, Value::F32(present)),
        (3, Value::Bool(mask)),
        (4, Value::U32(words)),
    ]
}

// ------------------------------------------------------------------ tests

#[test]
fn an_epilogue_agrees_with_the_host_interpreter_every_case() {
    let Some(dev) = device() else {
        return;
    };
    let device = &dev.device;
    let mut stages = Stages::default();

    the_sampler_agrees(device, &mut stages, VOCAB);
    a_group_answers_what_each_lane_answers_alone(device, &mut stages);
    a_guest_reads_no_row_past_its_own_lanes(device, &mut stages);
    eprintln!("compiled {} stage program(s)", stages.len());
}

fn the_sampler_agrees(device: &Device, stages: &mut Stages, vocab: u32) {
    let (container, outs, _) = sampler(vocab);
    let plan = plan_of(container, vocab);
    for seed in [3u64, 4, 5] {
        let seeds = sampler_seeds(vocab, seed);
        let plane = logits_plane(1, vocab, seed);
        let want = host(&plan, &seeds, &plane, 1, &outs);
        let kept = kept(device, &plane, 1, vec![(0, 1)]);
        let got = on_device(
            device,
            stages,
            &plan,
            &seeds,
            Some(&kept),
            bound(&plan, &kept, 0),
            &outs,
        );
        exact(&got[0], &want[0], "the sampled token");
        exact(&got[1], &want[1], "the greedy token");
        exact(&got[2], &want[2], "the next histogram");
        exact(&got[3], &want[3], "the next rng state");
        exact(&got[4], &want[4], "the top-k keep");
        exact(&got[5], &want[5], "the top-p keep");
        close(&got[6], &want[6], 1e-5, "the probabilities");
        close(&got[7], &want[7], 1e-5, "the Gumbel draw");
    }
}

fn a_group_answers_what_each_lane_answers_alone(device: &Device, stages: &mut Stages) {
    let (container, outs, _) = sampler(VOCAB);
    let plan = plan_of(container, VOCAB);
    let lanes = 5u32;
    let plane = logits_plane(lanes, VOCAB, 21);
    let kept = kept(device, &plane, lanes, (0..lanes).map(|l| (l, 1)).collect());
    // Three instances, reading lanes 4, 1 and 2 of the readout.
    let seated = [4usize, 1, 2];
    let seeds: Vec<Vec<(u32, Value)>> = (0..3).map(|i| sampler_seeds(VOCAB, 40 + i)).collect();
    let mut insts: Vec<InterpInstance> = seeds.iter().map(|s| instance(&plan, s)).collect();
    let key = key_of(&plan);
    let mut members: Vec<Member<'_>> = insts
        .iter_mut()
        .zip(seated)
        .map(|(inst, lane)| Member {
            inst,
            bound: bound(&plan, &kept, lane),
            cells: Vec::new(),
        })
        .collect();
    let outcomes = step_group(
        device,
        stages,
        key,
        &plan,
        Some(&kept),
        &mut members,
        &[],
        &mut None,
        eta_ir::registry::Stage::Epilogue,
    );
    assert!(
        outcomes.iter().all(|o| *o == StepOutcome::Committed),
        "{outcomes:?}"
    );
    for (i, lane) in seated.iter().enumerate() {
        let row = &plane[*lane * VOCAB as usize..(*lane + 1) * VOCAB as usize];
        let want = host(&plan, &seeds[i], row, 1, &outs);
        let got = take_all(&plan, &insts[i], &outs);
        for j in 0..6 {
            exact(&got[j], &want[j], &format!("group lane {i} output {j}"));
        }
        close(&got[6], &want[6], 1e-5, "group probabilities");
    }
}

/// Each row's largest logit over `rows` rows of the lane `lane` the
/// program is attached at (`lane` past the first, a lane after it).
fn row_peaks(rows: u32, lane: u32) -> (TraceContainer, Vec<u32>) {
    let mut p = Program::new();
    let logits = p.op(Op::Output {
        index: 0,
        lane,
        shape: Shape::matrix(rows, VOCAB),
        dtype: Dtype::F32,
    });
    let peak = p.op(Op::ReduceMax(logits));
    let peak = p.op(Op::Reshape {
        value: peak,
        shape: Shape::vector(rows),
    });
    let out = p.output(Shape::vector(rows), Dtype::F32, peak);
    (p.container(), vec![out])
}

/// A guest reads its own lanes' rows and no other request's: lane 1's row
/// (a sentinel) lies right after lane 0's, and a program attached at lane 0
/// alone that reads two rows is refused by name, its channel holding
/// nothing; attached over both lanes it reads both rows. A program reading
/// a lane past the ones it is attached over is refused before it binds.
fn a_guest_reads_no_row_past_its_own_lanes(device: &Device, stages: &mut Stages) {
    const SENTINEL: f32 = 4321.0;
    let mut plane = logits_plane(2, VOCAB, 61);
    plane[VOCAB as usize..].fill(SENTINEL);
    let kept = kept(device, &plane, 2, vec![(0, 1), (1, 1)]);
    let (container, outs) = row_peaks(2, 0);
    let plan = plan_of(container, VOCAB);

    let alone = bound(&plan, &kept, 0);
    assert_eq!(
        alone[0].seat,
        Seat { first: 0, count: 1 },
        "a lane attached alone is seated on its own row, not its neighbour's"
    );
    let mut inst = instance(&plan, &[]);
    let mut runner = OnDevice::new(device, stages, key_of(&plan), Some(&kept), alone);
    let outcome = eta_exec::step_with(
        &mut inst,
        &plan,
        &PassInputs::none(),
        &mut runner,
        eta_ir::registry::Stage::Epilogue,
    );
    match &outcome {
        StepOutcome::Faulted(why) => assert!(
            why.contains("reads 2 rows of output `logits` and its lane holds 1"),
            "refused for reading past its lane: {why}"
        ),
        other => panic!("a pass reading its neighbour's row was not refused: {other:?}"),
    }
    for &c in &outs {
        let held = eta_exec::host_take(&inst, &plan, c);
        assert!(
            !matches!(&held.1, Some(Value::F32(x)) if x.contains(&SENTINEL)),
            "the refused pass put its neighbour's row on channel {c}: {held:?}"
        );
    }

    // Attached over both lanes, its two rows are its own.
    let both = backend_xla::guest::run::bound(&plan, Some(&kept), 0, 2)
        .expect("the program reads its own lanes")
        .expect("the lanes bind");
    assert_eq!(both[0].seat, Seat { first: 0, count: 2 });
    let got = on_device(device, stages, &plan, &[], Some(&kept), both, &outs);
    let want = host(&plan, &[], &plane, 2, &outs);
    exact(&got[0], &want[0], "the peaks of the attachment's two rows");
    assert!(
        matches!(&got[0], Value::F32(x) if x[1] == SENTINEL),
        "the second lane's row is the attachment's own: {got:?}"
    );

    // A program reading its lane 1, attached over lane 0 alone.
    let (container, _) = row_peaks(1, 1);
    let plan = plan_over(container, VOCAB, 2);
    let refused = backend_xla::guest::run::bound(&plan, Some(&kept), 0, 1)
        .expect_err("a program reading a lane it is not attached over binds nothing");
    assert!(
        refused.contains("reads output `logits` of its lane 1, and it is attached over 1 lane(s)"),
        "refused by name: {refused}"
    );
}
