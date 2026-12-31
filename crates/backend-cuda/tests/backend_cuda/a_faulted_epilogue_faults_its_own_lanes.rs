#![cfg(feature = "device")]
//! One instance's epilogue faulting fails its own lanes: the step settles
//! with those lanes in `faulted`, and every other lane commits its tokens.

use crate::common::Weights;
use std::sync::{Arc, Mutex};

use crate::common::micro::{self, VOCAB};
use backend_cuda::serve::{Attached, Done, StepView};
use backend_cuda::{Graphs, Lane, Seated, Shell};
use engine::frame::Shell as FrameShell;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, PortMask, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::Request;
use poem_compiler::testing;

const ROWS: u32 = 3;

/// An epilogue putting the lane's argmax; `faulting`, it also takes from a
/// host-written channel nothing was published on, so it never commits.
fn epilogue(faulting: bool) -> TraceContainer {
    let decl = |host_role| ChannelDecl {
        shape: Shape::vector(1),
        dtype: ChanDType::Concrete(EtaDtype::I32),
        capacity: 2,
        host_role,
        seeded: false,
    };
    let mut ops = vec![
        Op::Output {
            index: 0,
            lane: 0,
            shape: Shape::matrix(1, VOCAB),
            dtype: EtaDtype::F32,
        },
        Op::ReduceArgmax(0),
    ];
    let mut channels = vec![decl(HostRole::Reader)];
    if faulting {
        channels.push(decl(HostRole::Writer));
        ops.extend([
            Op::ChanTake(1),
            Op::Add(1, 2),
            Op::ChanPut { chan: 0, value: 3 },
        ]);
    } else {
        ops.push(Op::ChanPut { chan: 0, value: 1 });
    }
    TraceContainer {
        names: vec!["logits".to_string()],
        channels,
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn bind(
    shell: &mut Shell,
    guest: &mut crate::guest::Guest,
    faulting: bool,
    first_channel: u64,
) -> engine::InstanceId {
    let bound = crate::bound::logits(epilogue(faulting), VOCAB).expect("the epilogue binds");
    let program = shell
        .register_program(&crate::guest::registration(
            &bound,
            0xfa17 + u64::from(faulting),
        ))
        .expect("the program registers");
    let count = bound.container.channels.len();
    let ids: Vec<engine::ChannelId> = (0..count as u64)
        .map(|at| engine::ChannelId(first_channel + at))
        .collect();
    let extents = Extents {
        row_count: 1,
        sampled_rows: 1,
        query_len: 1,
        ..Extents::default()
    };
    let seat = guest.seat(shell, program, extents, |_| false);
    shell
        .bind_program(
            program,
            &[],
            extents,
            GeometryClass::Host,
            PortMask::NONE,
            &vec![None; count],
            &ids,
            seat,
        )
        .expect("the instance binds")
}

type Told = Arc<Mutex<Vec<engine::StepOutcome>>>;

/// Fires `tokens` a lane each, told to a sink where `told`; each lane's last
/// row of logits.
fn fire(
    shell: &mut Shell,
    word: u64,
    tokens: &[Vec<u32>],
    attachments: &[Attached],
    told: Option<&Told>,
) -> Vec<Vec<f32>> {
    let seated: Vec<Seated<'_>> = tokens
        .iter()
        .enumerate()
        .map(|(lane, tokens)| Seated {
            reports: 10 + lane as u64,
            ..Seated::of(Lane {
                slot: lane as u32,
                word,
                tokens,
            })
        })
        .collect();
    let done = told.map(|told| {
        let told = Arc::clone(told);
        Done {
            at: engine::StepDone {
                frame: engine::FrameId(0),
                step: 0,
            },
            sink: Arc::new(move |_, outcome| told.lock().expect("the sink's lock").push(outcome)),
        }
    });
    let prepared = FrameShell::prepare(
        shell,
        StepView {
            lanes: &seated,
            cleared: engine::fire::TOP_RUNG,
            attachments,
            media: &[],
            voxels: &[],
            shape: None,
        },
        None,
    )
    .expect("the step prepares");
    let enqueued = FrameShell::enqueue(shell, prepared).expect("the step enqueues");
    let mut settled = shell
        .settle_step(enqueued, done)
        .expect("a guest fault is not a refused step");
    shell.read_out(&mut settled).expect("the step reads out");
    std::mem::take(&mut settled.logits)
}

#[test]
fn a_faulted_epilogue_faults_its_own_lanes() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("lane-fault-micro");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4242).write(dir.path());
    let word = trace.facts.word(&Request::new(ROWS, false));
    let tokens: Vec<Vec<u32>> = vec![vec![3, 9, 27], vec![5, 25, 61]];

    let mut plain = micro::load(
        &trace,
        &path,
        (2, 64),
        micro::CONTEXT,
        2,
        micro::pinned(Graphs::Off),
    );
    let want = fire(&mut plain, word, &tokens, &[], None);
    drop(plain);

    let mut shell = micro::load(
        &trace,
        &path,
        (2, 64),
        micro::CONTEXT,
        2,
        micro::pinned(Graphs::Off),
    );
    let mut guest = crate::guest::Guest::in_shell(&mut shell);
    let sound = bind(&mut shell, &mut guest, false, 1);
    let faulting = bind(&mut shell, &mut guest, true, 11);
    let attachments = [
        Attached {
            lane: 0,
            lanes: 1,
            instance: sound,
            adapter_only: false,
        },
        Attached {
            lane: 1,
            lanes: 1,
            instance: faulting,
            adapter_only: false,
        },
    ];
    let told: Told = Arc::default();
    let got = fire(&mut shell, word, &tokens, &attachments, Some(&told));
    shell.drain().expect("the device drains");

    let outcomes = told.lock().expect("the sink's lock").clone();
    let [outcome] = outcomes.as_slice() else {
        panic!("the step is told once, told {outcomes:?}");
    };
    let [fault] = outcome.faulted.as_slice() else {
        panic!("one lane faults: {:?}", outcome.faulted);
    };
    assert_eq!(
        fault.lane, 1,
        "the faulting instance's lane faults: {fault:?}"
    );
    assert_eq!(fault.instance, Some(faulting), "{fault:?}");
    assert!(
        fault.reason.contains(&faulting.to_string()),
        "the reason names the instance: {}",
        fault.reason
    );

    // The sound lane commits: its writes are its tokens, its logits the
    // unattached fire's.
    let wrote = outcome
        .wrote
        .iter()
        .find(|writes| writes.tag == 10)
        .expect("the sound lane reports its writes");
    assert_eq!(wrote.tokens, tokens[0], "the sound lane's tokens land");
    let off = testing::worst(&got[0], &want[0]);
    assert!(
        off <= 1e-2,
        "the sound lane answers {off} away from the plain fire"
    );
    let cell = shell
        .program_instance(sound)
        .expect("the instance settles")
        .expect("the sound instance")
        .take(0)
        .expect("its channel reads")
        .expect("its epilogue put a cell");
    let argmax = i32::from_le_bytes(cell[..4].try_into().expect("an i32 cell"));
    let host = want[0]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(at, _)| at as i32)
        .expect("a logit");
    assert_eq!(argmax, host, "the sound epilogue committed its argmax");

    // The next step reaps the faulted step's batch without failing.
    shell.open(0).expect("slot 0 reopens");
    shell.open(1).expect("slot 1 reopens");
    let again = fire(
        &mut shell,
        word,
        &tokens[..1],
        &attachments[..1],
        Some(&told),
    );
    assert_eq!(again.len(), 1);
    shell.drain().expect("the device drains");
    let outcomes = told.lock().expect("the sink's lock");
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes[1].faulted.is_empty(), "{:?}", outcomes[1].faulted);
}
