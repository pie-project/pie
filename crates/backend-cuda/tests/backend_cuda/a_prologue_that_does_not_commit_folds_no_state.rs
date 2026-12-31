#![cfg(feature = "device")]
//! A lane whose prologue does not commit folds nothing into its recurrent
//! state, on every body: a decode step on a set that folds all it writes
//! (`record::RsBody::Folds`) served from a body the load armed holds back
//! the row its gate refused, as the eager walk does. The step after reads
//! the state as if the refused step never ran.

use crate::common::Weights;
use std::path::Path;
use std::sync::{Arc, Mutex};

use backend_cuda::serve::{Attached, Done, StepView};
use backend_cuda::{Graphs, Lane, Seated, Shell};
use engine::frame::Shell as FrameShell;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, PortMask, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, ops};
use poem_compiler::testing;

use crate::common::micro::{self, CONTEXT, HEAD_DIM, HEADS, PAGE, VOCAB, WIDTH, w};

const TAPS: u32 = 4;
const CONV_ROW: &str = "conv";
const PROMPT: u32 = 24;
/// The refused step, the folding twin and the step that reads them.
const SLOTS: u32 = 3;

/// A causal conv over the embeddings in its chunked form (its last taps the
/// recurrent state, the form a lone conv buffers through),
/// then one attention layer.
struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        micro::kv(&mut spec, HEADS, HEAD_DIM);
        spec.state(CONV_ROW, [u64::from(TAPS), WIDTH], Dtype::Bf16);
        spec
    }

    fn forward(&self, inputs: Input) {
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let taps = w("conv", WIDTH, u64::from(TAPS));
        let state = inputs.state(CONV_ROW);
        let c = ops::ssm::causal_conv1d_dilated(&x, &taps, None, state, TAPS, 1);
        let h = micro::attended(&inputs, &c, false);
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

/// A prologue taking from a host-written channel nothing was published on:
/// it never commits.
fn refusing_prologue() -> TraceContainer {
    let decl = |host_role| ChannelDecl {
        shape: Shape::vector(1),
        dtype: ChanDType::Concrete(EtaDtype::I32),
        capacity: 2,
        host_role,
        seeded: false,
    };
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::Writer), decl(HostRole::Reader)],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Prologue,
            ops: vec![Op::ChanTake(0), Op::ChanPut { chan: 1, value: 0 }],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn bind(shell: &mut Shell) -> engine::InstanceId {
    let bound = crate::bound::logits(refusing_prologue(), VOCAB).expect("the prologue binds");
    let program = shell
        .register_program(&crate::guest::registration(&bound, 0x9a7e))
        .expect("the program registers");
    let count = bound.container.channels.len();
    let ids: Vec<engine::ChannelId> = (1..=count as u64).map(engine::ChannelId).collect();
    let mut guest = crate::guest::Guest::in_shell(shell);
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

/// One lane of `tokens` in `slot`, `held` rows before them; its last row of
/// logits.
fn fire(
    shell: &mut Shell,
    trace: &poem::Trace,
    slot: u32,
    tokens: &[u32],
    held: u32,
    attachments: &[Attached],
) -> Vec<f32> {
    let per = 256 / PAGE;
    let pages: Vec<u32> = (slot * per..(slot + 1) * per).collect();
    let word = trace.facts.word(&Request::new(tokens.len() as u32, false));
    let seated = [Seated {
        pages: &pages,
        held: Some(held),
        reports: 10 + u64::from(slot),
        ..Seated::of(Lane { slot, word, tokens })
    }];
    // A lane whose prologue does not commit is faulted where its step is
    // told, the rest of the fire served.
    let told: Arc<Mutex<Vec<engine::StepOutcome>>> = Arc::default();
    let sink = Arc::clone(&told);
    let done = Done {
        at: engine::StepDone {
            frame: engine::FrameId(0),
            step: 0,
        },
        sink: Arc::new(move |_, outcome| sink.lock().expect("the sink's lock").push(outcome)),
    };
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
        .settle_step(enqueued, Some(done))
        .expect("a guest fault is not a refused step");
    shell.read_out(&mut settled).expect("the step reads out");
    std::mem::take(&mut settled.logits)
        .into_iter()
        .next()
        .unwrap_or_default()
}

/// Slot 0 is refused a decode step, slot 1 folds it, slot 2 never fires
/// it; each then decodes the same token at the same place. What slot 0 and
/// slot 2 answer, and what slot 1 answers apart.
fn serve(trace: &poem::Trace, path: &Path, graphs: Graphs) -> (f32, f32) {
    let mut shell = micro::load(trace, path, (1, 64), CONTEXT, SLOTS, micro::pinned(graphs));
    let instance = bind(&mut shell);
    let prompt: Vec<u32> = (0..PROMPT).map(|t| (t * 7 + 11) % VOCAB).collect();
    for slot in 0..SLOTS {
        fire(&mut shell, trace, slot, &prompt, 0, &[]);
    }
    let step = [prompt[PROMPT as usize - 1] ^ 5];
    let refused = [Attached {
        lane: 0,
        lanes: 1,
        instance,
        adapter_only: false,
    }];
    let hits = shell.body_stats().tally.hits;
    fire(&mut shell, trace, 0, &step, PROMPT, &refused);
    fire(&mut shell, trace, 1, &step, PROMPT, &[]);
    if matches!(graphs, Graphs::On) {
        assert!(
            shell.body_stats().tally.hits > hits,
            "the refused step and its folding twin are served from armed bodies"
        );
        let key = shell
            .replayed_body()
            .expect("the decode step replays a body")
            .to_string();
        assert!(
            !key.contains("~rs"),
            "the decode step folds all it writes: {key} buffers"
        );
    }
    // Each answers the token again where it stands: the refused step's kv
    // row is written over with the same row, its state is what it folded.
    let after_refused = fire(&mut shell, trace, 0, &step, PROMPT, &[]);
    let after_folded = fire(&mut shell, trace, 1, &step, PROMPT, &[]);
    let alone = fire(&mut shell, trace, 2, &step, PROMPT, &[]);
    assert!(
        after_refused.iter().all(|x| x.is_finite()),
        "{graphs:?}: the step after a refused one answers a non-finite logit"
    );
    (
        testing::worst(&after_refused, &alone),
        testing::worst(&after_folded, &alone),
    )
}

#[test]
fn a_prologue_that_does_not_commit_folds_no_state() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("refused-fold-micro", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 3307).write(dir.path());
    for graphs in [Graphs::Off, Graphs::On] {
        let (held_back, folded) = serve(&trace, &path, graphs);
        eprintln!("{graphs:?}: refused {held_back}, folded {folded}");
        assert!(
            folded > 0.0,
            "{graphs:?}: a folded step moves the next one's logits ({folded}), so a fold \
             the gate let through would be seen"
        );
        assert!(
            held_back <= folded * 0.1,
            "{graphs:?}: the step after a refused one answers {held_back} away from a lane \
             that never fired it (a folded step: {folded}): the refused row was folded"
        );
    }
}
