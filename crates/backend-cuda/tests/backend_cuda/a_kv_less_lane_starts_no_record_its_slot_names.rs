#![cfg(feature = "device")]
//! A kv-less lane takes no seat: the slot it names (every one names slot 0)
//! is no record of its own. Fired beside a lane seated on that slot, it
//! leaves the seated lane's recurrent state as the step found it: the
//! seated lane's decode answers what the same decode answers alone.

use std::path::Path;

use backend_cuda::serve::StepView;
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::frame::Shell as FrameShell;
use poem::star::{Program, Source};
use poem::{Platform, Request};
use poem_compiler::Budget;

use crate::common_encoder::{Weights, contract_for};

const VOCAB: u32 = 64;
const PROMPT: u32 = 12;
/// The seated lane beside a kv-less one, its twin alone, and a slot that
/// never heard the prompt.
const SLOTS: u32 = 3;

/// A `text` reading that convolves its embeddings over its recurrent state,
/// and a `float` reading that reads none.
fn trace() -> poem::Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    switch("reading", ["text", "float"])
    text = inputs.on(fact.switch("reading", "text"))
    heard = ops.ssm.causal_conv1d(s.embed(text.tokens()), s.conv, text.state(s.state), 4)
    output("logits", ops.linear.lm_head(ops.gather.rows(heard, text.readout_rows()), s.head))
    float = inputs.on(fact.switch("reading", "float"))
    rows = ops.gather.rows(s.embed(float.tokens()), float.readout_rows())
    output("float", ops.linear.lm_head(rows, s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, 128),
    conv = weight([128, 4]),
    state = state([4, 128], dtype.bf16),
    head = linear(128, {VOCAB}),
), forward)
"#
    );
    Program::open(
        &Source::files([("kv_less.poem", entry)]).unwrap(),
        "kv_less.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
    .trace(
        "kv-less-seat",
        Platform::Cuda,
        &poem::star::Knobs::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
}

fn shell(trace: poem::Trace, path: &Path, graphs: Graphs) -> Shell {
    let contract = contract_for(&trace, path).expect("the random planes fit the trace");
    let mut shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((graphs, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace, &contract, path, Budget::new(2, 64), 256, SLOTS)
    })
    .expect("the shell loads");
    for slot in 0..SLOTS {
        shell.open(slot).expect("a slot opens");
    }
    shell
}

/// One step of `lanes`; each lane's last row of its output.
fn fire(shell: &mut Shell, lanes: &[Seated<'_>]) -> Vec<Vec<f32>> {
    let prepared = FrameShell::prepare(
        shell,
        StepView {
            lanes,
            attachments: &[],
            media: &[],
            voxels: &[],
            shape: None,
        },
        None,
    )
    .expect("the step prepares");
    let enqueued = FrameShell::enqueue(shell, prepared).expect("the step enqueues");
    let mut settled = shell.settle_step(enqueued, None).expect("the step settles");
    shell.read_out(&mut settled).expect("the step reads out");
    std::mem::take(&mut settled.logits)
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "one row of logits each");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// How far the seated lane's decode beside a kv-less lane lands from its
/// twin's alone, and how far a decode that never heard the prompt does.
fn serve(trace: &poem::Trace, path: &Path, graphs: Graphs) -> (f32, f32) {
    let mut shell = shell(trace.clone(), path, graphs);
    let word = |reading: &str, rows: u32| {
        trace
            .facts
            .word(&Request::new(rows, false).switched("reading", reading))
    };
    let seated = |slot: u32, tokens: &'static [u32], held: u32| Seated {
        held: Some(held),
        ..Seated::of(Lane {
            slot,
            word: word("text", tokens.len() as u32),
            tokens,
        })
    };
    static PROMPT_TOKENS: [u32; PROMPT as usize] = [3, 41, 9, 27, 60, 5, 18, 33, 50, 7, 22, 44];
    static STEP: [u32; 1] = [29];
    static FLOAT: [u32; 1] = [11];
    for slot in 0..2 {
        fire(&mut shell, &[seated(slot, &PROMPT_TOKENS, 0)]);
    }
    let kv_less = Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: word("float", 1),
            tokens: &FLOAT,
        })
    };
    let beside = fire(&mut shell, &[seated(0, &STEP, PROMPT), kv_less]);
    let alone = fire(&mut shell, &[seated(1, &STEP, PROMPT)]);
    let unheard = fire(&mut shell, &[seated(2, &STEP, 0)]);
    (worst(&beside[0], &alone[0]), worst(&unheard[0], &alone[0]))
}

#[test]
fn a_kv_less_lane_starts_no_record_its_slot_names() {
    if !crate::common::require_device() {
        return;
    }
    let trace = trace();
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4421).write(dir.path());
    for graphs in [Graphs::Off, Graphs::On] {
        let (beside, unheard) = serve(&trace, &path, graphs);
        eprintln!("{graphs:?}: beside {beside}, unheard {unheard}");
        assert!(
            unheard > 0.0,
            "{graphs:?}: a decode that never heard the prompt answers as one that did, so a \
             state the kv-less lane cleared would not be seen"
        );
        assert!(
            beside <= unheard * 0.1,
            "{graphs:?}: the seated lane's decode beside a kv-less lane answers {beside} away \
             from its twin's alone (one that never heard the prompt: {unheard}): the kv-less \
             lane started the record its slot names"
        );
    }
}
