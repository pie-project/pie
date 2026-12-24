#![cfg(feature = "device")]
//! A state op's step behind another class's lane reads and writes its own
//! lane's state. A captured body stages a window's rows and lanes as
//! `[rows, row_offset, lanes, lane_offset]` and hands its state rows as
//! the whole fire's, so a step's lane in the fire stands `lane_offset`
//! lanes past its lane in the window. Two decodes fired behind a kv-less
//! lane of another reading each answer what they answer alone, and the
//! first steps on after as its twin that never had a neighbour does: its
//! state is its own, and no other lane's step wrote it.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Value, Weight, fact, ops,
    trace_hybrid,
};
use poem_compiler::Budget;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
const STATE_ROW: &str = "state";
const CONV_ROW: &str = "conv";
/// The taps of the convolution the delta rule reads its rows through.
const TAPS: u32 = 4;
/// What the delta rule's read is scaled by before it joins the embedding.
const KDA_GAIN: f32 = 256.0;
/// How far a lane may stand from its twin, against how far the two
/// decodes stand apart: rounding, never another lane's state.
const BAR: f32 = 0.02;
const PAGE: u32 = 16;
const PROMPT: u32 = 40;
/// Two decodes, their twins, and the other reading's lane.
const SLOTS: u32 = 5;
const FRONT: u32 = 4;
/// The n-gram the hashed memory reads: the token and the two before it.
const NGRAM: usize = 3;
/// Its hashed ids land below this, as the primes and offsets lay them.
const MEMORY: u32 = 128;

/// The state op a `text` lane steps.
#[derive(Clone, Copy, Debug)]
enum Step {
    /// An n-gram's hashed ids over the lane's last ids (`gather.ngram_ids`).
    Ngram,
    /// A gated delta rule over the lane's key-value state (`ssm.kda`), its
    /// rows through a causal convolution over the lane's last rows.
    Kda,
}

/// A `float` reading of no kv over its embeddings, and a `text` reading of
/// one attention layer and the state op, its logits gathered at the
/// readout rows.
struct Micro(Step);

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        match self.0 {
            Step::Ngram => spec.state(STATE_ROW, [NGRAM as u64 - 1], Dtype::I32),
            Step::Kda => {
                spec.state(CONV_ROW, [u64::from(TAPS), 3 * plane], Dtype::Bf16);
                spec.state(
                    STATE_ROW,
                    [u64::from(HEADS), u64::from(HEAD_DIM), u64::from(HEAD_DIM)],
                    Dtype::F32,
                )
            }
        };
        spec
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "float"]);
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let float = inputs.on(fact::switch_is("reading", "float"));
        let f = ops::gather::embed(&float.tokens(), &table, VOCAB);
        poem::output(
            "float",
            &ops::linear::matmul(&f, &w("f", WIDTH, WIDTH)),
            None,
        );
        let text = inputs.on(fact::switch_is("reading", "text"));
        let x = ops::gather::embed(&text.tokens(), &table, VOCAB);
        let stepped: Value = match self.0 {
            Step::Ngram => {
                let ids = ops::gather::ngram_ids(
                    &text.tokens(),
                    text.state(STATE_ROW),
                    0,
                    &[1_000_003, 999_983, 998_839],
                    &[61, 67],
                    &[0, 61],
                    1,
                    None,
                );
                let memory = w("memory", u64::from(MEMORY), WIDTH / 2);
                ops::gather::embed_concat(&ids, &memory, MEMORY)
            }
            Step::Kda => {
                let mixed = ops::ssm::causal_conv1d(
                    &ops::linear::matmul(&x, &w("mixed", 3 * plane, WIDTH)),
                    &w("conv", 3 * plane, u64::from(TAPS)),
                    None,
                    text.state(CONV_ROW),
                    TAPS,
                );
                let y = ops::ssm::kda(
                    &mixed,
                    &ops::linear::matmul(&x, &w("decay", plane, WIDTH)),
                    &ops::linear::matmul(&x, &w("beta", u64::from(HEADS), WIDTH)),
                    &Weight::sym(
                        "dt_bias",
                        [u64::from(HEADS), u64::from(HEAD_DIM)],
                        Dtype::F32,
                    ),
                    &Weight::sym("a_log", [u64::from(HEADS)], Dtype::F32),
                    text.state(STATE_ROW),
                    HEADS,
                    HEAD_DIM,
                    1e-6,
                    0.0,
                );
                // The read scaled to stand beside the embedding, so a state
                // not the lane's own shows in its logits.
                ops::elemwise::cast(&ops::elemwise::mul_scalar(KDA_GAIN, &y), Dtype::Bf16)
            }
        };
        let x = ops::elemwise::add(&x, &stepped);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            text.kv(KV_ROW),
            &text.write_page(KV_ROW),
            &text.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &text, KV_ROW, HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, false, None, None,
            false, false,
        );
        let h = ops::elemwise::add(&x, &ops::linear::matmul(&a, &w("o", WIDTH, plane)));
        let h = ops::gather::gather_rows(&h, &text.readout_rows());
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "one row of logits each");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn serve(step: Step, trace: &poem::Trace, path: &Path, graphs: Graphs) {
    let contract = contract_for(trace, path).expect("the random planes fit the trace");
    let mut shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((graphs, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(
            trace.clone(),
            &contract,
            path,
            Budget::new(4, 64),
            256,
            SLOTS,
        )
    })
    .expect("the shell loads");
    let pages: Vec<Vec<u32>> = (0..SLOTS)
        .map(|slot| {
            let per = 256 / PAGE;
            (slot * per..(slot + 1) * per).collect()
        })
        .collect();
    let word = |reading: &str, rows: u32| {
        trace
            .facts
            .word(&Request::new(rows, false).switched("reading", reading))
    };
    let float = [11u32];
    // `(slot, tokens, held)` a text lane, behind a kv-less float lane where
    // `behind`; each text lane's last row.
    let fire = |shell: &mut Shell, lanes: &[(u32, &[u32], u32)], behind: bool| {
        let mut seated: Vec<Seated<'_>> = lanes
            .iter()
            .map(|&(slot, tokens, held)| Seated {
                pages: &pages[slot as usize],
                held: Some(held),
                ..Seated::of(Lane {
                    slot,
                    word: word("text", tokens.len() as u32),
                    tokens,
                })
            })
            .collect();
        if behind {
            seated.insert(
                0,
                Seated {
                    kv_less: true,
                    ..Seated::of(Lane {
                        slot: FRONT,
                        word: word("float", 1),
                        tokens: &float,
                    })
                },
            );
        }
        let want: Vec<Readout> = seated.iter().map(|_| Readout::Last).collect();
        let mut rows = shell.fire_rows(&seated, &want).expect("the fire serves");
        if behind {
            rows.remove(0);
        }
        rows
    };
    for slot in 0..SLOTS {
        shell.open(slot).expect("a slot opens");
    }
    let prompt = |salt: u32| -> Vec<u32> {
        (0..PROMPT)
            .map(|t| (t * 7 + 11 + salt * 13) % VOCAB)
            .collect()
    };
    // Decoding lanes in slots 0 and 1, their twins in 2 and 3.
    for (slot, salt) in [(0, 0), (2, 0), (1, 2), (3, 2)] {
        fire(&mut shell, &[(slot, &prompt(salt), 0)], false);
    }
    let (one, other, again) = ([5u32], [9u32], [23u32]);
    let alone = [
        fire(&mut shell, &[(2, &one, PROMPT)], false).swap_remove(0),
        fire(&mut shell, &[(3, &other, PROMPT)], false).swap_remove(0),
    ];
    let apart = worst(&alone[0], &alone[1]);
    assert!(
        apart > 0.0,
        "{step:?} {graphs:?}: the two decodes answer alike ({apart}), so a swapped state \
         would not be seen"
    );
    let behind = fire(&mut shell, &[(0, &one, PROMPT), (1, &other, PROMPT)], true);
    for (lane, (alone, behind)) in alone.iter().zip(&behind).enumerate() {
        let off = worst(alone, behind);
        eprintln!("{step:?} {graphs:?} behind lane {lane}: {off} (apart {apart})");
        assert!(
            off <= apart * BAR,
            "{step:?} {graphs:?}: lane {lane} behind another class's lane steps a state not \
             its own ({off} from what it answers alone; the two decodes stand {apart} apart)"
        );
    }
    // The first decode steps on alone, as its twin does.
    let twin = fire(&mut shell, &[(2, &again, PROMPT + 1)], false).swap_remove(0);
    let after = fire(&mut shell, &[(0, &again, PROMPT + 1)], false).swap_remove(0);
    let off = worst(&twin, &after);
    eprintln!("{step:?} {graphs:?} the first decode after: {off} (apart {apart})");
    assert!(
        off <= apart * BAR,
        "{step:?} {graphs:?}: the first decode steps on from a state another lane's step \
         wrote ({off} from its twin's; the two decodes stand {apart} apart)"
    );
}

#[test]
fn a_state_step_behind_another_class_keeps_to_its_own_lane() {
    if !crate::common::require_device() {
        return;
    }
    for step in [Step::Ngram, Step::Kda] {
        let trace = trace_hybrid("state-behind-another-class", &Micro(step), Platform::Cuda);
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = Weights::random(&trace, 2213).write(dir.path());
        serve(step, &trace, &path, Graphs::Off);
        serve(step, &trace, &path, Graphs::On);
    }
}
