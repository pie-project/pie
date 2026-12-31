#![cfg(feature = "device")]
//! A lane whose class runs past another class's rows reads out its own rows:
//! two decodes fired behind a kv-less lane of another reading (an audio
//! tower's pass, say) each answer what they answer alone, not the row their
//! readout index names in their class's window. That lane reads out its every
//! row by name, more than the readouts ceiling bounds the decodes' plane by,
//! as an encoder's pass beside another request's decode does. What the
//! decodes rank over their own token rows feeds what they read out.

use crate::common::Weights;
use std::path::Path;

use crate::common::micro::{self, CONTEXT, HEAD_DIM, HEADS, PAGE, WIDTH, w};
use backend_cuda::{Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, fact, ops, trace_hybrid};
use poem_compiler::testing;

const VOCAB: u32 = 128;
const PROMPT: u32 = 40;
const SLOTS: u32 = 4;

/// A `float` reading of no kv over its embeddings, and a `text` reading of
/// one attention layer, its logits gathered at the readout rows.
struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        micro::kv(&mut spec, HEADS, HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        (inputs.recorder()).declare_switch("reading", &["text", "float"]);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let float = inputs.on(fact::switch_is("reading", "float"));
        let f = ops::gather::embed(&float.tokens(), &table, VOCAB);
        let f = ops::linear::matmul(&f, &w("f", WIDTH, WIDTH));
        poem::output("float", &f, None);
        let text = inputs.on(fact::switch_is("reading", "text"));
        let x = ops::gather::embed(&text.tokens(), &table, VOCAB);
        let h = micro::attended(&text, &x, false);
        let picked = ops::gather::embed(&ops::sampling::argmax(&[&h]), &table, VOCAB);
        let (best, _) = ops::sampling::top_k(&h, 8);
        let best = ops::linear::matmul(&ops::elemwise::cast(&best, Dtype::Bf16), &w("b", WIDTH, 8));
        let h = ops::elemwise::residual_add(&best, &ops::elemwise::residual_add(&picked, &h));
        let h = ops::gather::gather_rows(&h, &text.readout_rows());
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

fn serve(trace: &poem::Trace, path: &Path, graphs: Graphs) {
    let mut shell = micro::load(trace, path, (4, 64), CONTEXT, SLOTS, micro::pinned(graphs));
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
    let float: Vec<u32> = (0..20).map(|t| (t * 5 + 3) % VOCAB).collect();
    let every: Vec<u32> = (0..float.len() as u32).collect();
    let floats = || Seated {
        kv_less: true,
        readout: Some(&every),
        ..Seated::of(Lane {
            slot: 0,
            word: word("float", float.len() as u32),
            tokens: &float,
        })
    };
    // `(slot, tokens, held)` a text lane, behind a kv-less float lane where
    // `behind`; the float lane's every row there, then each text lane's last.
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
            seated.insert(0, floats());
        }
        let want: Vec<Readout> = (seated.iter())
            .map(|lane| {
                lane.readout
                    .map_or(Readout::Last, |rows| Readout::Rows(rows.to_vec()))
            })
            .collect();
        shell.fire_rows(&seated, &want).expect("the fire serves")
    };
    let prompt = |salt: u32| -> Vec<u32> {
        (0..PROMPT)
            .map(|t| (t * 7 + 11 + salt * 13) % VOCAB)
            .collect()
    };
    // Decoding lanes in slots 0 and 1, their twins in 2 and 3.
    for (slot, salt) in [(0, 0), (2, 0), (1, 2), (3, 2)] {
        fire(&mut shell, &[(slot, &prompt(salt), 0)], false);
    }
    let (one, other) = ([5u32], [9u32]);
    let alone = [
        fire(&mut shell, &[(2, &one, PROMPT)], false).swap_remove(0),
        fire(&mut shell, &[(3, &other, PROMPT)], false).swap_remove(0),
    ];
    let apart = testing::worst(&alone[0], &alone[1]);
    assert!(
        apart > 0.0,
        "{graphs:?}: the two decodes answer alike ({apart}), so a swapped row would not be seen"
    );
    let rows = fire(&mut shell, &[], true).swap_remove(0);
    let mut behind = fire(&mut shell, &[(0, &one, PROMPT), (1, &other, PROMPT)], true);
    let beside = behind.remove(0);
    assert_eq!(rows.len(), float.len() * WIDTH as usize, "{graphs:?}");
    let off = testing::worst(&rows, &beside);
    assert!(
        off <= 1e-3,
        "{graphs:?}: the rows of a lane beside two decodes stand {off} from its own alone"
    );
    for (lane, (alone, behind)) in alone.iter().zip(&behind).enumerate() {
        let off = testing::worst(alone, behind);
        eprintln!("{graphs:?} behind lane {lane}: {off} (apart {apart})");
        assert!(
            off <= apart * 0.1,
            "{graphs:?}: lane {lane} behind a kv-less lane reads out a row not its own ({off} \
             from what it answers alone; the two decodes stand {apart} apart)"
        );
    }
}

#[test]
fn a_lane_past_another_classs_rows_reads_out_its_own() {
    if !crate::common::require_device() {
        return;
    }
    let trace = trace_hybrid("past-another-class", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 2209).write(dir.path());
    serve(&trace, &path, Graphs::Off);
    serve(&trace, &path, Graphs::On);
}
