#![cfg(feature = "device")]
//! A pooled attention behind another class's lane reads its own request's
//! pool. A row names its request by its lane in the fire
//! (`request_of_token`), and a window behind another class's lanes starts
//! past them: its pool's tables are read as the whole fire's. Two decodes
//! fired behind a kv-less lane of another reading each answer what they
//! answer alone, and the first decodes on after as its twin that never had
//! a neighbour does.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact, ops, trace_hybrid,
};
use poem_compiler::Budget;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
const POOL_ROW: &str = "pool";
/// How far a lane may stand from its twin, against how far the two
/// decodes stand apart: rounding, never another lane's pool.
const BAR: f32 = 0.02;
/// What the pool's read is scaled by before it joins the embedding.
const POOL_GAIN: f32 = 16.0;
const PAGE: u32 = 16;
const PROMPT: u32 = 40;
/// Two decodes, their twins, and the other reading's lane.
const SLOTS: u32 = 5;
const FRONT: u32 = 4;

/// A `float` reading of no kv over its embeddings, and a `text` reading of
/// one attention layer beside a pool of one entry every `ratio` rows (its
/// rows' latents at the pool's boundaries), its logits gathered at the
/// readout rows.
struct Micro(u32);

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let mut spec = StateRows::new();
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec.kv(
            POOL_ROW,
            Dtype::Bf16,
            [u64::from(HEAD_DIM) / u64::from(self.0)],
            HEAD_DIM,
        );
        spec
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "float"]);
        let ratio = self.0;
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
        let positions = text.positions();
        let (bpos, breq, _) = ops::attn::pool_boundary(&positions, &text.row_valid(), ratio);
        ops::attn::pool_kv_append(
            &ops::linear::matmul(&x, &w("latent", u64::from(HEAD_DIM), WIDTH)),
            &bpos,
            &breq,
            text.kv(POOL_ROW),
            &text.write_page(POOL_ROW),
            &text.write_offset(POOL_ROW),
        );
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let (pooled, _) = ops::attn::pool_lse(
            &q,
            &positions,
            &text.request_of_token(),
            text.kv(POOL_ROW),
            ratio,
            HEADS,
            HEAD_DIM,
            0.125,
            None,
            None,
        )
        .expect("the pool is read");
        // The pool's read scaled to stand beside the embedding, so another
        // request's entries show in the lane's logits.
        let pooled = ops::elemwise::mul_scalar(
            POOL_GAIN,
            &ops::linear::matmul(&pooled, &w("p", WIDTH, plane)),
        );
        let x = ops::elemwise::add(&x, &pooled);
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

fn serve(ratio: u32, trace: &poem::Trace, path: &Path, graphs: Graphs) {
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
        "pool at {ratio} {graphs:?}: the two decodes answer alike ({apart}), so a swapped pool \
         would not be seen"
    );
    let behind = fire(&mut shell, &[(0, &one, PROMPT), (1, &other, PROMPT)], true);
    for (lane, (alone, behind)) in alone.iter().zip(&behind).enumerate() {
        let off = worst(alone, behind);
        eprintln!("pool at {ratio} {graphs:?} behind lane {lane}: {off} (apart {apart})");
        assert!(
            off <= apart * BAR,
            "pool at {ratio} {graphs:?}: lane {lane} behind another class's lane reads a pool not \
             its own ({off} from what it answers alone; the two decodes stand {apart} apart)"
        );
    }
    // The first decode goes on alone, as its twin does.
    let twin = fire(&mut shell, &[(2, &again, PROMPT + 1)], false).swap_remove(0);
    let after = fire(&mut shell, &[(0, &again, PROMPT + 1)], false).swap_remove(0);
    let off = worst(&twin, &after);
    eprintln!("pool at {ratio} {graphs:?} the first decode after: {off} (apart {apart})");
    assert!(
        off <= apart * BAR,
        "pool at {ratio} {graphs:?}: the first decode goes on from a pool another lane's rows \
         wrote ({off} from its twin's; the two decodes stand {apart} apart)"
    );
}

#[test]
fn a_pooled_lane_behind_another_class_reads_its_own_pool() {
    if !crate::common::require_device() {
        return;
    }
    for ratio in [2, 1] {
        let trace = trace_hybrid("pool-behind-another-class", &Micro(ratio), Platform::Cuda);
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = Weights::random(&trace, 2213).write(dir.path());
        serve(ratio, &trace, &path, Graphs::Off);
        serve(ratio, &trace, &path, Graphs::On);
    }
}
