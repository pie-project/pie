#![cfg(feature = "device")]
//! A composition arming gives back for the bodies' allowance is stated eager
//! by its key alone: the key is whole once its fire is prepared, so arming
//! fires it no further. An arming that holds no body fires as many steps as
//! a load that arms nothing, and its serving fires walk eagerly by
//! statement.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Graphs, Knobs, Lane, Seated, Shell};
use engine::fire::Readout;
use engine::live::Tally;
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
const PAGE: u32 = 16;
const PROMPT: u32 = 24;

/// One attention layer.
struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, false, None,
            None, false, false,
        );
        let o = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let h = ops::elemwise::residual_add(&o, &x);
        let logits = ops::linear::lm_head(&h, &table);
        poem::output("logits", &logits, None);
    }
}

/// A load of `trace` under `knobs`.
fn shell(trace: poem::Trace, path: &Path, knobs: Knobs) -> Shell {
    let contract = contract_for(&trace, path).expect("the random planes fit the trace");
    Shell::load(backend_cuda::Boot {
        knobs,
        ..crate::common::boot(trace, &contract, path, Budget::new(2, 64), 256, 4)
    })
    .expect("the shell loads")
}

#[test]
fn a_composition_given_back_is_stated_without_a_fire() {
    if !crate::common::require_device() {
        return;
    }
    let trace = trace_hybrid("given-back-micro", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4111).write(dir.path());

    // A load that arms nothing, and one whose arming holds no body: every
    // composition it reaches is stated, none of them fired.
    let walked = shell(
        trace.clone(),
        &path,
        Knobs {
            walked: true,
            ..Knobs::default()
        },
    );
    let walked_fired = walked.steps_fired();
    drop(walked);
    let mut tight = shell(
        trace.clone(),
        &path,
        Knobs {
            pin: Some((Graphs::On, None)),
            bodies_belt: Some(0),
            ..Knobs::default()
        },
    );
    let (tight_fired, stated) = (tight.steps_fired(), tight.stated_eager());
    eprintln!(
        "arming nothing: {walked_fired} steps fired; holding no body: {tight_fired} steps \
         fired, {} stated: {stated:?}",
        stated.len()
    );
    assert!(
        !stated.is_empty(),
        "an arming that holds no body states every composition it reaches"
    );
    assert_eq!(
        tight_fired, walked_fired,
        "the arming that holds no body fired {tight_fired} steps, a load that arms nothing \
         {walked_fired}: a stated composition was fired to learn its key"
    );

    // Its serving fires, a prompt and a decode, walk eagerly by statement:
    // the key learned unfired is the one they compose.
    let pages: Vec<u32> = (0..256 / PAGE).collect();
    let word = |rows: u32| trace.facts.word(&Request::new(rows, false));
    let prompt: Vec<u32> = (0..PROMPT).map(|t| (t * 7 + 11) % VOCAB).collect();
    tight.open(0).expect("a slot opens");
    let fire = |shell: &mut Shell, tokens: &[u32], held: u32| -> Vec<f32> {
        let seated = [Seated {
            pages: &pages,
            held: Some(held),
            ..Seated::of(Lane {
                slot: 0,
                word: word(tokens.len() as u32),
                tokens,
            })
        }];
        shell
            .fire_rows(&seated, &[Readout::Last])
            .expect("the fire serves")
            .swap_remove(0)
    };
    let first = fire(&mut tight, &prompt, 0);
    let next = first
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(at, _)| at as u32);
    fire(&mut tight, &[next], PROMPT);
    let tally = tight.body_stats().tally;
    eprintln!("census: {tally:?}");
    assert_eq!(
        tight.tallied(Tally::Eager),
        2,
        "the prompt and the decode walk eagerly by statement"
    );
    assert_eq!(
        tally.sealed_declines, 0,
        "no serving fire composes a key arming did not state"
    );
    assert_eq!(
        tight.tallied(Tally::Unrecorded),
        0,
        "no fire walked unstated"
    );
    assert_eq!(
        tight.tallied(Tally::Compiled),
        0,
        "no serving fire captured a body"
    );
}
