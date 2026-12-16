#![cfg(feature = "device")]

//! The masks one fire's lanes state are held to an allowance of the
//! staging (`inputs::MASK_ALLOWANCE`), `N` rows at the full context: a
//! masked prompt past it is cut by the runtime into pieces each within it,
//! every piece reading the ones before as its buffer under the same rows'
//! masks. A load whose allowance is forced to a page of rows refuses the
//! prompt whole by name, and its pieces answer, row for row, what a load
//! taking it whole answers.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::{Mask, Masking, Readout};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const SM_SCALE: f32 = 0.125;
const KV_ROW: &str = "kv";
const PAGE: u32 = 16;
const CONTEXT: u32 = 256;
const CEILING: u32 = 128;
const PROMPT: u32 = 96;
const PIECE: u32 = 32;
/// A page of rows at the full context: 16 x 256 bits.
const FORCED: u64 = (PAGE * CONTEXT / 8) as u64;

/// One attention layer whose masked lanes read by their masks.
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
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, SM_SCALE, None, None, None, true, None,
            None, false, false,
        );
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let logits = ops::linear::lm_head(&h, &table);
        poem::output("logits", &logits, None);
    }
}

fn shell(trace: poem::Trace, path: &Path, mask_allowance: Option<u64>) -> Shell {
    let contract = contract_for(&trace, path).expect("the random planes fit the trace");
    let mut shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::Off, None)),
            mask_allowance,
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace, &contract, path, Budget::new(2, CEILING), CONTEXT, 2)
    })
    .expect("the shell loads");
    shell.open(0).expect("the slot opens");
    shell
}

/// Row `q`'s keys: every one up to its own but those `(q + k) % 5 == 3`,
/// over `extent` columns, run-length, hidden first.
fn row_mask(q: u32, extent: u32) -> Mask {
    let admits = |k: u32| k <= q && (k == q || (q + k) % 5 != 3);
    let mut runs = Vec::new();
    let mut admitted = false;
    let mut run = 0u32;
    for k in 0..extent {
        if admits(k) == admitted {
            run += 1;
        } else {
            runs.push(run);
            admitted = !admitted;
            run = 1;
        }
    }
    runs.push(run);
    Mask::new(runs, u64::from(extent))
}

/// The prompt's rows `from..to`, a piece over the rows before it as its
/// buffer: each row's logits.
fn fire(
    shell: &mut Shell,
    trace: &poem::Trace,
    tokens: &[u32],
    from: u32,
    to: u32,
) -> backend_cuda::Result<Vec<f32>> {
    let pages: Vec<u32> = (0..CONTEXT / PAGE).collect();
    let rows = &tokens[from as usize..to as usize];
    let mask = Masking::Rows((from..to).map(|q| row_mask(q, to)).collect());
    let every: Vec<u32> = (0..to - from).collect();
    let seated = Seated {
        readout: Some(&every),
        pages: &pages,
        held: Some(from),
        mask: Some(&mask),
        ..Seated::of(Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(to - from, true)),
            tokens: rows,
        })
    };
    shell
        .fire_rows(&[seated], &[Readout::Rows(every.clone())])
        .map(|mut out| out.remove(0))
}

#[test]
fn a_masked_prompt_cut_to_its_staging_answers_as_whole() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let trace = trace_hybrid("mask-cut-micro", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4409).write(dir.path());
    let tokens: Vec<u32> = (0..PROMPT).map(|t| (t * 13 + 5) % VOCAB).collect();

    let mut whole_load = shell(trace.clone(), &path, None);
    assert_eq!(
        whole_load.mask_bits(),
        u64::from(CEILING) * u64::from(CONTEXT),
        "at a short context the allowance keeps every row"
    );
    let whole = fire(&mut whole_load, &trace, &tokens, 0, PROMPT).expect("the prompt fires whole");
    drop(whole_load);

    let mut cut_load = shell(trace.clone(), &path, Some(FORCED));
    assert_eq!(
        cut_load.mask_bits(),
        u64::from(PAGE) * u64::from(CONTEXT),
        "the forced allowance holds a page of rows at the context"
    );
    let refused = fire(&mut cut_load, &trace, &tokens, 0, PROMPT)
        .expect_err("a prompt past the staging's masks is refused whole");
    assert!(refused.to_string().contains("mask bits"), "{refused}");
    let mut cut = Vec::new();
    for from in (0..PROMPT).step_by(PIECE as usize) {
        let to = from + PIECE;
        // The runtime's cut: a piece's rows by its buffer and its rows.
        assert!(u64::from(PIECE) * u64::from(to) <= cut_load.mask_bits());
        cut.extend(fire(&mut cut_load, &trace, &tokens, from, to).expect("a piece fires"));
    }

    assert_eq!(cut.len(), whole.len());
    let worst = whole
        .iter()
        .zip(&cut)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let bitwise = whole
        .iter()
        .zip(&cut)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    eprintln!("cut against whole: worst {worst}, bitwise {bitwise}");
    assert!(
        worst <= TOLERANCE,
        "the pieces answer {worst} apart from the whole prompt"
    );
}

/// Not bitwise: a piece runs at another rung, whose attention tiles split
/// the keys differently and so sum the same bf16 keys' softmax terms in
/// another order in f32. The pieces measured 1.5e-5 apart from the whole.
const TOLERANCE: f32 = 1e-4;
