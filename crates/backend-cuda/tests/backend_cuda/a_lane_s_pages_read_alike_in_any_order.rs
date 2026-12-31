#![cfg(feature = "device")]

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact, ops};
use poem_compiler::Budget;
use poem_compiler::testing;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 128;
const HEADS: u32 = 32;
const KV_ROW: &str = "kv";
const CONTEXT: u32 = 8192;
/// The rows a lane holds and the rows it then writes, reading one another:
/// an edit's text and reference, and the picture drawn.
const HELD: [(&str, u32); 3] = [("encode", 8), ("denoise", 4096), ("encode", 14)];
const DRAWN: u32 = 1024;
/// A page is then 10,747,904 bytes.
const REST: u64 = 163_840;

struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        // (nothing reads it: it makes a page of a deep model's bytes)
        spec.kv("rest", Dtype::Bf16, [REST, REST], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("mode", &["encode", "denoise"]);
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        let pages = inputs.kv(KV_ROW);
        ops::attn::kv_append(
            &k,
            Some(&v),
            pages,
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let causal = !fact::switch_is("mode", "denoise");
        let a = ops::attn::attend(
            &q,
            &inputs,
            KV_ROW,
            HEADS,
            HEADS,
            HEAD_DIM,
            0.088,
            None,
            None,
            Some(&causal),
            false,
            None,
            None,
            false,
            false,
        );
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

/// The second lane's pages, those it holds and then those it draws on: in
/// short runs, and in one run through the whole reference.
const LAYOUTS: [(&str, &[(u32, u32)]); 2] = [
    (
        "runs of 100",
        &[(100, 100), (201, 100), (302, 100), (403, 22)],
    ),
    ("257 in a run", &[(100, 257), (360, 65)]),
];

fn serve(trace: &poem::Trace, path: &Path) {
    let contract = contract_for(trace, path).expect("the random planes fit the trace");
    let mut shell = Shell::load(Boot {
        kv_budget: Some(backend_cuda::store::KvSize::Bytes(800 * 10_747_904)),
        ..crate::common::boot(
            trace.clone(),
            &contract,
            path,
            Budget::new(2, 8192),
            CONTEXT,
            3,
        )
    })
    .expect("the shell loads");
    for slot in 0..2 {
        shell.open(slot).expect("a slot opens");
    }
    let word = |mode: &str, rows: u32| {
        let request = Request::new(rows, false).switched("mode", mode);
        trace.facts.word(&request)
    };
    let tokens = |salt: u32, n: u32| -> Vec<u32> {
        (0..n)
            .map(|t| (t * 7 + t / 9 + 11 + salt * 13) % VOCAB)
            .collect()
    };
    let read: Vec<u32> = (0..DRAWN).step_by(16).collect();
    let first: Vec<u32> = (461..783).collect();
    let mut want: Option<Vec<Vec<f32>>> = None;
    let (mut worst, mut control) = (0f32, None);
    let held: u32 = HELD.iter().map(|&(_, rows)| rows).sum();
    let pair = |shell: &mut Shell, pages: [&Vec<u32>; 2]| {
        let drawn = [tokens(5, DRAWN), tokens(9, DRAWN)];
        let lanes: Vec<Seated<'_>> = (0..2u32)
            .map(|slot| Seated {
                pages: pages[slot as usize],
                held: Some(held),
                readout: Some(&read),
                ..Seated::of(Lane {
                    slot,
                    word: word("denoise", DRAWN),
                    tokens: &drawn[slot as usize],
                })
            })
            .collect();
        let rows = [Readout::Rows(read.clone()), Readout::Rows(read.clone())];
        shell.fire_rows(&lanes, &rows).expect("the pair is drawn")
    };
    for (name, runs) in LAYOUTS {
        let second: Vec<u32> = runs.iter().flat_map(|&(at, n)| at..at + n).collect();
        let pages = [&first, &second];
        for slot in 0..2u32 {
            let mut at_row = 0;
            for (at, (mode, rows)) in (0u32..).zip(HELD) {
                let prompt = tokens(slot + 3 * at, rows);
                let seated = Seated {
                    pages: pages[slot as usize],
                    held: Some(at_row),
                    ..Seated::of(Lane {
                        slot,
                        word: word(mode, rows),
                        tokens: &prompt,
                    })
                };
                shell
                    .fire_rows(&[seated], &[Readout::Last])
                    .expect("a stretch is read");
                at_row += rows;
            }
        }
        let got = pair(&mut shell, [&first, &second]);
        let wrong = control.is_none().then(|| {
            // (one page of the reference is the other lane's)
            let mut strayed = second.clone();
            strayed[200] = first[200];
            testing::worst(&pair(&mut shell, [&first, &strayed])[1], &got[1])
        });
        control = control.or(wrong);
        let want = want.get_or_insert_with(|| got.clone());
        for (lane, (got, want)) in got.iter().zip(want.iter()).enumerate() {
            let off = testing::worst(got, want);
            eprintln!("{name}: lane {lane} is off by {off}");
            worst = worst.max(off);
        }
    }
    let control = control.expect("a control");
    eprintln!("a page of the other lane's is off by {control}");
    // (the same keys at other addresses: the same bits)
    assert!(control > 0.0, "a page of another lane's is not seen");
    assert!(worst == 0.0, "a layout answers {worst} away");
}

/// Two lanes drawn together answer the same wherever the second's pages lie.
#[test]
fn a_lane_s_pages_read_alike_in_any_order() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("worn-pool", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 1103).write(dir.path());
    serve(&trace, &path);
}
