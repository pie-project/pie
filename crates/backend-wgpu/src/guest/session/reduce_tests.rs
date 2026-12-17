//! A guest's row reductions on the device, run from their own tables and
//! steps as a bind lays them (the top-k's harness, [`Bench`]), against the
//! host: a max, a min and an argmax exactly (each fold alike in any order:
//! a NaN under every number, of equal values the smaller index), a sum
//! within its rounding. And the same timed, for the before-and-after table
//! of a change to the reduction's ladder.

use super::top_k_tests::{Bench, RESIDENT, leak, logits, rows_of};
use eta_dsl::Traced;
use eta_dsl::prelude::*;
use eta_ir::op::tags;
use eta_ir::registry::Port;

/// The reductions here, each its node's tag.
const KINDS: [(&str, u8); 5] = [
    ("sum", tags::REDUCE_SUM),
    ("max", tags::REDUCE_MAX),
    ("min", tags::REDUCE_MIN),
    ("argmax", tags::REDUCE_ARGMAX),
    ("gumbel", tags::GUMBEL_ARGMAX),
];

/// An epilogue taking `rows` rows of `vocab` from a channel and putting
/// each row's reduction `kind`.
fn reduce_program(rows: u32, vocab: u32, kind: &str) -> Traced {
    let mut b = Builder::new(vocab, 16);
    b.outputs(logits(vocab));
    b.bind_port(Port::EmbedTokens, leak(Channel::from([42i32])));
    b.bind_port(Port::EmbedIndptr, leak(Channel::from([0u32, 1])));
    b.bind_port(Port::Fold, leak(Channel::from([u32::MAX])));
    let x_in = leak(Channel::seeded([rows, vocab], dtype::f32));
    let state = leak(Channel::from([7u32, 11]));
    let kind = kind.to_owned();
    let out = leak(Channel::new(
        [rows],
        if matches!(kind.as_str(), "argmax" | "gumbel") {
            dtype::i32
        } else {
            dtype::f32
        },
    ));
    b.stage(Stage::Epilogue, move || {
        let x = x_in.take();
        let reduced = match kind.as_str() {
            "sum" => reduce_sum(x),
            "max" => reduce_max(x),
            "min" => reduce_min(x),
            "argmax" => reduce_argmax(x),
            _ => gumbel_argmax(x, true, 1.0f32, state.take()),
        };
        out.put(&reduced);
    });
    b.build().expect("the reduction epilogue traces")
}

/// The fold of an argmax: the larger value, of equal ones the smaller
/// index, a number over a NaN; every NaN, the first.
fn argmax(row: &[f32]) -> u32 {
    let mut best: Option<usize> = None;
    for (i, &x) in row.iter().enumerate() {
        best = match best {
            None => Some(i),
            Some(b) if row[b].is_nan() && !x.is_nan() => Some(i),
            Some(b) if !x.is_nan() && x > row[b] => Some(i),
            keep => keep,
        };
    }
    u32::try_from(best.unwrap_or(0)).expect("an index")
}

fn check(rows: u32, vocab: u32, kind: &str, tag: u8, shape: &str) {
    let Some(mut bench) = Bench::of(&reduce_program(rows, vocab, kind), vocab, tag, RESIDENT)
    else {
        return;
    };
    let values = rows_of(rows, vocab, 0xa11 ^ u64::from(rows * vocab), shape);
    bench.load(&values);
    bench.pass();
    let (status, got) = bench.read_first(rows as usize);
    let at = format!("{rows}x{vocab} {kind} ({shape})");
    assert_eq!(status, 0, "{at} faulted");
    for (r, row) in values.chunks(vocab as usize).enumerate() {
        let got = got[r];
        match kind {
            "sum" => {
                let exact: f64 = row.iter().map(|&x| f64::from(x)).sum();
                let scale: f64 = row.iter().map(|&x| f64::from(x).abs()).sum();
                let got = f64::from(f32::from_bits(got));
                // A row's every partial sum rounded once in f32 at most
                // log2(len) deep.
                let bound = scale * f64::from(f32::EPSILON) * f64::from(vocab.ilog2() + 2);
                assert!(
                    row.iter().any(|x| x.is_nan()) || (got - exact).abs() <= bound,
                    "{at} row {r}: {got} vs {exact} (bound {bound})"
                );
            }
            "max" | "min" => {
                let numbers = row.iter().copied().filter(|x| !x.is_nan());
                let want = if kind == "max" {
                    numbers.fold(f32::NEG_INFINITY, f32::max)
                } else {
                    numbers.fold(f32::INFINITY, f32::min)
                };
                assert_eq!(f32::from_bits(got), want, "{at} row {r}");
            }
            "argmax" => assert_eq!(got, argmax(row), "{at} row {r}"),
            // A draw: an index of the row.
            _ => assert!(got < vocab, "{at} row {r}: {got}"),
        }
    }
}

#[test]
fn a_reduction_answers_the_host_at_every_row_count() {
    for (rows, vocab) in [
        (1, 1),
        // Rows shorter than the first level's runs, and just past them.
        (3, 20),
        (2, 33),
        (1, 1000),
        (3, 1024),
        (2, 1025),
        (8, 5000),
        // More jobs than the grid's workgroups.
        (40, 151_936),
        (200, 3000),
        (1, 262_144),
    ] {
        for (kind, tag) in KINDS {
            for shape in ["spread", "ties", "coarse"] {
                check(rows, vocab, kind, tag, shape);
            }
        }
    }
}

/// A reduction's time a pass (the least of `SAMPLES` frames of `REPS`
/// passes each, after a warm frame), at row counts and vocabularies prompt
/// scoring and decode sampling take.
/// Run alone, the device otherwise idle:
/// `cargo test --release -p backend-wgpu --features wgpu --lib reduce_bench -- --ignored --nocapture`.
#[test]
#[ignore = "a benchmark: run alone on an idle device"]
fn reduce_bench() {
    const SAMPLES: usize = 7;
    const REPS: u32 = 20;
    for vocab in [32_000u32, 151_936, 262_144] {
        for rows in [1u32, 8, 40, 64] {
            for (kind, tag) in [KINDS[0], KINDS[3], KINDS[4]] {
                let Some(mut bench) =
                    Bench::of(&reduce_program(rows, vocab, kind), vocab, tag, RESIDENT)
                else {
                    return;
                };
                bench.load(&rows_of(rows, vocab, 7, "spread"));
                bench.time(REPS);
                let least = (0..SAMPLES)
                    .map(|_| bench.time(REPS))
                    .fold(f64::INFINITY, f64::min);
                eprintln!(
                    "REDUCE vocab {vocab} rows {rows} {kind}: {:.1} us (scratch {} bytes, grids {:?})",
                    least / 1e3,
                    bench.scratch,
                    bench.grids
                );
            }
        }
    }
}
