//! A served stream step continues its forward's caches: Florence-2's decode
//! (a lane of tokens holding kv, attending its own rows and, across, the
//! rows a `memory` lane feeds) stepped a row at a time, each step at its
//! position, reads out the logits one step of every row reads out.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

const D: usize = 64;
const MEMORY: usize = 3;

fn plane(name: &str, count: usize) -> Vec<f32> {
    let mut seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            if name.contains("norm") || name.ends_with("ln.weight") {
                1.0 + 0.5 * unit
            } else {
                0.2 * unit
            }
        })
        .collect()
}

fn word(trace: &Trace, rows: usize, stream: &str) -> u64 {
    (trace.facts).word(
        &Request::new(rows as u32, false)
            .switched("reading", "decode")
            .switched("stream", stream),
    )
}

/// One step of `tokens` at `positions` beside the memory lane, its last token
/// row's logits.
fn step(fwd: &mut Forward, trace: &Trace, tokens: &[u32], positions: &[i32]) -> Vec<f32> {
    let n = tokens.len();
    let memory: Vec<f32> = (0..MEMORY * D)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let mut fed = vec![0.0; n * D];
    fed.extend(memory);
    let mut at = positions.to_vec();
    at.extend(0..MEMORY as i32);
    let mut toks = tokens.to_vec();
    toks.resize(n + MEMORY, 0);
    let outs = fwd
        .stream_served(
            &StreamStep {
                lanes: vec![
                    StreamLane {
                        word: word(trace, n, "tokens"),
                        rows: n,
                        clip: None,
                    },
                    StreamLane {
                        word: word(trace, MEMORY, "memory"),
                        rows: MEMORY,
                        clip: None,
                    },
                ],
                inputs: vec![("memory", fed)],
                tokens: toks,
            },
            &[n as i32 - 1],
            &at,
        )
        .unwrap_or_else(|why| panic!("the step runs: {why}"));
    match outs.into_iter().find(|out| out.name == "logits") {
        Some(Output {
            values: Values::F32(v),
            rows: 1,
            ..
        }) => v,
        other => panic!("the step reads out one row of logits: {other:?}"),
    }
}

#[test]
fn a_stream_step_continues_its_lane_s_kv() {
    let trace = poem_compiler::catalog::trace_of(
        "florence2(size=base, layers=1, vocab=96, d_model=64, heads=2, ffn=128)",
        Dtype::F32,
        Dtype::F32,
        Platform::Cuda,
    );
    let tokens = [2u32, 0, 17, 40];
    let whole = {
        let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
        step(&mut fwd, &trace, &tokens, &[0, 1, 2, 3])
    };
    let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let mut last = Vec::new();
    for (at, &token) in tokens.iter().enumerate() {
        last = step(&mut fwd, &trace, &[token], &[at as i32]);
    }
    assert_eq!(whole.len(), last.len());
    let worst = (whole.iter().zip(&last))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // (and the rows before it are read: the last alone reads out other logits)
    let alone = {
        let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
        step(&mut fwd, &trace, &tokens[3..], &[0])
    };
    let apart = (whole.iter().zip(&alone))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        apart > 1e-3,
        "the last row alone reads out what every row does"
    );
    assert!(
        worst < 1e-4,
        "a row at a time reads out what one step does (off by {worst})"
    );
}
