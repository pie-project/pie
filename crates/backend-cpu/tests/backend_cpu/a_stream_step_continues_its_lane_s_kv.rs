//! A served stream step continues its forward's caches: Florence-2's decode
//! (its memory's keys and values appended first to its decoder's kv by a
//! `memory` step, then a lane of tokens past them, attending its own rows
//! and the memory's) stepped a row at a time, each step at its position,
//! reads out the logits one step of every row reads out.

use backend_cpu::Forward;
use backend_cpu::forward::{Fire, Output, StreamLane, StreamStep, Values};
use poem::{Dtype, Platform};
use poem_compiler::testing;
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

/// The memory's step: its rows at the decoder's first slots, read out none.
fn remember(fwd: &mut Forward, trace: &Trace) {
    let memory: Vec<f32> = (0..MEMORY * D)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let at: Vec<i32> = (0..MEMORY as i32).collect();
    fwd.stream_served(
        &StreamStep {
            lanes: vec![StreamLane {
                word: word(trace, MEMORY, "memory"),
                rows: MEMORY,
                clip: None,
            }],
            inputs: vec![("memory", memory)],
            tokens: vec![0; MEMORY],
        },
        &[],
        &at,
    )
    .unwrap_or_else(|why| panic!("the memory's step runs: {why}"));
}

/// One step of `tokens` at `positions` past the memory, its last token row's
/// logits.
fn step(fwd: &mut Forward, trace: &Trace, tokens: &[u32], positions: &[i32]) -> Vec<f32> {
    let n = tokens.len();
    let at: Vec<i32> = positions.iter().map(|p| p + MEMORY as i32).collect();
    let outs = fwd
        .stream_served(
            &StreamStep {
                lanes: vec![StreamLane {
                    word: word(trace, n, "tokens"),
                    rows: n,
                    clip: None,
                }],
                inputs: vec![
                    ("memory_rows", vec![MEMORY as f32; n]),
                    ("memory_last", vec![(MEMORY - 1) as f32; n]),
                ],
                tokens: tokens.to_vec(),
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
        remember(&mut fwd, &trace);
        step(&mut fwd, &trace, &tokens, &[0, 1, 2, 3])
    };
    let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    remember(&mut fwd, &trace);
    let mut last = Vec::new();
    for (at, &token) in tokens.iter().enumerate() {
        last = step(&mut fwd, &trace, &[token], &[at as i32]);
    }
    let worst = testing::worst(&whole, &last);
    // (and the rows before it are read: the last alone reads out other logits)
    let alone = {
        let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
        remember(&mut fwd, &trace);
        step(&mut fwd, &trace, &tokens[3..], &[0])
    };
    let apart = testing::worst(&whole, &alone);
    assert!(
        apart > 1e-3,
        "the last row alone reads out what every row does"
    );
    assert!(
        worst < 1e-4,
        "a row at a time reads out what one step does (off by {worst})"
    );
}

/// Two requests' lanes in one step, each its own sequence of its own length:
/// each reads out what it reads out alone.
#[test]
fn a_request_beside_another_answers_as_alone() {
    let trace = poem_compiler::catalog::trace_of(
        "gpt2(size=small, layers=2, vocab=96, hidden=64, heads=2, head_dim=32, inter=128)",
        Dtype::F32,
        Dtype::F32,
        Platform::Cuda,
    );
    let requests: [&[u32]; 2] = [&[2, 0, 17, 40], &[9, 33, 5]];
    // each request's prompt, then one row past it
    let fires = [
        requests.map(|r| (0, &r[..r.len() - 1])),
        requests.map(|r| (r.len() - 1, &r[r.len() - 1..])),
    ];
    let run = |of: &[usize]| -> Vec<Vec<f32>> {
        let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
        (fires.iter())
            .map(|fire| {
                let lanes: Vec<_> = of.iter().map(|&r| fire[r]).collect();
                let step = StreamStep {
                    lanes: (lanes.iter())
                        .map(|(_, tokens)| StreamLane {
                            word: (trace.facts).word(&Request::new(tokens.len() as u32, false)),
                            rows: tokens.len(),
                            clip: None,
                        })
                        .collect(),
                    inputs: Vec::new(),
                    tokens: lanes.iter().flat_map(|(_, t)| t.to_vec()).collect(),
                };
                let positions: Vec<i32> = (lanes.iter())
                    .flat_map(|(at, tokens)| (0..tokens.len()).map(move |r| (at + r) as i32))
                    .collect();
                let fire = Fire {
                    positions: Some(&positions),
                    ..Fire::default()
                };
                let outs = fwd.stream_fire(&step, &fire).expect("the step runs");
                match outs.into_iter().find(|out| out.name == "logits") {
                    Some(Output {
                        values: Values::F32(v),
                        ..
                    }) => v,
                    other => panic!("the step reads out logits: {other:?}"),
                }
            })
            .collect()
    };
    let (first, second, beside) = (run(&[0]), run(&[1]), run(&[0, 1]));
    for (at, together) in beside.iter().enumerate() {
        let apart = [&first[at][..], &second[at][..]].concat();
        assert_eq!(together, &apart, "fire {at}");
    }
}
