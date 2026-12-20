//! `attn.channel` on the host: a channel attends its group's channels,
//! scored by their planes' product over its clip's rows over the square root
//! of how many rows it has. Two clips of different sizes in one step answer
//! the worked values, and each answers them alone: no row of one is read
//! for the other.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::InputAxis;

/// Two groups of two channels.
const C: usize = 4;

struct Channels;

impl ForwardHybrid for Channels {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("qkv", Dtype::Bf16, InputAxis::Voxel, 3 * C as u32, None);
        let (q, k, v) = gather::split_qkv(&x, C as u32, C as u32);
        poem::output(
            "o",
            &attn::channel(&q, &k, &v, &grid, 2).unwrap(),
            Some(&grid),
        );
    }
}

/// The step's `o` over `clips`, each its box and its `[q, k, v]` rows.
fn step(clips: &[([u32; 3], Vec<f32>)]) -> Vec<f32> {
    let trace = poem::trace_hybrid("channels", &Channels, Platform::Cuda);
    let mut forward =
        Forward::new(trace, None, &|_: &str, _: usize| Vec::new()).expect("no weights to load");
    let outs = forward
        .stream(&StreamStep {
            lanes: clips
                .iter()
                .map(|(b, _)| StreamLane {
                    word: 0,
                    rows: (b[0] * b[1] * b[2]) as usize,
                    clip: Some(*b),
                })
                .collect(),
            inputs: vec![(
                "qkv",
                clips.iter().flat_map(|(_, x)| x.iter().copied()).collect(),
            )],
            tokens: Vec::new(),
        })
        .expect("the step runs");
    match &outs.iter().find(|o| o.name == "o").expect("an `o`").values {
        Values::F32(o) => o.clone(),
        Values::I32(_) => panic!("`o` is a float output"),
    }
}

/// Rows whose queries are all 1 and whose keys are 1 in the first channel of
/// the first group and in the second of the second, 0 in the others, so the
/// scores of `n` rows are `sqrt(n)` and 0; row `r` holds the values `r` and
/// `-r` in the first group, 1 and 3 in the second.
fn rows(n: usize) -> Vec<f32> {
    (0..n)
        .flat_map(|r| {
            let r = r as f32;
            [1., 1., 1., 1., 1., 0., 0., 1., r, -r, 1., 3.]
        })
        .collect()
}

/// What those rows answer where the attended channel's weight is `p`.
fn worked(n: usize, p: f32) -> Vec<f32> {
    (0..n)
        .flat_map(|r| {
            let first = r as f32 * (2.0 * p - 1.0);
            let second = 3.0 * p + (1.0 - p);
            [first, first, second, second]
        })
        .collect()
}

#[test]
fn a_channel_attends_its_group_within_its_clip() {
    // 1 x 2 x 2 rows score 4 / sqrt(4) = 2: e^2 / (e^2 + 1). One row scores 1.
    let (four, one) = (([1, 2, 2], rows(4)), ([1, 1, 1], rows(1)));
    let (of_four, of_one) = (worked(4, 0.880_797_1), worked(1, 0.731_058_6));
    let close = |got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            // (an output is a bf16 row)
            assert!(
                (a - b).abs() <= b.abs() / 128.0 + 1e-6,
                "{got:?}, not {want:?}"
            );
        }
    };
    let (alone_four, alone_one) = (
        step(std::slice::from_ref(&four)),
        step(std::slice::from_ref(&one)),
    );
    close(&alone_four, &of_four);
    close(&alone_one, &of_one);
    assert_eq!(
        step(&[four.clone(), one.clone()]),
        [alone_four.clone(), alone_one.clone()].concat()
    );
    assert_eq!(step(&[one, four]), [alone_one, alone_four].concat());
}
