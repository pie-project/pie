//! A gather of several rows a token (each routed expert's own row, eight
//! experts a token) out of a table streamed by its rows, two layers of it in
//! each of two classes: the load stages a row an id, and every token's rows are
//! the ones its own layer's routes name, wherever its class starts in the fire,
//! by the sum the host computes of them.

use std::collections::BTreeMap;

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::ops::{elemwise, gather, linear, sampling};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, loaded_over};
use crate::backend;

const STREAMS: [&str; 2] = ["prompt", "decode"];
const LAYERS: u32 = 2;
const VOCAB: u32 = 64;
const EXPERTS: u32 = 16_384;
const WIDTH: u32 = 1024;
const TOP: u32 = 8;
const LANES: u32 = 8;

struct Routed;

impl ForwardHybrid for Routed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let table = |name: String, rows: u32, wide: u32| {
            Weight::sym(name, [u64::from(rows), u64::from(wide)], Dtype::Bf16)
        };
        let arms = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let sums: Vec<Value> = (0..LAYERS)
                .map(|layer| {
                    let scores = table(format!("scores.{layer}"), VOCAB, EXPERTS);
                    let scores = gather::embed(&own.tokens(), &scores, VOCAB);
                    let (gains, routes) =
                        sampling::top_k(&elemwise::cast(&scores, Dtype::F32), TOP);
                    let rows = table(format!("rows.{layer}"), EXPERTS, WIDTH);
                    let rows = gather::embed(&routes, &rows, EXPERTS);
                    elemwise::cast(&linear::weighted_sum(&rows, &gains), Dtype::F32)
                })
                .collect();
            gather::concat_cols(&sums.iter().collect::<Vec<_>>())
        });
        let y = Value::merge(arms.to_vec());
        poem::output(
            "logits",
            &gather::gather_rows(&y, &inputs.readout_rows()),
            None,
        );
    }
}

/// The experts token `t` routes to in `layer`, the best first.
fn routes(layer: u32, t: u32) -> [u32; TOP as usize] {
    std::array::from_fn(|k| (t * 257 + layer * 5_003 + k as u32 * 1_999 + 13) % EXPERTS)
}

/// The best route's gain, and each after it one less.
fn gain(k: usize) -> f32 {
    (TOP as usize - k) as f32
}

fn value(layer: u32, expert: u32, column: u32) -> f32 {
    ((expert * 37 + column * 11 + layer * 29 + expert / 61) % 61) as f32 / 64.0 - 0.5
}

fn planes() -> BTreeMap<String, (Vec<u64>, Vec<f32>)> {
    let mut planes = BTreeMap::new();
    for layer in 0..LAYERS {
        let mut scores = vec![0.0f32; (VOCAB * EXPERTS) as usize];
        for t in 0..VOCAB {
            for (k, expert) in routes(layer, t).into_iter().enumerate() {
                scores[(t * EXPERTS + expert) as usize] = gain(k);
            }
        }
        let rows = (0..EXPERTS)
            .flat_map(|expert| (0..WIDTH).map(move |column| value(layer, expert, column)))
            .collect();
        let of = |rows: u32, wide: u32| vec![u64::from(rows), u64::from(wide)];
        planes.insert(format!("scores.{layer}"), (of(VOCAB, EXPERTS), scores));
        planes.insert(format!("rows.{layer}"), (of(EXPERTS, WIDTH), rows));
    }
    planes
}

/// What token `t` answers: each layer's routed rows by their gains.
fn wanted(t: u32) -> Vec<f32> {
    (0..LAYERS)
        .flat_map(|layer| {
            let routes = routes(layer, t);
            (0..WIDTH).map(move |column| {
                (routes.iter().enumerate())
                    .map(|(k, &expert)| gain(k) * value(layer, expert, column))
                    .sum()
            })
        })
        .collect()
}

#[test]
fn a_token_s_routed_rows_are_its_own_behind_another_class() {
    let boot = backend::DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::bare_boot()
    };
    let Some(Loaded {
        mut engine,
        trace,
        dir,
        ..
    }) = loaded_over("routed-rows", &Routed, planes(), LANES, None, boot, 1)
    else {
        return;
    };
    let mut wrong = Vec::new();
    for (fire, ahead) in [0u32, 1, 2, 3, 7, 17].into_iter().enumerate() {
        let said = |lane: u32, rows: u32| -> Vec<u32> {
            (0..rows)
                .map(|r| (r * 5 + 3 + lane * 23 + fire as u32 * 11) % VOCAB)
                .collect()
        };
        let fed: Vec<(usize, Vec<u32>)> = [(0, said(0, ahead)), (1, said(1, 9))]
            .into_iter()
            .filter(|(_, tokens)| !tokens.is_empty())
            .collect();
        let lanes = (0u32..)
            .zip(&fed)
            .map(|(slot, (stream, tokens))| Lane {
                slot,
                word: (trace.facts).word(
                    &Request::new(tokens.len() as u32, false).switched("stream", STREAMS[*stream]),
                ),
                readout: Readout::Rows((0..tokens.len() as u32).collect()),
                tokens: tokens.clone(),
                kv_less: true,
                ..Lane::default()
            })
            .collect();
        let step = Step {
            lanes,
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        for ((stream, tokens), read) in fed.iter().zip(&ticket.steps[0].readouts) {
            let wide = (LAYERS * WIDTH) as usize;
            assert_eq!(read.values.len(), tokens.len() * wide, "a row a token");
            for (row, (&t, got)) in tokens.iter().zip(read.values.chunks(wide)).enumerate() {
                let want = wanted(t);
                for layer in 0..LAYERS as usize {
                    let of = layer * WIDTH as usize..(layer + 1) * WIDTH as usize;
                    let (got, want) = (&got[of.clone()], &want[of]);
                    let top = want.iter().fold(0.0f32, |top, v| top.max(v.abs()));
                    let near = |(a, b): (&f32, &f32)| (a - b).abs() <= top / 64.0;
                    let off = got.iter().zip(want).position(|pair| !near(pair));
                    if let Some(at) = off {
                        wrong.push(format!(
                            "{ahead} rows ahead, {} row {row}, layer {layer}: {} for {}",
                            STREAMS[*stream], got[at], want[at]
                        ));
                    }
                }
            }
        }
    }
    let shell = engine.shell_mut().expect("loaded");
    let streamed =
        (shell.asked_kernels().iter()).any(|kernel| kernel.starts_with("gather_embed_tabled"));
    assert!(
        streamed,
        "a table gathered by ids alone streams by its rows"
    );
    assert!(
        wrong.is_empty(),
        "{} rows of a layer apart:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
