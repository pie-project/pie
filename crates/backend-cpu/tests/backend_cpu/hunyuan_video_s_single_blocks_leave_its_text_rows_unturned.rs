//! HunyuanVideo's single blocks turn the picture's rows alone: its release
//! rotates `query[:, :-text]` and `key[:, :-text]`, the text rows past them
//! unturned (diffusers' transformer_hunyuan_video.py:84-105). No block of it
//! places a text row, so its velocity is the same whatever order its prompt's
//! rows come in.
//!
//! The miniature runs one denoise step on the host over weights drawn here:
//! the prompt's rows in reverse answer the velocity they answer in order, to
//! the rounding of the attention's sums; a text row turned by its index (at
//! `(i, 0, 0)`) moves it by far more.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::Platform;
use poem::star::Knobs;
use poem_ir::Request;

/// The prompt's rows, and the latent's frames, height and width.
const TEXT: usize = 5;
const CLIP: [u32; 3] = [1, 4, 6];

fn units(salt: u64, count: usize) -> Vec<f32> {
    let mut seed = salt.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 40) as i64 - (1 << 23)) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

#[test]
fn its_prompt_s_rows_in_any_order_answer_one_velocity() {
    let source = poem_compiler::testing::sized_source("hunyuan_video.poem")
        .expect("the tests hold a HunyuanVideo miniature");
    let trace = poem_compiler::catalog::open_spelled(&source, "hunyuan_video(size=mini)")
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace("hunyuan_video_mini", Platform::Cuda, &Knobs::default())
        .expect("the HunyuanVideo miniature traces");
    let salt = std::cell::Cell::new(0u64);
    let plane = |_: &str, len: usize| {
        salt.set(salt.get() + 1);
        units(salt.get(), len).iter().map(|u| u / 4.0).collect()
    };
    let mut host = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let word = |stream: &str| {
        let asked = Request::new(TEXT as u32, false).switched("reading", "denoise");
        (trace.facts).word(
            &asked
                .switched("stream", stream)
                .switched("positions", "computed"),
        )
    };
    let patches = (CLIP[0] * CLIP[1] / 2 * CLIP[2] / 2) as usize;
    let latents = units(101, CLIP.iter().product::<u32>() as usize * 16);
    let prompt: Vec<f32> = units(102, TEXT * 32).iter().map(|u| 4.0 * u).collect();
    let pooled = units(103, 16);
    let mut velocity = |rows: &[f32]| {
        let mut context = rows.to_vec();
        context.resize((TEXT + patches) * 32, 0.0);
        let step = StreamStep {
            lanes: vec![
                StreamLane {
                    word: word("context"),
                    rows: TEXT,
                    clip: None,
                },
                StreamLane {
                    word: word("latents"),
                    rows: patches,
                    clip: Some(CLIP),
                },
            ],
            inputs: vec![
                ("timestep", vec![875.0; 2]),
                ("guidance", vec![6.0; 2]),
                ("pooled", [pooled.clone(), pooled.clone()].concat()),
                ("context", context),
                ("latents", latents.clone()),
            ],
            tokens: Vec::new(),
        };
        let outs = host.stream(&step).unwrap_or_else(|e| panic!("{e:#}"));
        match outs.iter().find(|o| o.name == "velocity") {
            Some(Output {
                values: Values::F32(v),
                ..
            }) => v.clone(),
            _ => panic!("the step reads out no velocity"),
        }
    };
    let reversed: Vec<f32> = prompt.chunks(32).rev().flatten().copied().collect();
    let (ahead, behind) = (velocity(&prompt), velocity(&reversed));
    let apart = ahead
        .iter()
        .zip(&behind)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    let norm = ahead.iter().map(|a| a * a).sum::<f32>().sqrt();
    assert!(
        apart <= 1e-5 * norm,
        "the prompt's rows in reverse move the velocity by {} of it: a text row is turned",
        apart / norm
    );
}
