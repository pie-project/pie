//! FLUX.2's denoiser embeds the timestep and guidance its release hands it,
//! each a product of bf16: the timestep in the latents' dtype over 1000 and
//! times 1000, `bf16(bf16(bf16(t) / 1000) * 1000)`, the guidance
//! `bf16(bf16(g) * 1000)` (diffusers' pipelines/flux2/pipeline_flux2.py:951,
//! 965, 977; models/transformers/transformer_flux2.py:1284-1287). A
//! timestep of 875 and one of 877 are both bf16's 876, over 1000 0.875,
//! times 1000 876 again; 872 is 0.87109375 so, and 872 again. A guidance of
//! 4.0 is 4000 (bf16's 4000), 4.001 too, and 4.02 (4.03125, 4031.25) 4032.
//!
//! The tests' miniature runs one denoise step on the host over weights
//! drawn here: what the release hands over as one value answers one
//! velocity, bit for bit, and another value another.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::Platform;
use poem::star::Knobs;
use poem_ir::Request;

/// The prompt's rows, the latent's frames, height and width, and its
/// channels, the context's width and the rope's axes.
const TEXT: usize = 4;
const CLIP: [u32; 3] = [1, 4, 4];
const CHANNELS: usize = 32;
const CONTEXT: usize = 192;
const AXES: usize = 4;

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
fn timesteps_and_guidances_its_release_hands_over_alike_answer_one_velocity() {
    let source = poem_compiler::testing::sized_source("flux2.poem")
        .expect("the tests hold a FLUX.2 miniature");
    let trace = poem_compiler::catalog::open_spelled(&source, "flux2(size=mini)")
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace("flux2_mini", Platform::Cuda, &Knobs::default())
        .expect("the FLUX.2 miniature traces");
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
                .switched("positions", "given"),
        )
    };
    let patches = (CLIP[1] / 2 * CLIP[2] / 2) as usize;
    let rows = TEXT + patches;
    let latents = units(101, CLIP.iter().product::<u32>() as usize * CHANNELS);
    let mut context: Vec<f32> = units(102, TEXT * CONTEXT).iter().map(|u| 4.0 * u).collect();
    context.resize(rows * CONTEXT, 0.0);
    let positions: Vec<f32> = (0..rows * AXES).map(|i| (i / AXES) as f32).collect();
    let mut velocity = |timestep: f32, guidance: f32| {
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
                ("timestep", vec![timestep; 2]),
                ("guidance", vec![guidance; 2]),
                ("positions", positions.clone()),
                ("context", context.clone()),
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
    let at_875 = velocity(875.0, 4.0);
    assert!(at_875 == velocity(877.0, 4.0), "875 and 877 are both 876");
    assert!(at_875 != velocity(872.0, 4.0), "872 is 872");
    assert!(
        at_875 == velocity(875.0, 4.001),
        "4.0 and 4.001 are both 4000"
    );
    assert!(at_875 != velocity(875.0, 4.02), "4.02 is 4032");
}
