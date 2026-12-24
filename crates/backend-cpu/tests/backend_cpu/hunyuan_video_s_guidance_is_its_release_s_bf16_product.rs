//! HunyuanVideo's denoiser embeds the guidance its release hands it: the
//! guidance in the transformer's dtype times 1000, a product of that dtype,
//! `bf16(bf16(g) * 1000)` (hyvideo/diffusion/pipelines/
//! pipeline_hunyuan_video.py:976-985). Its 6.0 is 6016 so, a tie that rounds
//! to even, and 6.03125 (the next bf16 past it, 6031.25) is 6016 as well;
//! 4.3 is bf16's 4.3125, 4312.5 and so 4320, as is 4.32 (4.3125 too).
//!
//! The miniature runs one denoise step on the host over weights drawn here:
//! guidances the release hands over as one value answer one velocity, bit
//! for bit, and 6.0625 (6062.5, so 6048) another.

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
fn guidances_its_release_hands_over_alike_answer_one_velocity() {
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
    let mut context: Vec<f32> = units(102, TEXT * 32).iter().map(|u| 4.0 * u).collect();
    context.resize((TEXT + patches) * 32, 0.0);
    let pooled = units(103, 16);
    let mut velocity = |guidance: f32| {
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
                ("guidance", vec![guidance; 2]),
                ("pooled", [pooled.clone(), pooled.clone()].concat()),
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
    let at_6 = velocity(6.0);
    assert!(at_6 == velocity(6.031_25), "6.0 and 6.03125 are both 6016");
    assert!(at_6 != velocity(6.062_5), "6.0625 is 6048");
    assert!(
        velocity(4.3) == velocity(4.32),
        "4.3 and 4.32 are both 4320"
    );
}
