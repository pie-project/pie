//! SD 3.5's CLIP-L reads out its final rows projected by the release's
//! `text_projection`, as diffusers' `CLIPTextModelWithProjection` pools
//! them (`text_embeds`), after its penultimate layer's rows.
//!
//! The miniature runs its `text` reading on the host with every weight zero
//! but the final norm's bias and the projection: each final row is then the
//! bias, and each projected row the projection of it.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

const TOKENS: usize = 8;
const HIDDEN: usize = 64;

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// sd35-mini's trace, its weights and activations the deployments' bf16.
fn trace() -> Trace {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let program = Program::open(&Source::dir(&models), "sd35_mini.poem")
        .expect("the SD 3.5 miniature's entry opens");
    let knobs = Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    program
        .trace("sd35-mini", Platform::Cuda, &knobs)
        .expect("the SD 3.5 miniature traces")
}

#[test]
fn sd35_s_clip_l_reads_out_its_rows_projected() {
    let trace = trace();
    // The bias and the projection: small multiples of 1/8, exact in bf16.
    let bias: Vec<f32> = (0..HIDDEN).map(|i| ((i % 9) as f32 - 4.0) / 8.0).collect();
    let proj: Vec<f32> = (0..HIDDEN * HIDDEN)
        .map(|i| (((i * 7) % 11) as f32 - 5.0) / 8.0)
        .collect();
    let plane = |name: &str, count: usize| -> Vec<f32> {
        match name {
            "te1.final_norm.bias" => bias.clone(),
            "te1.text_proj" => proj.clone(),
            _ => vec![0.0; count],
        }
    };
    let word = trace
        .facts
        .word(&Request::new(TOKENS as u32, false).switched("reading", "text"));
    let step = StreamStep {
        lanes: vec![StreamLane {
            word,
            rows: TOKENS,
            clip: None,
        }],
        inputs: Vec::new(),
        tokens: (0..TOKENS as u32).collect(),
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("sd35-mini loads");
    let outs = forward.stream(&step).expect("the text reading runs");
    // Its rows read out joined: the penultimate layer's, then the final
    // rows projected.
    let projected: Vec<f32> = match outs.iter().find(|o| o.name == "hidden") {
        Some(Output {
            values: Values::F32(v),
            rows,
            width,
            ..
        }) => {
            assert_eq!((*rows, *width), (TOKENS, 2 * HIDDEN));
            v.chunks(2 * HIDDEN)
                .flat_map(|r| r[HIDDEN..].to_vec())
                .collect()
        }
        _ => panic!("CLIP-L reads out no rows"),
    };
    let want: Vec<f32> = (0..HIDDEN)
        .map(|o| {
            let row = &proj[o * HIDDEN..(o + 1) * HIDDEN];
            bf16(row.iter().zip(&bias).map(|(w, b)| w * b).sum())
        })
        .collect();
    for (r, got) in projected.chunks(HIDDEN).enumerate() {
        for (o, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-2 * (1.0 + w.abs()),
                "row {r}, column {o}: {g}, where the projection gives {w}"
            );
        }
    }
}
