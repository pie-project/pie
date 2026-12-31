//! SD 3.5's denoiser lays its patches as diffusers' `SD3Transformer2DModel`
//! does: each patch adds its row of the `pos_max`² position table with the
//! patch grid centred in the table (`PatchEmbed.cropped_pos_embed`), and the
//! final projection's row `(p * patch + q) * channels + c` of the release
//! lands at the latent's pixel `(patch * h + p, patch * w + q)`, channel `c`.
//!
//! The miniature runs one denoise step on the host with every weight zero
//! but the position table and the final projection, so each joint block
//! adds nothing and the velocity is the projection of each patch's table
//! row, layer-normed: here worked out as diffusers works it out.

use crate::common::bf16;
use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::Knobs;
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

const TEXT: usize = 8;
/// The latent's height and width, and its patch grid's.
const H: usize = 16;
const W: usize = 16;
const PATCH: usize = 2;
const CHANNELS: usize = 16;
const DIM: usize = 128;
const POS_MAX: usize = 16;
const CONTEXT: usize = 128;
const POOLED: usize = 128;
const BLOCKS: usize = 3;
const EPS: f32 = 1e-6;

fn units(salt: u64, count: usize) -> Vec<f32> {
    let mut seed = salt.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 40) as i64 - (1 << 23)) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

/// sd35-mini's trace, its weights and activations the deployments' bf16.
fn trace() -> Trace {
    let source = poem_compiler::testing::sized_source("sd35.poem")
        .expect("the tests hold an SD 3.5 miniature");
    let program = poem_compiler::catalog::open_spelled(&source, "sd35(size=mini)")
        .expect("the SD 3.5 miniature's entry opens");
    let knobs = Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    program
        .trace("sd35_mini", Platform::Cuda, &knobs)
        .expect("the SD 3.5 miniature traces")
}

/// The position table, `[pos_max², dim]`, and the release's final
/// projection, `[patch² * channels, dim]` and its bias: each value exact
/// in bf16.
struct Drawn {
    table: Vec<f32>,
    proj: Vec<f32>,
    bias: Vec<f32>,
}

fn drawn() -> Drawn {
    let rows = PATCH * PATCH * CHANNELS;
    let exact = |v: Vec<f32>| v.into_iter().map(bf16).collect();
    Drawn {
        table: exact(
            units(1, POS_MAX * POS_MAX * DIM)
                .iter()
                .map(|u| 4.0 * u)
                .collect(),
        ),
        proj: exact(units(2, rows * DIM).iter().map(|u| u / 4.0).collect()),
        bias: exact(units(3, rows)),
    }
}

/// The velocity, `[H * W, channels]`, as diffusers computes it.
fn diffusers(d: &Drawn) -> Vec<f32> {
    let (gh, gw) = (H / PATCH, W / PATCH);
    let (top, left) = ((POS_MAX - gh) / 2, (POS_MAX - gw) / 2);
    let mut velocity = vec![0f32; H * W * CHANNELS];
    for h in 0..gh {
        for w in 0..gw {
            let at = ((top + h) * POS_MAX + left + w) * DIM;
            let x = &d.table[at..at + DIM];
            let mean = x.iter().sum::<f32>() / DIM as f32;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / DIM as f32;
            let normed: Vec<f32> = x.iter().map(|v| (v - mean) / (var + EPS).sqrt()).collect();
            for p in 0..PATCH {
                for q in 0..PATCH {
                    for c in 0..CHANNELS {
                        let row = (p * PATCH + q) * CHANNELS + c;
                        let weights = &d.proj[row * DIM..(row + 1) * DIM];
                        let out = weights.iter().zip(&normed).map(|(a, b)| a * b).sum::<f32>()
                            + d.bias[row];
                        let pixel = (PATCH * h + p) * W + PATCH * w + q;
                        velocity[pixel * CHANNELS + c] = out;
                    }
                }
            }
        }
    }
    velocity
}

/// The velocity the miniature computes over the same weights, the
/// release's projection read as `checkpoints_of` reads it: a patch's
/// channels first.
fn served(trace: &Trace, d: &Drawn) -> Vec<f32> {
    let cells = PATCH * PATCH;
    let plane = |name: &str, count: usize| -> Vec<f32> {
        match name {
            "dit.pos_embed" => d.table.clone(),
            "dit.proj_out.w" => (0..count)
                .map(|i| {
                    let (row, k) = (i / DIM, i % DIM);
                    let (c, cell) = (row / cells, row % cells);
                    d.proj[(cell * CHANNELS + c) * DIM + k]
                })
                .collect(),
            "dit.proj_out.bias" => (0..count)
                .map(|row| d.bias[(row % cells) * CHANNELS + row / cells])
                .collect(),
            _ => vec![0.0; count],
        }
    };
    velocity(trace, &plane, [0.0; BLOCKS])
}

/// The velocity of one denoise step over the weights `plane` holds, its
/// lanes leaving out the blocks `skips` marks.
fn velocity(
    trace: &Trace,
    plane: &dyn Fn(&str, usize) -> Vec<f32>,
    skips: [f32; BLOCKS],
) -> Vec<f32> {
    let word = |stream: &str| {
        let r = Request::new(TEXT as u32, false)
            .switched("reading", "denoise")
            .switched("stream", stream);
        trace.facts.word(&r)
    };
    let image_rows = (H / PATCH) * (W / PATCH);
    let step = StreamStep {
        lanes: vec![
            StreamLane {
                word: word("context"),
                rows: TEXT,
                clip: None,
            },
            StreamLane {
                word: word("latents"),
                rows: image_rows,
                clip: Some([1, H as u32, W as u32]),
            },
        ],
        inputs: vec![
            ("timestep", vec![500.0; 2]),
            ("pooled", units(4, POOLED).repeat(2)),
            ("context", units(5, (TEXT + image_rows) * CONTEXT)),
            ("latents", units(6, H * W * CHANNELS)),
            ("skips", [skips; 2].concat()),
        ],
        tokens: Vec::new(),
    };
    let mut forward = Forward::new(trace.clone(), None, plane).expect("sd35_mini loads");
    let outs = forward.stream(&step).expect("the denoise step runs");
    match outs.iter().find(|o| o.name == "velocity") {
        Some(Output {
            values: Values::F32(v),
            rows,
            width,
            ..
        }) => {
            assert_eq!((*rows, *width), (H * W, CHANNELS));
            v.clone()
        }
        _ => panic!("the step reads out no velocity"),
    }
}

#[test]
fn sd35_s_denoiser_lays_its_patches_as_diffusers() {
    let d = drawn();
    let (got, want) = (served(&trace(), &d), diffusers(&d));
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>();
    let diff: Vec<f32> = got.iter().zip(&want).map(|(a, b)| a - b).collect();
    let rel = (dot(&diff, &diff) / dot(&want, &want)).sqrt();
    assert!(rel <= 1e-2, "relative L2 {rel} from diffusers' velocity");
}

/// A block a lane skips leaves the text's rows and the picture's as it read
/// them: what the same block does whose weights are all zero, its gates shut.
#[test]
fn a_skipped_block_is_one_that_adds_nothing() {
    let trace = trace();
    let drawn = |zeroed: &str, skips: [f32; BLOCKS]| {
        let plane = |name: &str, count: usize| -> Vec<f32> {
            if !zeroed.is_empty() && name.starts_with(zeroed) {
                return vec![0.0; count];
            }
            let salt = (name.bytes()).fold(7, |h: u64, b| h.wrapping_mul(31) + u64::from(b));
            units(salt, count).iter().map(|u| bf16(u / 4.0)).collect()
        };
        velocity(&trace, &plane, skips)
    };
    let whole = drawn("", [0.0; BLOCKS]);
    assert!(whole.iter().all(|x| x.is_finite()));
    for block in 0..BLOCKS {
        let mut skips = [0.0; BLOCKS];
        skips[block] = 1.0;
        let skipped = drawn("", skips);
        assert_eq!(
            skipped,
            drawn(&format!("dit.blocks.{block}."), [0.0; BLOCKS]),
            "block {block}"
        );
        assert_ne!(skipped, whole, "block {block}");
    }
}
