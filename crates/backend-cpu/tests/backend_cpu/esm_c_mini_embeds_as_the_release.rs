//! esm-c-mini's program run on the host over three lanes of residues, a
//! stream step each (the host's step holds one cache, which lanes sharing it
//! would write over): its hidden rows are the release's own, on the same weights and
//! ids (`esm_c_mini_embeddings.f32`, drawn by `esm_c_mini_embeddings.py` out
//! of Synthyra's `modeling_esm_plusplus.py`), within the bf16 tolerance
//! (relative L2 2e-2, cosine 0.999), and within 1e-3 with every activation f32.
//!
//! What it holds the program to is the release's `residue_scaling_factor`,
//! `sqrt(n_layers / 36)`, which divides each residual: at two layers it
//! multiplies one by 4.24, where a 36-layer model shows nothing of it.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

const GOLDEN: &[u8] = include_bytes!("esm_c_mini_embeddings.f32");
const WIDTH: usize = 256;

/// The lanes the golden was drawn over.
const LANES: [&[u32]; 3] = [&[0, 5, 7, 9, 11, 2], &[0, 5, 32, 9, 32, 13, 2], &[0, 32, 2]];

fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// `count` values in [-1/2, 1/2), each exact in f32: what the golden's
/// generator draws for `name`.
fn units(name: &str, count: usize) -> Vec<f32> {
    let mut seed = fnv(name);
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 40) as i64 - (1 << 23)) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

/// esm-c-mini's trace, its weights and activations the deployments' bf16.
fn trace() -> Trace {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let program = Program::open(&Source::dir(&models), "esm_c_mini.poem")
        .expect("the ESM C miniature's entry opens");
    let knobs = Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    program
        .trace("esm-c-mini", Platform::Cuda, &knobs)
        .expect("the ESM C miniature traces")
}

/// A forward holding the golden's weights.
fn setup(trace: &Trace) -> Forward {
    let shapes: Vec<(String, Vec<u64>)> = (trace.params.iter())
        .map(|p| (p.name.clone(), p.shape.clone()))
        .collect();
    let plane = |name: &str, count: usize| -> Vec<f32> {
        let u = units(name, count);
        if name.ends_with("norm.w") || name.ends_with("_ln.w") {
            return u.iter().map(|u| 1.0 + 0.5 * u).collect();
        }
        let fan_in = (shapes.iter())
            .find(|(n, _)| n == name)
            .and_then(|(_, s)| s.last().copied())
            .unwrap_or_else(|| panic!("the trace holds no `{name}`")) as f32;
        let s = (12.0 / fan_in).sqrt();
        u.iter().map(|u| u * s).collect()
    };
    Forward::new(trace.clone(), None, &plane).expect("esm-c-mini loads")
}

/// The relative L2 distance and cosine of `trace`'s hidden rows from
/// the release's.
fn against_the_release(trace: &Trace) -> (f64, f64) {
    let mut forward = setup(trace);
    let mut got: Vec<f32> = Vec::new();
    for ids in LANES {
        let step = StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&Request::new(ids.len() as u32, false)),
                rows: ids.len(),
                clip: None,
            }],
            inputs: Vec::new(),
            tokens: ids.to_vec(),
        };
        let outs = forward.stream(&step).expect("the encode step runs");
        let out = (outs.iter())
            .find(|o| o.name == "embeddings")
            .expect("the step reads out its embeddings");
        assert_eq!((out.rows, out.width), (ids.len(), WIDTH), "a row a token");
        let Values::F32(rows) = &out.values else {
            panic!("float embeddings");
        };
        got.extend(rows);
    }
    let want: Vec<f32> = GOLDEN
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(got.len(), want.len());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>();
    let diff: Vec<f32> = got.iter().zip(&want).map(|(a, b)| a - b).collect();
    let rel = (dot(&diff, &diff) / dot(&want, &want)).sqrt();
    let cos = dot(&got, &want) / (dot(&got, &got) * dot(&want, &want)).sqrt();
    (rel, cos)
}

#[test]
fn esm_c_mini_embeds_as_the_release() {
    let mut trace = trace();
    let (rel, cos) = against_the_release(&trace);
    eprintln!("esm-c-mini embeddings vs the release: rel L2 {rel:.3e}, cosine {cos:.6}");
    // Two layers scale each residual by 4.24, which bf16's rounding grows
    // with: the f32 run below holds the arithmetic itself.
    assert!(rel <= 2e-2, "relative L2 {rel}");
    assert!(cos >= 0.999, "cosine {cos}");
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == poem_ir::Dtype::Bf16
        {
            *dtype = poem_ir::Dtype::F32;
        }
    }
    let (rel, cos) = against_the_release(&trace);
    eprintln!("every activation f32: rel L2 {rel:.3e}, cosine {cos:.8}");
    assert!(rel <= 1e-3, "relative L2 {rel} with every activation f32");
}
