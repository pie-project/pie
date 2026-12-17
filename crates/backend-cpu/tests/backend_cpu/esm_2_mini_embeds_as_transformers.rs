//! ESM-2 at a miniature width (`MINI`) run on the host as one stream step (three lanes of
//! residues: none masked, two masked, and one masked of three rows): its
//! hidden rows are transformers' `EsmModel`'s on the same weights and ids
//! (`esm_2_mini_embeddings.f32`, drawn by `esm_2_mini_embeddings.py`), within
//! the bf16 tolerance (relative L2 1e-2, cosine 0.999).
//!
//! What it holds the program to is the release's `token_dropout`: a
//! `<mask>`'s row zeroed, and every row of a lane
//! scaled by `(1 - 0.15 * 0.8)` over the share of its rows that are not
//! `<mask>`, the lane's `<cls>` and `<eos>` counted among them. The third
//! lane masks one row of three and the first masks none (so it is scaled by
//! 0.88 throughout), which the hidden rows of each tell apart.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};

/// ESM-2 35M's dimensions cut to the golden's width: two layers at 256 wide.
const MINI: &str = r#"load("./esm2.poem", "SIZES", "esm2")
load("./lib/sizes.poem", "amended")

MODEL = esm2(amended(SIZES["t12_35m"], layers = 2, hidden = 256, heads = 4, head_dim = 64, inter = 512))
"#;
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

const GOLDEN: &[u8] = include_bytes!("esm_2_mini_embeddings.f32");
const WIDTH: usize = 256;

/// The lanes the golden was drawn over, `<mask>` 32 among their residues.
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

/// `MINI`'s trace, its weights and activations the deployments' bf16.
fn trace() -> Trace {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push(("esm2_mini.poem".to_string(), MINI.to_string()));
    let source = Source::files(files).expect("the files are held");
    let program =
        Program::open(&source, "esm2_mini.poem").expect("the ESM-2 miniature's entry opens");
    let knobs = Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    program
        .trace("esm2_mini", Platform::Cuda, &knobs)
        .expect("the ESM-2 miniature traces")
}

/// The step the golden was drawn over, and a forward holding its weights.
fn setup(trace: &Trace) -> (Forward, StreamStep<'static>) {
    let shapes: Vec<(String, Vec<u64>)> = (trace.params.iter())
        .map(|p| (p.name.clone(), p.shape.clone()))
        .collect();
    let plane = |name: &str, count: usize| -> Vec<f32> {
        let u = units(name, count);
        if name.ends_with("norm.w") {
            return u.iter().map(|u| 1.0 + 0.5 * u).collect();
        }
        let fan_in = (shapes.iter())
            .find(|(n, _)| n == name)
            .and_then(|(_, s)| s.last().copied())
            .unwrap_or_else(|| panic!("the trace holds no `{name}`")) as f32;
        let s = (12.0 / fan_in).sqrt();
        u.iter().map(|u| u * s).collect()
    };
    let step = StreamStep {
        lanes: (LANES.iter())
            .map(|ids| StreamLane {
                word: trace.facts.word(&Request::new(ids.len() as u32, false)),
                rows: ids.len(),
                clip: None,
            })
            .collect(),
        inputs: Vec::new(),
        tokens: LANES.concat(),
    };
    let forward = Forward::new(trace.clone(), None, &plane).expect("esm2_mini loads");
    (forward, step)
}

/// The relative L2 distance and cosine of `trace`'s hidden rows from
/// transformers'.
fn against_transformers(trace: &Trace) -> (f64, f64) {
    let (mut forward, step) = setup(trace);
    let outs = forward.stream(&step).expect("the encode step runs");
    let out = (outs.iter())
        .find(|o| o.name == "embeddings")
        .expect("the step reads out its embeddings");
    let rows: usize = LANES.iter().map(|ids| ids.len()).sum();
    assert_eq!((out.rows, out.width), (rows, WIDTH), "a row a token");
    let Values::F32(got) = &out.values else {
        panic!("float embeddings");
    };
    let want: Vec<f32> = GOLDEN
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(got.len(), want.len());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>();
    let diff: Vec<f32> = got.iter().zip(&want).map(|(a, b)| a - b).collect();
    let rel = (dot(&diff, &diff) / dot(&want, &want)).sqrt();
    let cos = dot(got, &want) / (dot(got, got) * dot(&want, &want)).sqrt();
    (rel, cos)
}

#[test]
fn esm_2_mini_embeds_as_transformers() {
    let mut trace = trace();
    let (rel, cos) = against_transformers(&trace);
    eprintln!("esm2_mini embeddings vs transformers: rel L2 {rel:.3e}, cosine {cos:.6}");
    assert!(rel <= 1e-2, "relative L2 {rel}");
    assert!(cos >= 0.999, "cosine {cos}");
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == poem_ir::Dtype::Bf16
        {
            *dtype = poem_ir::Dtype::F32;
        }
    }
    let (rel, cos) = against_transformers(&trace);
    eprintln!("every activation f32: rel L2 {rel:.3e}, cosine {cos:.8}");
    assert!(rel <= 1e-3, "relative L2 {rel} with every activation f32");
}
