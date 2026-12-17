//! The FastConformer miniatures' `audio.conv` and `audio.encode` readings
//! (Parakeet, Nemotron ASR, Cohere Transcribe) run on the host over two
//! clips:
//!
//! - their features and hidden rows are transformers' on the same weights and rows
//!   (`conformer_encoders.f32`, written by `conformer_encoders.py`), each
//!   family's attention reading relative positions as its release states
//!   them: the whole clip, or Nemotron's chunks of 4 rows and the 14 chunks
//!   before, which the longer clip outruns;
//! - with the relative positions' weights zero, they are the values of the
//!   older deployment, whose attention reads no positions: all that the two
//!   encoders differ by is what those weights add. Nemotron's older one is
//!   given its release's causal padding first, without which its
//!   convolution does not answer a row a row, and refuses a short clip.

use std::collections::BTreeMap;

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform};
use poem_ir::ops::conv::{Conv, GridRule};
use poem_ir::{Operation, Request, Trace};

const GOLDEN: &[u8] = include_bytes!("conformer_encoders.f32");
const ENC: usize = 256;
const HIDDEN: usize = 256;
/// The clips' rows; the second is past Nemotron's window of 60.
const CLIPS: [usize; 2] = [13, 75];
const MEL: usize = 128;
/// The relative L2 distance, activations f32, two encoders answer alike
/// within; and what a difference the test must see is past.
const ALIKE: f64 = 1e-5;
const SEEN: f64 = 100.0 * ALIKE;
/// The mel clips' frames.
const FRAMES: [usize; 2] = [40, 24];

struct Family {
    /// The family's program, spelled with its size: `parakeet(size=mini)`.
    entry: &'static str,
    deployment: &'static str,
    /// The rows its subsampler makes of `FRAMES`.
    features: usize,
}

const FAMILIES: [Family; 3] = [
    Family {
        entry: "parakeet(size=mini)",
        deployment: "parakeet(size=mini)-bf16-kv-bf16",
        features: 5 + 3,
    },
    Family {
        entry: "nemotron_asr(size=mini)",
        deployment: "nemotron_asr(size=mini)-bf16-kv-bf16",
        features: 6 + 4,
    },
    Family {
        entry: "cohere_transcribe(size=mini)",
        deployment: "cohere_transcribe(size=mini)-bf16-kv-bf16",
        features: 5 + 3,
    },
];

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

/// The weight `name` of `shape`, as the golden's generator draws it: a
/// norm's scale about 1, a bias within 1/4, the attention's biases within
/// 1/2 and f32, any other weight of unit variance over its inputs.
fn drawn(name: &str, shape: &[u64], count: usize) -> Vec<f32> {
    let scale = match shape {
        _ if name.ends_with("bias_u") || name.ends_with("bias_v") => {
            return units(name, count);
        }
        [_] if name.ends_with("norm.w")
            || name.ends_with("bn_weight")
            || name.ends_with("bn_rstd") =>
        {
            return units(name, count)
                .iter()
                .map(|u| bf16(1.0 + 0.5 * u))
                .collect();
        }
        [_] => 0.5,
        // Positions the attention turns on.
        _ if name.ends_with("rel_k") => (192.0 / *shape.last().unwrap() as f32).sqrt(),
        _ => (12.0 / *shape.last().unwrap() as f32).sqrt(),
    };
    units(name, count).iter().map(|u| bf16(u * scale)).collect()
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

fn models() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The program `spelled` names: a family's file called with its arguments
/// (`parakeet(size=mini)`), or an entry's file as it is.
fn open_spelled(source: &Source, spelled: &str) -> Program {
    let opened = match spelled.strip_suffix(')').and_then(|s| s.split_once('(')) {
        Some((stem, args)) => {
            let args =
                poem::Args::parse(args.split(',')).unwrap_or_else(|e| panic!("{spelled}: {e:#}"));
            Program::open_with_args(source, &format!("{stem}.poem"), &args)
        }
        None => Program::open(source, spelled),
    };
    opened.unwrap_or_else(|e| panic!("{spelled}: {e:#}"))
}

fn traced(source: &Source, f: &Family) -> Trace {
    let knobs = Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    open_spelled(source, f.entry)
        .trace(f.deployment, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{}: {e:#}", f.entry))
}

/// Every activation f32, so that rounding hides nothing.
fn in_f32(mut trace: Trace) -> Trace {
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

fn shapes(trace: &Trace) -> BTreeMap<String, Vec<u64>> {
    (trace.params.iter())
        .map(|p| (p.name.clone(), p.shape.clone()))
        .collect()
}

type Weights<'a> = &'a dyn Fn(&str, &[u64], usize) -> Vec<f32>;

/// `trace`'s hidden rows over clips of `clips` rows, its weights `weight`'s.
fn hidden(trace: &Trace, clips: &[usize], weight: Weights) -> Vec<f32> {
    let boxes: Vec<_> = clips.iter().map(|&t| [1, 1, t as u32]).collect();
    read(
        trace,
        "audio.encode",
        ("rows", ENC),
        &boxes,
        "hidden",
        weight,
    )
    .unwrap_or_else(|e| panic!("{}: {e}", trace.name))
}

/// `trace`'s features of the mel clips, each bands by frames.
fn features(trace: &Trace) -> Vec<f32> {
    let boxes = FRAMES.map(|t| [1, MEL as u32, t as u32]);
    read(trace, "audio.conv", ("mel", 1), &boxes, "features", &drawn)
        .unwrap_or_else(|e| panic!("{}: {e}", trace.name))
}

/// The rows `out` of `trace`'s `reading` over `clips` of the input `input`.
fn read(
    trace: &Trace,
    reading: &str,
    input: (&'static str, usize),
    clips: &[[u32; 3]],
    out: &str,
    weight: Weights,
) -> Result<Vec<f32>, String> {
    let shapes = shapes(trace);
    let plane = |name: &str, count: usize| weight(name, &shapes[name], count);
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the miniature loads");
    let voxels = |c: &[u32; 3]| c.iter().product::<u32>() as usize;
    let rows: usize = clips.iter().map(voxels).sum();
    let step = StreamStep {
        lanes: (clips.iter())
            .map(|c| StreamLane {
                word: trace
                    .facts
                    .word(&Request::new(voxels(c) as u32, false).switched("reading", reading)),
                rows: voxels(c),
                clip: Some(*c),
            })
            .collect(),
        inputs: vec![(
            input.0,
            units(&format!("input.{}", input.0), rows * input.1)
                .iter()
                .map(|u| u * 4.0)
                .map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
                .collect(),
        )],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step)?;
    let out = (outs.iter())
        .find(|o| o.name == out)
        .expect("the step reads its rows out");
    assert_eq!(out.width, HIDDEN);
    let Values::F32(got) = &out.values else {
        panic!("float rows");
    };
    assert!(got.iter().all(|v| v.is_finite()));
    Ok(got.clone())
}

/// The relative L2 distance of `got` from `want`.
fn distance(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square = |v: f64| v * v;
    let apart: f64 = (got.iter().zip(want))
        .map(|(a, b)| square(f64::from(a - b)))
        .sum();
    let norm: f64 = want.iter().map(|b| square(f64::from(*b))).sum();
    (apart / norm).sqrt()
}

#[test]
fn conformer_encoders_answer_transformers() {
    let golden: Vec<f32> = GOLDEN
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut golden = golden.as_slice();
    for f in &FAMILIES {
        let mut take = |rows: usize| {
            let (want, rest) = golden.split_at(rows * HIDDEN);
            golden = rest;
            want
        };
        let want = take(CLIPS.iter().sum());
        let want_features = take(f.features);
        let trace = traced(&Source::dir(models()), f);
        let conv = distance(&features(&trace), want_features);
        let conv_f32 = distance(&features(&in_f32(trace.clone())), want_features);
        eprintln!(
            "{} features vs transformers: rel L2 {conv:.3e}, {conv_f32:.3e} with f32 activations",
            f.entry
        );
        assert!(
            conv_f32 <= ALIKE,
            "{}: relative L2 {conv_f32} in f32",
            f.entry
        );
        assert!(conv <= 2e-2, "{}: relative L2 {conv} in bf16", f.entry);
        let bf16 = distance(&hidden(&trace, &CLIPS, &drawn), want);
        let trace = in_f32(trace);
        let f32s = distance(&hidden(&trace, &CLIPS, &drawn), want);
        let unplaced = |name: &str, shape: &[u64], count: usize| match name {
            _ if name.ends_with("rel_k") => vec![0.0; count],
            _ => drawn(name, shape, count),
        };
        let without = distance(&hidden(&trace, &CLIPS, &unplaced), want);
        eprintln!(
            "{} vs transformers: rel L2 {bf16:.3e}, {f32s:.3e} with f32 activations, {without:.3e} without positions",
            f.entry
        );
        assert!(f32s <= ALIKE, "{}: relative L2 {f32s} in f32", f.entry);
        assert!(bf16 <= 2e-2, "{}: relative L2 {bf16} in bf16", f.entry);
        assert!(without > SEEN, "{}: positions weigh {without}", f.entry);
        if f.entry.starts_with("nemotron") {
            for (from, to) in [
                ("left_chunks = 14", "left_chunks = 15"),
                ("    chunk = 4", "    chunk = 5"),
            ] {
                let edited = in_f32(traced(&source(f, from, to), f));
                let apart = distance(&hidden(&edited, &CLIPS, &drawn), want);
                eprintln!("{}, {to}: rel L2 {apart:.3e}", f.entry);
                assert!(apart > SEEN, "{}, {to}: {apart} apart", f.entry);
            }
        }
    }
    assert!(golden.is_empty());
}

/// The older Nemotron trace, its depthwise convolution over 9 rows padded 8
/// before as its release pads it: the package pads time, the one axis a
/// clip's rows are not on.
fn padded_over_rows(mut trace: Trace) -> Trace {
    let mut padded = 0;
    for node in &mut trace.nodes {
        match &mut node.op {
            Operation::Conv(
                Conv::Grid {
                    rule: GridRule::Conv { k, pad, .. },
                    ..
                }
                | Conv::Conv3d { k, pad, .. },
            ) if *k == [1, 1, 9] => {
                assert_eq!(pad[2], 0);
                *pad = [0, 0, 8];
                padded += 1;
            }
            _ => {}
        }
    }
    assert!(padded > 0);
    trace
}

/// The entry `f` in memory, `from` in it written `to`.
fn source(f: &Family, from: &str, to: &str) -> Source {
    let root = models();
    let read = |p: &std::path::Path| std::fs::read_to_string(p).expect("a model file is read");
    let entry = read(&root.join(f.entry)).replace(from, to);
    let mut files = vec![(f.entry.to_string(), entry)];
    files.extend(poem::star::shared_files(&root).expect("the shared files are read"));
    Source::files(files).expect("the files are held")
}

#[test]
fn conformer_encoders_answer_their_older_deployments_where_positions_weigh_nothing() {
    for f in &FAMILIES {
        // Older Nemotron rows read the whole clip: one chunk is all it is.
        let nemotron = f.entry.starts_with("nemotron");
        let clips: [usize; 2] = if nemotron { [4, 3] } else { CLIPS };
        let d = poem_compiler::catalog::deployment(f.deployment).expect("the catalog serves it");
        let old = (d.package().expect("an older package serves it"))
            .trace(&d.model.id, &d.deploy, &d.name, Platform::Cuda)
            .unwrap_or_else(|e| panic!("{}: {e:#}", f.deployment));
        // Nemotron's prompt projector twice its rows wide, to be the identity.
        let old = if nemotron {
            let why = read(
                &old,
                "audio.encode",
                ("rows", ENC),
                &[[1, 1, 8]],
                "hidden",
                &drawn,
            )
            .unwrap_err();
            assert!(why.contains("a grid its rule does not map"), "{why}");
            padded_over_rows(old)
        } else {
            old
        };
        let new = traced(&source(f, "prompt_ffn = 128", "prompt_ffn = 512"), f);
        let held = shapes(&old);
        for (name, shape) in held.iter().filter(|(n, _)| n.starts_with("encoder.")) {
            assert_eq!(shapes(&new).get(name), Some(shape), "{}: `{name}`", f.entry);
        }
        // What the older deployment holds is drawn alike for both; what it
        // lacks is zero, the prompt projector `relu(h) - relu(-h)`.
        let weight = |name: &str, shape: &[u64], count: usize| -> Vec<f32> {
            if held.contains_key(name) {
                return drawn(name, shape, count);
            }
            let mut w = vec![0.0; count];
            if name.contains("rel_k") || name.contains("bias_u") || name.contains("bias_v") {
                return w;
            }
            assert!(nemotron && name.contains("prompt"), "{}: `{name}`", f.entry);
            if shape.len() == 2 {
                let (rows, cols) = (shape[0] as usize, shape[1] as usize);
                for at in 0..rows.max(cols) {
                    w[at % rows * cols + at % cols] = if at < ENC { 1.0 } else { -1.0 };
                }
            }
            w
        };
        let apart = |old: &Trace, new: &Trace| {
            distance(&hidden(new, &clips, &weight), &hidden(old, &clips, &weight))
        };
        let bf16 = apart(&old, &new);
        let f32s = apart(&in_f32(old), &in_f32(new));
        eprintln!(
            "{} vs {}: rel L2 {bf16:.3e}, {f32s:.3e} with f32 activations",
            f.entry, f.deployment
        );
        assert!(f32s <= ALIKE, "{}: relative L2 {f32s} in f32", f.entry);
        assert!(bf16 <= 2e-2, "{}: relative L2 {bf16} in bf16", f.entry);
    }
}
