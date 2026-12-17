//! A SAM 2.1's vision reading run on the host over a 1024 x 1024 image: its
//! Hiera stages and FPN levels are transformers'
//! `Sam2Model.vision_encoder`'s (`backbone`, then `neck`) on the release's
//! weights. Ignored: it reads the release's checkpoint and transformers'
//! features from disk, `SAM2_CHECKPOINT` (the snapshot directory) and
//! `SAM2_REFERENCE` (the features `samref_gen.py` saves: `input_chw.npy`,
//! `hiera_stage{0..3}_bhwc.npy`, `fpn_out{0..3}_chw.npy`), and runs the
//! whole backbone on the host. `SAM2_SIZE` is the release's size (`tiny`
//! where unset, `small`, `base_plus`, `large`). `SAM2_HOST`, where set, is
//! the directory the step's outputs as served are written to
//! (`<output>.f32`, little-endian rows), which the device's test reads.
//!
//! The reference's input is `x[c, h, w] = sin(0.05 (h + 1)(c + 1))
//! cos(0.031 (w + 1))`, already normalized. It runs at f32 over the weights
//! served: the release's rounded to bf16, its convolutions' biases kept at
//! f32. `bf16/` under it holds transformers' own features at bf16 activations
//! (its convolutions' biases bf16 too, which it has them be), under the same
//! names.
//!
//! With every activation f32 this forward is the reference's, to rounding
//! ([`EXACT`]). As served it is at bf16, whose rounding a size amplifies as
//! its weights say (transformers' own moves base-plus's stage 2 by a quarter
//! of its peak), so it is held to transformers' own distance from the same
//! reference ([`MARGIN`]), in the largest difference and in the norm.

use std::path::{Path, PathBuf};

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use checkpoint::types::{DType, Encoding};
use poem_compiler::catalog::Deployment;
use poem_ir::{Conv, Operation, Platform, Request, Trace};

const SIDE: u32 = 1024;
/// The host runs any platform's trace.
const PLATFORM: Platform = Platform::Cerebras;
/// How far an f32 level may be from the reference's: its largest difference
/// as a share of the reference's peak, and the difference's norm of its norm.
const EXACT: f32 = 1e-3;
/// How many times transformers' own distance at bf16 a bf16 level's may be.
const MARGIN: f32 = 1.25;

/// A little-endian f32 `.npy`, C order: its shape and values.
fn npy(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "{path:?} is no .npy");
    let (len, at) = match bytes[6] {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        _ => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
    };
    let header = std::str::from_utf8(&bytes[at..at + len]).expect("an ascii header");
    assert!(
        header.contains("'<f4'") && header.contains("'fortran_order': False"),
        "{header}"
    );
    let shape = header[header.find("'shape': (").expect("a shape") + 10..]
        .split(')')
        .next()
        .expect("a shape's close")
        .split(',')
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    let values = bytes[at + len..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (shape, values)
}

/// `[c, h, w]` values laid `[h, w, c]`, a voxel row a pixel.
fn rows_of_chw(shape: &[usize], v: &[f32]) -> Vec<f32> {
    let [c, h, w] = [shape[0], shape[1], shape[2]];
    let mut out = vec![0.0; v.len()];
    for ch in 0..c {
        for p in 0..h * w {
            out[p * c + ch] = v[ch * h * w + p];
        }
    }
    out
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Every param of `size` as its import contract lands it from `dir`.
fn weights(size: &Deployment, dir: &Path) -> std::collections::HashMap<String, Vec<f32>> {
    let source = checkpoint::file::snapshot::open(dir).expect("the snapshot opens");
    let contract = size.contract(&source, PLATFORM).expect("the release reads");
    let metadata = checkpoint::file::read::parse_metadata(dir).expect("the snapshot parses");
    let plan = checkpoint::plan::compile_streaming(
        &metadata,
        &contract,
        checkpoint::plan::StorageTarget::default(),
    )
    .expect("the contract plans");
    let mut sink = checkpoint::executor::sink::MemorySink::default();
    checkpoint::executor::Execution::new(&plan, dir)
        .streaming()
        .sink(&mut sink)
        .run()
        .expect("the plan runs");
    let mut out = std::collections::HashMap::new();
    for t in &contract.tensors {
        let Some(bytes) = sink.tensors.get(&t.name) else {
            continue;
        };
        let v = match &t.encoding {
            Encoding::Raw(DType::F32) => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Encoding::Raw(DType::Bf16) => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16(u16::from_le_bytes(*b)))
                .collect(),
            other => panic!("`{}` lands {other:?}", t.name),
        };
        out.insert(t.name.clone(), v);
    }
    out
}

/// The vision reading's 1 x 1 convolutions in their order: the neck's four
/// (`p3`'s, the top-down level's lateral, `p1`'s, `p0`'s), then `conv_s0`
/// and `conv_s1`.
fn necks(trace: &Trace) -> Vec<usize> {
    let patch = (trace.nodes.iter())
        .position(|n| matches!(&n.op, Operation::Conv(Conv::Conv3d { k, stride, .. }) if *k == [1, 7, 7] && *stride == [1, 4, 4]))
        .expect("the patch embedding");
    (trace.nodes.iter().enumerate())
        .skip(patch + 1)
        .filter(
            |(_, n)| matches!(&n.op, Operation::Conv(Conv::Conv3d { k, .. }) if *k == [1, 1, 1]),
        )
        .map(|(i, _)| i)
        .take(6)
        .collect()
}

fn floats(v: &Values) -> &[f32] {
    match v {
        Values::F32(v) => v,
        Values::I32(_) => panic!("a float value"),
    }
}

fn max_delta(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The norm of `got - want` as a share of `want`'s.
fn norm_share(got: &[f32], want: &[f32]) -> f32 {
    let square = |v: f64| v * v;
    let apart: f64 = (got.iter().zip(want))
        .map(|(a, b)| square(f64::from(a - b)))
        .sum();
    let whole: f64 = want.iter().map(|b| square(f64::from(*b))).sum();
    (apart / whole).sqrt() as f32
}

/// How far a level is from the reference's.
struct Apart {
    what: String,
    delta: f32,
    peak: f32,
    norm: f32,
    /// Transformers' own at bf16: its largest difference and its norm.
    theirs: (f32, f32),
}

impl Apart {
    fn of(what: String, got: &[f32], want: &[f32], theirs: &[f32]) -> Self {
        Self {
            what,
            delta: max_delta(got, want),
            peak: want.iter().fold(0.0, |m, v| m.max(v.abs())),
            norm: norm_share(got, want),
            theirs: (max_delta(theirs, want), norm_share(theirs, want)),
        }
    }
}

fn run(size: &Deployment, dir: &Path, reference: &Path, exact: bool) -> Vec<Apart> {
    let trace = &size.trace(PLATFORM);
    let w = weights(size, dir);
    let plane = |name: &str, count: usize| -> Vec<f32> {
        let v = w.get(name).unwrap_or_else(|| panic!("no plane `{name}`"));
        assert_eq!(v.len(), count, "`{name}`");
        v.clone()
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the release loads");
    if exact {
        forward = forward.exact();
    }
    let (shape, input) = npy(&reference.join("input_chw.npy"));
    assert_eq!(shape, [3, SIDE as usize, SIDE as usize]);
    let rows = (SIDE * SIDE) as usize;
    let word = trace
        .facts
        .word(&Request::new(1, false).switched("reading", "vision"));
    let step = StreamStep {
        lanes: vec![StreamLane {
            word,
            rows,
            clip: Some([1, SIDE, SIDE]),
        }],
        inputs: vec![("pixels", rows_of_chw(&shape, &input))],
        tokens: Vec::new(),
    };
    let necks = necks(trace);
    let (outs, caps) = forward
        .stream_capture(&step, &necks)
        .expect("the vision step runs");
    if let Some(host) = std::env::var_os("SAM2_HOST").filter(|_| !exact) {
        for o in &outs {
            let bytes: Vec<u8> = (floats(&o.values).iter())
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(Path::new(&host).join(format!("{}.f32", o.name)), bytes)
                .expect("the output is written");
        }
    }
    let held = |node: usize, input: bool| {
        caps.iter()
            .find(|c| c.node == node && c.input == input)
            .expect("a captured value")
    };
    let mut out = Vec::new();
    // the stages, as the neck reads them: stage 3 by p3's, 0 by p0's
    for (stage, node) in [(3, necks[0]), (2, necks[1]), (1, necks[2]), (0, necks[3])] {
        let file = format!("hiera_stage{stage}_bhwc.npy");
        let (_, want) = npy(&reference.join(&file));
        let (_, theirs) = npy(&reference.join("bf16").join(&file));
        let got = floats(&held(node, true).values);
        out.push(Apart::of(
            format!("hiera stage {stage}"),
            got,
            &want,
            &theirs,
        ));
    }
    // fpn_out0 is p3, 1 the top-down p2 (`features`), 2 p1, 3 p0
    let p2 = (outs.iter())
        .find(|o| o.name == "features")
        .map(|o| floats(&o.values).to_vec())
        .expect("the step reads out its features");
    for (level, got) in [
        (0, floats(&held(necks[0], false).values).to_vec()),
        (1, p2),
        (2, floats(&held(necks[2], false).values).to_vec()),
        (3, floats(&held(necks[3], false).values).to_vec()),
    ] {
        let file = format!("fpn_out{level}_chw.npy");
        let read = |path: PathBuf| {
            let (shape, v) = npy(&path);
            rows_of_chw(&shape, &v)
        };
        let want = read(reference.join(&file));
        let theirs = read(reference.join("bf16").join(&file));
        out.push(Apart::of(
            format!("fpn level {level}"),
            &got,
            &want,
            &theirs,
        ));
    }
    out
}

#[test]
#[ignore = "reads a SAM 2.1 checkpoint and transformers' features from SAM2_CHECKPOINT and SAM2_REFERENCE"]
fn sam2_hiera_answers_transformers() {
    let dir = PathBuf::from(std::env::var("SAM2_CHECKPOINT").expect("SAM2_CHECKPOINT"));
    let reference = PathBuf::from(std::env::var("SAM2_REFERENCE").expect("SAM2_REFERENCE"));
    let size = std::env::var("SAM2_SIZE").unwrap_or_else(|_| "tiny".into());
    let size = poem_compiler::catalog::parse(&format!("sam2p1_hiera_{size}-bf16-kv-bf16"))
        .expect("an entry serves the size");
    let mut past = Vec::new();
    for exact in [true, false] {
        for Apart {
            what,
            delta,
            peak,
            norm,
            theirs,
        } in run(&size, &dir, &reference, exact)
        {
            let dtype = if exact { "f32" } else { "bf16" };
            eprintln!(
                "{dtype:4} {what}: max |delta| {delta:.4e} (max |ref| {peak:.3e}), norm {norm:.2e}; \
                 transformers at bf16 {:.4e}, {:.2e}",
                theirs.0, theirs.1
            );
            let (most, most_norm) = if exact {
                (EXACT * peak, EXACT)
            } else {
                (MARGIN * theirs.0, MARGIN * theirs.1)
            };
            if delta > most || norm > most_norm {
                past.push(format!(
                    "{dtype} {what}: {delta:.4e}, {norm:.2e} is past {most:.4e}, {most_norm:.2e}"
                ));
            }
        }
    }
    assert!(past.is_empty(), "{past:#?}");
}
