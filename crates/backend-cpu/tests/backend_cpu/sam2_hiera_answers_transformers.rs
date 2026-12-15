//! SAM 2.1 hiera-tiny's vision reading run on the host over a 1024 x 1024
//! image: its Hiera stages and FPN levels are transformers'
//! `Sam2Model.vision_encoder`'s (`backbone`, then `neck`) on the release's
//! weights. Ignored: it reads the release's checkpoint and transformers'
//! features from disk, `SAM2_CHECKPOINT` (the snapshot directory) and
//! `SAM2_REFERENCE` (the features `samref_gen.py` saves: `input_chw.npy`,
//! `hiera_stage{0..3}_bhwc.npy`, `fpn_out{0..3}_chw.npy`), and runs the
//! whole backbone on the host.
//!
//! The reference's input is `x[c, h, w] = sin(0.05 (h + 1)(c + 1))
//! cos(0.031 (w + 1))`, already normalized; the reference runs at f32. The
//! test reports the largest absolute difference a level, as served (bf16
//! activations) and with every activation f32 (its weights bf16 still).

use std::path::{Path, PathBuf};

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use checkpoint::types::{DType, Encoding};
use poem_ir::{Conv, Operation, Platform, Request, Trace};

const DEPLOYMENT: &str = "sam2.1-hiera-tiny-bf16-kv-bf16";
const SIDE: u32 = 1024;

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

/// Every param of `trace` as the import contract lands it from `dir`.
fn weights(trace: &Trace, dir: &Path) -> std::collections::HashMap<String, Vec<f32>> {
    let contract = poem_compiler::catalog::repository()
        .contract_for(trace, dir)
        .expect("the release reads");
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

fn run(trace: &Trace, dir: &Path, reference: &Path, exact: bool) -> Vec<(String, f32, f32)> {
    let w = weights(trace, dir);
    let plane = |name: &str, count: usize| -> Vec<f32> {
        let v = w.get(name).unwrap_or_else(|| panic!("no plane `{name}`"));
        assert_eq!(v.len(), count, "`{name}`");
        v.clone()
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("hiera-tiny loads");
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
    let held = |node: usize, input: bool| {
        caps.iter()
            .find(|c| c.node == node && c.input == input)
            .expect("a captured value")
    };
    let mut out = Vec::new();
    // the stages, as the neck reads them: stage 3 by p3's, 0 by p0's
    for (stage, node) in [(3, necks[0]), (2, necks[1]), (1, necks[2]), (0, necks[3])] {
        let (_, want) = npy(&reference.join(format!("hiera_stage{stage}_bhwc.npy")));
        let got = floats(&held(node, true).values);
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        out.push((format!("hiera stage {stage}"), max_delta(got, &want), peak));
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
        let (shape, want) = npy(&reference.join(format!("fpn_out{level}_chw.npy")));
        let want = rows_of_chw(&shape, &want);
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        out.push((format!("fpn level {level}"), max_delta(&got, &want), peak));
    }
    out
}

#[test]
#[ignore = "reads SAM 2.1 hiera-tiny and transformers' features from SAM2_CHECKPOINT and SAM2_REFERENCE"]
fn sam2_hiera_answers_transformers() {
    let dir = PathBuf::from(std::env::var("SAM2_CHECKPOINT").expect("SAM2_CHECKPOINT"));
    let reference = PathBuf::from(std::env::var("SAM2_REFERENCE").expect("SAM2_REFERENCE"));
    let trace = poem_compiler::catalog::repository()
        .parse(DEPLOYMENT)
        .expect("the catalog holds hiera-tiny")
        .trace(Platform::Cerebras);
    for exact in [true, false] {
        for (what, delta, peak) in run(&trace, &dir, &reference, exact) {
            eprintln!(
                "{} {what}: max |delta| {delta:.4e} (max |ref| {peak:.3e})",
                if exact { "f32 " } else { "bf16" }
            );
            // an f32 forward differs from the reference by its weights'
            // bf16 rounding; the bf16 one by every value's too
            let share = if exact { 0.03 } else { 0.08 };
            assert!(
                delta <= share * peak,
                "{what}: {delta:.4e} is past {share} of {peak:.3e}"
            );
        }
    }
}
