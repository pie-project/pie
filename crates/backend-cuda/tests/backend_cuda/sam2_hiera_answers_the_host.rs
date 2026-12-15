#![cfg(feature = "device")]
//! SAM 2.1 hiera-tiny's vision reading on the card over a 1024 x 1024
//! image answers the host's, and transformers': each output of the reading
//! (the top-down level, and the two finer ones the mask decoder reads) to
//! the host's as served, and the top-down level to
//! `Sam2Model.vision_encoder`'s at f32. Ignored: it reads from disk the
//! release's snapshot (`SAM2_CHECKPOINT`), transformers' features
//! (`SAM2_REFERENCE`) and the host's outputs (`SAM2_HOST`), which
//! `backend-cpu`'s `sam2_hiera_answers_transformers` reads and writes.

use std::path::{Path, PathBuf};

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{Platform, Request};

const DEPLOYMENT: &str = "sam2p1_hiera_tiny-bf16-kv-bf16";
const SIDE: usize = 1024;
/// The reading's outputs, each read back from a load that keeps it alone.
const OUTPUTS: [&str; 3] = ["features", "feat_s1", "feat_s0"];
/// The largest difference allowed, a share of the reference's peak: the
/// host's test's, of a bf16 forward.
const SHARE: f32 = 0.08;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The `count` f32 values ending the `.npy` at `path` (`[c, h, w]`, C
/// order), laid `[h, w, c]`.
fn chw(path: &Path, c: usize, count: usize) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let v = floats(&bytes[bytes.len() - 4 * count..]);
    let area = count / c;
    let mut out = vec![0.0; count];
    for ch in 0..c {
        for p in 0..area {
            out[p * c + ch] = v[ch * area + p];
        }
    }
    out
}

fn agrees(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        assert!(a.is_finite(), "{what}: {a}");
        worst = worst.max((a - b).abs());
    }
    eprintln!("{what}: max |delta| {worst:.4e} (max |want| {peak:.3e})");
    assert!(
        worst <= SHARE * peak,
        "{what}: {worst:.4e} is past {SHARE} of {peak:.3e}"
    );
}

#[test]
#[ignore = "reads SAM 2.1 hiera-tiny, transformers' features and the host's from disk"]
fn sam2_hiera_answers_the_host() {
    assert!(backend_cuda::device::present(), "no CUDA device");
    let dir = |name: &str| PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name}")));
    let (checkpoint, reference, host) = (
        dir("SAM2_CHECKPOINT"),
        dir("SAM2_REFERENCE"),
        dir("SAM2_HOST"),
    );
    let tiny = poem_compiler::catalog::parse(DEPLOYMENT).expect("an entry serves hiera-tiny");
    let whole = tiny.trace(Platform::Cuda);
    let source = checkpoint::file::snapshot::open(&checkpoint).expect("the snapshot opens");
    let pixels: Vec<u8> = chw(&reference.join("input_chw.npy"), 3, 3 * SIDE * SIDE)
        .iter()
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    for output in OUTPUTS {
        let mut trace = whole.clone();
        trace
            .outputs
            .retain(|o| o.name == output || !OUTPUTS.contains(&o.name.as_str()));
        let word = trace
            .facts
            .word(&Request::new(1, false).switched("reading", "vision"));
        let contract = tiny
            .contract(&source, Platform::Cuda)
            .expect("the release reads");
        let mut shell = Shell::load(Boot {
            voxels: Some(VoxelLadder::new((SIDE * SIDE) as u32, 1)),
            knobs: Knobs {
                pin: Some((Graphs::Off, Some(Recording::Off))),
                ..Knobs::default()
            },
            ..crate::common::boot(trace, &contract, &checkpoint, Budget::new(1, 16), 64, 1)
        })
        .expect("hiera-tiny loads");
        shell.open(0).expect("slot 0 opens");
        let tokens = [0u32];
        let lanes = [Seated::of(Lane {
            slot: 0,
            word,
            tokens: &tokens,
        })];
        let fired = [Clips {
            lane: 0,
            clips: &[[1, SIDE as u32, SIDE as u32]],
            payload: &pixels,
        }];
        let answered = shell.fire_voxels(&lanes, &fired).expect("the step fires");
        let (got, _) = &answered[0];
        let want = std::fs::read(host.join(format!("{output}.f32"))).expect("the host's output");
        agrees(&format!("{output}, to the host's"), got, &floats(&want));
        if output == "features" {
            let want = chw(&reference.join("fpn_out1_chw.npy"), 256, got.len());
            agrees("features, to transformers'", got, &want);
        }
    }
}
