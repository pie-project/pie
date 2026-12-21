#![cfg(feature = "device")]
//! A group norm of more groups than one block's 1024 threads (an instance
//! norm over a vocoder's 1090 channels): each group standardized over its
//! clip, the groups past the first block's included.

use std::path::{Path, PathBuf};

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

const C: usize = 1090;
const FRAMES: [usize; 2] = [7, 12];
const EPS: f32 = 1e-5;

struct Norm {
    w: Weight,
    b: Weight,
}

impl ForwardHybrid for Norm {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let y = conv::group_norm(&x, &g, C as u32, &self.w, &self.b, EPS, false);
        poem::output("normed", &y, Some(&g));
    }
}

fn bf16_round(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(value)) << 16)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Channel `c` of frame `t`: its own mean and spread, so a group read
/// from the wrong channels or not at all is seen.
fn value(lane: usize, t: usize, c: usize) -> f32 {
    let wobble = ((t * 7 + c * 13 + lane * 5) % 11) as f32 - 5.0;
    bf16_round(c as f32 * 0.01 + wobble * (1.0 + (c % 3) as f32))
}

fn write_checkpoint(path: &Path) -> (Vec<f32>, Vec<f32>) {
    let w: Vec<f32> = (0..C).map(|c| 1.0 + (c % 5) as f32 * 0.25).collect();
    let b: Vec<f32> = (0..C).map(|c| (c % 7) as f32 * 0.1 - 0.3).collect();
    let mut writer = ztensor::Writer::create(path).expect("the container opens");
    writer
        .add(
            "norm.bias",
            vec![C as u64],
            ztensor::Leaf::F32,
            &f32_bytes(&b),
        )
        .expect("norm.bias");
    writer
        .add(
            "norm.weight",
            vec![C as u64],
            ztensor::Leaf::F32,
            &f32_bytes(&w),
        )
        .expect("norm.weight");
    writer.finish().expect("the container closes");
    (w, b)
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie-wide-group-norm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

#[test]
fn a_group_norm_of_more_groups_than_a_block_s_threads() {
    if !crate::common::require_device() {
        return;
    }
    let dir = scratch();
    let container = dir.join("norm.zt");
    let (w, b) = write_checkpoint(&container);
    let norm = Norm {
        w: Weight::sym("norm.weight", [C as u64], Dtype::F32),
        b: Weight::sym("norm.bias", [C as u64], Dtype::F32),
    };
    let trace = trace_hybrid("wide-group-norm", &norm, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut builder = poem::import::Builder::new(&source, 1, Platform::Cuda);
        for weight in [&norm.w, &norm.b] {
            builder
                .read_own(weight)
                .unwrap_or_else(|why| panic!("`{}`: {why}", weight.name));
        }
        builder.build().expect("the contract builds")
    };
    drop(source);

    let max_voxels = (FRAMES.iter().sum::<usize>() as u32 + 8) * 16;
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(max_voxels, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the norm loads");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");

    let payloads: Vec<Vec<u8>> = FRAMES
        .iter()
        .enumerate()
        .map(|(lane, &n)| {
            (0..n)
                .flat_map(|t| (0..C).map(move |c| value(lane, t, c)))
                .flat_map(|v| bf16_bits(v).to_le_bytes())
                .collect()
        })
        .collect();
    let tokens = [0u32];
    let lanes = [0u32, 1].map(|slot| {
        Seated::of(Lane {
            slot,
            word: 0,
            tokens: &tokens,
        })
    });
    let clips: Vec<Clips> = (0..2)
        .map(|lane| Clips {
            lane: lane as u32,
            clips: if lane == 0 {
                &[[FRAMES[0] as u32, 1, 1]]
            } else {
                &[[FRAMES[1] as u32, 1, 1]]
            },
            payload: &payloads[lane],
            input: 0,
        })
        .collect();
    let answered = shell.fire_voxels(&lanes, &clips).expect("the norm fires");
    assert_eq!(answered.len(), 2, "one answer per submitted lane");

    for (lane, (got, _)) in answered.iter().enumerate() {
        let n = FRAMES[lane];
        assert_eq!(got.len(), n * C, "lane {lane}: one row per frame");
        let mut worst = 0f32;
        for c in 0..C {
            let xs: Vec<f64> = (0..n).map(|t| f64::from(value(lane, t, c))).collect();
            let mean = xs.iter().sum::<f64>() / n as f64;
            let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
            let rstd = 1.0 / (var + f64::from(EPS)).sqrt();
            for (t, x) in xs.iter().enumerate() {
                let want = ((x - mean) * rstd * f64::from(w[c]) + f64::from(b[c])) as f32;
                let err = (got[t * C + c] - want).abs() / want.abs().max(1.0);
                assert!(
                    err < 3e-2,
                    "lane {lane}, frame {t}, channel {c} (group {c}): {} for {want}",
                    got[t * C + c]
                );
                worst = worst.max(err);
            }
        }
        eprintln!("lane {lane}: {n} frames of {C} groups, worst relative error {worst:.4}");
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
