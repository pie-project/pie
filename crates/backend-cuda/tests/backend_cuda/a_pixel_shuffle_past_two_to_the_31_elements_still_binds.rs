#![cfg(feature = "device")]

//! A pixel shuffle whose ladder's largest class holds more than 2^31
//! elements (a video head's unpatchify at a long clip) binds: an element
//! is indexed at 64 bits, so only a voxel row and the grid stay at 32. A
//! small clip fired at that ladder answers the reference.

use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

use crate::common::bf16_bits;

const R: [usize; 3] = [1, 1, 2];
const C_OUT: usize = 16;
const C_IN: usize = C_OUT * 2;
/// The ladder's voxels: its largest class's output holds past 2^31
/// elements.
const MAX_VOXELS: u32 = 140_000_000;
const BOX: [usize; 3] = [2, 3, 5];

struct Shuffle;

impl ForwardHybrid for Shuffle {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C_IN as u32, None);
        let (y, gy) = conv::pixel_shuffle(&x, &g, [1, 1, 2]);
        poem::output("pixels", &y, Some(&gy));
    }
}

#[test]
fn a_pixel_shuffle_past_two_to_the_31_elements_still_binds() {
    if !crate::common::require_device() {
        return;
    }
    assert!(
        u64::from(MAX_VOXELS) * C_OUT as u64 > 1 << 31,
        "the ladder's top class must hold past 2^31 output elements"
    );
    let dir = std::env::temp_dir().join(format!("pie-shuffle-wide-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let trace = trace_hybrid("shuffle-wide", &Shuffle, Platform::Cuda);
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, Platform::Cuda)
            .build()
            .expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(MAX_VOXELS, 1)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("a shuffle past 2^31 elements binds");
    shell.open(0).expect("slot 0 opens");

    let voxels = BOX[0] * BOX[1] * BOX[2];
    let x: Vec<f32> = (0..voxels * C_IN)
        .map(|i| (i % 251) as f32 - 125.0)
        .collect();
    let payload: Vec<u8> = x.iter().flat_map(|&v| bf16_bits(v).to_le_bytes()).collect();
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let clips = [Clips {
        lane: 0,
        clips: &[[BOX[0] as u32, BOX[1] as u32, BOX[2] as u32]],
        payload: &payload,
        input: 0,
    }];
    let answered = shell
        .fire_voxels(&lanes, &clips)
        .expect("the shuffle fires");
    let (got, _) = &answered[0];

    let ob = [BOX[0] * R[0], BOX[1] * R[1], BOX[2] * R[2]];
    let vol = R[0] * R[1] * R[2];
    assert_eq!(got.len(), ob[0] * ob[1] * ob[2] * C_OUT);
    for to in 0..ob[0] {
        for ho in 0..ob[1] {
            for wo in 0..ob[2] {
                let m = (to * ob[1] + ho) * ob[2] + wo;
                let src = ((to / R[0]) * BOX[1] + ho / R[1]) * BOX[2] + wo / R[2];
                let block = ((to % R[0]) * R[1] + ho % R[1]) * R[2] + wo % R[2];
                for c in 0..C_OUT {
                    let want = x[src * C_IN + c * vol + block];
                    assert_eq!(got[m * C_OUT + c], want, "voxel {m}, channel {c}");
                }
            }
        }
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
