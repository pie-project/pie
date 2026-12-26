#![cfg(feature = "device")]
//! Two voxel classes, each reading its own input at its own most: the
//! store lays each input's rectangle at the rows of the classes reading
//! it, and each class, fired in turn, reads back its own input's bits.

use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, RowCount};

use crate::common::bf16_bits;

const WIDTH: u32 = 4;
/// The wide stream's clip and most (64 voxels), the narrow one's (8).
const WIDE: [u32; 3] = [1, 4, 16];
const NARROW: [u32; 3] = [1, 2, 4];

struct TwoReaders;

impl ForwardHybrid for TwoReaders {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["wide", "narrow"]);
        let wide = fact::switch_is("stream", "wide");
        // Each stream its own arm, input and output; the cast wide is exact.
        for (arm, name, clip) in [
            (inputs.on(wide.clone()), "wide", WIDE),
            (inputs.on(!wide), "narrow", NARROW),
        ] {
            let most = Some(RowCount::Most(clip.iter().product()));
            let x = arm.input(name, Dtype::Bf16, InputAxis::Voxel, WIDTH, most);
            let x = poem::ops::elemwise::cast(&x, Dtype::F32);
            poem::output("pixels", &x, Some(&arm.grid()));
        }
    }
}

/// `n` bf16 values from `seed`, each distinct, as f32 and as their bytes.
fn drawn(seed: u32, n: usize) -> (Vec<f32>, Vec<u8>) {
    let values: Vec<f32> = (0..n)
        .map(|at| f32::from_bits(u32::from(bf16_bits(seed as f32 + at as f32 / 64.0)) << 16))
        .collect();
    let bytes = values
        .iter()
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    (values, bytes)
}

#[test]
fn two_voxel_classes_each_read_their_own_rows() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-two-readers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let trace = trace_hybrid("two-readers", &TwoReaders, Platform::Cuda);
    let word = |stream: &str| {
        trace
            .facts
            .word(&Request::new(1, false).switched("stream", stream))
    };
    let (wide, narrow) = (word("wide"), word("narrow"));
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::Builder::new(&source, 1, Platform::Cuda)
        .build()
        .expect("the contract builds");
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(64, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the two readers load");
    shell.open(0).expect("slot 0 opens");
    let tokens = [0u32];
    // Each stream in turn, the narrow one after the wide one has filled the
    // store: each reads its own bits, from its own rectangle.
    for (round, (stream, clip, input, seed)) in [
        (wide, WIDE, 0, 1),
        (narrow, NARROW, 1, 2),
        (wide, WIDE, 0, 3),
        (narrow, NARROW, 1, 4),
    ]
    .into_iter()
    .enumerate()
    {
        let voxels = clip.iter().product::<u32>() as usize;
        let (want, payload) = drawn(seed, voxels * WIDTH as usize);
        let lanes = [Seated::of(Lane {
            slot: 0,
            word: stream,
            tokens: &tokens,
        })];
        let clips = [Clips {
            lane: 0,
            clips: &[clip],
            payload: &payload,
            input,
        }];
        let answered = shell
            .fire_voxels(&lanes, &clips)
            .unwrap_or_else(|why| panic!("round {round} fires: {why}"));
        let (got, boxes) = &answered[0];
        assert_eq!(boxes, &vec![clip], "round {round}: its clip comes back");
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "round {round}: input {input} reads back its own bits"
        );
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
