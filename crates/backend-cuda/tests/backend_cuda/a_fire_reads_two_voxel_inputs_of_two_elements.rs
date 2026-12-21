#![cfg(feature = "device")]

//! A fire reads each voxel input it is fed: a lane laying a clip's i32 ids
//! and its f32 spans, two inputs at two elements, reads both exactly.

use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

const BOX: [u32; 3] = [5, 1, 1];

/// Each voxel's id beside its two spans.
struct IdsAndSpans;

impl ForwardHybrid for IdsAndSpans {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let ids = inputs.input("ids", Dtype::I32, InputAxis::Voxel, 1, None);
        let spans = inputs.input("spans", Dtype::F32, InputAxis::Voxel, 2, None);
        let rows = gather::concat_cols(&[&elemwise::cast(&ids, Dtype::F32), &spans]);
        poem::output("rows", &rows, Some(&g));
    }
}

#[test]
fn a_fire_reads_two_voxel_inputs_of_two_elements() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-two-voxel-inputs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let trace = trace_hybrid("ids-and-spans", &IdsAndSpans, Platform::Cuda);
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, Platform::Cuda)
            .build()
            .expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(64, 1)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("two voxel inputs bind");
    shell.open(0).expect("slot 0 opens");

    let ids: Vec<i32> = vec![7, 1, 300, 0, 65_537];
    // Past 1 a bf16 rounds each.
    let spans: Vec<f32> = (0..10).map(|k| 1.0 + k as f32 / 1000.0).collect();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let span_bytes: Vec<u8> = spans.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let clips = [
        Clips {
            lane: 0,
            input: 0,
            clips: &[BOX],
            payload: &id_bytes,
        },
        Clips {
            lane: 0,
            input: 1,
            clips: &[BOX],
            payload: &span_bytes,
        },
    ];
    let answered = shell
        .fire_voxels(&lanes, &clips)
        .expect("the fire reads both");
    let (got, _) = &answered[0];

    let want: Vec<f32> = (0..ids.len())
        .flat_map(|v| [ids[v] as f32, spans[2 * v], spans[2 * v + 1]])
        .collect();
    assert_eq!(got, &want, "each voxel's id beside its spans");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
