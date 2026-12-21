//! A fire reads each voxel input it is fed: a lane laying a clip's i32 ids
//! and its f32 spans, two inputs at two elements, reads both exactly.

use crate::backend::{self, Boot, Clips, Context, Lane, Seated, Shell};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

const BOX: [u32; 3] = [5, 1, 1];

/// Each voxel's id beside its three spans, as the pixel plane.
struct IdsAndSpans;

impl ForwardHybrid for IdsAndSpans {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let ids = inputs.input("ids", Dtype::I32, poem_ir::InputAxis::Voxel, 1, None);
        let spans = inputs.input("spans", Dtype::F32, poem_ir::InputAxis::Voxel, 3, None);
        let rows = gather::concat_cols(&[&elemwise::cast(&ids, Dtype::F32), &spans]);
        poem::output("pixels", &elemwise::cast(&rows, Dtype::Bf16), Some(&g));
    }
}

#[test]
fn a_fire_reads_two_voxel_inputs_of_two_elements() {
    let device = crate::gpu::device_boot();
    if Context::bind(&device, backend::ALLOWANCE).is_err() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-two-voxel-inputs-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let trace = trace_hybrid("ids-and-spans", &IdsAndSpans, backend::PLATFORM);
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, backend::PLATFORM)
            .build()
            .expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        trace,
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, 16),
        patches: None,
        voxels: Some(VoxelLadder::new(64, 1)),
        profile: None,
        page_size: 16,
        context: 64,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: None,
        places_programs: false,
    })
    .expect("two voxel inputs bind");
    shell.open(0).expect("slot 0 opens");

    // Values a bf16 holds whole: the plane reads back widened from one.
    let ids: Vec<i32> = vec![7, 1, 200, 0, 96];
    let spans: Vec<f32> = (0..15).map(|k| 1.0 + k as f32 / 8.0).collect();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let span_bytes: Vec<u8> = spans.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tokens = [0u32];
    let lanes = [Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: 0,
            tokens: &tokens,
        })
    }];
    let boxes = [BOX];
    let clips = [
        Clips {
            lane: 0,
            boxes: &boxes,
            payload: &id_bytes,
            input: 0,
        },
        Clips {
            lane: 0,
            boxes: &boxes,
            payload: &span_bytes,
            input: 1,
        },
    ];
    let plane = shell
        .fire_voxels(&lanes, &clips)
        .expect("the fire reads both");

    let want: Vec<f32> = (0..ids.len())
        .flat_map(|v| {
            [
                ids[v] as f32,
                spans[3 * v],
                spans[3 * v + 1],
                spans[3 * v + 2],
            ]
        })
        .collect();
    assert_eq!(plane, want, "each voxel's id beside its spans");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
