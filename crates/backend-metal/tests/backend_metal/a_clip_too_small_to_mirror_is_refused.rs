#![cfg(target_vendor = "apple")]

//! A clip a convolution reflecting its pads has too few voxels to mirror is
//! refused before its fire is laid, naming the axis; one it can mirror fires.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight};
use poem_ir::{InputAxis, PadMode};

const CHANNELS: u32 = 16;
const TAPS: u32 = 9;

/// One convolution, its height reflected two voxels behind.
struct Reflect;

impl ForwardHybrid for Reflect {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, CHANNELS, None);
        let extents = [u64::from(CHANNELS), u64::from(CHANNELS * TAPS)];
        let w = Weight::sym("w", extents, Dtype::Bf16).conv_taps_major(CHANNELS, TAPS);
        let shape = ConvShape::conv3d([1, 3, 3], [1, 1, 1], [0, 0, 0])
            .pad_back([0, 2, 1])
            .space_pad(PadMode::Reflect);
        let (y, to) = conv::conv3d(&x, &grid, &w, None, shape, None);
        poem::output("pixels", &y, Some(&to));
    }
}

#[test]
fn a_clip_too_small_to_mirror_is_refused() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-reflect-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("w.zt");
    let mut writer = ztensor::Writer::create(&path).expect("the container opens");
    let weights = (CHANNELS * CHANNELS * TAPS) as usize;
    writer
        .add(
            "w",
            vec![u64::from(CHANNELS), u64::from(CHANNELS * TAPS)],
            ztensor::Leaf::BF16,
            &0x3f80u16.to_le_bytes().repeat(weights),
        )
        .expect("the weight");
    writer.finish().expect("the container closes");

    let trace = poem::trace_hybrid("reflect", &Reflect, Platform::Metal);
    let contract_for = super::a_refused_lane_is_refused_alone::contract_for;
    let mut engine = backend_metal::Metal::new(backend_metal::DeviceBoot::default(), contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 1,
                max_tokens: 16,
                buckets: vec![16],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 1,
                max_patches: None,
                max_images: None,
                max_voxels: Some(256),
                max_clips: Some(1),
            },
            residency: Residency {
                device: engine::Allowance::WHOLE,
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the miniature loads");
    let mut fire = |clip: [u32; 3]| {
        let voxels = clip.iter().product::<u32>() * CHANNELS;
        let step = Step {
            lanes: vec![Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(1, false)),
                tokens: vec![0],
                readout: Readout::Last,
                kv_less: true,
                ..Lane::default()
            }],
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: vec![StepVoxels {
                lane: 0,
                clips: vec![clip],
                payload: vec![1.0; voxels as usize],
                input: 0,
            }],
            shape: None,
        };
        let mut ticket = engine.submit(&FrameSubmission::of(step))?;
        engine.settle_frame(&mut ticket)
    };
    fire([1, 4, 3]).expect("a clip it mirrors fires");
    let why = fire([1, 2, 3])
        .expect_err("torch refuses it too")
        .to_string();
    assert!(why.contains("height") && why.contains("2 long"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}
