#![cfg(target_vendor = "apple")]

//! Three streams of one fire each patch a clip of their own and lay it back,
//! the first and the last read together: their tokens then lie in another
//! order than their voxels, and the last's voxels start past the token rows
//! a fire holds. Each reads its own box and its own rows. backend-gpu's suite holds the same test
//! (`runtime/clip_streams.rs`); this is Metal's, through its own engine.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::ops::{conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Platform, Request, StateRows, Value, fact};

use crate::a_refused_lane_is_refused_alone::{contract_for, table, write};

const STREAMS: [&str; 3] = ["first", "alone", "last"];
const CLIPS: [[u32; 3]; 3] = [[1, 2, 4], [1, 4, 4], [1, 4, 6]];
const PATCH: [u32; 3] = [1, 2, 2];

struct Streams;

impl ForwardHybrid for Streams {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let [first, alone, last] = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, 1, None);
            let (grid, tokens) = (own.grid(), own.token_grid(PATCH));
            let rows = conv::patchify(&x, &grid, PATCH, &tokens);
            let back = conv::unpatchify(&rows, &tokens, PATCH, &grid);
            conv::patchify(&back, &grid, PATCH, &tokens)
        });
        let both = Value::merge(vec![first, last]);
        let rows = Value::merge(vec![elemwise::add(&both, &both), alone]);
        poem::output(
            "logits",
            &gather::gather_rows(&rows, &inputs.readout_rows()),
            None,
        );
    }
}

#[test]
fn each_stream_s_clips_lie_in_their_own_boxes() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-clips-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("clips.zt");
    write(&path, &table());
    let trace = poem::trace_hybrid("clip-streams-mini", &Streams, Platform::Metal);
    let mut engine = backend_metal::Metal::new(backend_metal::DeviceBoot::default(), contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 3,
                max_tokens: 16,
                buckets: vec![16],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 3,
                max_patches: None,
                max_images: None,
                max_voxels: Some(48),
                max_clips: Some(3),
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
    // Voxel `v` of stream `s` holds `100 s + v`.
    let step = Step {
        lanes: (0..3u32)
            .map(|s| {
                let rows = CLIPS[s as usize].iter().product::<u32>() / 4;
                Lane {
                    slot: s,
                    word: (trace.facts)
                        .word(&Request::new(rows, false).switched("stream", STREAMS[s as usize])),
                    tokens: vec![0; rows as usize],
                    readout: Readout::Last,
                    kv_less: true,
                    ..Lane::default()
                }
            })
            .collect(),
        attachments: Vec::new(),
        media: Vec::new(),
        voxels: (0..3u32)
            .map(|s| StepVoxels {
                lane: s,
                clips: vec![CLIPS[s as usize]],
                payload: (0..CLIPS[s as usize].iter().product())
                    .map(|v| (100 * s + v) as f32)
                    .collect(),
                input: s,
            })
            .collect(),
        shape: None,
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(step))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    // Each lane's last token: its clip's last square of voxels.
    for (s, readout) in ticket.steps[0].readouts.iter().enumerate() {
        let [_, h, w] = CLIPS[s];
        let end = 100 * s as u32 + h * w;
        let square = [end - w - 2, end - w - 1, end - 2, end - 1];
        let twice = if s == 1 { 1.0 } else { 2.0 };
        assert_eq!(
            readout.values,
            square.map(|v| twice * v as f32),
            "{}",
            STREAMS[s]
        );
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
