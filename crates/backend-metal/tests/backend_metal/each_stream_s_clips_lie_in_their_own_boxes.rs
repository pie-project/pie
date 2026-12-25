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
use poem::{
    Dtype, ForwardHybrid, Input, InputAxis, Platform, Request, StateRows, Value, Weight, fact,
};
use poem_exec::fire;

use crate::a_refused_lane_is_refused_alone::{VOCAB, WIDTH, contract_for, table, write};

const STREAMS: [&str; 4] = ["first", "alone", "last", "words"];
/// The token rows of the stream that reads no clip.
const WORDS: u32 = 5;
const CLIPS: [[u32; 3]; 3] = [[1, 2, 4], [1, 4, 4], [1, 4, 6]];
const PATCH: [u32; 3] = [1, 2, 2];

/// The streams in the order the program reads them, which orders their rows
/// in a fire.
struct Streams([&'static str; 4]);

impl ForwardHybrid for Streams {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &self.0);
        let streams = self.0.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            if stream == "words" {
                let table = [u64::from(VOCAB), u64::from(WIDTH)];
                let table = Weight::sym("embed", table, Dtype::Bf16);
                let words = gather::embed(&own.tokens(), &table, VOCAB);
                return elemwise::cast(&gather::split_cols(&words, &[4, WIDTH - 4])[0], Dtype::F32);
            }
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, 1, None);
            let (grid, tokens) = (own.grid(), own.token_grid(PATCH));
            let rows = conv::patchify(&x, &grid, PATCH, &tokens);
            let back = conv::unpatchify(&rows, &tokens, PATCH, &grid);
            conv::patchify(&back, &grid, PATCH, &tokens)
        });
        let of = |stream| {
            let at = self.0.iter().position(|&name| name == stream);
            streams[at.expect("a stream")].clone()
        };
        let both = Value::merge(vec![of("first"), of("last")]);
        let twice = elemwise::add(&both, &both);
        let rows = Value::merge(vec![twice, of("alone"), of("words")]);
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
    // The stream that reads no clip is read, and its rows lie, before the
    // others, between them (the first and the last lie together) and after
    // them. Voxel `v` of stream `s` holds `100 s + v`.
    for (at, before) in [(0, 0), (1, 2), (3, 3)] {
        let mut order: Vec<usize> = (0..CLIPS.len()).collect();
        order.insert(at, CLIPS.len());
        let read = std::array::from_fn(|i| STREAMS[order[i]]);
        let trace = poem::trace_hybrid("clip-streams-mini", &Streams(read), Platform::Metal);
        let mut engine =
            backend_metal::Metal::new(backend_metal::DeviceBoot::default(), contract_for);
        engine
            .load(LoadRequest {
                trace: trace.clone(),
                checkpoint: Checkpoint::Path(path.clone()),
                budgets: Budgets {
                    max_lanes: 4,
                    max_tokens: 32,
                    buckets: vec![32],
                    max_adapters: 0,
                    page_size: 16,
                    max_context: 64,
                    context_from: Default::default(),
                    slots: 4,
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
        let step = Step {
            lanes: (order.iter().zip(0..))
                .map(|(&s, slot)| {
                    let rows = CLIPS
                        .get(s)
                        .map_or(WORDS, |c| c.iter().product::<u32>() / 4);
                    Lane {
                        slot,
                        word: (trace.facts)
                            .word(&Request::new(rows, false).switched("stream", STREAMS[s])),
                        tokens: (0..rows).collect(),
                        readout: Readout::Last,
                        kv_less: true,
                        ..Lane::default()
                    }
                })
                .collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: (order.iter().zip(0..))
                .filter_map(|(&s, lane)| {
                    let clip = *CLIPS.get(s)?;
                    Some(StepVoxels {
                        lane,
                        clips: vec![clip],
                        payload: (0..clip.iter().product())
                            .map(|v| (100 * s as u32 + v) as f32)
                            .collect(),
                        input: s as u32,
                    })
                })
                .collect(),
            shape: None,
        };
        let lanes = step.lanes.iter();
        let lanes: Vec<_> = (lanes.map(|lane| fire::Lane::new(lane.word, lane.rows()))).collect();
        let shell = engine.shell_mut().expect("a shell");
        let composed = fire::compose(shell.compiled_model(), shell.budget(), &lanes)
            .expect("the lanes compose");
        let row = |i| composed.lanes().iter().find(|l| l.source as usize == i);
        let from = |i| row(i).expect("every lane composes").row_offset;
        let lie = (0..order.len()).filter(|&i| from(i) < from(at)).count();
        assert_eq!(lie, before, "the streams its rows lie behind");
        let mut ticket = engine
            .submit(&FrameSubmission::of(step))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        // Each lane's last token: its clip's last square of voxels, or its
        // word's row.
        for (&s, readout) in order.iter().zip(&ticket.steps[0].readouts) {
            let want = if let Some([_, h, w]) = CLIPS.get(s) {
                let end = 100 * s as u32 + h * w;
                let square = [end - w - 2, end - w - 1, end - 2, end - 1];
                let twice = if s == 1 { 1.0 } else { 2.0 };
                square.map(|v| twice * v as f32).to_vec()
            } else {
                table()[((WORDS - 1) * WIDTH) as usize..][..4].to_vec()
            };
            assert_eq!(readout.values, want, "{} of {order:?}", STREAMS[s]);
        }
        drop(engine);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
