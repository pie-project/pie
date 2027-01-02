//! A clip's voxels attend the words of their group, held by a lane of another
//! stream, by the bounds the fire packs them between: each answers by its own
//! group's alone, whichever stream's rows lie before its own in the fire.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::ops::{attn, conv, elemwise, gather};
use poem::{
    Dtype, ForwardHybrid, Input, InputAxis, Platform, RaggedMask, Request, StateRows, Value,
    Weight, fact,
};
use poem_exec::fire;

use crate::a_refused_lane_is_refused_alone::{VOCAB, WIDTH, contract_for, table, write};

const CLIP: [u32; 3] = [1, 2, 4];
/// The words each group's clip reads, and those of a stream it does not.
const WORDS: [&[u32]; 2] = [&[4, 4, 4], &[9, 9]];
const OTHERS: [&[u32]; 2] = [&[1, 2, 3, 5, 6], &[7, 8, 10, 11]];

/// The streams in the order the program reads them, which orders their rows
/// in a fire.
struct Streams([&'static str; 3]);

impl ForwardHybrid for Streams {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &self.0);
        let of = |stream: &str| inputs.on(fact::switch_is("stream", stream));
        let table = [u64::from(VOCAB), u64::from(WIDTH)];
        let table = Weight::sym("embed", table, Dtype::Bf16);
        let (mut rows, mut words, mut clip) = (Vec::new(), None, None);
        for stream in self.0 {
            let own = of(stream);
            if stream == "clip" {
                clip = Some(own.input("clip", Dtype::F32, InputAxis::Voxel, WIDTH, None));
                continue;
            }
            let read = gather::embed(&own.tokens(), &table, VOCAB);
            if stream == "words" {
                words = Some(read.clone());
            }
            rows.push(elemwise::cast(&read, Dtype::F32));
        }
        let (words, clip) = (words.expect("a stream"), clip.expect("a stream"));
        let (own, held) = (of("clip"), of("words"));
        let (grid, tokens) = (own.grid(), own.token_grid([1, 1, 1]));
        let packed = gather::pack_rows(&words, &held.row_permutation());
        let read = attn::ragged(
            &elemwise::cast(&clip, Dtype::Bf16),
            &packed,
            &packed,
            &own.group_indptr_at(&grid),
            &held.group_indptr(),
            WIDTH,
            1.0,
            RaggedMask::GroupBlockDiagonal,
        )
        .expect("an attention");
        rows.push(elemwise::cast(
            &conv::patchify(&read, &grid, [1, 1, 1], &tokens),
            Dtype::F32,
        ));
        poem::output(
            "logits",
            &gather::gather_rows(&Value::merge(rows), &inputs.readout_rows()),
            None,
        );
    }
}

#[test]
fn a_clip_reads_its_group_s_words_wherever_its_lane_lies() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("pie-metal-clip-words-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("words.zt");
    let table = table();
    write(&path, &table);
    let mut firsts = Vec::new();
    for streams in [["clip", "words", "others"], ["others", "clip", "words"]] {
        let trace = poem::trace_hybrid("clip-words-mini", &Streams(streams), Platform::Metal);
        let boot = backend_metal::DeviceBoot {
            top: Some(backend_metal::Top::EveryRung),
            measure: engine::rates::Measuring::Skip,
            ..backend_metal::DeviceBoot::default()
        };
        let mut engine = backend_metal::Metal::new(boot, contract_for);
        engine
            .load(LoadRequest {
                trace: trace.clone(),
                checkpoint: Checkpoint::Path(path.clone()),
                budgets: Budgets {
                    max_lanes: 6,
                    max_tokens: 32,
                    buckets: vec![32],
                    page_size: 16,
                    max_context: 64,
                    context_from: Default::default(),
                    slots: 6,
                    max_patches: None,
                    max_images: None,
                    max_voxels: Some(16),
                    max_clips: Some(2),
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
        let voxels = CLIP.iter().product::<u32>();
        let (mut lanes, mut clips) = (Vec::new(), Vec::new());
        for group in 0..2u32 {
            for stream in ["clip", "words", "others"] {
                let slot = lanes.len() as u32;
                let tokens = match stream {
                    "words" => WORDS[group as usize].to_vec(),
                    "others" => OTHERS[group as usize].to_vec(),
                    _ => {
                        clips.push(StepVoxels {
                            lane: slot,
                            clips: vec![CLIP],
                            payload: vec![0.5; (voxels * WIDTH) as usize],
                            input: 0,
                        });
                        (0..voxels).collect()
                    }
                };
                lanes.push(Lane {
                    slot,
                    word: (trace.facts)
                        .word(&Request::new(tokens.len() as u32, false).switched("stream", stream)),
                    tokens,
                    readout: Readout::Last,
                    kv_less: true,
                    group: Some(group),
                    ..Lane::default()
                });
            }
        }
        let laid: Vec<_> = (lanes.iter())
            .map(|lane| fire::Lane::new(lane.word, lane.rows()))
            .collect();
        let shell = engine.shell_mut().expect("a shell");
        let composed = fire::compose(shell.compiled_model(), shell.budget(), &laid)
            .expect("the lanes compose");
        let first = (composed.lanes().iter().filter(|l| l.source % 3 == 0))
            .map(|l| l.row_offset)
            .min();
        firsts.push(first.expect("a clip's lane"));
        let step = Step {
            lanes,
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: clips,
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        // (a group's words are one word over and over: what attends them is its row)
        for (group, words) in WORDS.iter().enumerate() {
            let got = &ticket.steps[0].readouts[3 * group].values;
            let want = &table[words[0] as usize * WIDTH as usize..][..WIDTH as usize];
            for (got, want) in got.iter().zip(want) {
                assert!(
                    (got - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "group {group} of {streams:?}: {got}, where its words hold {want}"
                );
            }
        }
        drop(engine);
    }
    assert!(firsts.contains(&0), "{firsts:?}");
    assert!(firsts.iter().any(|&first| first > 0), "{firsts:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
