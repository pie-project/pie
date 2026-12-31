#![cfg(target_vendor = "apple")]

//! A lane's pooled row, by a number a lane: at one lane that is a scale, at more a
//! row scale, another kernel. The load walks fires of several lanes too, so
//! a fire of four meets no kernel it did not build before ready.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, ForwardHybrid, Input, Platform, Pooling, Request, StateRows, Weight, ops};

use crate::a_refused_lane_is_refused_alone::{VOCAB, WIDTH, contract_for, table, write};

const NAME: &str = "scaled-lanes-mini";

struct Scaled;

impl ForwardHybrid for Scaled {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let x = ops::gather::segment_pool(
            &ops::gather::pack_rows(&x, &inputs.row_permutation()),
            &inputs.lane_indptr(),
            Pooling::Last,
        );
        let x = ops::elemwise::cast(&x, Dtype::F32);
        let sum = ops::elemwise::reduce_sum_row(&x);
        poem::output("logits", &ops::elemwise::mul(&x, &sum), None);
    }
}

#[test]
fn a_fire_of_several_lanes_meets_only_built_kernels() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-{NAME}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join(format!("metal-{NAME}.zt"));
    let table = table();
    write(&path, &table);
    let trace = poem::trace_hybrid(NAME, &Scaled, Platform::Metal);
    let boot = backend_metal::DeviceBoot {
        top: Some(backend_metal::Top::EveryRung),
        ..backend_metal::DeviceBoot::default()
    };
    let mut engine = backend_metal::Metal::new(boot, contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 4,
                max_tokens: 64,
                buckets: vec![64],
                page_size: 16,
                max_context: 16,
                context_from: Default::default(),
                slots: 4,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: None,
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
    engine
        .shell_mut()
        .expect("loaded")
        .raise_whole()
        .expect("the widest rung");
    let lanes: Vec<Vec<u32>> = (0..4)
        .map(|lane| vec![lane, 2 * lane + 3, lane + 9])
        .collect();
    let mut ticket = engine
        .submit(&FrameSubmission::of(
            engine::fire::TOP_RUNG,
            Step {
                lanes: lanes
                    .iter()
                    .zip(0..)
                    .map(|(tokens, slot)| Lane {
                        slot,
                        word: trace.facts.word(&Request::new(tokens.len() as u32, false)),
                        tokens: tokens.clone(),
                        readout: Readout::Last,
                        kv_less: true,
                        ..Lane::default()
                    })
                    .collect(),
                attachments: Vec::new(),
                media: Vec::new(),
                voxels: Vec::new(),
                shape: None,
            },
        ))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    for (tokens, readout) in lanes.iter().zip(&ticket.steps[0].readouts) {
        let row = &table[tokens[2] as usize * WIDTH as usize..][..WIDTH as usize];
        let sum: f32 = row.iter().sum();
        for (have, x) in readout.values.iter().zip(row) {
            assert!((have - x * sum).abs() <= 1e-3, "{have}, not {}", x * sum);
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
