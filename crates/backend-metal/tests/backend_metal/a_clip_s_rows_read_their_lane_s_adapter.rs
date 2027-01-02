//! Three clips of one fire, folded onto a grid a quarter of theirs and
//! corrected there by two adapters and by none: every row of a clip reads its
//! own lane's, wherever the clip lies, as the `backend-cpu` oracle does.

use std::collections::BTreeMap;

use backend_cpu::forward::{Fire, StreamLane, StreamStep, Values};
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::{AdapterPlane, AdapterRegistration, Adapters, Engine};
use poem::ops::{conv, elemwise, linear};
use poem::{
    AdapterWeight, Dtype, ForwardHybrid, Input, InputAxis, Platform, Request, StateRows, Value,
    fact, switch,
};

use crate::a_refused_lane_is_refused_alone::{contract_for, table, write};

const CLIPS: [[u32; 3]; 3] = [[1, 2, 4], [1, 4, 4], [1, 4, 6]];
const ADAPTERS: [Option<u32>; 3] = [Some(1), None, Some(0)];
const PATCH: [u32; 3] = [1, 2, 2];
const CHANNELS: u32 = 4;
/// The channels of a voxel of the folded grid.
const FOLDED: u64 = 16;
const RANK: u64 = 2;

struct Corrected;

impl ForwardHybrid for Corrected {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("x", Dtype::F32, InputAxis::Voxel, CHANNELS, None);
        let (grid, tokens) = (inputs.grid(), inputs.token_grid(PATCH));
        let (folded, small) = conv::pixel_unshuffle(&x, &grid, PATCH);
        let folded = elemwise::cast(&folded, Dtype::Bf16);
        let down = AdapterWeight::sym("w.lora_a", [RANK, FOLDED], Dtype::Bf16);
        let up = AdapterWeight::sym("w.lora_b", [FOLDED, RANK], Dtype::Bf16);
        let corrected = switch(&folded)
            .case(fact::has(fact::Adapter), |y| {
                let delta = linear::adapter_matmul(&linear::adapter_matmul(y, &down), &up);
                elemwise::residual_add(&delta, y)
            })
            .otherwise(Value::clone);
        let (back, _) = conv::pixel_shuffle(&corrected, &small, PATCH);
        let back = elemwise::cast(&back, Dtype::F32);
        poem::output(
            "logits",
            &conv::patchify(&back, &grid, PATCH, &tokens),
            None,
        );
    }
}

/// A bank's plane in adapter `id`, small whole numbers a bf16 holds.
fn plane(bank: &poem_ir::BankDecl, id: usize) -> Vec<f32> {
    let count = bank.shape.iter().product::<u64>() as usize;
    (0..count)
        .map(|at| ((at * 5 + at / 3 + id * 7) % 5) as f32 - 2.0)
        .collect()
}

#[test]
fn a_clip_s_rows_read_their_lane_s_adapter() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("pie-metal-adapted-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("clips.zt");
    write(&path, &table());
    let trace = poem::trace_hybrid("adapted-clips-mini", &Corrected, Platform::Metal);
    let planes = |id: usize| -> BTreeMap<String, Vec<f32>> {
        (trace.banks.iter())
            .map(|bank| (bank.name.clone(), plane(bank, id)))
            .collect()
    };
    let served = [0, 1].map(|id| AdapterRegistration {
        id: id as u32,
        planes: (planes(id).into_iter())
            .map(|(bank, values)| AdapterPlane {
                bank,
                bytes: (values.iter())
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            })
            .collect(),
    });
    let rows = CLIPS.map(|clip| clip.iter().product::<u32>() / 4);
    let word = |lane: usize, adapter: Option<u32>| {
        let asked = Request::new(rows[lane], false).adapted(adapter.is_some());
        trace.facts.word(&asked)
    };
    let voxels = |lane: usize| -> Vec<f32> {
        (0..CLIPS[lane].iter().product::<u32>() * CHANNELS)
            .map(|at| ((at * 3 + at / 7 + lane as u32) % 9) as f32 - 4.0)
            .collect()
    };

    let mut oracle = backend_cpu::Forward::new(trace.clone(), None, &|_, count| vec![0.0; count])
        .expect("the oracle reads every op");
    for id in [0, 1] {
        oracle.bind_adapter(id, &planes(id)).expect("it binds");
    }
    let mut answered = |adapters: [Option<u32>; 3]| -> Vec<f32> {
        let step = StreamStep {
            lanes: (0..CLIPS.len())
                .map(|lane| StreamLane {
                    word: word(lane, adapters[lane]),
                    rows: rows[lane] as usize,
                    clip: Some(CLIPS[lane]),
                })
                .collect(),
            inputs: vec![("x", (0..CLIPS.len()).flat_map(voxels).collect())],
            tokens: Vec::new(),
        };
        let fire = Fire {
            adapters: &adapters.map(|id| id.map_or(-1, |id| id as i32)),
            ..Fire::default()
        };
        let answers = oracle.stream_fire(&step, &fire);
        match &answers.expect("the oracle answers")[0].values {
            Values::F32(rows) => rows.clone(),
            _ => panic!("the oracle's rows"),
        }
    };
    let (wanted, plain) = (answered(ADAPTERS), answered([None; 3]));

    let mut engine = backend_metal::Metal::new(backend_metal::DeviceBoot::default(), contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 3,
                max_tokens: 32,
                buckets: vec![32],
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
                adapters: Adapters {
                    served: served.into(),
                    ..Adapters::default()
                },
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the miniature loads");
    let step = Step {
        lanes: (0..CLIPS.len())
            .map(|lane| Lane {
                slot: lane as u32,
                word: word(lane, ADAPTERS[lane]),
                tokens: (0..rows[lane]).collect(),
                readout: Readout::Last,
                kv_less: true,
                adapter: ADAPTERS[lane],
                ..Lane::default()
            })
            .collect(),
        attachments: Vec::new(),
        media: Vec::new(),
        voxels: (0..CLIPS.len())
            .map(|lane| StepVoxels {
                lane: lane as u32,
                clips: vec![CLIPS[lane]],
                payload: voxels(lane),
                input: 0,
            })
            .collect(),
        shape: None,
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    let mut end = 0;
    for (lane, readout) in ticket.steps[0].readouts.iter().enumerate() {
        end += (rows[lane] as u64 * FOLDED) as usize;
        let want = &wanted[end - FOLDED as usize..end];
        assert_eq!(readout.values, want, "lane {lane}");
        let same = plain[end - FOLDED as usize..end] == *want;
        assert_eq!(same, ADAPTERS[lane].is_none(), "lane {lane}");
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
