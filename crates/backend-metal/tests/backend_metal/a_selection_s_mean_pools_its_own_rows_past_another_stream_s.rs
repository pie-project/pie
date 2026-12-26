#![cfg(target_vendor = "apple")]

//! `gather.segment_pool` over one stream's packed rows, where another
//! stream's lane comes first in the fire: the packing's lane bounds count
//! the fire's rows, so a selection's pool reads from the fire's first row,
//! not the window its own rows start at. An image lane, then a text lane:
//! each text row adds its lane's mean, each image row doubles, each
//! lane's last row read out.
//! backend-gpu's suite holds the same test (`runtime/pooled_selection.rs`);
//! this is Metal's, through its own engine.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Pooling, Request, StateRows, Value, Weight, fact, ops,
};

use crate::a_refused_lane_is_refused_alone::{VOCAB, WIDTH, contract_for, table, write};

const NAME: &str = "pooled-selection-mini";

struct Pooled;

impl ForwardHybrid for Pooled {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["text", "image"]);
        let text = fact::switch_is("stream", "text");
        let txt = inputs.on(text.clone());
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let wide = u64::from(WIDTH);
        // (its columns turned and turned back: a transpose reads the
        // selection's rows, not the fire's)
        let turned = |x: &Value, dims: [u64; 2]| {
            ops::gather::transpose(&ops::gather::reshape(x, &dims), &[1, 0])
        };
        let x_txt = turned(&x.on(text.clone()), [2, wide / 2]);
        let x_txt = turned(&x_txt, [wide / 2, 2]);
        let x_txt = ops::gather::reshape(&x_txt, &[wide]);
        let pooled = ops::gather::segment_pool(
            &ops::gather::pack_rows(&x_txt, &txt.row_permutation()),
            &txt.lane_indptr(),
            Pooling::Mean,
        );
        let lanes = inputs.request_of_token().on(text.clone());
        let added = ops::elemwise::add(
            &ops::elemwise::cast(&x_txt, Dtype::F32),
            &ops::gather::gather_rows(&pooled, &lanes),
        );
        let x_img = ops::elemwise::cast(&x.on(!text), Dtype::F32);
        let out = Value::merge(vec![added, ops::elemwise::add(&x_img, &x_img)]);
        let out = ops::gather::gather_rows(&out, &inputs.readout_rows());
        poem::output("logits", &out, None);
    }
}

#[test]
fn a_selection_s_mean_pools_its_own_rows_past_another_stream_s() {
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
    let trace = poem::trace_hybrid(NAME, &Pooled, Platform::Metal);
    let tokens = 16;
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
                max_lanes: 2,
                max_tokens: tokens,
                buckets: vec![tokens],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 2,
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
    let width = WIDTH as usize;
    let image: Vec<u32> = vec![1, 2, 3];
    let text: Vec<u32> = vec![4, 9, 6, 15, 11];
    let lane = |slot: u32, stream: &str, tokens: &[u32]| Lane {
        slot,
        word: trace
            .facts
            .word(&Request::new(tokens.len() as u32, false).switched("stream", stream)),
        tokens: tokens.to_vec(),
        // (Metal reads out rows by list only where a guest is attached.)
        readout: Readout::Last,
        kv_less: true,
        ..Lane::default()
    };
    let step = Step {
        lanes: vec![lane(0, "image", &image), lane(1, "text", &text)],
        attachments: Vec::new(),
        media: Vec::new(),
        voxels: Vec::new(),
        shape: None,
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(step))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    let row = |token: u32| &table[token as usize * width..][..width];
    let mean: Vec<f32> = (0..width)
        .map(|c| text.iter().map(|&t| row(t)[c]).sum::<f32>() / text.len() as f32)
        .collect();
    let readouts = &ticket.steps[0].readouts;
    assert_eq!(readouts.len(), 2, "a readout a lane");
    for (readout, tokens, pooled) in [(&readouts[0], &image, false), (&readouts[1], &text, true)] {
        assert_eq!(readout.values.len(), width);
        let token = *tokens.last().expect("a lane has rows");
        for (c, &have) in readout.values.iter().enumerate() {
            let want = if pooled {
                row(token)[c] + mean[c]
            } else {
                2.0 * row(token)[c]
            };
            assert!(
                (have - want).abs() <= 2e-2 * want.abs().max(1.0),
                "{}, column {c}: {have}, where its own rows' mean makes {want}",
                if pooled { "text" } else { "image" }
            );
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
