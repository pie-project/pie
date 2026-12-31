//! `gather.segment_pool` over one stream's packed rows, where another
//! stream's lane comes first in the fire: the packing's lane bounds count
//! the fire's rows, so a selection's pool reads from the fire's first row,
//! not the window its own rows start at. An image lane, then a text lane:
//! each text row adds its lane's mean, each image row doubles. A
//! backend with no pool kernel refuses the fire naming the op; none
//! answers another lane's rows, or none.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::{Dtype, ForwardHybrid, Input, Pooling, Request, StateRows, Value, Weight, fact, ops};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded};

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
        let x_txt = x.on(text.clone());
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
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded("pooled-selection", &Pooled)
    else {
        return;
    };
    let table = &planes["embed"].1;
    let width = WIDTH as usize;
    let image: Vec<u32> = vec![1, 2, 3];
    let text: Vec<u32> = vec![4, 9, 6, 15, 11];
    let lane = |slot: u32, stream: &str, tokens: &[u32]| Lane {
        slot,
        word: trace
            .facts
            .word(&Request::new(tokens.len() as u32, false).switched("stream", stream)),
        tokens: tokens.to_vec(),
        readout: Readout::Rows((0..tokens.len() as u32).collect()),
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
    let fired = engine
        .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
        .and_then(|mut ticket| engine.settle_frame(&mut ticket).map(|()| ticket));
    let ticket = match fired {
        Ok(ticket) => ticket,
        Err(why) => {
            let why = why.to_string();
            assert!(
                why.contains("gather.segment_pool"),
                "the fire is refused for another reason than a pool it lacks: {why}"
            );
            eprintln!("refused, naming the pool: {why}");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };
    let row = |token: u32| &table[token as usize * width..][..width];
    let mean: Vec<f32> = (0..width)
        .map(|c| text.iter().map(|&t| row(t)[c]).sum::<f32>() / text.len() as f32)
        .collect();
    let readouts = &ticket.steps[0].readouts;
    assert_eq!(readouts.len(), 2, "a readout a lane");
    for (readout, tokens, pooled) in [(&readouts[0], &image, false), (&readouts[1], &text, true)] {
        assert_eq!(readout.values.len(), tokens.len() * width);
        for (r, &token) in tokens.iter().enumerate() {
            for c in 0..width {
                let want = if pooled {
                    row(token)[c] + mean[c]
                } else {
                    2.0 * row(token)[c]
                };
                let have = readout.values[r * width + c];
                assert!(
                    (have - want).abs() <= 2e-2 * want.abs().max(1.0),
                    "{} row {r}, column {c}: {have}, where its own rows' mean makes {want}",
                    if pooled { "text" } else { "image" }
                );
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
