#![cfg(feature = "device")]
//! `gather.segment_pool` over one stream's packed rows pools that stream's
//! rows where another stream's come first in the fire: the packing's lane
//! bounds count fire rows, so the packed value is read fire-wide, not
//! through the window its own rows start at. An image lane, then a text
//! lane: each text row adds its lane's mean, each image row doubles.

use crate::common_dit::{Rig, WIDTH, Weights, attach, lane};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Pooling, StateRows, Value, fact, ops, trace_hybrid,
};
use poem_ir::InputAxis;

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
        let x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let _t = inputs.input("timestep", Dtype::F32, InputAxis::Lane, 1, None);
        let _p = inputs.input("positions", Dtype::F32, InputAxis::Row, 2, None);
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
        let x_img = x.on(!text);
        let out = Value::merge(vec![
            ops::elemwise::cast(&added, Dtype::Bf16),
            ops::elemwise::add(&x_img, &x_img),
        ]);
        poem::output("velocity", &out, None);
    }
}

#[test]
fn a_selection_s_mean_pools_its_own_rows_past_another_stream_s() {
    if !crate::common::require_device() {
        return;
    }
    let plan = trace_hybrid("pooled", &Pooled, Platform::Cuda);
    let weights = Weights::random(&plan, 7);
    let mut rig = Rig::load_plan(plan, &weights, 32, vec![32]);
    let (image_rows, text_rows) = (3u32, 5u32);
    let width = WIDTH as usize;
    let rows_of = |n: u32, base: f32| -> Vec<f32> {
        (0..n as usize * width)
            .map(|i| base + (i / width) as f32 * 2.0 + (i % width) as f32 / 8.0)
            .collect()
    };
    let (hi, ht) = (rig.lane(image_rows), rig.lane(text_rows));
    let (xi, xt) = (rows_of(image_rows, 100.0), rows_of(text_rows, 1.0));
    for (h, x) in [(&hi, &xi), (&ht, &xt)] {
        rig.publish(h.instance, 0, x);
        rig.publish(h.instance, 1, &[0.5]);
        rig.publish(h.instance, 2, &vec![0.0; h.rows as usize * 2]);
    }
    rig.fire(
        vec![
            lane(&rig, 0, &hi, "image", 0),
            lane(&rig, 1, &ht, "text", 1),
        ],
        vec![attach(0, &hi), attach(1, &ht)],
    );
    // The epilogue lands the velocity beside the latent it was fed.
    let mean: Vec<f32> = (0..width)
        .map(|c| {
            (0..text_rows as usize)
                .map(|r| xt[r * width + c])
                .sum::<f32>()
                / text_rows as f32
        })
        .collect();
    let text_want: Vec<f32> = (0..xt.len())
        .map(|i| 2.0 * xt[i] + mean[i % width])
        .collect();
    let image_want: Vec<f32> = xi.iter().map(|x| 3.0 * x).collect();
    for (h, want, what) in [(&ht, &text_want, "text"), (&hi, &image_want, "image")] {
        let got = rig.take(h.instance, 3);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 0.02 * w.abs().max(1.0),
                "{what} row {}, column {}: {g}, where its own rows' mean makes {w}",
                i / width,
                i % width
            );
        }
    }
}
