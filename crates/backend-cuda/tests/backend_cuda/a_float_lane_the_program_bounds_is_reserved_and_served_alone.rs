#![cfg(feature = "device")]
//! A float lane reads out every row it carries, through the readout planes
//! a vocab-wide head carves for the load's readouts. A program stating the
//! most rows a lane binding its row input carries (`most`) has its load
//! reserve at least those, past what the lanes' logit readouts alone
//! reserve, and serves one such lane alone.

use crate::common_dit::{Rig, WIDTH, Weights, attach, frame, lane};
use engine::Engine;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_ir::{InputAxis, RowCount};

/// The rows the program states a lane carries at most: past the 32 the
/// load's 8 lanes of logit readouts reserve.
const ROWS: u32 = 48;
/// A head wider than a narrow readout row (64 KiB), so its plane is carved
/// for the load's readouts, not its tokens.
const WIDE: u32 = 33_280;

struct Bounded;

impl ForwardHybrid for Bounded {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &["text"]);
        let x = inputs.input(
            "latents",
            Dtype::Bf16,
            InputAxis::Row,
            WIDTH,
            Some(RowCount::Most(ROWS)),
        );
        let _t = inputs.input("timestep", Dtype::F32, InputAxis::Lane, 1, None);
        let _pos = inputs.input("positions", Dtype::F32, InputAxis::Row, 2, None);
        // The rows the fixture's epilogue reads (its first output), then the
        // vocab-wide head over every row the lane reads out.
        poem::output("velocity", &ops::elemwise::residual_add(&x, &x), None);
        let head = Weight::sym("head", [u64::from(WIDE), u64::from(WIDTH)], Dtype::Bf16);
        let read = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &ops::linear::matmul(&read, &head), None);
    }
}

#[test]
fn a_float_lane_the_program_bounds_is_reserved_and_served_alone() {
    if !crate::common::require_device() {
        return;
    }
    let plan = trace_hybrid("bounded", &Bounded, Platform::Cuda);
    let weights = Weights::random(&plan, 29);
    let mut rig = Rig::load_plan(plan, &weights, 64, vec![32, 64]);
    let reserved = rig.loaded.caps.limits.max_readouts;
    assert!(
        reserved >= ROWS,
        "the load reserves {reserved} readout rows, fewer than the {ROWS} one lane the \
         program states reads out"
    );
    let handles = rig.lane(ROWS);
    let latents: Vec<f32> = (0..ROWS * WIDTH)
        .map(|i| crate::common_dit::bf((i % 97) as f32 / 97.0 - 0.5))
        .collect();
    rig.publish(handles.instance, 0, &latents);
    rig.publish(handles.instance, 1, &[0.3]);
    rig.publish(handles.instance, 2, &vec![0.0; (ROWS * 2) as usize]);
    rig.engine
        .submit(&frame(
            vec![lane(&rig, 0, &handles, "text", 0)],
            vec![attach(0, &handles)],
        ))
        .expect("a lane of the rows the program states fires alone");
    // The fixture's epilogue answers the latents past the velocity, 2x.
    let got = rig.take(handles.instance, 3);
    let want: Vec<f32> = latents.iter().map(|x| 3.0 * x).collect();
    crate::common_dit::assert_close(&got, &want, "the lane's rows");
}
