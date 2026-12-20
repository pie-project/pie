#![cfg(feature = "device")]
//! An RMSNorm over f32 rows with an f32 gain, row-wide and per head (a
//! VAE's norms, held in f32 as its reference holds them), fused as the
//! pack's `fused.rmsnorm`: each row answers on the device what the host
//! answers of it.

use crate::common_dit::{Rig, WIDTH, Weights, attach, frame, lane};
use engine::Engine;
use poem::ops::elemwise::{rmsnorm, rmsnorm_per_head};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_ir::InputAxis;

const HEAD: u32 = 16;
const EPS: f32 = 1e-5;

struct Norms;

impl ForwardHybrid for Norms {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let _t = inputs.input("timestep", Dtype::F32, InputAxis::Lane, 1, None);
        let x = ops::elemwise::cast(&x, Dtype::F32);
        let row = Weight::sym("row.weight", [u64::from(WIDTH)], Dtype::F32);
        let head = Weight::sym("head.weight", [u64::from(HEAD)], Dtype::F32);
        let y = rmsnorm_per_head(&rmsnorm(&x, &row, EPS), &head, HEAD, EPS);
        poem::output("velocity", &ops::elemwise::cast(&y, Dtype::Bf16), None);
    }
}

fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + EPS).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

#[test]
fn an_f32_rmsnorm_answers_what_the_host_answers() {
    if !crate::common::require_device() {
        return;
    }
    let plan = trace_hybrid("norms", &Norms, Platform::Cuda);
    let weights = Weights::random(&plan, 11);
    let mut rig = Rig::load_plan(plan, &weights, 32, vec![32]);
    let rows = 5u32;
    let h = rig.lane(rows);
    let width = WIDTH as usize;
    // Eighths, which bf16 holds exactly.
    let x: Vec<f32> = (0..rows as usize * width)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 8.0)
        .collect();
    rig.publish(h.instance, 0, &x);
    rig.publish(h.instance, 1, &[0.3]);
    rig.engine
        .submit(&frame(
            vec![lane(&rig, 0, &h, "image", 0)],
            vec![attach(0, &h)],
        ))
        .expect("fires");
    let got = rig.take(h.instance, 3);
    let (row_w, head_w) = (weights.get("row.weight"), weights.get("head.weight"));
    for r in 0..rows as usize {
        let normed = norm(&x[r * width..(r + 1) * width], row_w);
        let want: Vec<f32> = normed
            .chunks(HEAD as usize)
            .flat_map(|c| norm(c, head_w))
            .collect();
        let at = r * width..(r + 1) * width;
        for (c, ((g, x), w)) in got[at.clone()].iter().zip(&x[at]).zip(&want).enumerate() {
            // The frame steps the latents by the velocity: what is past them.
            let g = g - x;
            assert!(
                (g - w).abs() <= 0.01 * w.abs().max(0.1),
                "row {r} column {c}: {g}, the host {w}"
            );
        }
    }
}
