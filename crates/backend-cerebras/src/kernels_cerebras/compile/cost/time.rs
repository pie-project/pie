//! A decode step's time in ms: the plan's partition ([`Features`]) at per-unit rates, plus each
//! layer's own cost. The rates are the chip's ([`crate::kernels_cerebras::tuning`]): weight and head elements from
//! `TSTAMP:1` phase stamps, the reductions' chains by their critical path
//! ([`super::chain_cycles`]) at a fitted rate, KV elements and row span fitted. A layer's own cost
//! is its kinds'.

use super::Features;
use crate::kernels_cerebras::compile::plan::{Plan, Shape};
use crate::kernels_cerebras::tuning;

/// One PE cycle ([`super::CLOCK_HZ`]), in ms.
const CYCLE: f64 = 1e3 / super::CLOCK_HZ;

/// The partition's part of a step, in ms.
#[must_use]
pub fn partition(f: &Features) -> f64 {
    let t = tuning::get();
    t.decode_matvec * CYCLE * f.matvec
        + t.decode_kv * f.kv
        + t.decode_chain * f.chain
        + t.decode_span_row * f.span_rows
        + t.decode_span_col * f.span_cols
        + t.decode_head * CYCLE * f.head
        + t.decode_loop_reduce * CYCLE * f.loop_reduce
}

/// A layer's own cost by its mixer's kind (`layer_*`), over `shape`'s layers, a layer's mean.
#[must_use]
pub fn kinds_layer(shape: &Shape) -> f64 {
    use crate::kernels_cerebras::compile::plan::LayerKind;
    let t = tuning::get();
    let n = shape.layers.len().max(1) as f64;
    shape
        .layers
        .iter()
        .map(|l| match l {
            LayerKind::Gdn => t.layer_gdn,
            LayerKind::Global => t.layer_global,
            LayerKind::Sliding { .. } => t.layer_sliding,
            LayerKind::SharedKv { .. } => t.layer_shared_kv,
        })
        .sum::<f64>()
        / n
}

/// A step of `plan`, in ms, with each layer costing `layer`.
#[must_use]
pub fn step(plan: &Plan, layer: f64) -> f64 {
    let f = Features::of(plan);
    partition(&f) + layer * f.layers
}

/// A ring's pass stage over the slowest unit's part of [`step`]; the Experts set's.
const RING_PASS: (f64, f64) = (1.15, 1.21);
/// A ring's loop latency a seat past the first, over [`step`]; the Shared set's.
const RING_SEAT: (f64, f64) = (0.01, 0.031);

/// A ring's stages a pass, in ms: each unit's, then the head's and its token loop's.
#[must_use]
pub fn stages(plan: &Plan) -> Vec<f64> {
    let t = tuning::get();
    let n = plan.shape.layers.len();
    let k = plan.partition.layers_per_unit.max(1) as usize;
    let layer = kinds_layer(&plan.shape);
    let mut out: Vec<f64> = (0..plan.partition.units as usize)
        .map(|u| (u * k).min(n)..((u + 1) * k).min(n))
        .map(|r| {
            let f = Features {
                head: 0.0,
                loop_reduce: 0.0,
                ..Features::of_layers(plan, r)
            };
            partition(&f) + layer * f.layers
        })
        .collect();
    let f = Features::of_layers(plan, 0..0);
    out.push(t.decode_head * CYCLE * f.head + t.decode_loop_reduce * CYCLE * f.loop_reduce);
    out
}

/// A lap of `plan`'s ring in ms: its seats through the slowest stage, or a token's way around the
/// loop, the longer.
#[must_use]
pub fn lap(plan: &Plan) -> f64 {
    let m = f64::from(plan.seats.max(1));
    let slow = stages(plan).into_iter().fold(0.0, f64::max);
    let way = step(plan, kinds_layer(&plan.shape));
    let set = crate::kernels_cerebras::compile::kernels::KernelSet::of_shape(&plan.shape);
    let pass = match set {
        crate::kernels_cerebras::compile::kernels::KernelSet::Experts => RING_PASS.1,
        _ => RING_PASS.0,
    };
    let seat = match set {
        crate::kernels_cerebras::compile::kernels::KernelSet::Shared => RING_SEAT.1,
        _ => RING_SEAT.0,
    };
    (m * pass * slow).max(way * (1.0 + seat * (m - 1.0)))
}

/// A pass's stage under one shared-KV receive a pass over its slot ring's.
const ONE_RECEIVE: f64 = 2.0;

/// Whether `plan`'s ring wants its shared-KV words in a slot ring a seat's passes deep: one
/// receive a pass would bound its lap.
#[must_use]
pub fn slot_ring(plan: &Plan) -> bool {
    let m = f64::from(plan.seats.max(1));
    let slow = stages(plan).into_iter().fold(0.0, f64::max);
    let way = step(plan, kinds_layer(&plan.shape));
    let one = m * ONE_RECEIVE * RING_PASS.0 * slow;
    one > way * (1.0 + RING_SEAT.1 * (m - 1.0))
}
