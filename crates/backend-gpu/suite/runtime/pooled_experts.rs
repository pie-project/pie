//! A load whose pool holds fewer experts than two layers' routes name serves:
//! what no slot holds is staged beside the pool, so none is kept there for a
//! fire. No device is opened: the loads are fitted to stated ones.

use backend_gpu::named::Facts;
use poem::ops::{gather, linear};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight, trace_hybrid};
use poem_ir::RouteScore;

use super::declared_context::{Layer, Stored, layer_weights};
use crate::backend;

/// The attention layer, beside a layer of [`EXPERTS`] experts, [`NAMED`] a
/// token.
struct Routed;

const EXPERTS: u32 = 16;
const NAMED: u32 = 8;
/// The columns an expert reads and writes: 4 MiB of bf16 each.
const READ: u64 = 512;
const WRITTEN: u64 = 4096;

fn weights() -> [Weight; 3] {
    let experts = u64::from(EXPERTS);
    [
        Weight::sym("table", [256, READ], Dtype::Bf16),
        Weight::sym("router", [experts, READ], Dtype::Bf16),
        Weight::sym("experts", [experts, WRITTEN, READ], Dtype::Bf16),
    ]
}

impl ForwardHybrid for Routed {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        let [table, router, bank] = weights();
        let x = gather::embed(&inputs.tokens(), &table, 256);
        let scores = linear::matmul(&x, &router);
        let score = RouteScore::Softmax;
        let (routes, weights) =
            linear::moe_route(&scores, EXPERTS, NAMED, score, None, None, None, None, None);
        let x = linear::indexed_matmul(&x, &bank, &routes, NAMED, None);
        let x = linear::weighted_sum(&x, &weights);
        let x = gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("routed", &x, None);
        Layer.forward(inputs);
    }
}

#[test]
fn a_load_serves_with_less_pool_than_its_routes_name() {
    let mut stored = layer_weights();
    stored.extend(weights());
    let stored = Stored::new(&stored);
    let mut least = None;
    for mib in (8..=160).step_by(4) {
        let trace = trace_hybrid("routed", &Routed, backend::PLATFORM);
        let device = (Facts::roomy().of_capacity(mib << 20), 0);
        let Ok(seats) = stored.seats(trace, None, device, 1024, None) else {
            assert!(least.is_none(), "{mib} MiB, past {least:?}");
            continue;
        };
        let pool = &seats.pool;
        let experts = (pool.weights.iter())
            .find(|shape| shape.kind == engine::chunk::WeightKind::Expert)
            .expect("the experts are streamed");
        assert!(
            pool.weights.iter().all(|shape| shape.floor_slots == 0),
            "{mib} MiB: {pool:?}"
        );
        let act = pool.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
        let state = u64::from(pool.total_chunks - act) * pool.chunk_bytes;
        least.get_or_insert((mib, state));
        assert!(experts.slot_bytes >= 2 * WRITTEN * READ);
    }
    let (mib, state) = least.expect("some device serves");
    let named = u64::from(NAMED) * 2 * WRITTEN * READ;
    assert!(state < named, "{mib} MiB: {state} bytes past a fire's");
}
