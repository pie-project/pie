//! A load whose model states a pass its guests cannot cut is offered a rung
//! for it past the asked top, and stands wherever it stands without one: a
//! rung the device refuses gives way to the next narrower, down to the asked
//! top. No device is opened: the loads are fitted to stated ones.

use backend_gpu::books::owners;
use backend_gpu::named::Facts;
use backend_gpu::serve::Seats;
use poem::ops::gather;
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, fact, trace_hybrid};
use poem_compiler::Budget;

use super::declared_context::{Layer, Stored, layer_stored};
use crate::backend;

/// The attention layer, beside a reading of rows a guest brings.
struct LayerAndRows;

/// The columns of a guest's row.
const COLUMNS: u32 = 2048;

impl ForwardHybrid for LayerAndRows {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "rows"]);
        let rows = inputs.on(fact::switch_is("reading", "rows"));
        Layer.forward(inputs.on(fact::switch_is("reading", "text")));
        let x = rows.input("rows", Dtype::Bf16, InputAxis::Row, COLUMNS, None);
        poem::output("read", &gather::slice(&x, 0, 8), None);
    }
}

/// The top asked, and the rows of the pass no guest cuts.
const ASKED: u32 = 1024;
const PASS: u32 = 4096;

/// What a load of it serves on a device of `facts`, its model stating a pass
/// of `pass` rows.
fn seats(stored: &Stored, facts: Facts, pass: Option<u32>) -> Result<Seats, String> {
    let mut trace = trace_hybrid("past", &LayerAndRows, backend::PLATFORM);
    trace.facts.fire_rows = pass;
    trace.facts.default_rows = pass.map(|_| ASKED / 2);
    stored.seats(trace, None, (facts, 0), ASKED, None)
}

/// A fire asks for more than the search counted, as a store the device does
/// not give shows once the rung is named: the load is laid to the widest rung
/// whose store it gives, and to no less than without the pass.
#[test]
fn a_rung_past_the_top_that_is_refused_gives_way_to_the_next() {
    let stored = layer_stored();
    let mut tops = Vec::new();
    for mib in (4..40).step_by(2) {
        let facts = || Facts::roomy().withholding(owners::INPUTS, mib << 20);
        let Ok(without) = seats(&stored, facts(), None) else {
            continue;
        };
        let with = seats(&stored, facts(), Some(PASS))
            .unwrap_or_else(|why| panic!("a store of {mib} MiB, {without:?} without: {why}"));
        assert!(with.top >= without.top, "{mib} MiB: {with:?}, {without:?}");
        tops.push((mib, with.top));
    }
    for top in [ASKED, PASS / 2, PASS] {
        assert!(
            tops.iter().any(|&(_, laid)| laid == top),
            "some store ends at {top} rows: (MiB, top) {tops:?}"
        );
    }
}

/// A load asked for, or down to, fewer lanes than a naming walk mixes is named
/// by fires of as many as it holds, whatever seats it has.
#[test]
fn a_load_of_few_lanes_is_named_by_fires_of_no_more() {
    let stored = layer_stored();
    for lanes in 1..=4 {
        let trace = trace_hybrid("few-lanes", &LayerAndRows, backend::PLATFORM);
        let budget = Budget::new(lanes, 64);
        let seats = stored
            .seats_in(8, trace, budget, None, (Facts::roomy(), 0), ASKED, None)
            .unwrap_or_else(|why| panic!("{lanes} lanes: {why}"));
        assert_eq!((seats.lanes, seats.top), (lanes, 64));
    }
}

/// The naming walk feeds its lanes from the pool, which has what is left of
/// the device by then, all of it backed where it is one segment: a cell of its
/// own would leave no rung past the asked top its room, where the books hold a
/// host's buffers.
#[test]
fn a_walk_is_fed_from_no_room_past_the_pool() {
    let stored = layer_stored();
    for mib in [256, 384, 512, 1024] {
        let facts = Facts::roomy().of_capacity(mib << 20).of_segments(1);
        let seats = seats(&stored, facts, Some(PASS)).expect("a load");
        assert_eq!(seats.top, PASS, "{mib} MiB: {seats:?}");
    }
}
