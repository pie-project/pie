//! A pool of weight slots takes what a load leaves of the device, and leaves
//! what fills them: a held table past one upload is laid on any device its
//! pool holds it on. No device is opened: the loads are fitted to stated ones.

use backend_gpu::named::Facts;
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight, trace_hybrid};

use super::declared_context::{Layer, Stored, layer_weights};
use crate::backend;

/// The attention layer, beside a reading of a table of 96 MiB.
struct LayerAndTable;

const ROWS: u64 = 6144;
const WIDE: u64 = 8192;

fn table() -> Weight {
    Weight::sym("table", [ROWS, WIDE], Dtype::Bf16)
}

impl ForwardHybrid for LayerAndTable {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        let x = gather::embed(&inputs.tokens(), &table(), ROWS as u32);
        let x = gather::slice(&x, 0, 8);
        poem::output("read", &elemwise::add(&x, &x), None);
        Layer.forward(inputs);
    }
}

#[test]
fn a_held_table_past_one_upload_is_laid_wherever_its_pool_holds_it() {
    let mut weights = layer_weights();
    weights.push(table());
    let stored = Stored::new(&weights).held();
    // (each size, its top, its lanes, and whether its pool holds the table)
    let mut seen: Vec<(u64, u32, u32, bool)> = Vec::new();
    for mib in (128..256).step_by(2).chain((256..=512).step_by(32)) {
        let trace = trace_hybrid("table", &LayerAndTable, backend::PLATFORM);
        let device = (Facts::roomy().of_capacity(mib << 20), 0);
        let seats = match stored.seats(trace, None, device, 1024, None) {
            Ok(seats) => seats,
            Err(why) => {
                assert!(seen.is_empty(), "{mib} MiB, past {seen:?}: {why}");
                continue;
            }
        };
        let held = seats
            .pool
            .weights
            .iter()
            .all(|shape| shape.seated.is_some());
        if let Some(&(_, top, lanes, whole)) = seen.last() {
            assert!(
                seats.top >= top && seats.lanes >= lanes && (held || !whole),
                "{mib} MiB lose what fewer have, {seen:?}: {seats:?}"
            );
        }
        seen.push((mib, seats.top, seats.lanes, held));
    }
    assert!(
        seen.iter().any(|&(.., held)| held),
        "some device holds the table: {seen:?}"
    );
}
