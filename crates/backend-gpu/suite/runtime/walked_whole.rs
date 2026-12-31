//! What a load fires before it serves asks the device for nothing the load
//! left no room for: the naming load's fires, which take the whole top where
//! no rate is measured, and the bind walk's. No device is opened: the loads
//! are fitted to stated ones, which they fill.

use backend_gpu::named::{Facts, Named};
use backend_gpu::serve::{Boot, Shell};
use checkpoint::contract::ModelContract;
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::Trace;

use super::declared_context::{Layer, Stored, layer, layer_weights};
use super::lent_span::{PICTURED, REPLAYED, fixture};
use crate::backend::{self, Api, DeviceBoot};
use crate::model_logits::corrected;

/// The rows a fire of these loads brings at most, and a request's context.
const TOP: u32 = 10_240;

/// Walks a load of `trace` on devices of each of `sizes` MiB, at a top of
/// [`TOP`] rows.
fn walked(
    name: &str,
    trace: &Trace,
    contract: &ModelContract,
    at: &std::path::Path,
    sizes: &[u64],
) {
    let device = DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..DeviceBoot::default()
    };
    for &mib in sizes {
        let mut trace = trace.clone();
        (trace.facts.fire_rows, trace.facts.default_rows) = (Some(TOP), Some(TOP));
        let boot = Boot {
            trace,
            contract,
            checkpoint: at,
            budget: Budget::new(64, TOP),
            patches: None,
            voxels: (name == "pictured").then(|| VoxelLadder::new(1 << 16, 4)),
            profile: None,
            page_size: 16,
            context: TOP,
            declared: None,
            slots: 4,
            runahead: engine::runahead::Runahead::F1,
            device: &device,
            residency: engine::load::Residency::default(),
            handed: None,
            check: None,
            places_programs: true,
        };
        // (every buffer of such a device is of the one heap, whatever its API)
        let facts = Facts::roomy().of_capacity(mib << 20).of_the_host();
        // (no rate of it is stored: its whole top is fired once, to be launched)
        let tuning = backend::tuning_of("a device nobody measured");
        let seats = Shell::<Named<Api>>::walked_on(boot, facts, tuning);
        let seats = seats.unwrap_or_else(|why| panic!("{name} on {mib} MiB: {why}"));
        assert_eq!(seats.top, TOP, "{name} on {mib} MiB");
    }
}

/// The attention layer, its lanes' masks read, beside a row input of so many
/// columns, which a program feeds from a cell the device keeps.
struct LayerAndRows(u32);

impl ForwardHybrid for LayerAndRows {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        if self.0 > 0 {
            let x = inputs.input("rows", Dtype::Bf16, InputAxis::Row, self.0, None);
            let x = gather::slice(&x, 0, 8);
            poem::output("read", &elemwise::add(&x, &x), None);
        }
        layer(&inputs, None, true);
    }
}

#[test]
fn a_loads_own_fires_take_no_room_for_a_mask_or_a_fed_row() {
    let stored = Stored::new(&layer_weights());
    let (contract, at) = stored.parts();
    for columns in [0, 4096] {
        let trace = trace_hybrid("walked", &LayerAndRows(columns), backend::PLATFORM);
        let name = format!("{columns} columns");
        walked(&name, &trace, contract, &at, &[192, 256]);
    }
}

/// Nor for an adapter, the rows a recurrence replays or a clip.
#[test]
fn a_loads_own_fires_take_no_room_for_what_else_a_lane_brings() {
    for (name, fixture) in [
        ("adapted", corrected()),
        ("replayed", fixture("lent_replayed", REPLAYED)),
        ("pictured", fixture("lent_pictured", PICTURED)),
    ] {
        walked(
            name,
            &fixture.trace,
            &fixture.contract,
            &fixture.container,
            &[1024],
        );
    }
}
