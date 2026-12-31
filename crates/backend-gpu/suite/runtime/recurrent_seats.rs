//! A served model with recurrent rows beside its kv comes up wherever one
//! sequence of it fits, and serves as long a context as its state seats: no
//! seat keeps a run of the rows its lanes leave unfolded, which its walks name
//! by ref. No device is opened.

use backend_gpu::named::{Facts, Named};
use backend_gpu::serve::{Boot, Seats, Shell, naming_lanes};
use backend_gpu::store::layout::{LIST, RS};
use poem::ops::{elemwise, ssm};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight, trace_hybrid};
use poem_compiler::Budget;
use poem_ir::Trace;

use super::declared_context::{Layer, Stored, layer, layer_weights};
use crate::backend;

/// The rows of each table, and the columns the convolution reads of its own:
/// a slot of its unfolded rows takes more than a page of the layer's kv.
const ROWS: u32 = 256;
const WIDE: u32 = 4096;
const TAPS: u32 = 4;
const CONTEXT: u32 = 4096;
const LANES: u32 = 64;
const MIB: u64 = 1 << 20;

fn taps() -> Weight {
    let shape = [u64::from(WIDE), u64::from(TAPS)];
    Weight::sym("taps", shape, Dtype::Bf16)
}

fn table() -> Weight {
    Weight::sym("mixed", [u64::from(ROWS), u64::from(WIDE)], Dtype::Bf16)
}

/// An attention layer beside a short convolution over a state of its own.
struct Hybrid;

impl ForwardHybrid for Hybrid {
    fn states(&self) -> StateRows {
        let mut rows = Layer.states();
        let slab = [u64::from(TAPS), u64::from(WIDE)];
        rows.state("conv", slab, Dtype::Bf16);
        rows
    }

    fn forward(&self, inputs: Input) {
        layer(&inputs, None, false);
        let x = poem::ops::gather::embed(&inputs.tokens(), &table(), ROWS);
        let kept = ssm::causal_conv1d(&x, &taps(), None, inputs.state("conv"), TAPS);
        let read = elemwise::add(&x, &kept);
        let read = poem::ops::gather::gather_rows(&read, &inputs.readout_rows());
        poem::output("mixed", &read, None);
    }
}

/// The hybrid, asked to take tokens back: its lanes leave rows unfolded, as
/// those of any state but a short convolution's do.
fn hybrid() -> Trace {
    let mut trace = trace_hybrid("hybrid", &Hybrid, backend::PLATFORM);
    trace.facts.retracts = true;
    trace
}

fn stored() -> Stored {
    Stored::new(&[layer_weights(), vec![taps(), table()]].concat())
}

/// What a load of the hybrid serves on a device of `capacity` bytes that holds
/// `taken` more of them once it is named, as the engine raises one.
fn seats(
    stored: &Stored,
    budget: Budget,
    (capacity, taken): (u64, u64),
    context: u32,
    declared: Option<u32>,
) -> Result<Seats, String> {
    let trace = hybrid();
    let slots = poem_compiler::state_slots(0, &trace, naming_lanes());
    let device = (Facts::roomy().of_capacity(capacity), taken);
    stored.seats_in(slots, trace, budget, None, device, context, declared)
}

/// Whatever the device's size, and with what a driver takes once the load is
/// named: refused for a seat's runs, a load named to fit them was short of
/// them once raised.
#[test]
fn a_recurrent_load_is_never_refused_for_its_seats() {
    let stored = stored();
    let (mut up, mut short) = (0, 0);
    for mib in (8..72).step_by(2) {
        for (taken, declared) in [(0, None), (2 * MIB, None), (2 * MIB, Some(1 << 20))] {
            let budget = Budget::new(LANES, 1024);
            match seats(&stored, budget, (mib * MIB, taken), CONTEXT, declared) {
                Ok(_) => up += 1,
                Err(why) => {
                    assert!(
                        !why.contains("seats' runs"),
                        "{mib} MiB, {declared:?}: {why}"
                    );
                    short += 1;
                }
            }
        }
    }
    assert!(up > 0 && short > 0, "{up} up and {short} short of room");
}

/// A longer context than the default is what half of the state seats of one
/// sequence, its pages, its record and a chunk of unfolded rows.
#[test]
fn a_recurrent_load_serves_what_half_of_its_state_seats() {
    let budget = Budget::new(LANES, 1024);
    let served = seats(&stored(), budget, (512 * MIB, 0), CONTEXT, Some(1 << 20));
    let served = served.expect("served in part");
    let pool = &served.pool;
    let held = |id| pool.shapes.iter().find(|shape| shape.id == id);
    assert!(held(RS).is_some(), "its unfolded rows' list: {pool:?}");
    let act = pool.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
    let pages = served.context.div_ceil(16);
    let chunks = pages.div_ceil(held(LIST).expect("a kv list").slots_per_chunk);
    let half = (pool.total_chunks - act) / 2;
    // (the null chunk, two records and the unfolded rows', and the last's rest)
    assert!(
        chunks <= half && chunks + 6 >= half,
        "{} tokens in {chunks} chunks, half of the state {half}: {pool:?}",
        served.context
    );
}

/// A load of a lane or two, as one tried in less is, fires its whole top once
/// where no rate weighs it: rows past the context came in a lane a seat, more
/// than its fires were baked for.
#[test]
fn a_load_of_one_lane_fires_its_top_in_one() {
    let stored = stored();
    let (contract, checkpoint) = stored.parts();
    let device = backend::DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..backend::DeviceBoot::default()
    };
    for lanes in [1, 2, LANES] {
        let trace = hybrid();
        let served = Shell::<Named<backend::Api>>::seats_on(
            Boot {
                slots: poem_compiler::state_slots(0, &trace, naming_lanes()),
                trace,
                contract,
                checkpoint: &checkpoint,
                budget: Budget::new(lanes, 1024),
                patches: None,
                voxels: None,
                profile: None,
                page_size: 16,
                context: 256,
                declared: None,
                runahead: engine::runahead::Runahead::F1,
                device: &device,
                residency: engine::load::Residency::default(),
                handed: None,
                check: None,
                places_programs: true,
            },
            Facts::roomy().of_capacity(512 * MIB),
            backend::tuning_of("a device nobody measured"),
        );
        let served = served.unwrap_or_else(|why| panic!("{lanes} lanes: {why}"));
        assert_eq!((served.lanes, served.top), (lanes, 1024));
    }
}
