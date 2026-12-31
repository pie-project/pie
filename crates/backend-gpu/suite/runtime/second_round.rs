//! A load the device leaves less past its weights than it was named in gives
//! them back, is named again in as much less room, and lays them once more;
//! short again, it is refused. No device is opened: the loads are fitted to
//! stated ones, which lose memory once the weights are laid.

use backend_gpu::named::Facts;
use backend_gpu::serve::{Seats, Serve};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight, trace_hybrid};

use super::declared_context::{Layer, Stored, layer_weights};
use crate::backend;

/// The attention layer, beside a reading of a table a fire's rows are
/// streamed of: 16 MiB of a pass of 1,024 rows, of 64. A narrower pass takes
/// less, and its default is one.
struct LayerAndTable;

const ROWS: u64 = 4096;
const WIDE: u64 = 8192;
const CONTEXT: u32 = 4096;
const MIB: u64 = 1 << 20;
/// What a device loses that leaves a request's state no room, and one that
/// leaves the pool none.
const LOST: [u64; 2] = [6 * MIB, 24 * MIB];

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

fn stored() -> Stored {
    let mut weights = layer_weights();
    weights.push(table());
    Stored::new(&weights).held()
}

fn seats(stored: &Stored, device: Facts) -> Result<Seats, String> {
    let mut trace = trace_hybrid("loses", &LayerAndTable, backend::PLATFORM);
    (trace.facts.fire_rows, trace.facts.default_rows) = (Some(1024), Some(8));
    stored.seats(trace, None, (device, 0), CONTEXT, None)
}

/// Whether the pool holds one request's state beside what its weights take of
/// it for life, or a fire of them, and its guests' chunks.
fn serves(seats: &Seats) -> bool {
    let pool = &seats.pool;
    let act = pool.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
    let chunks = |slots: fn(&engine::chunk::WeightShape) -> u32| -> u32 {
        (pool.weights.iter())
            .map(|shape| slots(shape).div_ceil(shape.slots_per_chunk))
            .sum()
    };
    let [whole, floor] = [
        chunks(|shape| shape.count),
        chunks(|shape| shape.floor_slots),
    ];
    let guests = 1 + u32::from(<backend::Api as Serve>::CHANNEL_CELLS);
    // (a context's pages of 16 tokens, 17 KiB each)
    let set = (u64::from(CONTEXT) / 16 * (17 << 10)).div_ceil(pool.chunk_bytes) as u32;
    let state = pool.total_chunks - act - 1;
    let held = engine::chunk::holds_whole(state, whole, pool.fire_chunks);
    state >= if held { whole } else { floor } + guests + set
}

/// It serves no less than one that had so much less from the start, whichever
/// it is short of: the pool, or the room of a request's state in it.
#[test]
fn a_load_short_past_its_weights_is_laid_again_in_less() {
    let stored = stored();
    let mut fell = [0, 0];
    for mib in (12..100).step_by(2) {
        let device = || Facts::roomy().of_capacity(mib * MIB);
        let Ok(whole) = seats(&stored, device()) else {
            continue;
        };
        assert_eq!(whole.fell, None, "{mib} MiB, none lost");
        for lost in LOST {
            // (the chunk it is named without, and what the ends of two leave)
            let less = (mib * MIB).saturating_sub(lost + 3 * whole.pool.chunk_bytes);
            let least = seats(&stored, Facts::roomy().of_capacity(less));
            let laid = match (seats(&stored, device().losing(lost)), least) {
                (Ok(laid), least) => {
                    let top = least.map_or(0, |least| least.top);
                    assert!(laid.top >= top, "{mib} MiB: {laid:?}, {top} from the start");
                    laid
                }
                (Err(why), Ok(least)) => panic!("{mib} MiB: {why}, where {least:?} is laid"),
                (Err(_), Err(_)) => continue,
            };
            assert!(serves(&laid), "{mib} MiB, {} lost: {laid:?}", lost / MIB);
            if let Some(why) = &laid.fell {
                fell[usize::from(why.contains("the pool leaves a request"))] += 1;
            }
        }
    }
    assert!(
        fell[0] > 0 && fell[1] > 0,
        "{} short of the pool, {} of a request's room",
        fell[0],
        fell[1]
    );
}

/// A device that loses as much again under the second weights is no third
/// time tried: the refusal tells both.
#[test]
fn a_load_short_twice_is_refused_by_both() {
    let stored = stored();
    let refused = (12..100).step_by(2).filter_map(|mib| {
        let device = Facts::roomy().of_capacity(mib * MIB);
        seats(&stored, device.losing(LOST[1]).and_again()).err()
    });
    let twice = refused.filter(|why| why.contains("both times its weights were laid"));
    assert!(twice.count() > 0, "some device is short of it twice");
}
