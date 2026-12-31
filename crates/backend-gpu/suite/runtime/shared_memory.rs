//! On a device whose memory is the host's a load's host buffers are of the one
//! memory there is: the walk that names a load leaves them the room the load
//! takes. No device is opened: the loads are fitted to stated ones.

use backend_gpu::named::Facts;
use backend_gpu::serve::Seats;
use poem::ops::{elemwise, gather};
use poem::{ForwardHybrid, Input, StateRows, trace_hybrid};

use super::declared_context::{Layer, Stored, layer_stored};
use crate::backend;

/// The attention layer, beside rows read out [`TIMES`] times as wide.
struct WideRead;

/// (as many streams as one concatenation takes, three deep)
const TIMES: usize = 8 * 8 * 4;
const WIDTH: u64 = 256;
const ROWS: u64 = 64;

impl ForwardHybrid for WideRead {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        let x = gather::embed(
            &inputs.tokens(),
            &super::declared_context::plane("embed"),
            WIDTH as u32,
        );
        let x = gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("wide", &widened(&x), None);
        Layer.forward(inputs);
    }
}

/// Rows [`TIMES`] times as wide as `x`'s.
pub(super) fn widened(x: &poem::Value) -> poem::Value {
    let x = gather::concat_cols(&[x; 8]);
    let x = gather::concat_cols(&[&x; 8]);
    let x = gather::concat_cols(&[&x; 4]);
    elemwise::add(&x, &x)
}

fn seats(stored: &Stored, facts: Facts) -> Seats {
    let trace = trace_hybrid("wide-read", &WideRead, backend::PLATFORM);
    let device = (facts.of_capacity(1 << 30), 0);
    (stored.seats(trace, None, device, 1024, None)).expect("the load stands")
}

#[test]
fn a_walk_leaves_a_host_s_buffers_their_room_where_the_memory_is_one() {
    let stored = layer_stored();
    let own = seats(&stored, Facts::roomy());
    let shared = seats(&stored, Facts::roomy().of_the_host());
    let bytes = |seats: &Seats| u64::from(seats.pool.total_chunks) * seats.pool.chunk_bytes;
    // (a row a lane for every arm, each of bf16 at least)
    let read = 2 * ROWS * WIDTH * TIMES as u64 * 2;
    assert!(
        bytes(&shared) + read <= 1 << 30,
        "a pool of {} beside {read} bytes read out",
        bytes(&shared)
    );
    if <backend::Api as backend_gpu::GpuApi>::BOOKS_HOST {
        assert_eq!(shared, own);
    } else {
        assert!(
            bytes(&shared) + read <= bytes(&own),
            "{own:?} of a card: {shared:?}"
        );
    }
}
