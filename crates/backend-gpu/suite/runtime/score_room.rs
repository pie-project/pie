//! The score rows of the fires a load records lie whole in one segment the
//! load backs, wherever its pool's segments end. No device is opened: the
//! loads are fitted to stated ones.

use backend_gpu::named::Facts;
use poem::ops::{attn, gather};
use poem::{ForwardHybrid, Input, StateRows, trace_hybrid};

use super::declared_context::{Layer, layer_stored, plane};
use super::shared_memory::widened;
use crate::backend;

/// The attention layer capturing its scores, beside rows read out so wide
/// that a fire takes most of a small pool's last segment.
struct Scored;

const WIDTH: u32 = 256;
const HEADS: u32 = 4;
const CONTEXT: u32 = 32_768;

impl ForwardHybrid for Scored {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        let x = gather::embed(&inputs.tokens(), &plane("embed"), WIDTH);
        attn::capture_scores(
            &x,
            &inputs,
            inputs.kv("kv"),
            HEADS,
            HEADS,
            WIDTH / HEADS,
            0.125,
            32,
        );
        let read = gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("wide", &widened(&read), None);
        Layer.forward(inputs);
    }
}

#[test]
fn a_walk_s_score_rows_lie_in_a_segment_the_load_backs() {
    let stored = layer_stored();
    let mut short = 0;
    for mib in (48..=256).step_by(8) {
        let trace = trace_hybrid("scored", &Scored, backend::PLATFORM);
        let device = (Facts::roomy().of_capacity(mib << 20), 0);
        let seats = match stored.seats(trace, None, device, CONTEXT, None) {
            Ok(seats) => seats,
            Err(why) => {
                assert!(!why.contains("committed segments"), "at {mib} MiB: {why}");
                continue;
            }
        };
        let pool = &seats.pool;
        let segment = u64::from(pool.segment_chunks) * pool.chunk_bytes;
        let (at, bytes) = seats.scores.expect("a load that captures lays a room");
        assert!(
            at + bytes <= segment,
            "at {mib} MiB {bytes} bytes from {at}: {pool:?}"
        );
        // (what the span leaves of its segment)
        let act = pool.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
        let rest = (pool.total_chunks - act) % pool.segment_chunks;
        short += u32::from(u64::from(rest) * pool.chunk_bytes < bytes);
    }
    assert!(short > 0, "no pool's last segment is short of the rows");
}
