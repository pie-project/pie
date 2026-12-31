#![cfg(feature = "device")]
//! A snapshot written back before the load's first fire lies in the slots its
//! refs name, where the fires after it read them.

use crate::common::Weights;
use crate::common::micro::{self};
use backend_cuda::Graphs;
use engine::chunk::{SlotKind, SlotRole};

const LANES: u32 = 4;

#[test]
fn a_slot_written_before_the_first_fire_lies_where_its_ref_says() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("slots-by-ref");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4252).write(dir.path());
    let mut shell = micro::load(
        &trace,
        &path,
        (LANES, 64),
        64,
        LANES,
        micro::pinned(Graphs::Off),
    );
    let facts = shell.chunk_facts().expect("the chunk facts");
    shell
        .commit_segments(facts.segments.committed.max(1))
        .expect("the first segment commits");
    let list = (facts.shapes.iter())
        .find(|shape| shape.role == SlotRole::State && matches!(shape.kind, SlotKind::List { .. }))
        .expect("the load pages its kv");
    // Two slots of the third chunk, then one of the second: no order the
    // engine would seat them in.
    let per = list.slots_per_chunk;
    let slots = [2 * per + per - 1, 2 * per, per].map(|slot| (list.id, slot));
    let bytes: Vec<Vec<u8>> = (1u8..=3)
        .map(|fill| {
            (0..list.slot_bytes)
                .map(|at| fill.wrapping_mul(31) ^ (at % 251) as u8)
                .collect()
        })
        .collect();
    shell.write_slots(&slots, &bytes).expect("the slots write");
    // As the first fire that names refs does.
    shell.take_refs();
    let read = shell.read_slots(&slots).expect("the slots read");
    assert!(read == bytes, "each slot holds what was written by its ref");

    let short = [vec![0u8; 16]];
    assert!(shell.write_slots(&slots[..1], &short).is_err());
    assert!(shell.write_slots(&slots, &bytes[..2]).is_err());
    let read = shell.read_slots(&slots).expect("the slots read");
    assert!(read == bytes, "a refused write writes nothing");
}
