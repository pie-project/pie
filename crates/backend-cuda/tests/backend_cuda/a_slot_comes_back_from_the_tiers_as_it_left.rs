#![cfg(feature = "device")]
//! A kv page and a recurrent state moved off the device come back byte for
//! byte: out to the host tier and on to the slot file, or straight to the
//! file, every place they leave overwritten behind them.

use crate::a_sequence_goes_on_from_its_pages_and_record_through_a_pool::Micro;
use crate::common::micro::PAGE;
use crate::common::{Weights, contract_for};
use engine::chunk::{SlotCopy, SlotRole};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::transfer::{DeviceReach, MemoryDomain};
use engine::{Engine, Pool, Tiers};
use poem::Platform;

const DEVICE: MemoryDomain = MemoryDomain::Device {
    ordinal: 0,
    reach: DeviceReach::Peer,
};
const HOST: MemoryDomain = MemoryDomain::HostPinned;
const DISK: MemoryDomain = MemoryDomain::LocalDisk;

#[test]
fn a_slot_comes_back_from_the_tiers_as_it_left() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("through-the-tiers", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 7302).write(dir.path());
    let mut engine = backend_cuda::open(backend_cuda::DeviceBoot::default(), contract_for)
        .expect("the engine opens");
    let loaded = engine
        .load(LoadRequest {
            trace,
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 4,
                max_tokens: 64,
                buckets: vec![64],
                page_size: PAGE,
                max_context: 128,
                slots: 4,
                ..Budgets::default()
            },
            residency: Residency {
                device_kv_budget: Some(crate::POOL),
                host_kv_budget: Some(crate::POOL),
                disk_kv_budget: Some(crate::POOL),
                disk_kv_dir: Some(dir.path().to_path_buf()),
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the hybrid loads");
    let facts = loaded.caps.chunks;
    engine
        .commit(facts.segments.committed.max(1))
        .expect("the first segment commits");

    let states: Vec<_> = (facts.shapes.iter())
        .filter(|shape| shape.role == SlotRole::State && shape.slot_bytes > 0)
        .collect();
    assert!(states.len() >= 2, "a kv page and a state: {states:?}");
    assert!(facts.host_chunks > 0 && facts.disk_chunks > 0, "{facts:?}");
    // Each shape in chunks of its own; the slot comes back beside where it was.
    for (at, shape) in (0u32..).zip(&states) {
        let (first, off) = (
            (2 + 2 * at) * shape.slots_per_chunk,
            at * shape.slots_per_chunk,
        );
        let (home, back) = (first, first + shape.slots_per_chunk);
        let draw = |salt: u32| -> Vec<u8> {
            let bytes = 0..u32::try_from(shape.slot_bytes).expect("a slot's bytes");
            bytes
                .map(|i| ((i ^ salt).wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect()
        };
        let (held, other) = (draw(1), draw(2));
        for road in [
            &[(DEVICE, HOST), (HOST, DEVICE)][..],
            &[(DEVICE, HOST), (HOST, DISK), (DISK, HOST), (HOST, DEVICE)],
            &[(DEVICE, DISK), (DISK, DEVICE)],
        ] {
            let write = |engine: &mut backend_cuda::Cuda, slot, bytes: &Vec<u8>| {
                let slots = [(shape.id, slot)];
                (engine.write_slots(&slots, std::slice::from_ref(bytes))).expect("a slot writes");
            };
            write(&mut engine, home, &held);
            write(&mut engine, back, &other);
            for (leg, &(src, dst)) in road.iter().enumerate() {
                let last = leg + 1 == road.len();
                let from = if src == DEVICE { home } else { off };
                let to = if dst == DEVICE { back } else { off };
                let mut copy = |src, dst, from, to| {
                    let copy = SlotCopy {
                        shape: shape.id,
                        src,
                        dst,
                        slots: vec![(from, to)],
                        runs: Vec::new(),
                    };
                    engine.copy(&copy).unwrap_or_else(|why| {
                        panic!("shape {} {src:?} to {dst:?}: {why}", shape.id)
                    });
                };
                copy(src, dst, from, to);
                if !last && src != DEVICE {
                    // Other bytes where it was.
                    copy(DEVICE, src, back, from);
                }
                if src == DEVICE {
                    write(&mut engine, home, &other);
                }
            }
            engine.settle().expect("the moves land");
            let came = (engine.read_slots(&[(shape.id, home), (shape.id, back)])).expect("reads");
            assert!(
                came[0] == other,
                "shape {}: its place was overwritten",
                shape.id
            );
            assert!(
                came[1] == held,
                "shape {} over {road:?} came back other",
                shape.id
            );
        }
    }
}
