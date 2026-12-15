use super::*;
use crate::core::ShardCore;
use engine::wire::{ApplyResult, Backend, ShardMutation::*, SnapshotSlots};

const FULL: u32 = 4;
const PARTIAL: u32 = FULL / 2;
fn round_trip(saved: u32, capacity: u32) -> (Result<()>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let record = 1;
    let (mut pool, mut driver) = init_pool(16, 0, 0, true);
    let mut facts = pool.facts.clone();
    let mut ring = facts.shapes.last().unwrap().clone();
    ring.id = ShapeId(facts.shapes.len() as u32);
    ring.role = SlotRole::Ring;
    ring.kind = SlotKind::Fixed { pieces: FULL };
    facts.shapes[0].role = SlotRole::WindowBuffer;
    facts.shapes.insert(0, ring);
    facts.ring_grows = true;
    let record_slots = |pool: &VmPool| -> Vec<_> {
        let pieces = pool.resolve_pinned_record(record).unwrap();
        pieces
            .iter()
            .flat_map(|(shape, ids)| ids.iter().map(move |&id| (*shape, id)))
            .collect()
    };
    let ev = &mut Vec::new();
    pool.init(&facts, dev_domain(), None);
    pool.alloc_record(&mut driver, record, ev).unwrap();
    pool.grow_record(&mut driver, record, saved, ev).unwrap();
    let source = record_slots(&pool);
    let before: Vec<_> = (0..source.len() as u8).map(|i| vec![i]).collect();
    driver.write_slots(&source, &before).unwrap();
    let root = std::env::temp_dir().join(format!("pie-ring-save-{}", std::process::id()));
    let mut shard = ShardCore::new(driver)
        .with_snapshot_dir(root.clone())
        .unwrap();
    *shard.pool_and_driver_mut().0 = pool;
    let slots = SnapshotSlots {
        space: "test".into(),
        snapshot: "ring".into(),
        shard: 0,
        slots: vec![(PageKind::Record, vec![record])],
    };
    let kept = shard.apply(vec![SaveSlots(slots.clone())]).unwrap();
    let ApplyResult::SlotsSaved { digest, .. } = kept.results[0] else {
        panic!("snapshot was not saved")
    };
    let (pool, driver) = shard.pool_and_driver_mut();
    facts.shapes[0].kind = SlotKind::Fixed { pieces: capacity };
    driver.bytes.clear();
    pool.init(&facts, dev_domain(), None);
    pool.alloc_record(driver, record, ev).unwrap();
    let loaded = shard.apply(vec![LoadSlots { slots, digest }]);
    std::fs::remove_dir_all(root).unwrap();
    let (pool, driver) = shard.pool_and_driver_mut();
    let after = if loaded.is_ok() {
        driver.read_slots(&record_slots(pool)).unwrap()
    } else {
        assert!(driver.bytes.is_empty());
        Vec::new()
    };
    (loaded.map(|_| ()), before, after)
}

#[test]
fn named_snapshots_restore_their_ring_pieces_in_order() {
    for saved in [FULL, PARTIAL] {
        let (loaded, before, after) = round_trip(saved, FULL);
        loaded.unwrap();
        assert_eq!(after, before);
    }
    let (loaded, ..) = round_trip(FULL, PARTIAL);
    assert!(matches!(loaded, Err(Error::Invalid(_))));
}
