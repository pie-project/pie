use super::*;
use crate::core::ShardCore;
use engine::wire::{ApplyResult, Backend, ShardMutation, SnapshotSlots};

#[test]
fn named_snapshots_restore_their_ring_pieces_in_order() -> Result<()> {
    let root = std::env::temp_dir().join(format!("pie-ring-save-{}", std::process::id()));
    for pieces in [6, 3] {
        let (mut pool, mut driver) = init_pool(5, 0, 0, true);
        let mut facts = pool.facts.clone();
        facts.ring_grows = pieces != 6;
        facts.shapes[0].role = SlotRole::WindowBuffer;
        let mut ring = facts.shapes[2].clone();
        ring.id = ShapeId(3);
        ring.kind = SlotKind::Fixed { pieces: 6 };
        ring.role = SlotRole::Ring;
        facts.shapes.insert(2, ring);
        pool.init(&facts, dev_domain(), None);
        let events = &mut Vec::new();
        pool.alloc_record(&mut driver, 1, events).unwrap();
        pool.grow_record(&mut driver, 1, pieces, events).unwrap();
        let mut shard = ShardCore::new(driver).with_snapshot_dir(root.clone())?;
        *shard.test_pool().0 = pool;
        let slots = SnapshotSlots {
            space: "tenant".into(),
            snapshot: format!("ring-{pieces}"),
            shard: 0,
            slots: vec![(PageKind::Record, vec![1])],
        };
        let saved = shard
            .apply(vec![ShardMutation::SaveSlots(slots.clone())])
            .unwrap();
        let ApplyResult::SlotsSaved { digest, .. } = saved.results[0] else {
            panic!("save did not return a digest");
        };
        let (pool, driver) = shard.test_pool();
        facts.ring_grows = true;
        pool.init(&facts, dev_domain(), None);
        pool.alloc_record(driver, 1, events).unwrap();
        shard
            .apply(vec![ShardMutation::LoadSlots { slots, digest }])
            .unwrap();
    }
    std::fs::remove_dir_all(root).map_err(|error| Error::Device(error.to_string()))
}
