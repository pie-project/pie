//! CONTRACT-BC 19, 21: a load whose engine serves windowed layers as ring +
//! buffer, against a fake engine stating windowed facts: the kv list, one
//! fixed record holding every windowed layer's ring, and
//! the window buffer. The rs store keeps each set's folded window as its
//! record and its unfolded rows in window-buffer slots; each lane names
//! them as `Lane::window` and its window-buffer table.

use std::collections::HashSet;

use ::engine::chunk::WindowedLayer;

use super::*;
use crate::pipeline::fire::rs::{
    GroupFold, GroupPlan, PreparedRs, RsPlan, demand, prepare, prepare_many, settle,
};
use crate::store::rs::{RsError, RsGeometry, RsGrant, RsStore, RsUnits, RsWorkingSetId};

/// The window buffer: 4 rows a slot.
const WB: EngineShape = EngineShape(6);
const WB_TOKENS: u32 = 4;
/// The facts' kv list, the one-piece record (`CONV`) holding two windowed
/// layers' rings (8 rows each), and the window buffer.
fn windowed_facts() -> ChunkFacts {
    let mut facts = facts();
    facts
        .shapes
        .retain(|shape| shape.id == LIST || shape.id == CONV);
    facts.shapes.push(Facts {
        role: SlotRole::WindowBuffer,
        ..shape(
            WB,
            SlotKind::List {
                tokens: WB_TOKENS,
                rate: 1,
                window: None,
            },
            MIB / 4,
        )
    });
    facts.windowed = vec![
        WindowedLayer {
            layer: 0,
            window: 8,
            bytes: 8 * 256,
        },
        WindowedLayer {
            layer: 2,
            window: 8,
            bytes: 8 * 256,
        },
    ];
    facts.record_bytes = facts.ring_bytes();
    facts.validate().unwrap();
    facts
}

fn geom() -> RsGeometry {
    RsGeometry {
        state_size: windowed_facts().record_bytes,
        buffer_page_tokens: 16,
    }
}

fn stores_of(facts: &ChunkFacts) -> (Shared, crate::store::registry::Stores) {
    let shared: Shared = Arc::new(Mutex::new(SharedPool::new(facts, 256).unwrap()));
    let stores = crate::store::registry::shared_stores(&shared, &Tiers::default(), 16, 256);
    (shared, stores)
}

/// The lanes of `out` as the engine gets them: lane `i` writes `rows[i] =
/// (held, count)`, its set folded through `folded` as the fire found it.
fn lanes_of(
    out: &PreparedRs,
    shared: &Shared,
    rows: &[(u32, u32)],
    folded: u32,
) -> Vec<::engine::Lane> {
    let mut req = crate::engine::FireRequest {
        lanes: rows
            .iter()
            .enumerate()
            .map(|(at, &(held, count))| {
                let mut lane = crate::engine::fire::lane_of(
                    at as u32,
                    vec![1; count as usize],
                    held,
                    Vec::new(),
                );
                lane.lane.kv.folded = folded;
                lane
            })
            .collect(),
        ..crate::engine::FireRequest::default()
    };
    out.apply_to(&mut req);
    crate::pipeline::fire::rs::apply_shared(&mut req, Some(shared), Some(out), &Default::default());
    req.lanes.into_iter().map(|lane| lane.lane).collect()
}

/// The lane's window-buffer table (empty where it names none).
fn table(lane: &::engine::Lane) -> Vec<u32> {
    lane.tables
        .iter()
        .find(|(shape, _)| *shape == WB)
        .map(|(_, refs)| refs.clone())
        .unwrap_or_default()
}

fn one(lanes: Vec<usize>, writes: std::ops::Range<u32>, fold: GroupFold) -> RsPlan {
    RsPlan::Groups(vec![GroupPlan {
        lanes,
        writes: Some(writes),
        fold,
        snapshots: Vec::new(),
        beams: false,
    }])
}

/// A set that has folded `rows` from nothing in one fire.
fn warm(rs: &mut RsStore, rows: u32) -> RsWorkingSetId {
    let ws = rs.create_working_set(geom());
    let out = prepare(rs, ws, rows).unwrap();
    settle(rs, out.txn);
    ws
}

/// A save inside a fire is cache: the fire asks no record for it, and it is
/// kept only where a record stands free, the write going on without it.
#[test]
fn a_save_inside_a_fire_asks_nothing_and_yields_when_no_record_is_free() {
    let facts = windowed_facts();
    let (_shared, stores) = stores_of(&facts);
    let mut rs = stores.rs.lock().unwrap();
    let ws = warm(&mut rs, 4);
    let saving = |at: u32| {
        let RsPlan::Groups(mut groups) = one(vec![0], at..at + 4, GroupFold::None);
        groups[0].snapshots = vec![at + 4];
        RsPlan::Groups(groups)
    };
    let bare = demand(&rs, &[ws], &one(vec![0], 4..8, GroupFold::None));
    assert_eq!(demand(&rs, &[ws], &saving(4)), bare);
    // The save at 4 is kept and idle: at 8, with no record free, it yields.
    for (at, kept) in [(4, 1), (8, 1), (12, 0)] {
        while at > 4 && rs.free().slots > 0 {
            warm(&mut rs, 1);
        }
        let out = prepare_many(&mut rs, &[ws], &saving(at), None).unwrap();
        assert_eq!(out.snapshots.len(), kept, "at {at}");
        settle(&mut rs, out.txn);
        if at == 4 {
            rs.keep(out.snapshots[0].snapshot, [4; 32], None);
        }
    }
}

/// A lane that names no record states no window; and a set whose first rows
/// such lanes wrote takes its first record where they end.
#[test]
fn a_set_takes_a_record_only_once_a_fire_reads_one() {
    let facts = windowed_facts();
    let (shared, stores) = stores_of(&facts);
    let mut req = crate::engine::FireRequest {
        lanes: vec![crate::engine::fire::lane_of(0, vec![1; 7], 0, Vec::new())],
        ..crate::engine::FireRequest::default()
    };
    crate::pipeline::fire::rs::apply_shared(&mut req, Some(&shared), None, &Default::default());
    let lane = &req.lanes[0].lane;
    assert_eq!(
        (&lane.record, lane.window),
        (&::engine::LaneRecord::Null, None)
    );
    let mut rs = stores.rs.lock().unwrap();
    let free = rs.free().slots;
    let ws = rs.create_working_set(geom());
    rs.stand_at(ws, 7).unwrap();
    assert_eq!((rs.frozen(ws).unwrap(), rs.free().slots), (7, free));
    let out = prepare_many(&mut rs, &[ws], &one(vec![0], 7..9, GroupFold::None), None).unwrap();
    assert_eq!(table(&lanes_of(&out, &shared, &[(7, 2)], 7)[0]).len(), 2);
    settle(&mut rs, out.txn);
}

/// A window kept at a row inside a buffer slot is resumed there: the fire
/// that goes on from it finds its first rows in the slot that row lies in.
#[test]
fn a_window_kept_inside_a_slot_goes_on_from_its_row() {
    let facts = windowed_facts();
    let (shared, stores) = stores_of(&facts);
    let mut rs = stores.rs.lock().unwrap();
    let ws = warm(&mut rs, 4);
    let RsPlan::Groups(mut groups) = one(vec![0], 4..12, GroupFold::Host(8));
    // (counted in the fire: row 7)
    groups[0].snapshots = vec![3];
    let out = prepare_many(&mut rs, &[ws], &RsPlan::Groups(groups), None).unwrap();
    rs.keep(out.snapshots[0].snapshot, [7; 32], None);
    settle(&mut rs, out.txn);
    let next = rs.create_working_set(geom());
    assert!(rs.adopt_checkpoint(next, &[7; 32]).unwrap());
    assert_eq!((rs.frozen(ws).unwrap(), rs.frozen(next).unwrap()), (12, 7));
    let out = prepare_many(&mut rs, &[next], &one(vec![0], 7..9, GroupFold::None), None).unwrap();
    let lanes = lanes_of(&out, &shared, &[(7, 2)], 7);
    assert_eq!(table(&lanes[0]).len(), 2, "rows 4..8 and 8..12");
    settle(&mut rs, out.txn);
}

/// A ring at chunk starts (CONTRACT-BC 21, `SlotRole::Ring`): one slot a
/// chunk.
const RINGS: EngineShape = EngineShape(7);
/// A hybrid's window buffer holds 8 rows a slot, its rs list 4.
const HY_WB_TOKENS: u32 = 8;

/// A hybrid of recurrent and windowed layers: the kv list, the ring shape
/// (before the state's), the recurrent state (`CONV`), the rs list (4 rows
/// a slot) and the window buffer (8 rows a slot).
pub(crate) fn hybrid_facts() -> ChunkFacts {
    let mut facts = facts();
    facts
        .shapes
        .retain(|shape| shape.id == LIST || shape.id == CONV);
    facts.shapes.insert(
        1,
        Facts {
            role: SlotRole::Ring,
            ..shape(RINGS, SlotKind::Fixed { pieces: 1 }, CHUNK)
        },
    );
    facts.shapes.push(Facts {
        role: SlotRole::RsBuffer,
        ..shape(
            RS,
            SlotKind::List {
                tokens: RS_TOKENS,
                rate: 1,
                window: None,
            },
            MIB / 8,
        )
    });
    facts.shapes.push(Facts {
        role: SlotRole::WindowBuffer,
        ..shape(
            WB,
            SlotKind::List {
                tokens: HY_WB_TOKENS,
                rate: 1,
                window: None,
            },
            MIB / 4,
        )
    });
    facts.windowed = vec![WindowedLayer {
        layer: 1,
        window: 8,
        bytes: 8 * 256,
    }];
    facts.record_bytes = facts.ring_bytes() + 4096;
    // Each rung's rs scratch: its rows only, nothing past them laid.
    facts.act_replay = facts
        .act_chunks
        .iter()
        .map(|&(tokens, _)| super::rows_only(tokens))
        .collect();
    facts.validate().unwrap();
    facts
}

/// Two frames in flight: lane A's fire folds its buffered rows (frame N,
/// still running), and every slot then free is handed to the next frame.
/// The slots A's fold frees are not among them: its fire still reads them
/// (buffer rows into the ring), so they stay held until it settles, and only
/// then come free.
#[test]
fn a_fold_s_freed_slots_stay_held_until_its_fire_settles() {
    let facts = windowed_facts();
    let (shared, stores) = stores_of(&facts);
    let mut rs = stores.rs.lock().unwrap();
    let a = warm(&mut rs, 6);
    let b = warm(&mut rs, 6);
    let out = prepare_many(&mut rs, &[a], &one(vec![0], 6..13, GroupFold::None), None).unwrap();
    let held: Vec<u32> = table(&lanes_of(&out, &shared, &[(6, 7)], 6)[0]);
    settle(&mut rs, out.txn);

    // Frame N: A folds through 12, freeing the slots of rows 4..12.
    let folding = prepare_many(
        &mut rs,
        &[a],
        &one(vec![0], 13..14, GroupFold::Host(6)),
        None,
    )
    .unwrap();
    rs.retire_idle();
    let freed: HashSet<u32> = held[..2].iter().copied().collect();
    let free_before = rs.free().pages;

    // Frame N+1, staged while N runs: B takes every slot that stands free.
    let grant = rs
        .reserve(RsUnits::of(0, free_before))
        .expect("what stands free");
    let taken: HashSet<u32> = grant.pages.iter().map(|&id| rs.engine_id(id)).collect();
    assert!(
        taken.is_disjoint(&freed),
        "a slot frame N's fold still reads was handed to frame N+1"
    );
    rs.release_reservation(grant);
    let out = prepare_many(&mut rs, &[b], &one(vec![0], 6..10, GroupFold::None), None).unwrap();
    let theirs: HashSet<u32> = table(&lanes_of(&out, &shared, &[(6, 4)], 6)[0])
        .into_iter()
        .collect();
    assert!(
        theirs.is_disjoint(&freed),
        "B's rows land in slots of their own"
    );

    // Frame N lands: its freed slots come back.
    settle(&mut rs, folding.txn);
    rs.retire_idle();
    assert!(rs.free().pages >= free_before - theirs.len() as u32 + freed.len() as u32);
    settle(&mut rs, out.txn);
}

/// Under the VM layer a window-buffer table names logical ids, not the slot
/// refs their credits hold, on a store of windowed layers alone and on a
/// hybrid: the stale-ref check passes a live id and refuses one given back.
#[test]
fn the_stale_ref_check_reads_window_ids_through_their_credits() {
    for (facts, apart) in [(windowed_facts(), 0), (hybrid_facts(), 1)] {
        let (_shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        let units = |n| RsUnits {
            slots: 0,
            pages: n,
            wbuf: n * apart,
        };
        let first = |grant: &crate::store::rs::RsGrant| {
            *grant.pages.iter().chain(&grant.wpages).next().unwrap()
        };
        let given = rs.reserve(units(64)).unwrap();
        let kept = rs.reserve(units(1)).unwrap();
        let live = rs.engine_id(first(&kept));
        assert!(rs.window_credit(live).is_some_and(|slot| slot != live));
        let gone = rs.engine_id(first(&given));
        rs.release_reservation(given);
        drop(rs);
        let check =
            |refs| crate::scheduler::lane::unassigned_ref_of(&stores, &one_lane_fire(WB, refs));
        assert_eq!(check(vec![live]), None);
        assert!(check(vec![gone]).is_some_and(|why| why.contains(&format!("slot ref {gone}"))));
    }
}

/// A parked set's record that another set's fire on its way still reads is
/// suspended once that fire settles: unpinned before, the shard refused the
/// fire.
#[test]
fn a_parked_record_a_fire_reads_goes_once_it_is_read() {
    for facts in [windowed_facts(), hybrid_facts()] {
        let (_shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        let key = [1; 32];
        let parked = warm(&mut rs, 8);
        assert!(rs.checkpoint(parked, key, None).unwrap());
        let other = rs.create_working_set(geom());
        assert!(rs.adopt_checkpoint_checked(other, &key).unwrap().0);
        let on_its_way = prepare(&mut rs, other, 8).unwrap();
        rs.drop_cache();
        rs.release_working_set(other);

        let sets = HashSet::from([parked]);
        let freed = rs.vm_suspend(&sets);
        assert!(!freed.is_zero(), "its room is coming");
        assert!(rs.vm_suspended_units().is_zero(), "read, it stays");
        assert_eq!(rs.swapped_units(&sets), freed);
        settle(&mut rs, on_its_way.txn);
        assert_eq!(rs.vm_suspended_units(), freed, "read, it goes");
        assert_eq!(rs.swapped_units(&sets), freed);
    }
}

/// A fire held out of the engine while its process is away gives back its
/// touch of its set's record ([`RsStore::park_fire`]): the eviction
/// suspends the record at once, where one still touched is left for the
/// fire to settle, and the restore brings it back under its id, which the
/// fire, taken back, names as before.
#[test]
fn a_parked_fire_s_record_is_suspended_and_comes_back_under_its_id() {
    for facts in [windowed_facts(), hybrid_facts()] {
        let (_shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        // Not parked: left for the fire.
        let touched = warm(&mut rs, 8);
        let on_its_way = prepare(&mut rs, touched, 8).unwrap();
        let freed = rs.vm_suspend(&HashSet::from([touched]));
        assert!(rs.vm_suspended_units().is_zero(), "touched, it stays");
        settle(&mut rs, on_its_way.txn);
        assert_eq!(rs.vm_suspended_units(), freed);

        let ws = warm(&mut rs, 8);
        let sets = HashSet::from([ws]);
        let record = rs.folded_slot(ws).unwrap();
        let held = prepare(&mut rs, ws, 8).unwrap();
        let seqs = held.txn.as_ref().unwrap().seqs().to_vec();
        rs.park_fire(&seqs, &[]);
        let before = rs.vm_suspended_units();
        let freed = rs.vm_suspend(&sets);
        assert!(!freed.is_zero());
        assert_eq!(
            rs.vm_suspended_units(),
            before.add(freed),
            "given back, its record goes at once"
        );
        let mut grant = rs.reserve(freed).unwrap();
        let (given, _) = rs.vm_prepare_restore(&sets, &mut grant).unwrap();
        rs.vm_commit_restore(given);
        rs.release_reservation(grant);
        assert_eq!(rs.vm_suspended_units(), before, "back");
        rs.unpark_fire(&seqs, &[]);
        assert_eq!(rs.folded_slot(ws).unwrap(), record, "under its id");
        // Taken back, it touches its record again: a suspend leaves it.
        let freed = rs.vm_suspend(&sets);
        assert_eq!(rs.vm_suspended_units(), before, "touched again, it stays");
        settle(&mut rs, held.txn);
        assert_eq!(rs.vm_suspended_units(), before.add(freed));
    }
}

/// Two sets hold one state and are put out together; one of them goes,
/// whichever it is. The state comes back with the other under its id, where
/// it went at once and where it goes only once a fire has read it, and a
/// restore whose pins fail leaves it as it was.
#[test]
fn a_state_two_sets_hold_comes_back_with_the_one_left() {
    for (facts, read, first_goes) in [windowed_facts as fn() -> ChunkFacts, hybrid_facts]
        .into_iter()
        .flat_map(|facts| [(facts, false), (facts, true)])
        .flat_map(|(facts, read)| [(facts(), read, true), (facts(), read, false)])
    {
        let (_shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        let first = warm(&mut rs, 8);
        let reading = read.then(|| {
            let key = [1; 32];
            assert!(rs.checkpoint(first, key, None).unwrap());
            let other = rs.create_working_set(geom());
            assert!(rs.adopt_checkpoint_checked(other, &key).unwrap().0);
            let on_its_way = prepare(&mut rs, other, 8).unwrap();
            rs.drop_cache();
            rs.release_working_set(other);
            on_its_way
        });
        let second = rs.fork(first).unwrap();
        let (goes, stays) = match first_goes {
            true => (first, second),
            false => (second, first),
        };
        let (record, both) = (
            rs.folded_slot(stays).unwrap(),
            HashSet::from([first, second]),
        );
        let freed = rs.vm_suspend(&both);
        assert!(!freed.is_zero());
        rs.release_working_set(goes);
        assert_eq!(rs.swapped_units(&HashSet::from([stays])), freed, "owed");
        if let Some(on_its_way) = reading {
            settle(&mut rs, on_its_way.txn);
        }
        for pins_fail in [true, false] {
            assert_eq!(rs.vm_suspended_units(), freed);
            let mut grant = rs.reserve(freed).unwrap();
            let (given, pins) = rs.vm_prepare_restore(&both, &mut grant).unwrap();
            assert!(!pins.is_empty());
            match pins_fail {
                true => rs.vm_abort_restore(given),
                false => rs.vm_commit_restore(given),
            }
            rs.release_reservation(grant);
        }
        assert!(rs.vm_suspended_units().is_zero(), "back");
        assert_eq!(rs.folded_slot(stays).unwrap(), record, "under its id");
    }
}

/// On a shard that keeps its own tiers, a checkpoint its row lets on the
/// host gives back its room when the runtime is short, all of it, and is
/// still kept: a hit takes the room for it again before it adopts it.
#[test]
fn a_checkpoint_set_aside_takes_room_before_it_is_adopted() {
    for facts in [windowed_facts(), hybrid_facts()] {
        let (shared, stores) = stores_of(&facts);
        let used = || shared.lock().unwrap().used_state_chunks();
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        let empty = used();
        let key = [1; 32];
        let ws = warm(&mut rs, 6);
        assert!(rs.checkpoint(ws, key, None).unwrap());
        rs.release_working_set(ws);
        rs.retire_idle();
        let kept = used();
        assert!(kept > empty);

        assert!(rs.reclaim_cache(|_| 0) > 0);
        assert_eq!(used(), empty, "its room went back");
        assert_eq!(rs.reclaim_cache(|_| 0), 0, "nothing more to give");
        assert!(rs.keeps_checkpoint(&key) && !rs.has_checkpoint(&key));

        assert!(!rs.take_up(&key, &mut Default::default()));
        let units = rs.aside_units(&key);
        let mut granted = rs.reserve(units).unwrap();
        assert!(rs.take_up(&key, &mut granted));
        assert_eq!(used(), kept);
        let ws = rs.create_working_set(geom());
        let (adopted, pins) = rs.adopt_checkpoint_checked(ws, &key).unwrap();
        assert!(adopted && !pins.is_empty(), "pinned on the shard first");
        // Let go and dropped, it leaves nothing out.
        rs.release_working_set(ws);
        rs.drop_cache();
        rs.retire_idle();
        assert_eq!(used(), empty);
    }
}

/// A checkpoint a fire on its way still reads keeps its room, though the set
/// that resumed from it has written on into slots of its own: set aside, the
/// shard could take it before the fire got there.
#[test]
fn a_checkpoint_a_fire_reads_is_not_set_aside() {
    for facts in [windowed_facts(), hybrid_facts()] {
        let (_shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        let key = [1; 32];
        let ws = warm(&mut rs, 8);
        assert!(rs.checkpoint(ws, key, None).unwrap());
        rs.release_working_set(ws);
        let ws = rs.create_working_set(geom());
        assert!(rs.adopt_checkpoint_checked(ws, &key).unwrap().0);
        let on_its_way = prepare(&mut rs, ws, 8).unwrap();
        rs.release_working_set(ws);
        rs.reclaim_cache(|_| 0);
        assert!(!rs.keeps_checkpoint(&key) || rs.has_checkpoint(&key));
        settle(&mut rs, on_its_way.txn);
    }
}

/// A load whose one state is windowed layers, an encoder's beside classes
/// that read none, holds a pass's rows back from its rings in the window
/// buffer; one with a recurrent state no buffer carries folds them as it
/// runs, windowed layers beside it or not.
#[test]
fn rings_alone_hold_rows_back_and_an_unbuffered_state_does_not() {
    let unbuffered = |mut facts: ChunkFacts| {
        facts
            .shapes
            .retain(|shape| shape.role != SlotRole::RsBuffer);
        facts
    };
    let mut rings = unbuffered(hybrid_facts());
    rings.shapes.retain(|shape| shape.id != CONV);
    rings.record_bytes = rings.ring_bytes();
    for (facts, folds) in [(rings, false), (unbuffered(hybrid_facts()), true)] {
        facts.validate().unwrap();
        let (_, stores) = stores_of(&facts);
        let rs = stores.rs.lock().unwrap();
        assert_eq!((rs.folds_as_run(), rs.holds_unfolded()), (folds, !folds));
    }
}

/// A state is put out, and a saved handle of it forked there. The fork comes
/// back alone, whole, and takes a fire; what a failed restore gave goes back,
/// and the first comes back with nothing left to ask for.
#[test]
fn a_state_forked_while_it_is_out_comes_back_with_the_fork_alone() {
    for facts in [windowed_facts(), hybrid_facts()] {
        let (_shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        rs.attach_vm_tracker(Arc::new(crate::store::vm::VmTracker::new(16)));
        let first = warm(&mut rs, 8);
        let one = HashSet::from([first]);
        let there = rs.private_slot_refs(&one);
        let freed = rs.vm_suspend(&one);
        assert!(!freed.is_zero());
        let fork = rs.fork(first).unwrap();
        let (alone, both) = (HashSet::from([fork]), HashSet::from([first, fork]));
        for pins_fail in [true, false] {
            assert_eq!(rs.swapped_units(&alone), freed, "owed to the fork too");
            let mut grant = rs.reserve(freed).unwrap();
            let (given, pins) = rs.vm_prepare_restore(&alone, &mut grant).unwrap();
            assert!(!pins.is_empty());
            let also = rs.vm_prepare_restore(&one, &mut RsGrant::default());
            assert!(matches!(also, Err(RsError::MoveInFlight)));
            match pins_fail {
                true => rs.vm_abort_restore(given),
                false => rs.vm_commit_restore(given),
            }
        }
        let refs = |rs: &RsStore, sets| -> usize {
            let refs = rs.private_slot_refs(sets);
            refs.iter().map(|(_, refs)| refs.len()).sum()
        };
        let whole: usize = there.iter().map(|(_, refs)| refs.len()).sum();
        assert_eq!(refs(&rs, &both), whole, "each slot has its room");
        let fire = prepare(&mut rs, fork, 8).expect("it takes a fire");
        settle(&mut rs, fire.txn);

        assert!(rs.swapped_units(&one).is_zero(), "there already");
        let (given, pins) = rs
            .vm_prepare_restore(&one, &mut RsGrant::default())
            .unwrap();
        assert!(given.is_empty() && pins.is_empty());
        rs.vm_commit_restore(given);
        rs.release_working_set(first);
        rs.release_working_set(fork);
        assert!(rs.vm_suspended_units().is_zero());
    }
}

/// A page a fire copies before it writes there is stated once, on the first
/// lane that writes the copy, whatever lane stands ahead of it.
#[test]
fn a_page_copy_is_stated_on_the_lane_that_writes_it() {
    let (shared, _) = stores_of(&windowed_facts());
    let lane = |at, pages: &[u32]| crate::engine::fire::lane_of(at, vec![1], 5, pages.to_vec());
    let mut req = crate::engine::FireRequest {
        lanes: vec![
            lane(0, &[1, 2]),
            lane(1, &[1, 9]),
            lane(2, &[1, 9]),
            lane(3, &[5, 10]),
        ],
        ..crate::engine::FireRequest::default()
    };
    // (page 11 lies past the rows of any lane)
    let copies = (vec![2, 3, 6], vec![9, 11, 10]);
    crate::pipeline::fire::rs::apply_shared(&mut req, Some(&shared), None, &copies);
    let stated: Vec<_> = req.lanes.iter().map(|at| at.slot_copies.clone()).collect();
    assert_eq!(
        stated,
        [
            Vec::new(),
            vec![(LIST, vec![[2, 9], [3, 11]])],
            Vec::new(),
            vec![(LIST, vec![[6, 10]])],
        ]
    );
}
