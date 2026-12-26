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
use crate::store::rs::{RsGeometry, RsStore, RsUnits, RsWorkingSetId};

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
    crate::pipeline::fire::rs::apply_shared(&mut req, Some(shared), Some(out));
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

/// Nine buffered rows a step of eight folds as it runs: a load of windowed
/// layers alone reads them from the window buffer, so the step fits the rung
/// of its own rows. A hybrid's recurrent layers replay them: they count.
#[test]
fn buffered_rows_a_step_folds_count_against_its_rung_only_where_replayed() {
    use ::engine::{Attachments, StepComposition, StepFacts, StepRules, StepShapes};
    for (mut facts, carried, rung) in [(windowed_facts(), 0, 8), (hybrid_facts(), 9, 16)] {
        let (shared, stores) = stores_of(&facts);
        let mut rs = stores.rs.lock().unwrap();
        let ws = warm(&mut rs, 5);
        let out = prepare_many(&mut rs, &[ws], &one(vec![0], 5..14, GroupFold::None), None);
        settle(&mut rs, out.unwrap().txn);
        let folding = one(vec![0], 14..22, GroupFold::Host(9));
        let out = prepare_many(&mut rs, &[ws], &folding, None).unwrap();
        let lanes = lanes_of(&out, &shared, &[(14, 8)], 5);
        assert_eq!(lanes[0].window.unwrap().fold, ::engine::FoldLen::Host(9));

        facts.act_chunks = vec![(8, 1), (16, 2)];
        let facts = StepFacts::of(&facts, 1, 16, 0, Attachments::default());
        let shapes = StepShapes::of(&StepRules::runtime(), &facts);
        let step = StepComposition::of(&lanes);
        assert_eq!(step.carried, carried);
        let at = shapes.holds(&step).unwrap_or_else(|gap| panic!("{gap}"));
        assert_eq!(shapes.shapes[at].rung, rung);
        settle(&mut rs, out.txn);
    }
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
        rs.vm_prepare_restore(&sets, &mut grant).unwrap();
        rs.vm_commit_restore(&sets);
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
