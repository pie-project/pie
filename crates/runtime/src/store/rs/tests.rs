use super::{RsError, RsGeometry, RsStore, RsUnits, RsWorkingSetId};

#[test]
fn subtracting_list_pages_keeps_window_buffer_slots() {
    let need = RsUnits {
        wbuf: 2,
        ..RsUnits::of(0, 3)
    };
    assert_eq!(need.sub(RsUnits::of(0, 3)), RsUnits { pages: 2, ..need });
}

fn slots(slots: u32) -> RsUnits {
    RsUnits::of(slots, 0)
}

fn geom() -> RsGeometry {
    RsGeometry {
        state_size: 4096,
        buffer_page_tokens: 4,
    }
}

fn store() -> RsStore {
    RsStore::new(12, 12)
}

fn settled(store: &mut RsStore, prepared: super::RsPreparedWrite) {
    let published = store.publish_prepared(prepared).unwrap();
    store.settle(published);
}

fn write_state(store: &mut RsStore, ws: RsWorkingSetId) {
    let prepared = store
        .prepare_group(ws, true, false, None, None, None)
        .unwrap();
    settled(store, prepared);
}

#[test]
fn tests_every_case() {
    a_truncate_takes_back_the_buffer_past_its_cut();
    a_checkpoint_is_cache_and_goes_when_idle();
}

// A checkpoint's rows are held by its cache entry: they count as cache only
// once no working set holds them too, and the hold goes with the checkpoint.

fn a_checkpoint_is_cache_and_goes_when_idle() {
    let mut s = store();
    let (k, o, r) = ([1; 32], [2; 32], [3; 32]);
    let ws = s.create_working_set(geom());
    write_state(&mut s, ws);
    assert!(s.checkpoint(ws, k, None).unwrap());
    let slot = s.folded_slot(ws).unwrap();

    write_state(&mut s, ws);
    assert_ne!(
        s.folded_slot(ws).unwrap(),
        slot,
        "the owner's next write copies"
    );
    let adopted = s.create_working_set(geom());
    assert!(s.adopt_checkpoint(adopted, &k).unwrap());
    assert_eq!(s.folded_slot(adopted).unwrap(), slot);
    assert_eq!(
        s.reclaim_cache(|_| 0),
        0,
        "an adopter still holds the state"
    );

    let other = s.create_working_set(geom());
    write_state(&mut s, other);
    assert!(s.checkpoint(other, o, None).unwrap());
    assert_eq!(s.group_demand(other, true, false, None), Ok(slots(1)));
    // Cached state yields to running work, whatever its key.
    assert_eq!(s.reclaim_sharing(&[other]), 1);
    assert_eq!(
        s.group_demand(other, true, false, None),
        Ok(slots(0)),
        "writes in place"
    );
    assert!(!s.has_checkpoint(&o));

    s.release_working_set(adopted);
    let busy = s
        .prepare_group(other, true, false, None, None, None)
        .unwrap();
    let busy = s.publish_prepared(busy).unwrap();
    assert_eq!(s.reclaim_cache(|_| 0), 1);
    assert!(!s.has_checkpoint(&k));
    assert_eq!(
        s.available().slots,
        10,
        "a write the checkpoint never fed does not hold its slot back"
    );

    let third = s.create_working_set(geom());
    write_state(&mut s, third);
    let read = s.folded_slot(third).unwrap().unwrap();
    assert!(s.checkpoint(third, r, None).unwrap());
    s.release_working_set(third);
    s.note_reads(*busy.seqs().last().unwrap(), [read]);
    let before = s.available().slots;
    assert_eq!(s.reclaim_cache(|_| 0), 1);
    assert_eq!(
        s.available().slots,
        before,
        "a fire reading a dropped checkpoint's slot holds it"
    );
    s.settle(busy);
    assert_eq!(s.available().slots, before + 1);
}

/// The first group of a clip's frames a set runs stays with it, and with what
/// is made of it: a fork, a checkpoint another set resumes, a saved set taken
/// in again. The other group is refused there, and taken by a fresh set.
#[test]
fn a_set_keeps_the_group_of_frames_it_first_ran() {
    let mut s = store();
    let ws = s.create_working_set(geom());
    // (a pass that never ran holds nothing yet)
    assert_eq!(s.keep_frames(ws, 1), Ok(true));
    assert_eq!(s.keep_frames(ws, 0), Ok(true));
    write_state(&mut s, ws);
    assert_eq!(s.keep_frames(ws, 0), Ok(true));
    assert_eq!(s.keep_frames(ws, 1), Ok(false));

    let fork = s.fork(ws).unwrap();
    assert_eq!(s.keep_frames(fork, 1), Ok(false));
    let key = [7; 32];
    assert!(s.checkpoint(ws, key, None).unwrap());
    let resumed = s.create_working_set(geom());
    assert!(s.adopt_checkpoint(resumed, &key).unwrap());
    assert_eq!(s.keep_frames(resumed, 1), Ok(false));
    let saved = s.export(ws).unwrap();
    let taken = s.import(geom(), saved);
    assert_eq!(s.keep_frames(taken, 1), Ok(false));

    s.forget_state(ws).unwrap();
    assert_eq!(s.keep_frames(ws, 1), Ok(true));
}

fn store_with_state(s: &mut RsStore) -> RsWorkingSetId {
    let ws = s.create_working_set(geom());
    write_state(s, ws);
    ws
}

// A stop's take-back on a set with a recurrent state: the buffer pages
// wholly past the cut go back, the page the cut falls in stays; a cut below
// what the state holds is refused, the buffer untouched.
fn a_truncate_takes_back_the_buffer_past_its_cut() {
    let mut s = store();
    let ws = store_with_state(&mut s);
    let prepared = s
        .prepare_group(ws, false, false, None, Some(0..12), None)
        .unwrap();
    settled(&mut s, prepared);
    s.fold(ws, 2);
    let held = s.held([ws]);
    assert_eq!(s.buffer_size(ws), Ok(3));
    s.truncate(ws, 5).unwrap();
    assert_eq!(
        s.buffer_size(ws),
        Ok(2),
        "slots 8..12 went, 4..8 holds row 4"
    );
    assert_eq!(s.held([ws]).pages + 1, held.pages, "and its page went back");
    assert_eq!(
        s.truncate(ws, 1),
        Err(RsError::FoldedPastCut {
            committed: 2,
            cut: 1
        })
    );
    assert_eq!(s.buffer_size(ws), Ok(2));
    s.truncate(ws, 2).unwrap();
    assert_eq!(s.buffer_size(ws), Ok(1), "the page the state ends in stays");
    // A state that buffers no row (no rs list) is refused by name.
    let mut bare = RsStore::new(4, 0);
    let ws = bare.create_working_set(geom());
    assert_eq!(bare.truncate(ws, 0), Err(RsError::Unbuffered));
}

// A fold the device counts: from its fire's submit until it settles the
// record stands ahead of the frozen length, and only the engine, and only
// where the record stands, knows by how much.

#[test]
fn device_fold_gate_every_case() {
    a_device_counted_fold_gates_every_copy_until_it_settles();
}

fn folded_at(s: &mut RsStore, frozen: u32) -> RsWorkingSetId {
    let ws = s.create_working_set(geom());
    write_state(s, ws);
    s.fold(ws, frozen);
    ws
}

fn a_device_counted_fold_gates_every_copy_until_it_settles() {
    let mut s = store();
    let ws = folded_at(&mut s, 4);
    s.begin_device_fold(ws);
    let unsettled = || RsError::DeviceFoldUnsettled;
    assert_eq!(s.fork(ws), Err(unsettled()));
    assert_eq!(s.export(ws).map(|set| set.frozen), Err(unsettled()));
    assert_eq!(s.checkpoint(ws, [1; 32], None), Err(unsettled()));
    assert!(!s.has_checkpoint(&[1; 32]));

    s.end_device_fold(ws, Some(3), None);
    let child = s.fork(ws).expect("the fold settled");
    assert_eq!(s.frozen(child), Ok(7), "the child takes what the fold left");
    assert_eq!(s.export(ws).map(|set| set.frozen), Ok(7));
    assert_eq!(s.checkpoint(ws, [1; 32], None), Ok(true));
    let resumed = s.create_working_set(geom());
    assert!(s.adopt_checkpoint(resumed, &[1; 32]).unwrap());
    assert_eq!(s.frozen(resumed), Ok(7));
}

/// A fire held out of the engine while its process is away keeps the slots it
/// touches, and holds back none another fire touched last.
#[test]
fn a_parked_fire_holds_back_only_what_it_touches() {
    let mut s = store();
    let (parked, other) = (s.create_working_set(geom()), s.create_working_set(geom()));
    let fire = |s: &mut RsStore, ws| {
        let prepared = s.prepare_group(ws, true, false, None, None, None);
        s.publish_prepared(prepared.unwrap()).unwrap()
    };
    let held = fire(&mut s, parked);
    let ran = fire(&mut s, other);
    s.park_fire(held.seqs(), &[]);
    s.release_working_set(other);
    s.release_working_set(parked);
    assert_eq!(s.available().slots, 10);
    s.settle(ran);
    assert_eq!(s.available().slots, 11);
    s.unpark_fire(held.seqs(), &[]);
    s.settle(held);
    assert_eq!(s.available().slots, 12);
}
