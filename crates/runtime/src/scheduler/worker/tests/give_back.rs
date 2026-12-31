//! A process's fires held for room, given back by its eviction
//! ([`BatchScheduler::give_back_held`]): out of their batches with their
//! leases, back once the leases are granted again, failed if it ends.

use super::*;
use crate::scheduler::{FireGiveBack, KvEpochs};
use crate::store::kv::page_table::{PhysicalKvPageId, WorkingSetId};
use crate::store::kv::working_set::{KvFireLease, KvWorkingSet};
use crate::store::kv::write::PageCommit;
use crate::store::kv::{KvStore, KvStoreError};

/// A working set of a test model, whose leases are what an eviction waits on.
fn set() -> KvWorkingSet {
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let stores = crate::store::registry::get(model, 0);
    let id = crate::store::registry::with_kv_lock(&stores.kv, "test", |kv| kv.create_working_set());
    KvWorkingSet::new(model, 0, id, 16)
}

/// A fire of `process` on `pipeline` leasing `sets`, with what it gives back.
fn leased(
    fire: u64,
    pipeline: ProcessId,
    process: ProcessId,
    sets: &[&KvWorkingSet],
) -> (Box<PendingRequest>, Vec<KvFireLease>) {
    let mut request = held_fire_of(fire, pipeline, process);
    let leases: Vec<KvFireLease> = sets.iter().map(|set| set.fire_lease().unwrap()).collect();
    request.give_back = Some(FireGiveBack::new(
        leases.iter().map(KvFireLease::back).collect(),
        None,
        None,
        Vec::new(),
    ));
    (request, leases)
}

fn leases(set: &KvWorkingSet) -> usize {
    set.suspend_handle().active_leases()
}

fn launch(request: Box<PendingRequest>) -> QueuedItem {
    QueuedItem::Launch(QueuedLaunch::new(request))
}

/// Only the evicted process's fires leave, with what its pipeline queued
/// behind them, their leases given back: another's held beside them keep
/// their batches and their order. Nothing of its held, nothing is taken.
/// Back once its leases are granted again: not while its sets are fenced,
/// and at once where the eviction was taken back, never moved.
#[test]
fn only_its_fires_are_given_back_and_go_again_once_it_is_resident() {
    let engine = 9_981;
    let (a, b) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0xb));
    let (pa, pb) = (ProcessId::from_u128(0x1a), ProcessId::from_u128(0x1b));
    let (sa, sb) = (set(), set());
    let (a60, _l60) = leased(60, pa, a, &[&sa]);
    let (b61, _l61) = leased(61, pb, b, &[&sb]);
    let (a62, _l62) = leased(62, pa, a, &[&sa]);
    let (b63, _l63) = leased(63, pb, b, &[&sb]);
    let (b64, _l64) = leased(64, pb, b, &[&sb]);
    let mut held = vec![
        held_batch([a60, b61], vec![launch(a62), launch(b63)], true),
        held_batch([b64], Vec::new(), true),
    ];
    assert_eq!((leases(&sa), leases(&sb)), (2, 3));
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, ProcessId::from_u128(0xc), engine),
        0,
        "nothing of its held"
    );

    assert_eq!(BatchScheduler::give_back_held(&mut held, a, engine), 2);
    assert_eq!((leases(&sa), leases(&sb)), (0, 3), "its leases alone");
    let fires = |batch: &HeldForPlacement| {
        let mut fires: Vec<u64> = batch.requests.iter().map(|r| r.logical_fire_id).collect();
        fires.extend(later_fires(batch));
        fires
    };
    let shape: Vec<(bool, Vec<u64>)> = held.iter().map(|b| (b.away, fires(b))).collect();
    assert_eq!(
        shape,
        [
            (false, vec![61, 63]),
            (false, vec![64]),
            (true, vec![60, 62])
        ]
    );
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, a, engine),
        0,
        "given back once"
    );

    // Its eviction stands: its sets are fenced, and nothing of it goes.
    sa.suspend_handle().fence();
    assert!(!BatchScheduler::retake_given_back(&mut held, a));
    assert_eq!(leases(&sa), 0);
    for batch in held.iter_mut().filter(|batch| !batch.away) {
        batch.room_after = None;
    }
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pb, vec![61, 63, 64])])
    );
    assert_eq!(held.len(), 1);

    // Taken back (or restored): its sets unfenced, its fires go, in order,
    // their leases counted again.
    sa.suspend_handle().unfence();
    assert!(BatchScheduler::retake_given_back(&mut held, a));
    assert_eq!(leases(&sa), 2);
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(held.is_empty());
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pa, vec![60, 62])])
    );
}

/// A fire with nothing to give its lease back with is not taken out, nor
/// is any other of its process's: its eviction would wait on it still.
#[test]
fn a_fire_with_nothing_to_give_back_with_keeps_its_process_s_held() {
    let (a, pa) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0x1a));
    let sa = set();
    let (a60, _l60) = leased(60, pa, a, &[&sa]);
    let bare = held_fire_of(61, pa, a);
    let mut held = vec![held_batch([a60, bare], Vec::new(), true)];
    assert_eq!(BatchScheduler::give_back_held(&mut held, a, 9_982), 0);
    assert_eq!(leases(&sa), 1);
    assert!(!held[0].away && held[0].requests.len() == 2);
}

/// Taken again, a batch's leases come back all or none: one of its sets
/// refused (fenced), those taken before it are given back again.
#[test]
fn a_retake_refused_halfway_gives_back_what_it_took() {
    let (a, pa) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0x1a));
    let (s1, s2) = (set(), set());
    let (a60, _l60) = leased(60, pa, a, &[&s1]);
    let (a61, _l61) = leased(61, pa, a, &[&s1, &s2]);
    let mut held = vec![held_batch([a60, a61], Vec::new(), true)];
    assert_eq!(BatchScheduler::give_back_held(&mut held, a, 9_983), 2);
    assert_eq!((leases(&s1), leases(&s2)), (0, 0));
    s2.suspend_handle().fence();
    assert!(!BatchScheduler::retake_given_back(&mut held, a));
    assert_eq!((leases(&s1), leases(&s2)), (0, 0), "none of them");
    assert!(held[0].away);
    assert!(
        held[0]
            .requests
            .iter()
            .all(|request| request.give_back.as_ref().unwrap().given())
    );
    s2.suspend_handle().unfence();
    assert!(BatchScheduler::retake_given_back(&mut held, a));
    assert_eq!((leases(&s1), leases(&s2)), (2, 1));
}

/// Its process ending while they are away, they fail unfired as any held
/// fire of it: none stays for good, and its leases, given back, are
/// counted off once only as its pipeline lets them go.
#[test]
fn fires_given_back_fail_if_their_process_ends_first() {
    let (a, pa) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0x1a));
    let sa = set();
    let (a60, l60) = leased(60, pa, a, &[&sa]);
    let (a61, l61) = leased(61, pa, a, &[&sa]);
    let completions = [a60.completion.clone(), a61.completion.clone()];
    let mut held = vec![held_batch([a60], vec![launch(a61)], true)];
    assert_eq!(BatchScheduler::give_back_held(&mut held, a, 9_984), 2);
    assert!(BatchScheduler::reject_ended_held(
        &mut held,
        &HashSet::from([a])
    ));
    assert!(held.is_empty());
    assert!(completions.iter().all(WorkItemCompletion::is_settled));
    drop((l60, l61));
    assert_eq!(leases(&sa), 0);
}

/// A launch queued behind a held fire holds a token of it; given back,
/// each away fire holds one, its token of room gone; posted again, none.
#[test]
fn away_and_behind_fires_hold_their_tokens_until_they_go() {
    let engine = 9_985;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (a, pa) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0x1a));
    planner.register(a);
    let sa = set();
    let (mut a60, _l60) = leased(60, pa, a, &[&sa]);
    a60.room_held = Some(planner.fire_held_for_room(a));
    let (a61, _l61) = leased(61, pa, a, &[&sa]);
    let mut held = vec![held_batch([a60], Vec::new(), false)];
    let mut pending = PendingQueue::default();
    pending.push_back(launch(a61));
    BatchScheduler::hold_behind(&mut held, &mut pending, engine);
    BatchScheduler::hold_behind(&mut held, &mut pending, engine);
    assert_eq!(planner.held_tokens(a), (1, 1), "one of each, once");

    assert_eq!(BatchScheduler::give_back_held(&mut held, a, engine), 2);
    assert_eq!(planner.held_tokens(a), (0, 2), "away, they move no more");
    assert!(BatchScheduler::retake_given_back(&mut held, a));
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(planner.held_tokens(a), (0, 0));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pa, vec![60, 61])])
    );
    crate::planner::set_test_planner(0, engine, None);
}

/// A held fire released with others but sent back behind an earlier fire
/// of its pipeline still held waits there with a token, as what queued
/// behind that fire does: one already held for room keeps that token alone.
#[test]
fn a_held_fire_sent_back_behind_another_holds_a_token() {
    let engine = 9_986;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (p, q) = (ProcessId::from_u128(0x1a), ProcessId::from_u128(0x1b));
    let (pp, qp) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0xb));
    planner.register(pp);
    planner.register(qp);
    for room in [false, true] {
        let mut q4 = held_fire_of(4, q, qp);
        if room {
            q4.room_held = Some(planner.fire_held_for_room(qp));
        }
        let mut held = vec![
            held_batch([held_fire_of(1, p, pp), q4], Vec::new(), false),
            held_batch(
                [held_fire_of(2, q, qp), held_fire_of(3, p, pp)],
                Vec::new(),
                true,
            ),
        ];
        let mut pending = PendingQueue::default();
        assert!(BatchScheduler::release_held(
            &mut held,
            &mut pending,
            engine,
            None
        ));
        assert_eq!(later_fires(&held[0]), [4], "q's 4 waits behind its 2");
        let expected = if room { (1, 0) } else { (0, 1) };
        assert_eq!(planner.held_tokens(qp), expected, "room held: {room}");
        drop(held);
        assert_eq!(planner.held_tokens(qp), (0, 0));
    }
    crate::planner::set_test_planner(0, engine, None);
}

/// Given back, a fire sent back into `later` with its token of room gives
/// that token up for one of the away kind, as the held ones do: nothing of
/// its process reads as held for room while all of it is away.
#[test]
fn a_room_token_in_later_goes_with_the_give_back() {
    let engine = 9_987;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (p, q) = (ProcessId::from_u128(0x1a), ProcessId::from_u128(0x1b));
    let (pp, qp) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0xb));
    planner.register(pp);
    planner.register(qp);
    let sq = set();
    let (mut q4, _l4) = leased(4, q, qp, &[&sq]);
    q4.room_held = Some(planner.fire_held_for_room(qp));
    let (mut q2, _l2) = leased(2, q, qp, &[&sq]);
    q2.room_held = Some(planner.fire_held_for_room(qp));
    let mut held = vec![
        held_batch([held_fire_of(1, p, pp), q4], Vec::new(), false),
        held_batch([q2, held_fire_of(3, p, pp)], Vec::new(), true),
    ];
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(later_fires(&held[0]), [4]);
    assert_eq!(planner.held_tokens(qp), (2, 0));
    assert_eq!(BatchScheduler::give_back_held(&mut held, qp, engine), 2);
    assert_eq!(planner.held_tokens(qp), (0, 2));
    assert_eq!(leases(&sq), 0);
    crate::planner::set_test_planner(0, engine, None);
}

/// Fires cut to go one by one (refused for the rung together) are given
/// back as any, each with what it gives back, and go again one by one.
#[test]
fn fires_cut_for_the_rung_go_away_and_back_one_by_one() {
    let engine = 9_988;
    let (a, pa) = (ProcessId::from_u128(0xa), ProcessId::from_u128(0x1a));
    let sa = set();
    let (a60, _l60) = leased(60, pa, a, &[&sa]);
    let (a61, _l61) = leased(61, pa, a, &[&sa]);
    let mut cut = held_batch([a60, a61], Vec::new(), false);
    cut.solo = true;
    let mut held = vec![cut];
    assert_eq!(BatchScheduler::give_back_held(&mut held, a, engine), 2);
    assert_eq!(leases(&sa), 0);
    assert!(held[0].away && held[0].solo);
    assert!(BatchScheduler::retake_given_back(&mut held, a));
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(pending.iter().all(|item| match item {
        QueuedItem::Launch(launch) => launch.solo && launch.give_back.is_some(),
        _ => false,
    }));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pa, vec![60, 61])])
    );
    assert_eq!(leases(&sa), 2);
}

/// A fire the lane sends back fenced behind a fire of its set held for
/// room waits in a held batch of its own with a token of it, from the
/// moment it is held: one held for room and one fenced behind it are one of
/// each. Posted, the fenced one's goes; the held one's token of room goes
/// with its fire.
#[test]
fn a_fire_fenced_behind_a_held_one_holds_a_token_until_it_goes() {
    let engine = 9_974;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (a, pa) = (ProcessId::from_u128(0xc), ProcessId::from_u128(0x1c));
    planner.register(a);
    let mut a70 = held_fire_of(70, pa, a);
    a70.room_held = Some(planner.fire_held_for_room(a));
    let mut held = vec![held_batch([a70], Vec::new(), false)];
    BatchScheduler::hold_sent_back(&mut held, vec![held_fire_of(71, pa, a)], &[71], engine);
    assert_eq!(
        planner.held_tokens(a),
        (1, 1),
        "one held for room, one fenced behind it"
    );

    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert!(held.is_empty());
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pa, vec![70, 71])])
    );
    assert_eq!(
        planner.held_tokens(a),
        (1, 0),
        "posted, the fenced one's token goes"
    );
    drop(pending);
    assert_eq!(planner.held_tokens(a), (0, 0));
    crate::planner::set_test_planner(0, engine, None);
}

/// A batch that holds one fire for room and one behind a held fire, of two
/// processes: each token is its own fire's, so one process's end takes its
/// fire's token with it and leaves the other's, whichever stands first.
#[test]
fn a_mixed_batch_keeps_each_fire_s_token_with_it_when_one_process_ends() {
    let engine = 9_975;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (a, pa) = (ProcessId::from_u128(0xd), ProcessId::from_u128(0x1d));
    let (b, pb) = (ProcessId::from_u128(0xe), ProcessId::from_u128(0x1e));
    planner.register(a);
    planner.register(b);
    for ending in [a, b] {
        let mut a1 = held_fire_of(1, pa, a);
        a1.behind_held = Some(planner.fire_behind_held(a));
        let mut b2 = held_fire_of(2, pb, b);
        b2.room_held = Some(planner.fire_held_for_room(b));
        let mut held = vec![held_batch([a1, b2], Vec::new(), true)];
        assert_eq!(
            (planner.held_tokens(a), planner.held_tokens(b)),
            ((0, 1), (1, 0))
        );
        assert!(BatchScheduler::reject_ended_held(
            &mut held,
            &HashSet::from([ending])
        ));
        let (gone, stays) = if ending == a { (a, b) } else { (b, a) };
        assert_eq!(
            planner.held_tokens(gone),
            (0, 0),
            "its fire's token went with it"
        );
        assert_eq!(
            planner.held_tokens(stays),
            if stays == a { (0, 1) } else { (1, 0) },
            "the other's stays"
        );
        drop(held);
        assert_eq!(
            (planner.held_tokens(a), planner.held_tokens(b)),
            ((0, 0), (0, 0))
        );
    }
    crate::planner::set_test_planner(0, engine, None);
}

/// Given back, a fire that held a token behind a held fire keeps that one
/// and a fire held for room swaps its token of room for one: one token for
/// each fire, never two.
#[test]
fn a_mixed_batch_given_back_holds_one_token_a_fire() {
    let engine = 9_976;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (a, pa) = (ProcessId::from_u128(0xf), ProcessId::from_u128(0x1f));
    planner.register(a);
    let sa = set();
    let (mut a80, _l80) = leased(80, pa, a, &[&sa]);
    a80.room_held = Some(planner.fire_held_for_room(a));
    let (a81, _l81) = leased(81, pa, a, &[&sa]);
    let mut held = vec![held_batch([a80], Vec::new(), true)];
    BatchScheduler::hold_sent_back(&mut held, vec![a81], &[81], engine);
    assert_eq!(planner.held_tokens(a), (1, 1));
    assert_eq!(BatchScheduler::give_back_held(&mut held, a, engine), 2);
    assert_eq!(planner.held_tokens(a), (0, 2), "one each, away");
    assert!(BatchScheduler::retake_given_back(&mut held, a));
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(planner.held_tokens(a), (0, 0));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pa, vec![80, 81])])
    );
    crate::planner::set_test_planner(0, engine, None);
}

/// 810 of one process on set S is given back. Another's batch holds 811 on
/// set T with 812 on S behind it, held for room. That batch goes: 812 goes
/// back behind 810, away as it is, so it gives its lease on S back and
/// holds its token before its token of room goes, as one queued behind it
/// would.
#[test]
fn a_launch_sent_back_behind_a_fire_given_back_gives_its_lease_too() {
    let engine = 9_972;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (a, b) = (ProcessId::from_u128(0x30), ProcessId::from_u128(0x31));
    let (pa, pb) = (ProcessId::from_u128(0x40), ProcessId::from_u128(0x41));
    planner.register(a);
    planner.register(b);
    // Two sets of one store: their ids differ.
    let stores = crate::store::registry::get(model, 0);
    let one = || {
        let id =
            crate::store::registry::with_kv_lock(&stores.kv, "test", |kv| kv.create_working_set());
        KvWorkingSet::new(model, 0, id, 16)
    };
    let (sa, tb) = (one(), one());
    assert_ne!(sa.id, tb.id);
    let (a810, _l810) = leased(810, pa, a, &[&sa]);
    let mut a810 = on_set(a810, sa.id);
    a810.room_held = Some(planner.fire_held_for_room(a));
    let (b811, _l811) = leased(811, pb, b, &[&tb]);
    let b811 = on_set(b811, tb.id);
    let (b812, _l812) = leased(812, pb, b, &[&sa]);
    let mut b812 = on_set(b812, sa.id);
    b812.room_held = Some(planner.fire_held_for_room(b));
    let mut held = vec![held_batch([a810], Vec::new(), true)];
    assert_eq!(BatchScheduler::give_back_held(&mut held, a, engine), 1);
    held.push(held_batch([b811], vec![launch(b812)], false));
    assert_eq!(leases(&sa), 1, "812's");
    let mut pending = PendingQueue::default();
    assert!(BatchScheduler::release_held(
        &mut held,
        &mut pending,
        engine,
        None
    ));
    assert_eq!(
        fires_by_pipeline(&pending),
        HashMap::from([(pb, vec![811])])
    );
    assert_eq!(held.len(), 1);
    assert!(held[0].away);
    assert_eq!(later_fires(&held[0]), [812]);
    assert_eq!(leases(&sa), 0, "812 holds S's eviction no more");
    assert_eq!(planner.held_tokens(b), (0, 1));
    assert_eq!(planner.held_tokens(a), (0, 1));
    crate::planner::set_test_planner(0, engine, None);
}

/// A fire of a process held for room on set S, and a launch of another
/// pipeline of the same process on S waiting behind it (held by set): its
/// give-back takes both, the later one's lease on S too, or the eviction
/// waits on it, and nothing of it stays behind in the old batch.
#[test]
fn a_launch_held_behind_by_set_goes_away_with_its_process_s_fires() {
    let engine = 9_973;
    let model = crate::store::registry::register_model(16, &[8], &[4]);
    let planner = Arc::new(crate::planner::ResidencyPlanner::new(Arc::new(
        crate::planner::RegistryPool::new(model, 0, false),
    )));
    crate::planner::set_test_planner(0, engine, Some(planner.clone()));
    let (a, pa, pb) = (
        ProcessId::from_u128(0x10),
        ProcessId::from_u128(0x20),
        ProcessId::from_u128(0x21),
    );
    planner.register(a);
    let sa = set();
    let (mut a810, _l810) = leased(810, pa, a, &[&sa]);
    a810.room_held = Some(planner.fire_held_for_room(a));
    let (a812, _l812) = leased(812, pb, a, &[&sa]);
    let mut held = vec![held_batch([a810], vec![launch(a812)], true)];
    assert_eq!(leases(&sa), 2);
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, a, engine),
        2,
        "the one behind it by set goes too"
    );
    assert_eq!(leases(&sa), 0, "neither lease holds the eviction");
    assert_eq!(held.len(), 1);
    assert!(held[0].away);
    assert_eq!(planner.held_tokens(a), (0, 2));
    crate::planner::set_test_planner(0, engine, None);
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, below: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % below as u64) as usize
    }
}

const POOL: usize = 256;

/// A fire opened in the kv order and not settled.
struct Opened {
    of: usize,
    seqs: Vec<u64>,
    /// The pages it names, and those it copies from.
    reads: HashSet<PhysicalKvPageId>,
    _lease: KvFireLease,
}

/// `ws` with its pages from `from` on written by a fire not settled yet: its
/// epoch, and the pages it copies from.
fn written(kv: &mut KvStore, ws: WorkingSetId, from: u64, to: u64) -> (u64, Vec<PhysicalKvPageId>) {
    let have = kv.mapped_len(ws).unwrap();
    if to > have {
        kv.reserve(ws, to - have).unwrap();
    }
    let indexes: Vec<u64> = (from..to).collect();
    let need = kv.write_demand(ws, &indexes).unwrap();
    let mut granted = kv.reserve_device_pages(need).expect("the pool is large");
    let prepared = kv
        .prepare_write_reserved(ws, &indexes, &mut granted)
        .unwrap();
    let copied = prepared.copy_plan().map(|(from, _)| from).collect();
    let commits: Vec<PageCommit> = (prepared.targets().iter())
        .map(|_| PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        })
        .collect();
    (kv.publish_prepared(prepared, &commits).unwrap(), copied)
}

/// Fires of a few processes are opened, sent, held for room, given back while
/// their process is away, taken again, landed, and left by a process that ends,
/// in any order, while sets that share their pages are written, forked, cut and
/// let go. No page a fire may still read is had by anyone else, and with
/// nothing on the card and the held ones away, whatever is let go is free.
#[test]
fn pages_let_go_come_back_whatever_becomes_of_a_fire() {
    let model = crate::store::registry::register_model(16, &[POOL], &[4]);
    let stores = crate::store::registry::get(model, 0);
    let kv = |of: &mut dyn FnMut(&mut KvStore)| {
        crate::store::registry::with_kv_lock(&stores.kv, "test", |kv| of(kv));
    };
    let engine = 9_979;
    let mut counts = [0usize; 3];
    for seed in 1..=400u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let pid = |of: usize| ProcessId::from_u128(0x100 * u128::from(seed) + of as u128 + 1);
        let on = |of: usize| ProcessId::from_u128(0x100 * u128::from(seed) + of as u128 + 0x81);
        // Processes of one prefix, which none but the first wrote.
        let mut prefix = None;
        kv(&mut |kv| {
            let ws = kv.create_working_set();
            let (seq, _) = written(kv, ws, 0, 4);
            kv.settle(seq);
            prefix = Some(ws);
        });
        let mut sets: Vec<Option<KvWorkingSet>> = (0..4)
            .map(|_| {
                let mut ws = None;
                kv(&mut |kv| ws = Some(kv.fork(prefix.unwrap()).unwrap()));
                Some(KvWorkingSet::new(model, 0, ws.unwrap(), 16))
            })
            .collect();
        let ids: Vec<WorkingSetId> = sets.iter().flatten().map(|set| set.id).collect();
        let mut fires: HashMap<u64, Opened> = HashMap::new();
        let mut sent: Vec<Box<PendingRequest>> = Vec::new();
        let mut held: Vec<HeldForPlacement> = Vec::new();
        let land = |fires: &mut HashMap<u64, Opened>, fire: u64| {
            let opened = fires.remove(&fire).unwrap();
            kv(&mut |kv| opened.seqs.iter().for_each(|&seq| kv.settle(seq)));
        };
        for step in 0..60u64 {
            let of = rng.next(4);
            let away = |held: &[HeldForPlacement], of| {
                held.iter()
                    .any(|b| b.away && b.requests.iter().any(|r| r.process_id == Some(pid(of))))
            };
            match rng.next(10) {
                // A fire of a process that is there: it writes past what its
                // set holds, or over a page others share.
                0..=2 if !away(&held, of) && sets[of].is_some() => {
                    let set = sets[of].as_ref().unwrap();
                    let lease = set.fire_lease().unwrap();
                    let mut opened = None;
                    let over = rng.next(2) == 0;
                    kv(&mut |kv| {
                        let len = kv.mapped_len(set.id).unwrap();
                        let from = if over { len.saturating_sub(1) } else { len };
                        let (copy, copied) = written(kv, set.id, from, len + 1);
                        let reads = kv.flat_table(set.id).unwrap().to_vec();
                        opened = Some((vec![copy, kv.begin_fire()], reads, copied));
                    });
                    let (seqs, pages, copied) = opened.unwrap();
                    let fire = seed * 1000 + step;
                    let mut request = held_fire_of(fire, on(of), pid(of));
                    let lane = crate::engine::FireLane {
                        pages: pages.iter().map(|page| page.0).collect(),
                        ws: Some(set.id),
                        ..crate::engine::FireLane::default()
                    };
                    request.request.lanes = vec![lane];
                    request.give_back = Some(FireGiveBack::new(
                        vec![lease.back()],
                        Some(KvEpochs {
                            model,
                            engine: 0,
                            seqs: seqs.clone(),
                        }),
                        None,
                        Vec::new(),
                    ));
                    fires.insert(
                        fire,
                        Opened {
                            of,
                            seqs,
                            reads: pages.into_iter().chain(copied).collect(),
                            _lease: lease,
                        },
                    );
                    sent.push(request);
                }
                // One lands, whichever was sent first, or is refused for room
                // and held.
                3 if !sent.is_empty() => {
                    let fire = sent.remove(rng.next(sent.len())).logical_fire_id;
                    land(&mut fires, fire);
                }
                4 if !sent.is_empty() => {
                    held.push(held_batch([sent.remove(0)], Vec::new(), true));
                }
                5 => {
                    let given = BatchScheduler::give_back_held(&mut held, pid(of), engine);
                    // Its set's pages are its own from here on.
                    if given > 0 {
                        let mut pages = Vec::new();
                        kv(&mut |kv| pages.extend(kv.flat_table(ids[of]).unwrap_or_default()));
                        let away = held.iter().filter(|batch| batch.away);
                        for request in away.flat_map(|batch| &batch.requests) {
                            let fire = fires.get_mut(&request.logical_fire_id).unwrap();
                            if fire.of == of {
                                fire.reads.extend(&pages);
                            }
                        }
                    }
                }
                6 => {
                    BatchScheduler::retake_given_back(&mut held, pid(of));
                    let (back, still): (Vec<_>, Vec<_>) = (std::mem::take(&mut held).into_iter())
                        .partition(|batch| {
                            !batch.away
                                && batch.requests.iter().any(|r| r.process_id == Some(pid(of)))
                        });
                    held = still;
                    sent.extend(back.into_iter().flat_map(|batch| batch.requests));
                }
                // Its process ends.
                7 if rng.next(4) == 0 => {
                    BatchScheduler::reject_ended_held(&mut held, &HashSet::from([pid(of)]));
                    let gone = |fire: &u64| {
                        fires[fire].of == of && !sent.iter().any(|r| r.logical_fire_id == *fire)
                    };
                    let gone: Vec<u64> = fires.keys().copied().filter(gone).collect();
                    gone.into_iter().for_each(|fire| land(&mut fires, fire));
                    if let Some(set) = sets[of].take() {
                        set.release();
                    }
                }
                // A set cut while its fires are away, none on the card (a cut
                // waits for those), or the prefix let go.
                8 if away(&held, of)
                    && sets[of].is_some()
                    && !held.iter().any(|b| {
                        !b.away && b.requests.iter().any(|r| r.process_id == Some(pid(of)))
                    })
                    && !sent.iter().any(|r| r.process_id == Some(pid(of))) =>
                {
                    kv(
                        &mut |kv| match kv.truncate(sets[of].as_ref().unwrap().id, 16) {
                            Ok(()) | Err(KvStoreError::MoveInFlight) => {}
                            Err(error) => panic!("{error}"),
                        },
                    )
                }
                // Another chat comes and goes: what its fire read last is let
                // go behind it, newer than any held one.
                9 => kv(&mut |kv| {
                    let ws = kv.create_working_set();
                    let (seq, _) = written(kv, ws, 0, 5);
                    kv.settle(seq);
                    kv.release_working_set(ws, seq);
                }),
                8 => kv(&mut |kv| {
                    if let Some(ws) = prefix.take() {
                        kv.release_working_set(ws, kv.current_epoch());
                    }
                }),
                _ => {}
            }
            // One given back whose set is let go never runs again.
            let away = held.iter().filter(|batch| batch.away);
            for request in away.flat_map(|batch| &batch.requests) {
                let fire = fires.get_mut(&request.logical_fire_id).unwrap();
                kv(&mut |kv| {
                    if kv.flat_table(ids[fire.of]).is_err() {
                        fire.reads.clear();
                    }
                });
            }
            let quiet = sent.is_empty() && held.iter().all(|batch| batch.away);
            let at = format!("seed {seed}, step {step}");
            kv(&mut |kv| {
                kv.retire_idle();
                let n = kv.available_pages();
                let free = kv.reserve_device_pages(n).unwrap();
                for (fire, opened) in &fires {
                    let had = free.iter().find(|page| opened.reads.contains(page));
                    let on_card = sent.iter().any(|r| r.logical_fire_id == *fire);
                    assert_eq!(
                        had, None,
                        "{at}: a page fire {fire} reads is free ({on_card})"
                    );
                }
                kv.release_device_reservation(free);
                if quiet {
                    let mut kept: HashSet<PhysicalKvPageId> = HashSet::new();
                    for ws in sets.iter().flatten().map(|set| set.id).chain(prefix) {
                        kept.extend(kv.flat_table(ws).unwrap());
                    }
                    kept.extend(fires.values().flat_map(|fire| &fire.reads));
                    assert_eq!(n, POOL - kept.len(), "{at}: pages let go stay away");
                    counts[usize::from(!fires.is_empty())] += 1;
                }
            });
            counts[2] += held.iter().filter(|batch| batch.away).count();
        }
        // All of it ends.
        let left: Vec<u64> = fires.keys().copied().collect();
        left.into_iter().for_each(|fire| land(&mut fires, fire));
        sets.iter().flatten().for_each(KvWorkingSet::release);
        kv(&mut |kv| {
            if let Some(ws) = prefix.take() {
                kv.release_working_set(ws, kv.retired_through());
            }
            assert_eq!(kv.available_pages(), POOL, "seed {seed}: nothing is lost");
        });
    }
    assert!(counts.iter().all(|&seen| seen > 250), "{counts:?}");
}
