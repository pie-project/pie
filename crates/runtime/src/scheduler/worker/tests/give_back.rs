//! A process's fires held for room, given back by its eviction
//! ([`BatchScheduler::give_back_held`]): out of their batches with their
//! leases, back once the leases are granted again, failed if it ends.

use super::*;
use crate::scheduler::FireGiveBack;
use crate::store::kv::working_set::{KvFireLease, KvWorkingSet};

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
        BatchScheduler::give_back_held(
            &mut held,
            &InFlightControls::default(),
            ProcessId::from_u128(0xc),
            engine
        ),
        0,
        "nothing of its held"
    );

    // A copy of its pipeline's posted ahead of its fires is on the card:
    // not under it.
    let copying = InFlightControls {
        settling: vec![PendingControl {
            state: ControlSlotState::Posted { id: 1 },
            logical_completion: None,
            process_id: Some(a),
            pipeline_id: Some(pa),
            tracked_completion: None,
            operation: "kv-copy",
            holds_launches: false,
            prelaunch: true,
            what: String::new(),
            since: crate::rt::Instant::now(),
        }],
    };
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &copying, a, engine),
        0
    );
    assert_eq!(leases(&sa), 2);
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
        2
    );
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
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, 9_982),
        0
    );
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, 9_983),
        2
    );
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, 9_984),
        2
    );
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

    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
        2
    );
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), qp, engine),
        2
    );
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
        2
    );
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
        2
    );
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
    assert_eq!(
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
        1
    );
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
        BatchScheduler::give_back_held(&mut held, &InFlightControls::default(), a, engine),
        2,
        "the one behind it by set goes too"
    );
    assert_eq!(leases(&sa), 0, "neither lease holds the eviction");
    assert_eq!(held.len(), 1);
    assert!(held[0].away);
    assert_eq!(planner.held_tokens(a), (0, 2));
    crate::planner::set_test_planner(0, engine, None);
}
