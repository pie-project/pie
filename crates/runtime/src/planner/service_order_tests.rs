use super::*;

use std::sync::Arc;

use tokio::sync::Notify;

use crate::store::rs::RsUnits;

use super::inner::Inner;
use super::proc::{Proc, Residency};
use super::wait::{EntryKey, WaitKind};

use crate::planner::grant::Demand;

fn fleet(spec: &[(u64, Residency, bool)]) -> (Inner, Vec<ProcessId>) {
    let mut inner = Inner::default();
    let mut pids = Vec::new();
    for &(seq, state, admitted) in spec {
        let pid = ProcessId::new_v4();
        let mut proc = Proc::new(seq);
        proc.state = state;
        proc.admitted = admitted;
        inner.procs.insert(pid, proc);
        pids.push(pid);
    }
    (inner, pids)
}

fn park_allocation(inner: &mut Inner, pid: ProcessId, kv_pages: u32) -> EntryKey {
    inner.enqueue(
        pid,
        WaitKind::Allocation {
            demand: Demand {
                kv_pages,
                rs: RsUnits::default(),
            },
            notify: Arc::new(Notify::new()),
            outcome: None,
            yielded: false,
            snapshot: false,
        },
    )
}

fn park_restore(inner: &mut Inner, pid: ProcessId, kv_pages: u32) -> EntryKey {
    inner.enqueue(
        pid,
        WaitKind::Restore {
            demand: Demand {
                kv_pages,
                rs: RsUnits::default(),
            },
        },
    )
}

#[test]
fn planner_every_case() {
    an_early_evictee_is_restored_before_a_later_arrival_is_admitted();
    a_restore_takes_the_head_once_the_fleet_has_stalled();
}

/// An older restore heads ahead of a younger admission (a prompt not yet
/// seated), the fleet decoding or not; a seated process's own growth keeps its
/// turn, or the decoders whose completions free the restore's room would wait
/// on it.
fn an_early_evictee_is_restored_before_a_later_arrival_is_admitted() {
    let (mut inner, pids) = fleet(&[
        (1, Residency::Evicted, true),
        (2, Residency::Resident, true),
        (3, Residency::Resident, true),
    ]);
    // pids[1] decodes, seated; pids[2] is a later arrival, not yet seated.
    inner.procs.get_mut(&pids[1]).unwrap().seated = true;
    park_restore(&mut inner, pids[0], 18);
    park_allocation(&mut inner, pids[2], 1);
    assert!(!inner.fleet_stalled(), "the fleet decodes");
    let (key, waiter) = inner.unmet_head().expect("a head");
    assert_eq!(key.0.seq, 1, "the early evictee comes back first");
    assert!(matches!(waiter.kind, WaitKind::Restore { .. }));

    // The seated decoder asking for its next page keeps its turn.
    let (mut inner, pids) = fleet(&[
        (1, Residency::Evicted, true),
        (2, Residency::Resident, true),
    ]);
    let decoder = inner.procs.get_mut(&pids[1]).unwrap();
    decoder.seated = true;
    // On its way: a fire of its own in flight.
    decoder.fires = 1;
    park_restore(&mut inner, pids[0], 18);
    park_allocation(&mut inner, pids[1], 1);
    assert!(!inner.fleet_stalled(), "it decodes");
    let (key, waiter) = inner.unmet_head().expect("a head");
    assert_eq!(key.0.seq, 2, "a seated decoder's growth keeps its turn");
    assert!(matches!(waiter.kind, WaitKind::Allocation { .. }));
}

fn a_restore_takes_the_head_once_the_fleet_has_stalled() {
    let (mut inner, pids) = fleet(&[
        (1, Residency::Evicted, true),
        (3, Residency::Resident, true),
    ]);
    park_restore(&mut inner, pids[0], 18);
    park_allocation(&mut inner, pids[1], 1);

    assert!(inner.fleet_stalled(), "every admitted resident is parked");
    let (key, waiter) = inner.unmet_head().expect("a head");
    assert_eq!(key.0.seq, 1, "the older restore must take the head");
    assert!(matches!(waiter.kind, WaitKind::Restore { .. }));
}

#[test]
fn a_key_outranks_age_in_the_queue_and_among_victims() {
    let (mut inner, pids) = fleet(&[
        (1, Residency::Resident, true),
        (2, Residency::Resident, true),
    ]);
    let (old, young) = (pids[0], pids[1]);
    let old_key = park_allocation(&mut inner, old, 4);
    let young_key = park_allocation(&mut inner, young, 4);
    assert_eq!(inner.unmet_head().unwrap().1.pid, old, "no schedule: age");

    inner.reschedule(None, |pid| (if *pid == young { 5 } else { 0 }, false));
    let (head, waiter) = inner.unmet_head().unwrap();
    assert_eq!(waiter.pid, young, "the higher key takes the head");
    assert!(
        inner.procs[&old].rank() > head.0,
        "the older, lower-keyed process may now be preempted for it"
    );
    assert!(inner.procs[&young].rank() <= head.0);
    for handed_out in [old_key, young_key] {
        assert_eq!(
            inner.locate(handed_out).map(|(_, id)| id),
            Some(handed_out.1),
            "a key handed out before the re-sort still finds its entry"
        );
    }

    inner.reschedule(None, |_| (0, false));
    assert_eq!(
        inner.unmet_head().unwrap().1.pid,
        old,
        "an empty schedule is age again"
    );
}
