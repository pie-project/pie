use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::store::rs::RsUnits;

use super::grant::Demand;
use super::proc::Residency;
use super::wait::WaitKind;
use super::{ProcessId, ResidencyPlanner};

impl ResidencyPlanner {
    pub(super) fn report_evicted(self: &Arc<Self>, pid: ProcessId, freed: u32, rs_freed: RsUnits) {
        self.with_inner(|inner| {
            // One that left meanwhile is settled by its departure.
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return;
            };
            inner.evicting.remove(&pid);
            inner.moves_ended += 1;
            debug_assert_eq!(proc.state, Residency::Evicting);
            proc.state = Residency::Evicted;
            #[cfg(test)]
            inner.moves.push((pid, Some(proc.evicted_for)));
            // Parked again: the next suspended bind may come back.
            if inner.bind_restoring == Some(pid) {
                inner.bind_restoring = None;
            }
            // What waits for its move to end ([`ResidencyPlanner::wait_not_moving`]).
            proc.signal.notify_waiters();
            let demand = Demand {
                kv_pages: freed,
                rs: rs_freed,
            };
            // A holder owes nothing: whoever takes its set asks for it back.
            if proc.idle || proc.held || proc.holder {
                proc.parked = Some(demand);
                return;
            }
            inner.enqueue(pid, WaitKind::Restore { demand });
        });
        crate::policy::report(crate::policy::Event::Paused(pid));
        self.stats.evictions.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(target: "pie::kv", kv_pages = freed, "paused");
        self.vacate_held_seats();
        self.re_arm_idle_reclaim();
        self.poke();
    }

    pub(super) fn eviction_failed(self: &Arc<Self>, pid: ProcessId) {
        self.eviction_failed_inner(pid, false);
    }

    pub(super) fn eviction_found_nothing(self: &Arc<Self>, pid: ProcessId) {
        self.eviction_failed_inner(pid, true);
    }

    fn eviction_failed_inner(self: &Arc<Self>, pid: ProcessId, found_nothing: bool) {
        let pool_now = self.pool_now();
        let signal = self.with_inner(|inner| {
            if found_nothing {
                inner.block_on(pool_now);
            }
            // One that left meanwhile is settled by its departure.
            if inner.procs.contains_key(&pid) {
                inner.moves_ended += 1;
                inner.settle_eviction(pid);
            }
            if found_nothing {
                inner.prepare_blocked.insert(pid);
            }
            let proc = inner.procs.get_mut(&pid)?;
            if proc.state == Residency::Evicting {
                proc.state = Residency::Resident;
                // Never parked: its bind goes again as it stands. The room
                // a bind withdrawn by this eviction waited for is kept
                // until that bind asks again ([`Self::wait_room`]): moved
                // again before it did, its restore would come back without
                // the room, short, and its process go down a second time for
                // one bind.
            }
            Some(proc.signal.clone())
        });
        self.stats
            .eviction_rollbacks
            .fetch_add(1, Ordering::Relaxed);
        crate::scheduler::worker::notify_process_resume(pid);
        if let Some(signal) = signal {
            signal.notify_waiters();
        }
        self.poke();
    }

    pub(super) fn clear_host_swap_blocks(&self) {
        self.with_inner(|inner| {
            inner.host_swap_blocked.clear();
            inner.prepare_blocked.clear();
        });
    }

    pub(super) fn report_restored(self: &Arc<Self>, pid: ProcessId) {
        self.clear_host_swap_blocks();
        let signal = self.with_inner(|inner| {
            #[cfg(test)]
            inner.moves.push((pid, None));
            inner.arrived(pid);
            inner.moves_ended += 1;
            let head = inner.procs.get(&pid).and_then(|proc| proc.evicted_for);
            let runs = head.filter(|head| {
                let head = inner.procs.get(head);
                head.is_some_and(super::inner::Inner::in_request)
            });
            let proc = inner.procs.get_mut(&pid)?;
            debug_assert_eq!(proc.state, Residency::Restoring);
            proc.state = Residency::Resident;
            proc.progressed = false;
            // Back for a waiting head (its own restore): no victim until it
            // has fired once; and what it was evicted for is past.
            if !proc.unfired {
                inner.last_landing = Some(crate::rt::Instant::now());
            }
            proc.unfired = true;
            proc.stepped = false;
            proc.evicted_for = None;
            if std::mem::take(&mut proc.fits_beside) {
                proc.back_beside.extend(runs);
            }
            proc.evicted_queued = false;
            // Back with room for it: the bind goes again.
            proc.bind_room = None;
            Some(proc.signal.clone())
        });
        // Resident first, then every set it holds now unfenced: one
        // registered while it was away was born fenced
        // ([`Self::register_kv_working_set`]) and is read here, and one
        // registered from now on is born unfenced.
        let (model, engine) = self.port.locus();
        for handle in crate::inferlet::process::residency::kv_suspend_handles(pid, model, engine) {
            handle.unfence();
        }
        crate::scheduler::worker::notify_process_resume(pid);
        crate::policy::report(crate::policy::Event::Resumed(pid));
        self.stats.restores.fetch_add(1, Ordering::Relaxed);
        if let Some(signal) = signal {
            signal.notify_waiters();
        }
        self.poke();
    }

    /// A restore that failed at a step of its own (its kv, its state or its
    /// role slots prepared, or its copy back): a second try fails as the
    /// first did, so it is never queued again. The process is failed by
    /// name, `reason` given, and counted as a restore fault.
    pub(super) fn restore_faulted(self: &Arc<Self>, pid: ProcessId, reason: &str) {
        self.restore_failed(pid, reason);
    }

    pub(super) fn restore_failed(self: &Arc<Self>, pid: ProcessId, reason: &str) {
        let live = self.with_inner(|inner| {
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return false;
            };
            if proc.state != Residency::Restoring {
                return false;
            }
            proc.state = Residency::Evicted;
            inner.moves_ended += 1;
            true
        });
        if live {
            self.fail_restore_loud(pid, reason);
        } else {
            self.poke();
        }
    }

    /// More of `pid`'s pages were swapped out since its restore was quoted:
    /// it is queued again, to be quoted anew when served. No failure.
    pub(super) fn requeue_restore(self: &Arc<Self>, pid: ProcessId) {
        // Queued at what it has off the device, read now: its kv pages and
        // its state. Queued at nothing, the planner's need and placement
        // would read no state for it until its next serve re-quoted it,
        // stand a need its serve's state then breaks, and send it again,
        // refused, round after round.
        let (model, engine) = self.port.locus();
        let demand = Demand {
            kv_pages: super::holdings::swapped_page_count(pid, model, engine),
            rs: super::holdings::swapped_rs_units(pid, model, engine),
        };
        self.with_inner(|inner| {
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return;
            };
            if proc.state != Residency::Restoring {
                return;
            }
            proc.state = Residency::Evicted;
            inner.moves_ended += 1;
            if inner.bind_restoring == Some(pid) {
                inner.bind_restoring = None;
            }
            inner.enqueue(pid, WaitKind::Restore { demand });
        });
        self.poke();
    }

    /// Requeues `pid` after a shard `PinPages`/`PinRecords` returned `Exhausted`
    /// WITHOUT immediately calling `self.poke()` into an identical retry spin-loop.
    /// Instead, any eviction/completion wakes the planner naturally, with a bounded
    /// 10 ms fallback timer so the restore never strands if no other work is active.
    pub(super) fn requeue_restore_after_pin_exhausted(self: &Arc<Self>, pid: ProcessId) {
        let (model, engine) = self.port.locus();
        let demand = Demand {
            kv_pages: super::holdings::swapped_page_count(pid, model, engine),
            rs: super::holdings::swapped_rs_units(pid, model, engine),
        };
        self.with_inner(|inner| {
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return;
            };
            if proc.state != Residency::Restoring {
                return;
            }
            proc.state = Residency::Evicted;
            inner.moves_ended += 1;
            if inner.bind_restoring == Some(pid) {
                inner.bind_restoring = None;
            }
            inner.enqueue(pid, WaitKind::Restore { demand });
        });
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let planner = Arc::clone(self);
            handle.spawn(async move {
                crate::rt::time::sleep(Duration::from_millis(10)).await;
                planner.poke();
            });
        }
    }

    fn fail_restore_loud(self: &Arc<Self>, pid: ProcessId, reason: &str) {
        let reason = format!("KV restore failed: {reason}");
        // The engine's scheduler gone: the worker is shutting down, and the
        // restore was cut by it, no failure of the process's.
        let (_, engine) = self.port.locus();
        if crate::scheduler::scheduler_handle(engine).is_err() {
            tracing::debug!(pid = %pid, %reason, "planner: a restore cut by shutdown");
        } else {
            tracing::error!(pid = %pid, %reason, "planner: failing evicted process loud");
        }
        crate::inferlet::process::terminate_by(pid, Err(reason), crate::policy::By::Host);
    }
}
