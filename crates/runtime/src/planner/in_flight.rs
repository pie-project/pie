//! A process's fires on their way through the engine: while one is, the
//! process is not stalled, whatever else of it is parked.
//!
//! A process whose lanes ask apart parks one lane while the others' fires
//! run; read as stalled, the fleet would look wedged and the process be
//! reclaimed and replayed, often thousands of times, before the ask that
//! could never fit parked and failed. A fire
//! settles once the engine runs it, and its settling pokes the planner, so a
//! parked lane waits for it instead.
//!
//! What a fire waits on before it runs is never the parked ask of its own
//! process: the ask is quoted before the fire's slots are bound, a group
//! fire (contract 15) asks once for all its lanes, and a lane that parks
//! leaves its frame quorum first (`notify_lane_close`: its partial frame is
//! cut to the fires it has, and it is no longer awaited), so no frame, its
//! own or its peers', waits for it. A guest's own wait on its parked lane (a lockstep
//! barrier) holds no fire: the fires it has submitted run and settle all the
//! same. A fire can still wait on its guest (a host-written input), and that
//! guest on the parked lane; so a fire counts as progress only for
//! [`FIRE_PROGRESS`] since the process last began or settled one, past which
//! it is stalled as before.

use std::sync::{Arc, Weak};
use std::time::Duration;

use super::{ProcessId, ResidencyPlanner};

/// How long a process's fires in flight keep it from being stalled with
/// none of them settling.
pub(crate) const FIRE_PROGRESS: Duration = crate::pipeline::fire::SEAT_WAIT;

/// One fire of a process on its way through the engine, from its slots'
/// binding until the engine settles it (or, never submitted, until dropped).
pub struct FireInFlight {
    planner: Weak<ResidencyPlanner>,
    pid: ProcessId,
    counted: bool,
}

impl ResidencyPlanner {
    /// `pid` binds a fire's slots: it counts as in flight until the token
    /// drops.
    pub fn fire_in_flight(self: &Arc<Self>, pid: ProcessId) -> FireInFlight {
        let (counted, eligible) = self.with_counts(|inner| {
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return (false, false);
            };
            proc.fires += 1;
            proc.fired_at = crate::rt::Instant::now();
            proc.fire_lapsed = false;
            // It runs: an eviction candidate again, and no head of its
            // holds a restore back any more.
            let first = std::mem::replace(&mut proc.unfired, false);
            // Firing: a bind it was restored for went through.
            let bound = inner.bind_restoring == Some(pid);
            if bound {
                inner.bind_restoring = None;
            }
            (true, first || bound)
        });
        // Its first fire since a restore or a bind's serve ends what held
        // waiters behind it (a victim's restore held for the head it was
        // evicted for, the next bind-suspended restore): they plan now, not
        // when this fire lands, and not never where its landing is quiet
        // ([`Self::head_refused_on_room_unmoved`]).
        if eligible
            && self
                .returns
                .waiters
                .load(std::sync::atomic::Ordering::Acquire)
                != 0
        {
            self.poke();
        }
        FireInFlight {
            planner: Arc::downgrade(self),
            pid,
            counted,
        }
    }

    fn fire_landed(self: &Arc<Self>, pid: ProcessId) {
        self.with_counts(|inner| {
            inner.last_landing = Some(crate::rt::Instant::now());
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.fires = proc.fires.saturating_sub(1);
                proc.fired_at = crate::rt::Instant::now();
                proc.fire_lapsed = false;
            }
        });
        self.stats
            .fires_landed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // After the count drops: a poke read before it would see the fire
        // still in flight and wait on a settling that has passed. A head
        // refused on room that has not moved since is not planned again
        // for it: fire landings would re-plan such a head at hundreds a
        // second.
        if self.head_refused_on_room_unmoved() {
            self.pages_freed_quietly();
        } else {
            self.pages_freed();
        }
    }

    /// A parked process whose fires have stood unsettled past
    /// [`FIRE_PROGRESS`] is stalled now: told once, so the planner looks
    /// again. The parked waiters call this as they wait.
    pub(super) fn note_lapsed_fires(self: &Arc<Self>) {
        let lapsed = self.with_inner(|inner| {
            let mut lapsed = false;
            for proc in inner.procs.values_mut() {
                if proc.fires > 0 && !proc.fire_lapsed && proc.fired_at.elapsed() >= FIRE_PROGRESS {
                    proc.fire_lapsed = true;
                    lapsed = true;
                }
            }
            lapsed
        });
        if lapsed {
            self.poke();
        }
    }
}

/// A fire of a process the scheduler holds short of device room: the
/// engine's pool had no page to back it, it never ran, and it goes again
/// once room comes. Its sets' leases stand meanwhile, so an eviction of its
/// process, which waits for them, would wait on the room it was to give:
/// while the token stands the process is no victim
/// ([`super::proc::Proc::room_held`]), and an eviction of it already
/// waiting on those leases is taken back ([`ResidencyPlanner::quiesce_unless_held`]).
/// Dropped with the fire: landed, failed or gone; or taken off as it
/// goes again ([`ResidencyPlanner::held_fires_go`]).
pub struct RoomHeldFire {
    planner: Weak<ResidencyPlanner>,
    pid: ProcessId,
}

impl std::fmt::Debug for RoomHeldFire {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoomHeldFire")
            .field("pid", &self.pid)
            .finish()
    }
}

impl ResidencyPlanner {
    /// A fire of `pid` is held short of device room until the token drops.
    pub fn fire_held_for_room(self: &Arc<Self>, pid: ProcessId) -> RoomHeldFire {
        let signal = self.with_inner(|inner| {
            let proc = inner.procs.get_mut(&pid)?;
            proc.room_held += 1;
            Some(proc.signal.clone())
        });
        // An eviction of it waiting on its leases looks again.
        if let Some(signal) = signal {
            signal.notify_waiters();
        }
        RoomHeldFire {
            planner: Arc::downgrade(self),
            pid,
        }
    }

    /// Held fires go again, their processes `pids`, taking `marks` off
    /// as they go: in one step under the planner's lock, so no eviction
    /// begins between the check that each is resident and the marks going
    /// (one would see fires that are on their way to run as held, and
    /// take their state from under them). If one is not resident (parked
    /// or on its way out) the marks come back and the fires stay held.
    pub fn held_fires_go(
        self: &Arc<Self>,
        pids: &[ProcessId],
        marks: Vec<RoomHeldFire>,
    ) -> Result<(), Vec<RoomHeldFire>> {
        let freed = self.with_inner(|inner| {
            if !pids.iter().all(|&pid| inner.settled_resident(pid)) {
                return None;
            }
            // Every mark comes off, whether or not an earlier one freed its
            // process.
            let mut freed = false;
            for mark in &marks {
                if let Some(proc) = inner.procs.get_mut(&mark.pid) {
                    proc.room_held = proc.room_held.saturating_sub(1);
                    freed |= proc.room_held == 0;
                }
            }
            Some(freed)
        });
        let Some(freed) = freed else {
            return Err(marks);
        };
        for mut mark in marks {
            // Taken off above: its drop is nothing more.
            drop(std::mem::take(&mut mark.planner));
        }
        if freed {
            self.poke();
        }
        Ok(())
    }

    /// Whether the process a held fire is of has failed or left: the fire
    /// never goes again (it would pin back the pages its process parked,
    /// for nothing, and its lease would keep them counted on their way
    /// back for good).
    #[must_use]
    pub fn held_fire_owner_gone(&self, pid: ProcessId) -> bool {
        self.with_inner(|inner| !inner.procs.contains_key(&pid) || inner.failed.contains_key(&pid))
    }

    /// Where `pid` stands, for the stall dump of held fires.
    #[must_use]
    pub fn held_fire_owner_line(&self, pid: ProcessId) -> String {
        self.with_inner(|inner| match inner.procs.get(&pid) {
            None => "gone".to_owned(),
            Some(_) if inner.failed.contains_key(&pid) => "failed".to_owned(),
            Some(proc) => format!(
                "{:?} fires={} room_held={}",
                proc.state, proc.fires, proc.room_held
            ),
        })
    }

    /// Whether a fire of `pid` is held short of device room.
    #[must_use]
    pub fn room_held(&self, pid: ProcessId) -> bool {
        self.with_inner(|inner| inner.procs.get(&pid).is_some_and(|proc| proc.room_held > 0))
    }

    /// Whether every fire of `pid` in flight is held short of device room:
    /// none of them ran, so none reads or writes its state.
    #[must_use]
    pub fn fires_all_held(&self, pid: ProcessId) -> bool {
        self.with_inner(|inner| {
            inner
                .procs
                .get(&pid)
                .is_some_and(|proc| proc.fires_all_held())
        })
    }

    /// Waits until `quiesced` ends (an eviction's wait for its sets'
    /// fires), or until every fire of `pid` still in flight is held short
    /// of device room: those never ran and go again only once it is back,
    /// so its state is still and the eviction goes on (`true`). Held beside
    /// a fire of its running, `false` at once and the eviction is taken
    /// back: the running fire may wait on the room the held one lacks,
    /// which the eviction was to give.
    pub async fn quiesce_unless_held<F>(&self, pid: ProcessId, quiesced: F) -> bool
    where
        F: std::future::Future<Output = ()>,
    {
        let Some(signal) =
            self.with_inner(|inner| inner.procs.get(&pid).map(|proc| proc.signal.clone()))
        else {
            quiesced.await;
            return true;
        };
        let mut quiesced = std::pin::pin!(quiesced);
        loop {
            let notified = signal.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if self.fires_all_held(pid) {
                return true;
            }
            if self.room_held(pid) {
                return false;
            }
            match futures::future::select(quiesced.as_mut(), notified).await {
                futures::future::Either::Left(((), _)) => return true,
                futures::future::Either::Right(((), _)) => {}
            }
        }
    }
}

impl Drop for RoomHeldFire {
    fn drop(&mut self) {
        let Some(planner) = self.planner.upgrade() else {
            return;
        };
        let freed = planner.with_inner(|inner| {
            inner.procs.get_mut(&self.pid).is_some_and(|proc| {
                proc.room_held = proc.room_held.saturating_sub(1);
                proc.room_held == 0
            })
        });
        // A victim again: the planner looks again.
        if freed {
            planner.poke();
        }
    }
}

impl Drop for FireInFlight {
    fn drop(&mut self) {
        if self.counted
            && let Some(planner) = self.planner.upgrade()
        {
            planner.fire_landed(self.pid);
        }
    }
}

#[cfg(test)]
impl ResidencyPlanner {
    /// Under test: `pid` is parked, as an eviction leaves it.
    pub(crate) fn park_for_test(&self, pid: ProcessId) {
        self.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.state = super::proc::Residency::Evicted;
            }
        });
    }

    /// Under test: `pid` failed by name.
    pub(crate) fn fail_for_test(&self, pid: ProcessId) {
        self.with_inner(|inner| {
            inner
                .failed
                .insert(pid, super::PlannerError::Impossible { need: 1, total: 0 });
        });
    }
}
