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

use std::collections::HashSet;
use std::sync::{Arc, Weak};
use std::time::Duration;

use super::{ProcessId, ResidencyPlanner};

/// How long a process's fires in flight keep it from being stalled with
/// none of them settling.
pub(crate) const FIRE_PROGRESS: Duration = crate::pipeline::fire::SEAT_WAIT;

/// How long nobody but fires held for room moves before one is taken back
/// for the others, and again before the next: some tries of the scheduler's
/// (`scheduler::worker::ROOM_RETRY`), which room on its way serves.
pub(crate) const HELD_WHILE: Duration = Duration::from_millis(250);

/// The chunks a refused fire wanted and those available, of the engine's word
/// for it: the pool's own, or those a wider rung lacks, which it counts the
/// same. Pages count in another unit: a page with no place wants a chunk at
/// least, and none is free, or it would open that. A missing run of chunks
/// says nothing of how many are free.
fn chunks_short(why: &str) -> Option<(u32, u32)> {
    let (what, counts) = why.split_once(" exhausted: wanted ")?;
    let what = what.rsplit([' ', ':']).next()?;
    if what == "kv_pages" {
        return Some((1, 0));
    }
    if !["chunks", ::engine::error::FIRE_RUNG].contains(&what) {
        return None;
    }
    let (wanted, rest) = counts.split_once(", ")?;
    let available = rest.split(' ').next()?;
    Some((wanted.parse().ok()?, available.parse().ok()?))
}

/// A held fire's last refusal, in a batch of its own ([`RoomHeldFire::refused`]).
#[derive(Clone, Copy)]
pub(super) struct RefusedAlone {
    fire: u64,
    at: crate::rt::Instant,
    /// The chunks it wanted and those available, where the engine counted
    /// them.
    short: Option<(u32, u32)>,
}

/// What [`ResidencyPlanner::take_back_a_held_fire`] remembers between beats.
#[derive(Default)]
pub(super) struct TookBack {
    /// Since when nobody but held fires moved.
    quiet_since: Option<crate::rt::Instant>,
    /// Who gave way since the fires landed then.
    gave_way: HashSet<ProcessId>,
    landed: u64,
}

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
        // when this fire lands.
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
            inner.moves_ended += 1;
            inner.last_landing = Some(crate::rt::Instant::now());
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.fires = proc.fires.saturating_sub(1);
                proc.stepped = true;
                proc.fired_at = crate::rt::Instant::now();
                proc.fire_lapsed = false;
            }
        });
        self.stats
            .fires_landed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // After the count drops: a poke read before it would see the fire
        // still in flight and wait on a settling that has passed.
        self.pages_freed();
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
/// waiting on those leases is taken back ([`ResidencyPlanner::quiesce_unless_held`]),
/// but for the one that takes the fire back itself
/// ([`ResidencyPlanner::take_back_a_held_fire`]).
/// Dropped with the fire: landed, failed or gone.
pub struct RoomHeldFire {
    id: u64,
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

/// A fire the scheduler keeps behind a held one of its pipeline
/// ([`RoomHeldFire`]): it was never refused, and moves no more than that one
/// does. Dropped as it goes, with the held one or without.
#[derive(Debug)]
pub struct FireBehindHeld {
    planner: Weak<ResidencyPlanner>,
    pid: ProcessId,
}

impl Drop for FireBehindHeld {
    fn drop(&mut self) {
        if let Some(planner) = self.planner.upgrade() {
            planner.with_inner(|inner| {
                if let Some(proc) = inner.procs.get_mut(&self.pid) {
                    proc.behind_held = proc.behind_held.saturating_sub(1);
                }
            });
        }
    }
}

impl RoomHeldFire {
    /// It was refused, again too: in a batch of its own (`alone`) or beside
    /// other fires, which it might run without. `why` is the engine's word
    /// ([`::engine::Error::Exhausted`]).
    pub fn refused(&self, alone: bool, why: &str) {
        let Some(planner) = self.planner.upgrade() else {
            return;
        };
        let short = chunks_short(why);
        planner.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&self.pid) {
                proc.refused_alone.retain(|of| of.fire != self.id);
                if alone {
                    proc.refused_alone.push(RefusedAlone {
                        fire: self.id,
                        at: crate::rt::Instant::now(),
                        short,
                    });
                }
            }
        });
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
        // The planner's beat, which ends what no room comes for, sleeps while
        // nobody waits: held with nobody queued, this alone starts it.
        if let Some(drain) = self.returns.drain.get() {
            drain.notify_one();
        }
        static HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        RoomHeldFire {
            id: HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            planner: Arc::downgrade(self),
            pid,
        }
    }

    /// A fire of `pid` waits behind a held one of its pipeline until the
    /// token drops.
    pub fn fire_behind_held(self: &Arc<Self>, pid: ProcessId) -> FireBehindHeld {
        self.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.behind_held += 1;
            }
        });
        FireBehindHeld {
            planner: Arc::downgrade(self),
            pid,
        }
    }

    /// Fires held for room by the processes of a fleet none of whose others
    /// moves wait on each other: each keeps its state for a fire that lacks
    /// what the others keep, and none is a victim. One gives way: its fires
    /// are taken back from the scheduler, never run, and it is evicted as any
    /// other, for the queue's head or, with none, the first of those held. One
    /// at a time, and none twice before a fire lands, or two would give way
    /// to each other in turns. With nobody left who can, no held fire goes on
    /// for ever: once each was refused by itself since the rest fell quiet,
    /// the last fails by name ([`Self::fail_a_held_fire`]).
    /// Whether one gave way or failed.
    pub(super) fn take_back_a_held_fire(self: &Arc<Self>) -> bool {
        let quiet = self.with_inner(|inner| inner.only_held_fires_move());
        {
            let mut took = self.took_back.lock();
            if !quiet {
                took.quiet_since = None;
                return false;
            }
            let now = crate::rt::Instant::now();
            if now - *took.quiet_since.get_or_insert(now) < HELD_WHILE {
                return false;
            }
        }
        self.give_way(None) || self.fail_a_held_fire()
    }

    /// One whose fires are held for room gives way, for `head`'s sake or
    /// else as [`Inner::held_fire_to_take_back`] reads it: its fires taken
    /// back and it evicted. None twice before a fire lands. Whether one did, or
    /// moves already: restores refused at once each ask, and one shortage is
    /// one's to give way to.
    pub(super) fn give_way(self: &Arc<Self>, head: Option<ProcessId>) -> bool {
        let mut full = {
            let mut took = self.took_back.lock();
            // (read under the lock: an older count would forget who gave way)
            let landed = self
                .stats
                .fires_landed
                .load(std::sync::atomic::Ordering::Acquire);
            if took.landed != landed {
                (took.landed, took.gave_way) = (landed, HashSet::new());
            }
            took.gave_way.clone()
        };
        // Its move is read against the tiers below outside the book.
        let (pid, head, expected) = loop {
            let picked = self.with_inner(|inner| inner.held_fire_to_take_back(head, &full));
            let Some((pid, head)) = picked else {
                return false;
            };
            let (fits, _, expected) = self.victim_room(pid);
            if fits {
                break (pid, head, expected);
            }
            full.insert(pid);
        };
        let wake = self.with_inner(|inner| {
            // Looked at again: it was picked under a lock let go since.
            let stands = inner.procs.get(&pid).is_some_and(|proc| {
                proc.state == super::proc::Residency::Resident && proc.room_held > 0
            });
            if !inner.evicting.is_empty() || inner.killing.contains(&pid) || !stands {
                return None;
            }
            let wake = inner.begin_eviction(pid, expected);
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.gives_held_back = true;
                proc.evicted_for = Some(head);
                proc.evicted_queued = false;
            }
            // One made way for is held for no one: put out earlier for the
            // one that goes now, each would stay out for the other.
            if let Some(proc) = inner.procs.get_mut(&head) {
                proc.evicted_for = None;
            }
            Some(wake)
        });
        let Some(wake) = wake else {
            return true;
        };
        {
            let mut took = self.took_back.lock();
            took.gave_way.insert(pid);
            took.quiet_since = None;
        }
        tracing::info!(
            %pid,
            %head,
            "planner: fires held for room wait on each other: one process's are taken back, and it \
             gives way"
        );
        self.start_evictions(wake, vec![pid]);
        true
    }

    /// Fails the last in the policy's order of those holding a fire, where
    /// each held fire was refused by itself since nobody else moved: the room
    /// is what it was. For good where what it asks passes what is free and
    /// all others hold ([`super::PlannerError::HeldFireAlone`]); else they hold
    /// the room and cannot leave it now, and its client may ask again
    /// ([`super::PlannerError::TiersFull`]). Whether it did.
    fn fail_a_held_fire(self: &Arc<Self>) -> bool {
        let Some(since) = self.took_back.lock().quiet_since else {
            return false;
        };
        let last = self.with_inner(|inner| {
            let mut held: Vec<_> = inner
                .procs
                .iter()
                .filter(|(pid, proc)| proc.room_held > 0 && !inner.killing.contains(*pid))
                .map(|(&pid, proc)| (proc.rank(), proc.seq, pid, proc))
                .collect();
            held.sort_unstable_by_key(|&(rank, seq, pid, _)| (rank, seq, pid));
            let alone = |proc: &super::proc::Proc| {
                let of = &proc.refused_alone;
                of.len() == proc.room_held as usize && of.iter().all(|of| of.at >= since)
            };
            if !held.iter().all(|&(.., proc)| alone(proc)) {
                return None;
            }
            let &(.., pid, proc) = held.last()?;
            let short = proc.refused_alone.iter().filter_map(|of| of.short);
            Some((pid, short.max()))
        });
        let Some((pid, short)) = last else {
            return false;
        };
        // The device may back what it refused: its answer is waited for.
        if self.ask_device_again() {
            return false;
        }
        // What is not a lone process's own is nobody's: no exit gives it.
        let lone = self.with_inner(|inner| inner.procs.keys().all(|&other| other == pid));
        let others = if lone {
            0
        } else {
            self.port.others_chunks_most(pid)
        };
        let error = match short {
            Some((wanted, available)) if wanted > available.saturating_add(others) => {
                super::PlannerError::HeldFireAlone {
                    wanted,
                    available,
                    others,
                }
            }
            _ => super::PlannerError::TiersFull {
                need: self
                    .port
                    .chunks_as_pages(short.map_or(1, |(wanted, _)| wanted)),
                held: self.device_pages_held(pid),
                device: self.port.device_stats(),
                host: self.port.host_stats(),
            },
        };
        if !self.end_process(pid, error, None) {
            return false;
        }
        self.took_back.lock().quiet_since = None;
        tracing::warn!(%pid, reason = %error.coded(), "planner: a process fails: its held fire has no room and nobody gives way");
        true
    }

    /// `pid`'s eviction takes its held fires back, if it is one that does,
    /// and how many it took.
    async fn takes_held_back(&self, pid: ProcessId) -> Option<usize> {
        let gives = self.with_inner(|inner| {
            let proc = inner.procs.get(&pid);
            proc.is_some_and(|proc| proc.gives_held_back)
        });
        if gives {
            Some(self.port.give_back_held(pid).await)
        } else {
            None
        }
    }

    /// How many of `pid`'s held fires stand refused alone.
    #[cfg(test)]
    pub(crate) fn refused_alone(&self, pid: ProcessId) -> usize {
        self.with_inner(|inner| {
            inner
                .procs
                .get(&pid)
                .map_or(0, |proc| proc.refused_alone.len())
        })
    }

    /// `pid`'s fires held for room, and behind one or given back.
    #[cfg(test)]
    pub(crate) fn held_tokens(&self, pid: ProcessId) -> (u32, u32) {
        self.with_inner(|inner| {
            inner
                .procs
                .get(&pid)
                .map_or((0, 0), |proc| (proc.room_held, proc.behind_held))
        })
    }

    /// Whether a fire of `pid` is held short of device room.
    #[must_use]
    pub fn room_held(&self, pid: ProcessId) -> bool {
        self.with_inner(|inner| inner.procs.get(&pid).is_some_and(|proc| proc.room_held > 0))
    }

    /// Waits until `quiesced` ends (an eviction's wait for its sets'
    /// fires), unless a fire of `pid` is or comes to be held short of
    /// device room: then `false` at once, and the eviction is taken back,
    /// for that fire lands only once room comes, which the eviction was to
    /// give. `true` once quiesced.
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
        // One gone again as it was to be taken back lands, or is held again
        // shortly.
        const TRIES: u32 = 25;
        let mut went = 0;
        loop {
            let notified = signal.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if self.room_held(pid) {
                match self.takes_held_back(pid).await {
                    Some(0) if went < TRIES => {
                        went += 1;
                        crate::rt::time::sleep(HELD_WHILE / TRIES).await;
                    }
                    Some(0) | None => return false,
                    Some(_) => {}
                }
                continue;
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
                proc.refused_alone.retain(|of| of.fire != self.id);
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
mod tests {
    use super::*;

    #[test]
    fn only_a_count_of_chunks_says_what_a_refused_fire_lacks() {
        for (resource, short) in [
            ("chunks", Some((7, 1))),
            (::engine::error::FIRE_RUNG, Some((7, 1))),
            ("contiguous_chunks", None),
            ("scratch_chunks", None),
            ("kv_pages", Some((1, 0))),
        ] {
            let why = ::engine::Error::Exhausted {
                resource,
                wanted: 7,
                available: 1,
            };
            assert_eq!(chunks_short(&why.to_string()), short, "{why}");
            assert_eq!(chunks_short(&format!("vm flush: {why}")), short, "{why}");
        }
        assert_eq!(chunks_short("the device was lost"), None);
    }
}
