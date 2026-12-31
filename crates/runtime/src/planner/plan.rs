use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::sync::Notify;

use super::grant::{AllocationGrant, Demand, DevicePageReservation, RsSlotReservation};
use super::holdings::{swapped_page_count, swapped_rs_units};
use super::pool::{IdleShort, RunNeed};
use super::proc::{PendingBind, Residency};
use super::residency_planner::IdleOutcome;
use super::wait::{EntryKey, WaitKind, Waiter};
use super::{ProcessId, ResidencyPlanner, exec};
use crate::store::rs::RsUnits;

enum Step {
    Absorb {
        count: u32,
        /// What the queued allocations lack together, the head included.
        queued: u32,
        fund_by_eviction: bool,
    },
    ShortRs {
        pages: u32,
        fund_by_eviction: bool,
        /// Pages gathered past the head's own kv need.
        surplus: u32,
    },
    ServeAllocation {
        key: EntryKey,
        demand: Demand,
    },
    ServeAllocationBurst {
        extra: u32,
    },
    ServeRestore {
        key: EntryKey,
        pid: ProcessId,
    },
    /// The head is a restore of a process a bind short of guest-state
    /// room suspended, its kv gathered: it waits for the room that bind
    /// asks as the bind would ([`Self::BindRoom`]).
    RestoreBindRoom {
        key: EntryKey,
        need: PendingBind,
    },
    /// The head is a bind short of device room for its guest state.
    BindRoom {
        key: EntryKey,
        run: u32,
        pieces: u32,
        singles: u32,
    },
    Release(DevicePageReservation),
    /// Nothing to do this pass, and why (recorded as the pass's end).
    Done(&'static str),
}

pub(super) enum ServeOutcome {
    Served(Arc<Notify>),
    Stale(RsSlotReservation),
}

enum Board {
    Go(DevicePageReservation),
    Replan,
}

/// While a head stays unserved with nothing in flight, its stall dump is
/// said again as often as a process waiting at admission says why
/// ([`super::residency_planner::ADMIT_SAYS_AFTER`]), the drain task looking
/// with no plan pass: a stall that goes on is never silent, and no timer
/// ends it.
pub(super) const STALL_SAYS_AGAIN: std::time::Duration = super::residency_planner::ADMIT_SAYS_AFTER;

/// A count of processes and the first few of them, for a log line.
pub(super) fn some_pids<'a>(pids: impl ExactSizeIterator<Item = &'a ProcessId>) -> String {
    const SHOWN: usize = 4;
    let count = pids.len();
    let shown: Vec<String> = pids.take(SHOWN).map(ToString::to_string).collect();
    format!("{count}{:?}", shown)
}

// Tests that hold the planner to the progress invariant panic where a settled
// pass leaves a head waiting with nothing in flight (`dump_stall`). Per
// thread: a test's passes run on its own thread, and tests run side
// by side.
#[cfg(test)]
thread_local! {
    pub(super) static PROGRESS_STRICT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) const STALL_LIMIT: std::time::Duration = std::time::Duration::from_secs(20);

impl ResidencyPlanner {
    pub fn plan(self: &Arc<Self>) {
        // Idle cache appeared since this planner last looked, or a sweep was
        // asked of it off any runtime: where a tiers row is installed, it
        // sweeps now. Each planner keeps its own count, so another's plan
        // takes nothing of it.
        let appeared = crate::policy::retention::idle_cache_count();
        let fresh = self.idle_cache_seen.swap(appeared, Ordering::AcqRel) != appeared;
        let deferred = self.sweep_deferred.swap(false, Ordering::AcqRel);
        if (fresh || deferred) && crate::policy::retention::tiered() {
            self.sweep_tiers();
        }
        // A grant dropped unspent during the pass gave back room the pass
        // may have read before it came: the pass runs again on the pool as
        // it stands ([`super::grant::RoomReturns`]), so the drop, which
        // cannot plan itself, wakes the head within this step.
        // What a reader held is idle cache again.
        if self.returns.take_reader_ended() {
            self.re_arm_idle_reclaim();
        }
        // Edge-triggered: a wake on the generation the last no-step pass
        // ended on reads what that pass read, and plans nothing new. A
        // stuck head is said once and costs no pass until an event.
        let generation = self.generation();
        tracing::debug!(
            "plan pass settled={}",
            *self.settled_at.lock() == Some(generation)
        );
        if *self.settled_at.lock() == Some(generation) {
            self.stats.skipped_wakes.fetch_add(1, Ordering::Relaxed);
            self.returns
                .wake_cause
                .store(super::grant::WAKE_CALL, Ordering::Release);
            return;
        }
        self.stats.plan_passes.fetch_add(1, Ordering::Relaxed);
        self.pass_landed.store(
            self.stats.fires_landed.load(Ordering::Acquire),
            Ordering::Release,
        );
        let began = crate::rt::Instant::now();
        struct Timed<'a>(&'a super::stats::PlannerStats, crate::rt::Instant);
        impl Drop for Timed<'_> {
            fn drop(&mut self) {
                self.0
                    .pass_took(u64::try_from(self.1.elapsed().as_micros()).unwrap_or(u64::MAX));
            }
        }
        let _timed = Timed(&self.stats, began);
        let cause = self
            .returns
            .wake_cause
            .swap(super::grant::WAKE_CALL, Ordering::AcqRel);
        loop {
            self.returns.planning.store(true, Ordering::Release);
            self.returns.plan_begins();
            self.swap_bound.store(false, Ordering::Release);
            loop {
                let seen = self.returns.epoch();
                self.plan_once();
                if self.returns.epoch() == seen {
                    break;
                }
            }
            self.publish_wants();
            self.returns.planning.store(false, Ordering::Release);
            // Room that came free while the pass ran (its signal woke no one
            // then) and meets what the head lacks now: planned on at once.
            if self.returns.waiters.load(Ordering::Acquire) == 0
                || !(self.returns.freed_since_plan() && self.wants_met_now())
            {
                break;
            }
        }
        // A head left stuck is passed over and the pass planned on for the
        // waiters behind it, until one moves or none is left
        // ([`Self::stuck_head`]); the stall dump then reads the queue's
        // true head.
        let mut passed = false;
        while let Some(stuck) = self.stuck_head() {
            if self.refuse_snapshot(stuck.0) {
                self.plan_once();
                continue;
            }
            self.with_inner(|inner| inner.passed.push(stuck));
            passed = true;
            self.plan_once();
        }
        if passed {
            self.with_inner(|inner| inner.passed.clear());
            self.publish_wants();
        }
        // A force spans the one pass after the stall that set it: one this
        // pass did not take (it ended before its eviction step, or on
        // something in flight) is stale, read later beside evictions and
        // restores in flight.
        self.force_moves.store(false, Ordering::Release);
        // Stuck as it began, its head is said: only where a head was passed
        // over (every head after it found stuck too, or moved) can one be.
        if passed {
            self.dump_stall();
        }
        self.ask_device_again();
        // A waiter served or gone lacks nothing now.
        self.report_short();
        self.say_long_waits(cause);
        // Ended where it began, it took no step: settled until an event.
        let ended = self.generation();
        *self.settled_at.lock() = (ended == generation).then_some(ended);
    }

    /// Passes that built the occupancy map, their total microseconds, and
    /// the quiet waits ([`super::stats::PlannerStats::quiet_waits`]).
    #[must_use]
    pub fn map_census(&self) -> (u64, u64, u64) {
        (
            self.stats.map_passes.load(Ordering::Relaxed),
            self.stats.map_pass_us.load(Ordering::Relaxed),
            self.stats.quiet_waits.load(Ordering::Relaxed),
        )
    }

    /// Wakes skipped on a settled generation, and occupancy maps read from
    /// the cache ([`super::stats::PlannerStats::skipped_wakes`],
    /// [`super::stats::PlannerStats::map_cache_hits`]).
    #[must_use]
    pub fn edge_census(&self) -> (u64, u64) {
        (
            self.stats.skipped_wakes.load(Ordering::Relaxed),
            self.stats.map_cache_hits.load(Ordering::Relaxed),
        )
    }

    /// Settled passes that found a head stuck (each repeat), passes forced
    /// for one, and how long the oldest waiting head has waited (ms): a run
    /// that ends stuck reads so, never clean.
    #[must_use]
    pub fn stuck_census(&self) -> (u64, u64, u64) {
        let oldest = self.with_inner(|inner| {
            inner
                .queue
                .values()
                .filter(|waiter| waiter.is_unmet())
                .map(|waiter| waiter.since.elapsed())
                .max()
                .unwrap_or_default()
        });
        (
            self.stats.stuck_settles.load(Ordering::Relaxed),
            self.stats.forced_passes.load(Ordering::Relaxed),
            u64::try_from(oldest.as_millis()).unwrap_or(u64::MAX),
        )
    }

    /// Every opened chunk, by the live slots it holds and the state of the
    /// processes holding them: `firing` / `running` (resident, not queued,
    /// a fire in flight or none), `queued` / `queued-firing` (resident,
    /// waiting in the queue), `queued-evicted` (evicted, waiting to be
    /// restored, its state still on the device), `parked` (evicted, not
    /// queued), `other` (slots no process is named for: cache, a
    /// checkpoint). Read as `class:slots-bucket=chunks`: opened chunks no
    /// candidate holds are named by whose slots hold them.
    pub(super) fn held_by_state(&self) -> String {
        let (all, class) = self.with_inner(|inner| {
            let queued: std::collections::HashSet<ProcessId> = inner
                .queue
                .values()
                .filter(|waiter| waiter.is_unmet())
                .map(|waiter| waiter.pid)
                .collect();
            let class: std::collections::HashMap<ProcessId, &'static str> = inner
                .procs
                .iter()
                .map(|(pid, proc)| {
                    let resident = proc.state == Residency::Resident;
                    let label = match (queued.contains(pid), resident) {
                        (true, true) if proc.firing() => "queued-firing",
                        (true, true) => "queued",
                        (true, false) => "queued-evicted",
                        (false, true) if proc.firing() => "firing",
                        (false, true) => "running",
                        (false, false) => "parked",
                    };
                    (*pid, label)
                })
                .collect();
            (inner.procs.keys().copied().collect::<Vec<_>>(), class)
        });
        let map = self.occupants(&all);
        let bucket = |slots: u32| match slots {
            0 => "0",
            1 => "1",
            2..=3 => "2-3",
            4..=15 => "4-15",
            16..=63 => "16-63",
            _ => "64+",
        };
        let mut counts: std::collections::BTreeMap<(String, &'static str), u32> =
            std::collections::BTreeMap::new();
        for chunk in &map.held {
            let mut labels: std::collections::BTreeSet<&'static str> = chunk
                .by
                .iter()
                .map(|(pid, _)| class.get(pid).copied().unwrap_or("parked"))
                .collect();
            let named: u32 = chunk.by.iter().map(|&(_, slots)| slots).sum();
            if named < chunk.used {
                labels.insert("other");
            }
            let label = labels.into_iter().collect::<Vec<_>>().join("+");
            *counts.entry((label, bucket(chunk.used))).or_default() += 1;
        }
        counts
            .into_iter()
            .map(|((label, slots), chunks)| format!("{label}:{slots}={chunks}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Whether `pid` is a process this planner holds: a request of its that
    /// came back cancelled was dropped under it, not by its departure.
    #[must_use]
    /// The coded error the planner last handed `pid`, while it is here.
    pub fn handed(&self, pid: ProcessId) -> Option<super::PlannerError> {
        self.with_inner(|inner| inner.handed.get(&pid).copied())
    }

    /// `result`, its error kept as the one handed `pid` where it has a code
    /// ([`super::PlannerError::code`]): the process's result leads with
    /// that code ([`super::lead_result`]) however its text is wrapped on
    /// the way out, a bind's or a fire's, so the client reads by machine a
    /// need that can never fit as its own to shrink.
    pub fn hand<T>(
        &self,
        pid: ProcessId,
        result: Result<T, super::PlannerError>,
    ) -> Result<T, super::PlannerError> {
        if let Err(error) = &result
            && error.code().is_some()
        {
            let error = *error;
            self.with_inner(|inner| inner.handed.insert(pid, error));
        }
        result
    }

    pub fn registered(&self, pid: ProcessId) -> bool {
        self.with_inner(|inner| inner.procs.contains_key(&pid))
    }

    /// Plan passes so far, their total time (us), mean (us) and the power of
    /// two of microseconds 99 of each 100 fell under: the census the field
    /// reads a pass's cost by.
    #[must_use]
    pub fn pass_census(&self) -> (u64, u64, u64, u64) {
        self.stats.pass_census()
    }

    /// A restore head's whole restore placed by the store's takes
    /// ([`super::pool::PoolPort::restore_placement`]): its serve's state
    /// taken first, its pending bind's runs in what they leave. `None` for any other head.
    pub(super) fn head_placement(
        &self,
        head: EntryKey,
        need: &RunNeed,
    ) -> Option<super::pool::RestorePlacement> {
        let state = self.with_inner(|inner| {
            let waiter = inner.queue.get(&head)?;
            matches!(waiter.kind, WaitKind::Restore { .. }).then(|| waiter.rs_need())
        })?;
        // Its state is placed first where it fits: asked in the need too, it
        // was waited for twice, by a head alone on the device. Where it does
        // not, none of it is, and the need asks for it.
        let placed = self.port.rs_fits(self.port.rs_stats().0, state);
        let beside = placed.then(|| self.head_room_within(head, true, false));
        let need = beside.as_ref().and_then(Option::as_ref).unwrap_or(need);
        Some(self.port.restore_placement(need, state))
    }

    /// Whose the device's kv pages and state units are: every process the
    /// planner knows (resident or evicted), idle cache, and the rest no
    /// one here names (state of a process gone, a checkpoint): what the
    /// pool's census names only as "store".
    pub(super) fn store_holders(&self) -> String {
        let (model, engine) = self.port.locus();
        let pids: Vec<(ProcessId, bool)> = self.with_inner(|inner| {
            inner
                .procs
                .iter()
                .map(|(pid, proc)| (*pid, proc.state == Residency::Resident))
                .collect()
        });
        let (mut kv_resident, mut kv_away) = (0u32, 0u32);
        let (mut rs_resident, mut rs_away) = (RsUnits::default(), RsUnits::default());
        for &(pid, resident) in &pids {
            let pages = super::holdings::held_page_count(pid, model, engine);
            let rs = super::holdings::held_rs_units(pid, model, engine);
            if resident {
                kv_resident += pages;
                rs_resident = rs_resident.add(rs);
            } else {
                kv_away += pages;
                rs_away = rs_away.add(rs);
            }
        }
        let kv_out = self.port.device_out();
        let idle = self.port.reclaimable_idle();
        let rs_held = self.port.rs_held();
        let places = crate::store::registry::try_get(model, engine).map(|stores| {
            crate::store::registry::with_kv_lock(&stores.kv, "planner-open-places", |kv| {
                kv.open_places()
            })
        });
        format!(
            "kv: out={kv_out} resident={kv_resident} not_resident={kv_away} idle={idle} \
             unnamed={} fires: {}; state: held=({},{}) resident=({},{}) not_resident=({},{}) unnamed=({},{})",
            kv_out.saturating_sub(kv_resident + kv_away + idle),
            places.unwrap_or_default(),
            rs_held.slots,
            rs_held.pages,
            rs_resident.slots,
            rs_resident.pages,
            rs_away.slots,
            rs_away.pages,
            rs_held.sub(rs_resident.add(rs_away)).slots,
            rs_held.sub(rs_resident.add(rs_away)).pages,
        )
    }

    /// Each wait served this pass past [`super::wait::LONG_WAIT`], with
    /// what woke the pass, so gaps between dispatches are attributed to
    /// the room signal, a poke, the beat or a call.
    fn say_long_waits(&self, cause: u8) {
        let waits = self.with_inner(|inner| std::mem::take(&mut inner.long_waits));
        if waits.is_empty() {
            return;
        }
        let woken_by = match cause {
            super::grant::WAKE_SIGNAL => "room signal",
            super::grant::WAKE_POKE => "poke (a fire landing, a move ending, pages freed)",
            super::grant::WAKE_BEAT => "beat",
            _ => "call (an arrival, a release)",
        };
        let now = (
            self.port.free_chunks(),
            self.port.device_stats().0,
            self.raw_swap_free(),
        );
        for super::wait::LongWait {
            kind,
            lacked,
            wanted: ([want_chunks, want_list, want_swap], [free_then, pages_then]),
            waited,
        } in waits
        {
            let want = |n: u64| {
                if n == u64::MAX {
                    "-".to_owned()
                } else {
                    n.to_string()
                }
            };
            if let Some(count) = self.stats.long_waits.get(usize::from(cause)) {
                count.fetch_add(1, Ordering::Relaxed);
            }
            tracing::info!(
                kind,
                lacked,
                want_chunks = %want(want_chunks),
                want_list = %want(want_list),
                want_swap = %want(want_swap),
                free_chunks_then = free_then,
                free_pages_then = pages_then,
                free_chunks_after_pass = now.0,
                free_pages_after_pass = now.1,
                swap_free_after_pass = now.2,
                waited_ms = waited.as_millis() as u64,
                woken_by,
                "planner: a wait past 100 ms served"
            );
        }
    }

    /// The pass ended with the queue's head unserved and nothing in flight
    /// (no eviction, restore, fire or kill): only an outside event (an
    /// arrival, a departure, room given back, a policy answer) plans again,
    /// and the engine's stall watchdog sees no fire to time. Said once per
    /// head and room change, with what the head asks, the queue, and, for a
    /// head short of whole chunks, the pool's own census and the planner's
    /// map over every process, so a silent scheduler names the head that
    /// holds it.
    pub(super) fn dump_stall(self: &Arc<Self>) {
        let room_changes = self.port.room_changes();
        let gives = self.port.room_gives();
        let stalled = self.with_inner(|inner| {
            let Some((key, waiter)) = inner.unmet_head() else {
                inner.stall_dumped = None;
                return None;
            };
            if waiter.is_snapshot() {
                return None;
            }
            // A grant or a bind's room served and not yet taken is in
            // flight: its waiter takes it and fires (a head passed over for it,
            // [`Self::stuck_head`]).
            if !inner.no_work_in_progress() {
                return None;
            }
            // A process that can fire as it stands gets until the deadline to do so.
            if !inner.stall_expired(waiter) && inner.runnable() {
                return None;
            }
            // Found again: counted each time, said once a head and room
            // (`say` below), and read each time: the pass it forces, then
            // its end ([`Self::end_stall`]), go by passes, not by when it
            // was said.
            self.stats.stuck_settles.fetch_add(1, Ordering::Relaxed);
            let (pid, kind) = (waiter.pid, waiter.kind_name());
            let pids: Vec<ProcessId> = inner.procs.keys().copied().collect();
            // What was recorded as its need, set beside the map.
            let refusal = inner.procs.get(&waiter.pid).map(|proc| {
                let bind = proc.bind_room.map(|need| (need.run, need.pieces));
                format!("bind_room={bind:?}")
            });
            // Its kv pages still to gather: an allocation's need, and a
            // restore's beside its runs.
            let kv_missing = waiter.kv_need().saturating_sub(inner.accum.len() as u32);
            let again = inner
                .stall_dumped
                .is_some_and(|(at, seen, _)| (at, seen) == (key, gives));
            inner.stall_dumped = Some((key, gives, crate::rt::Instant::now()));
            // Said once a stall episode (the head stuck, whatever room moves
            // meanwhile), and again only as a stall that goes on: said on
            // each change of room, it repeats as gathered pages come and go.
            let say = !inner
                .stall_said
                .is_some_and(|(at, said)| at == key && said.elapsed() < STALL_SAYS_AGAIN);
            if say {
                inner.stall_said = Some((key, crate::rt::Instant::now()));
            }
            let (plan, blocked) = inner.plan_fields(key);
            Some((
                key, pid, kind, pids, again, refusal, kv_missing, plan, blocked, say,
            ))
        });
        let Some((key, pid, kind, pids, again, refusal, kv_missing, plan, blocked, say)) = stalled
        else {
            return;
        };
        // A reader's end gives room back and plans again, and so does the
        // device's answer: a wait on it.
        if self.port.readers_hold() || self.port.asking() {
            return;
        }
        // Every tier full with nothing runnable: no step can come, and the
        // lowest in the policy's order fails by name so the others proceed
        // ([`Self::fail_tiers_full`]): never read as a planner bug. Short
        // of that the head waits on the next event.
        if self.with_inner(|inner| {
            inner.truly_wedged()
                && (!inner.host_swap_blocked.is_empty()
                    || inner
                        .last_plan
                        .as_ref()
                        .is_some_and(|end| end.host_short || !end.unhostable.is_empty()))
        }) && !self.waits_on_policy()
            && self.fail_tiers_full(None)
        {
            return;
        }
        // What the head's step takes, read as the map and the step read it.
        let need = self.head_room(key);
        self.stats.stall_dumps.fetch_add(1, Ordering::Relaxed);
        let (free, total) = self.port.device_stats();
        // A head short of kv reads the map at runs of one chunk: what holds
        // the chunks it could take.
        let run = need
            .as_ref()
            .and_then(RunNeed::longest)
            .map_or(1, |(run, _)| run);
        // The candidates the eviction pass reads (nothing is in flight
        // here: every member), so the dump's map is the plan's.
        let pids: Vec<ProcessId> = self
            .victim_set()
            .map(|set| {
                set.candidates(true)
                    .into_iter()
                    .map(|(pid, _)| pid)
                    .collect()
            })
            .unwrap_or(pids);
        let mut map = self.occupants(&pids);
        // The moves the whole need takes, every length laid together (the
        // map's own line reads one run of the longest length alone), a
        // restore's own takes placed first by the store's takes, as the
        // eviction plan reads it ([`Self::head_placement`]).
        let placement = need
            .as_ref()
            .and_then(|need| self.head_placement(key, need));
        if let Some(placement) = &placement {
            placement.lay(&mut map);
        }
        let short = match (&placement, &need) {
            (Some(placement), _) => Some(placement.short.clone()),
            (None, need) => need.clone(),
        };
        let need_moves = short
            .as_ref()
            .map(|short| map.cheapest_need(short).map(|pids| pids.len()));
        let held_by = self.held_by_state();
        let store = self.store_holders();
        let (map, census) = (map.explain(run), self.port.chunk_census(run));
        // Every head queued fits the pool alone (one past it is refused at
        // its ask): unserved with nothing in flight, the planner found no
        // step for room that is there, which is its bug, never a wait.
        if say {
            tracing::error!(
                ?key,
                %pid,
                kind,
                need = ?need,
                short = ?short,
                own_opened = ?placement.as_ref().map(|placement| placement.opened.len()),
                kv_missing,
                kv_chunks = kv_missing.div_ceil(self.port.chunks_as_pages(1).max(1)),
                again,
                refusal = %refusal.unwrap_or_default(),
                ?need_moves,
                %plan,
                %blocked,
                passes = ?self.pass_census(),
                skipped_wakes = self.stats.skipped_wakes.load(Ordering::Relaxed),
                map_cache_hits = self.stats.map_cache_hits.load(Ordering::Relaxed),
                swap = ?self.swap_stats(),
                %held_by,
                %store,
                free_runs = ?need.as_ref().map(|need| {
                    need.entries()
                        .iter()
                        .map(|&(run, _)| (run, self.port.guest_free_runs(run)))
                        .collect::<Vec<_>>()
                }),
                device = ?(free, total),
                queue = %self.debug_queue(),
                %map,
                pool = %census,
                "planner: the queue's head fits the pool alone and is unserved with nothing in \
                 flight (a planner bug: no step found)"
            );
        }
        // The progress invariant: a settled pass leaves every waiting head
        // served or something in flight that moves the generation. Broken,
        // tests fail by name; served, the next pass plans the head's need
        // as if its placement did not stand, and never waits.
        #[cfg(test)]
        if PROGRESS_STRICT.with(std::cell::Cell::get) {
            panic!(
                "progress invariant: head {key:?} ({kind}, pid {pid}) waits with nothing in \
                 flight; need {need:?}, short {short:?}, need_moves {need_moves:?}, placement \
                 {placement:?}, plan {plan}"
            );
        }
        // A victim whose move found the tier below full waits for the pool
        // to move, and with nothing in flight nothing moves it: it goes
        // again in the forced pass (kept out, with nothing else moving, the
        // finisher's room goes unserved). Lifted once a stall, as the stall
        // is said. One whose move found nothing to move finds nothing again
        // on the same pool: it stays out.
        // Forced once on a room: the forced pass's own refused take gives
        // its room back, and read by the room's gives alone that would be a
        // new stall, forced again at once, a core burned. Room freed or a
        // fire landed forces it again.
        let room = (
            key,
            self.port.free_chunks(),
            self.stats.fires_landed.load(Ordering::Acquire),
        );
        let forced_here = self.with_inner(|inner| {
            let again = inner.stall_forced == Some(room);
            inner.stall_forced = Some(room);
            again
        });
        if forced_here {
            self.end_stall(key, pid, kv_missing, room_changes);
            return;
        }
        self.with_inner(|inner| {
            inner.host_swap_blocked.clear();
            if inner.prepare_blocked.is_empty() {
                inner.blocked_at = None;
            }
        });
        self.force_moves.store(true, Ordering::Release);
        self.events.fetch_add(1, Ordering::AcqRel);
        if let Some(notify) = self.returns.drain.get() {
            notify.notify_one();
        }
    }

    /// Ends the head when its stall expires. A sole holder's idle room goes first.
    fn end_stall(
        self: &Arc<Self>,
        key: EntryKey,
        pid: ProcessId,
        kv_missing: u32,
        room_changes: u64,
    ) {
        let expired = self.with_inner(|inner| {
            inner
                .queue
                .get(&key)
                .is_some_and(|head| inner.stall_expired(head))
        });
        let short = IdleShort {
            kv_pages: kv_missing.max(self.port.chunks_as_pages(1)).max(1),
            rs: true,
            chunks: 0,
        };
        let (model, engine) = self.port.locus();
        let holds = super::holdings::held_page_count(pid, model, engine) > 0
            || !super::holdings::held_rs_units(pid, model, engine).is_zero();
        if !expired && (!holds || !self.alone_on_device(pid)) {
            return;
        }
        // Pages on their way back are no room yet: whatever brings them wakes
        // the planner, and here nothing is in flight to bring any.
        if self.reclaim_idle_once(short) == IdleOutcome::Freed {
            self.poke();
            return;
        }
        if !expired {
            return;
        }
        if let Ok(lane) = crate::scheduler::scheduler_handle(self.locus().1) {
            if crate::rt::has_runtime() && !self.returns.memory_read.swap(true, Ordering::AcqRel) {
                let planner = Arc::clone(self);
                crate::rt::spawn(async move {
                    let (send, receive) = tokio::sync::oneshot::channel();
                    let read = lane.pool(crate::scheduler::worker::PoolOp::ReadMemory(send));
                    let busy = read.await.is_ok() && matches!(receive.await, Ok(true));
                    if !busy && !lane.registration_busy(STALL_LIMIT) {
                        planner.finish_stall(key, pid, room_changes);
                    }
                    planner.returns.memory_read.store(false, Ordering::Release);
                });
            }
            return;
        }
        self.finish_stall(key, pid, room_changes);
    }

    fn finish_stall(self: &Arc<Self>, key: EntryKey, pid: ProcessId, room_changes: u64) {
        let (free, total) = self.port.device_stats();
        let (rs_free, rs_total) = self.port.rs_stats();
        let (need, rs) = self
            .with_inner(|inner| {
                inner
                    .queue
                    .get(&key)
                    .map(|waiter| (waiter.kv_need(), waiter.rs_need()))
            })
            .unwrap_or_default();
        // Others to wait for are named only where there are any, or where
        // another program may let go of the device's memory.
        let alone = self.with_inner(|inner| {
            (inner.procs.iter()).all(|(&other, proc)| other == pid || proc.holder)
        });
        let cause = if alone && !self.port.device_refuses() {
            super::StarveCause::AloneNoRoom
        } else {
            super::StarveCause::CannotFreeRoom
        };
        let starved = super::PlannerError::Starved {
            need,
            free,
            total,
            cause,
            state: (!rs_free.covers(rs)).then_some((rs, rs_free, rs_total)),
        };
        // Told that it never fits only where it is past all the pool holds.
        let error = self.never_fits(key).unwrap_or(starved);
        if self.port.room_changes() != room_changes {
            self.poke();
            return;
        }
        if !self.end_process(pid, error, Some(key)) {
            return;
        }
        tracing::warn!(
            %pid,
            ?cause,
            need,
            %rs,
            free,
            total,
            %rs_free,
            "planner: the head waited past the stall limit with nothing in flight and no \
             step: it fails by name, never left waiting"
        );
    }

    /// Cache let go (0) or pages packed (1) once for head `key`, short of whole
    /// chunks: counted until it is served, in this pass or a later one.
    fn note_made(&self, key: EntryKey, what: usize) {
        let mut made = self.made.lock();
        if made.0 != Some(key) {
            *made = (Some(key), [0; 2]);
        }
        made.1[what] += 1;
    }

    /// Says that head `key` has its whole chunks by cache let go and pages
    /// packed for it.
    fn say_made_room(&self, key: EntryKey) {
        let [dropped, packed] = {
            let mut made = self.made.lock();
            if made.0 != Some(key) {
                return;
            }
            std::mem::take(&mut *made).1
        };
        let waiter = self.with_inner(|inner| {
            let waiter = inner.queue.get(&key)?;
            Some((waiter.pid, waiter.kind_name()))
        });
        if let Some((pid, kind)) = waiter {
            tracing::info!(
                %pid,
                kind,
                dropped,
                packed,
                "planner: whole chunks made for a waiting head: idle cache let go, pages packed"
            );
        }
    }

    /// The whole chunks an ask of `chunks` is short of: one at least, where
    /// those free lie in no run it takes.
    fn chunks_short(&self, chunks: u32) -> u32 {
        chunks.saturating_sub(self.port.free_chunks()).max(1)
    }

    /// One pass over the queue's heads. Heads passed over this pass
    /// ([`Self::stuck_head`]) stay passed until [`Self::plan`] clears them.
    pub(super) fn plan_once(self: &Arc<Self>) {
        self.plan_heads();
    }

    /// The queue's head left stuck as a pass settles: no move named for it,
    /// nothing in flight, no grant served and not yet taken. [`Self::plan`]
    /// passes such a head over for the rest of the pass and plans the next
    /// waiter, so one behind it that can go does (a decoder's page served
    /// from pages free, a restore whose room below the head's moves need);
    /// each heads the next pass again, planned first on whatever came back.
    /// Held at the stuck head, nothing would move and nothing come that
    /// could move it (a bind short of chunks only a full disk could empty,
    /// decoders behind it that free pages would serve, nothing in flight).
    /// Read once a pass where the stall dump read its head before: a firing
    /// fleet's pass pays nothing more.
    pub(super) fn stuck_head(&self) -> Option<(EntryKey, ProcessId)> {
        self.with_inner(|inner| {
            let Some((key, waiter)) = inner.unmet_head() else {
                // No head at all (none passed over): none to say again.
                if inner.passed.is_empty() {
                    inner.stall_dumped = None;
                }
                return None;
            };
            let pid = waiter.pid;
            (inner.nothing_in_flight() && !inner.queue.values().any(Waiter::untaken))
                .then_some((key, pid))
        })
    }

    fn plan_heads(self: &Arc<Self>) {
        if self.pause_due.swap(false, Ordering::AcqRel) {
            self.pause_held();
        }
        self.reseat_released();
        // The head restore whose pending bind's room was seen free this
        // pass: what it asks past its kv stands.
        let mut room_stood: Option<EntryKey> = None;
        loop {
            // Each step reads the head's need afresh (the cache spans one
            // step's reads: its own, the map's, the eviction's).
            *self.need_cache.lock() = None;
            let (rs_free, _) = self.port.rs_stats();
            // What the device has free past the pages the head gathered:
            // room a restore may take.
            let step = self.with_inner(|inner| {
                let Some((key, waiter)) = inner.unmet_head() else {
                    if inner.accum.len() > 0 && inner.queue.is_empty() {
                        let stranded = std::mem::take(&mut inner.accum);
                        return Step::Release(stranded);
                    }
                    return Step::Done("no unmet head");
                };
                if let WaitKind::BindRoom {
                    run,
                    pieces,
                    singles,
                    ..
                } = waiter.kind
                {
                    return Step::BindRoom {
                        key,
                        run,
                        pieces,
                        singles,
                    };
                }
                let is_restore = matches!(waiter.kind, WaitKind::Restore { .. });
                // Pages gathered past what a restore head needs were gathered
                // for another head (one a restore went ahead of): held while
                // this one waits, they spend the state budget its runs need
                // (opened chunks held by no candidate, nothing parked,
                // nothing in flight). They go back. An
                // allocation's surplus stays: a burst serves several from it.
                // Not while a head this pass passed over holds them: given
                // back, they would be gathered again for it on the next
                // pass, and given back again, a pass that never settles.
                if is_restore
                    && inner.passed.is_empty()
                    && inner.accum.len() as u32 > waiter.kv_need()
                {
                    let spare = inner.accum.len() as u32 - waiter.kv_need();
                    return Step::Release(inner.accum.donate(spare));
                }
                let pid = waiter.pid;
                let demand = match &waiter.kind {
                    WaitKind::Allocation { demand, .. } => Some(*demand),
                    WaitKind::Restore { .. } | WaitKind::BindRoom { .. } => None,
                };
                let missing = waiter.kv_need().saturating_sub(inner.accum.len() as u32);
                if missing > 0 {
                    return Step::Absorb {
                        count: missing,
                        queued: inner.burst_shortfall(),
                        fund_by_eviction: !is_restore || inner.nothing_in_flight(),
                    };
                }
                // rs slots are taken whole when the head is served; a short
                // pool is funded as paged pages are, by suspending holders.
                let need = waiter.rs_need();
                let chunks = self.port.rs_short_chunks(need);
                if !rs_free.covers(need) || chunks > 0 {
                    return Step::ShortRs {
                        pages: self.port.rs_as_pages(need.sub(rs_free))
                            .max(self.port.chunks_as_pages(chunks)),
                        fund_by_eviction: !is_restore || inner.nothing_in_flight(),
                        surplus: (inner.accum.len() as u32).saturating_sub(waiter.kv_need()),
                    };
                }
                match demand {
                    Some(demand) if !demand.rs.is_zero() => Step::ServeAllocation { key, demand },
                    Some(_) => Step::ServeAllocationBurst {
                        extra: inner.burst_shortfall(),
                    },
                    None => match inner.procs.get(&pid).and_then(|proc| proc.bind_room) {
                        // Another restored for its bind and not yet fired
                        // ([`Inner::bind_restoring`]): its bind goes first,
                        // served or funded as a bind is, and with none
                        // waiting the planner waits for it to fire. Funding
                        // this restore instead moved every resident for a
                        // restore the planner would not serve, and the
                        // restored one's bind waited behind it for good.
                        Some(need)
                            if inner
                                .bind_restoring
                                .is_some_and(|restoring| restoring != pid)
                                && !inner.bind_restoring_released() =>
                        {
                            let restoring = inner.bind_restoring;
                            inner
                                .queue
                                .iter()
                                .find_map(|(key, waiter)| match waiter.kind {
                                    WaitKind::BindRoom {
                                        run,
                                        pieces,
                                        singles,
                                        served: false,
                                        withdrawn: false,
                                        ..
                                    } if Some(waiter.pid) == restoring => Some(Step::BindRoom {
                                        key: *key,
                                        run,
                                        pieces,
                                        singles,
                                    }),
                                    _ => None,
                                })
                                .unwrap_or_else(|| {
                                    // Its bind served and not yet taken: the
                                    // hand-off is under way, no wait on a
                                    // fire. Withdrawn (evicted again): it
                                    // holds this head no longer.
                                    let bind = inner.queue.values().find_map(|waiter| match waiter.kind {
                                        WaitKind::BindRoom { served, withdrawn, .. }
                                            if Some(waiter.pid) == restoring && waiter.is_unmet() =>
                                        {
                                            Some((served, withdrawn))
                                        }
                                        _ => None,
                                    });
                                    match bind {
                                        Some((true, _)) => {
                                            Step::Done("the restored one's bind is served and not yet taken")
                                        }
                                        Some((_, true)) => Step::RestoreBindRoom { key, need },
                                        // Nothing in flight to fire it: its
                                        // room is planned, never waited on.
                                        _ if inner.nothing_in_flight() => {
                                            Step::RestoreBindRoom { key, need }
                                        }
                                        _ => Step::Done("waits for the restored one's bind to fire"),
                                    }
                                })
                        }
                        // Its whole need: the room its bind asks too.
                        Some(need) if room_stood != Some(key) => {
                            Step::RestoreBindRoom { key, need }
                        }
                        // Its kv gathered (the step before), its rs and its
                        // bind's runs standing: it goes, fires in flight or
                        // none, every one it holds at once.
                        _ => {
                            inner.completion_credit = inner.completion_credit.saturating_sub(1);
                            Step::ServeRestore { key, pid }
                        }
                    },
                }
            });
            let fund_by_eviction = match step {
                // Every pass that stops says where, for the stall line.
                Step::Done(ended) => {
                    self.plan_stopped(ended);
                    return;
                }
                Step::BindRoom {
                    key,
                    run,
                    pieces,
                    singles,
                } => {
                    // Its runs stand free, and its single chunks beside
                    // them: the bind takes them, unless the capacity gate
                    // holds its fresh state. Served there, its take was
                    // held, it asked again and was served at once, a spin
                    // in one step: it waits for the gate, which moves as
                    // those ahead of it finish.
                    if !self.bind_refused_here(key, run)
                        && self.port.guest_room_free(run, pieces)
                        && (singles == 0
                            || self.port.guest_room_free(
                                1,
                                run.saturating_mul(pieces).saturating_add(singles),
                            ))
                    {
                        self.say_made_room(key);
                        self.serve_bind_room(key);
                        continue;
                    }
                    // Idle cache first, one set or a sweep, and it looks
                    // again in what that left; then residents are moved for
                    // it by the planner's victim choice, as for an
                    // allocation: a bind is new demand, not a restore, and
                    // it is funded whether or not the fleet has stalled (a
                    // fleet that keeps decoding never stalls, and the bind
                    // waited behind it for good).
                    // A page held in each of many chunks keeps them all from
                    // it, however much cache goes from beside: laid together
                    // first, where the shard packs, as for state.
                    if self.port.pack_kv() > 0 {
                        self.note_made(key, 1);
                        continue;
                    }
                    let chunks =
                        self.chunks_short(run.saturating_mul(pieces).saturating_add(singles));
                    let asks = self.idle_for_chunks(chunks, run.saturating_mul(pieces), false);
                    let reclaimed = asks.map_or(IdleOutcome::Nothing, |kv_pages| {
                        self.reclaim_idle_once(IdleShort {
                            kv_pages,
                            rs: true,
                            chunks,
                        })
                    });
                    match reclaimed {
                        IdleOutcome::Freed => {
                            self.note_made(key, 0);
                            continue;
                        }
                        IdleOutcome::Returning => {
                            self.plan_stopped(
                                "bind room: reclaimed pages return as their fires retire",
                            );
                            return;
                        }
                        IdleOutcome::Nothing => {}
                    }
                    true
                }
                Step::RestoreBindRoom { key, need } => {
                    // As the bind it suspended for waits: served once the
                    // runs stand free past its gathered kv, else idle cache
                    // first, then, the fleet stalled, a resident parked
                    // for it by the planner's victim choice.
                    // One such restore at a time ([`Inner::bind_restoring`]).
                    let (pid, other_restoring) = self.with_inner(|inner| {
                        let pid = inner.queue.get(&key).map(|waiter| waiter.pid);
                        (
                            pid,
                            inner
                                .bind_restoring
                                .is_some_and(|restoring| Some(restoring) != pid)
                                && !inner.bind_restoring_released(),
                        )
                    });
                    debug_assert!(
                        !other_restoring,
                        "selected only with no other restoring that can still fire"
                    );
                    // Sent once its serve's state and the bind's runs stand
                    // together ([`super::pool::PoolPort::restore_placement`]).
                    let whole = self.head_room(key).unwrap_or_else(|| need.runs());
                    if pid.is_some_and(|pid| {
                        self.head_placement(key, &whole)
                            .is_some_and(|placement| placement.stands())
                            || self.take_send_regardless(pid)
                    }) {
                        self.say_made_room(key);
                        self.plan_stopped("bind-suspended restore sent: its placement stands");
                        room_stood = Some(key);
                        continue;
                    }
                    // A page held in each of many chunks keeps them all from
                    // it, however much cache goes from beside: laid together
                    // first, where the shard packs, as for state.
                    if self.port.pack_kv() > 0 {
                        self.note_made(key, 1);
                        continue;
                    }
                    let chunks = self.chunks_short(
                        need.run
                            .saturating_mul(need.pieces)
                            .saturating_add(need.singles),
                    );
                    let asks =
                        self.idle_for_chunks(chunks, need.run.saturating_mul(need.pieces), true);
                    let reclaimed = asks.map_or(IdleOutcome::Nothing, |kv_pages| {
                        self.reclaim_idle_once(IdleShort {
                            kv_pages,
                            rs: true,
                            chunks,
                        })
                    });
                    match reclaimed {
                        IdleOutcome::Freed => {
                            self.note_made(key, 0);
                            continue;
                        }
                        IdleOutcome::Returning => {
                            self.plan_stopped("bind-suspended restore: reclaimed pages return as their fires retire");
                            return;
                        }
                        IdleOutcome::Nothing => {}
                    }
                    // Funded once nothing in flight can free room
                    // ([`Inner::nothing_in_flight`]).
                    if !self.with_inner(|inner| inner.nothing_in_flight()) {
                        self.plan_stopped(
                            "bind-suspended restore: something in flight, not funded",
                        );
                        return;
                    }
                    true
                }
                Step::Release(stranded) => {
                    // Back to the pool; the head is planned on what came back.
                    drop(stranded);
                    continue;
                }
                Step::Absorb {
                    count,
                    queued,
                    fund_by_eviction,
                } => {
                    if self.absorb_free(count) {
                        continue;
                    }
                    // Idle cache is dropped, lowest key first.
                    // For the allocations behind the head too: one pass
                    // reclaims for a fleet that asked together.
                    let short = IdleShort {
                        kv_pages: count.max(queued),
                        rs: false,
                        chunks: 0,
                    };
                    match self.reclaim_idle_once(short) {
                        IdleOutcome::Freed => {
                            continue;
                        }
                        IdleOutcome::Returning => {
                            self.plan_stopped(
                                "short of kv: reclaimed pages return as their fires retire",
                            );
                            return;
                        }
                        IdleOutcome::Nothing => {}
                    }
                    fund_by_eviction
                }
                Step::ShortRs {
                    pages: as_pages,
                    fund_by_eviction,
                    surplus,
                } => {
                    // On a shared pool the pages gathered for an earlier head
                    // (one that left, or a restart's) hold chunks this head's
                    // state could take: they go back before anything moves.
                    // Kept, they starved every replay of a restarted process
                    // of the state slot its lanes asked for.
                    if surplus > 0
                        && as_pages > 0
                        && self.with_inner(|inner| inner.passed.is_empty())
                    {
                        let spare = self.with_inner(|inner| {
                            let keep = inner.unmet_head().map_or(0, |(_, head)| head.kv_need());
                            let spare = (inner.accum.len() as u32).saturating_sub(keep);
                            inner.accum.donate(spare)
                        });
                        if spare.len() > 0 {
                            drop(spare);
                            continue;
                        }
                    }
                    // State takes whole chunks, and kv pages of requests gone
                    // leave holes between those that stay: the shard packs
                    // them for the state it places, so the count does first,
                    // before anything moves or waits.
                    if as_pages > 0 && self.port.pack_kv() > 0 {
                        continue;
                    }
                    let short = IdleShort {
                        kv_pages: as_pages,
                        rs: true,
                        chunks: 0,
                    };
                    match self.reclaim_idle_once(short) {
                        IdleOutcome::Freed => {
                            continue;
                        }
                        IdleOutcome::Returning => {
                            self.plan_stopped(
                                "short of state: reclaimed pages return as their fires retire",
                            );
                            return;
                        }
                        IdleOutcome::Nothing => {}
                    }
                    if self.reclaim_head_sharing() {
                        continue;
                    }
                    fund_by_eviction
                }
                Step::ServeAllocation { key, demand } => {
                    let Some(rs) = self.reserve_rs_slots(demand.rs) else {
                        continue;
                    };
                    let outcome = self.with_inner(|inner| {
                        match inner.unmet_head() {
                            Some((head, _)) if head == key => {}
                            _ => return ServeOutcome::Stale(rs),
                        }
                        if (inner.accum.len() as u32) < demand.kv_pages {
                            return ServeOutcome::Stale(rs);
                        }
                        let kv = inner.accum.donate(demand.kv_pages);
                        let waiter = inner.queue.get_mut(&key).expect("head exists");
                        let WaitKind::Allocation {
                            outcome, notify, ..
                        } = &mut waiter.kind
                        else {
                            unreachable!("ServeAllocation only targets allocation entries");
                        };
                        debug_assert!(outcome.is_none(), "unserved head carries no outcome");
                        *outcome = Some(Ok(AllocationGrant::new(kv, rs)));
                        ServeOutcome::Served(notify.clone())
                    });
                    match outcome {
                        ServeOutcome::Served(notify) => {
                            self.stats.serves.fetch_add(1, Ordering::Relaxed);
                            notify.notify_waiters();
                            continue;
                        }
                        ServeOutcome::Stale(rs) => {
                            drop(rs);
                            continue;
                        }
                    }
                }
                Step::ServeAllocationBurst { extra } => {
                    if extra > 0 {
                        self.absorb_free(extra);
                    }
                    let wake = self.with_inner(|inner| inner.serve_burst());
                    if !wake.is_empty() {
                        self.stats
                            .serves
                            .fetch_add(wake.len() as u64, Ordering::Relaxed);
                    }
                    for (key, pages, notify) in wake {
                        tracing::debug!("serve key={:?} kv={:?}", key, pages);
                        notify.notify_waiters();
                    }
                    continue;
                }
                Step::ServeRestore { key, pid } => {
                    let (model, engine) = self.port.locus();
                    let need = Demand {
                        kv_pages: swapped_page_count(pid, model, engine),
                        rs: swapped_rs_units(pid, model, engine),
                    };
                    let stale = self.with_inner(|inner| match inner.queue.get_mut(&key) {
                        Some(Waiter {
                            kind: WaitKind::Restore { demand },
                            ..
                        }) if *demand != need => {
                            *demand = need;
                            true
                        }
                        _ => false,
                    });
                    if stale {
                        continue;
                    }
                    let Some(slots) = self.reserve_rs_slots(need.rs) else {
                        continue;
                    };
                    let boarded = self.with_inner(|inner| {
                        match inner.unmet_head() {
                            Some((head, _)) if head == key => {}
                            _ => return Board::Replan,
                        }
                        if (inner.accum.len() as u32) < need.kv_pages {
                            return Board::Replan;
                        }
                        // Suspended for a bind: the one restored at a time.
                        if inner
                            .procs
                            .get(&pid)
                            .is_some_and(|proc| proc.bind_room.is_some())
                        {
                            inner.bind_restoring = Some(pid);
                        }
                        let Some(proc) = inner.procs.get_mut(&pid) else {
                            inner.queue.remove(&key);
                            return Board::Replan;
                        };
                        if proc.state != Residency::Evicted {
                            return Board::Replan;
                        }
                        // Held below the policy's floor: never restored, on
                        // any path, forced or not, until the policy lifts it
                        // (its restore is queued again then).
                        if proc.held {
                            inner.queue.remove(&key);
                            return Board::Replan;
                        }
                        // Restored past the head it was evicted for, that
                        // head passed over: no victim for it until that head
                        // arrives ([`Inner::arrived`]). Moved for it again
                        // once it fired, it would go round with a head no
                        // move forms runs for, restored past it and moved
                        // back.
                        if let Some(head) = proc
                            .evicted_for
                            .filter(|head| inner.passed.iter().any(|&(_, passed)| passed == *head))
                            && !proc.restored_past.contains(&head)
                        {
                            proc.restored_past.push(head);
                        }
                        let proc = inner.procs.get_mut(&pid).expect("read above");
                        proc.state = Residency::Restoring;
                        if let Some(waiter) = inner.queue.remove(&key) {
                            let waited = waiter.since.elapsed();
                            if waited > super::wait::LONG_WAIT {
                                inner.long_waits.push(super::wait::LongWait {
                                    kind: "restore",
                                    lacked: waiter.lacked,
                                    wanted: waiter.wanted,
                                    waited,
                                });
                            }
                        }
                        Board::Go(inner.accum.donate(need.kv_pages))
                    });
                    match boarded {
                        Board::Go(pages) => {
                            // What held it for the head it was moved for, as
                            // that head stood when it went (the hold's terms,
                            // [`super::inner::Inner::unmet_head`]).
                            let held_for = tracing::enabled!(tracing::Level::DEBUG)
                                .then(|| {
                                    self.with_inner(|inner| {
                                        let head = inner.procs.get(&pid)?.evicted_for?;
                                        let queued = inner.queue.values().any(|waiter| waiter.pid == head);
                                        let state = inner.procs.get(&head).map(|proc| {
                                            format!(
                                                "{:?} unfired={} idle={} bind_waiting={} in_request={}",
                                                proc.state,
                                                proc.unfired,
                                                proc.idle,
                                                proc.bind_waiting,
                                                super::inner::Inner::in_request(proc)
                                            )
                                        });
                                        Some(format!(
                                            "head {head} queued={queued} passed={} {state:?}",
                                            inner.passed.iter().any(|&(_, passed)| passed == head)
                                        ))
                                    })
                                })
                                .flatten();
                            tracing::debug!(%pid, ?held_for, "planner: a restore sent");
                            // Said as the pass's end for this head: a restore
                            // refused and queued again showed "ended=none".
                            self.plan_ended(key, "restore sent", false, &[]);
                            exec::spawn_restore(self.clone(), pid, pages, slots);
                            continue;
                        }
                        Board::Replan => {
                            drop(slots);
                            continue;
                        }
                    }
                }
            };
            if fund_by_eviction {
                self.plan_eviction();
            } else {
                self.plan_stopped("restore short of kv: something in flight, not funded");
            }
            return;
        }
    }
}
