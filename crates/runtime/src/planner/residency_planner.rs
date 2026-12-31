use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use tokio::sync::Notify;

use crate::store::rs::RsUnits;

use super::departure::Departure;
use super::grant::{
    AllocationGrant, Demand, DevicePageReservation, RoomReturns, RsSlotReservation,
};
use super::holdings::{held_page_count, held_rs_units};
use super::inner::Inner;
use super::pool::{PoolPort, RunNeed};
use super::proc::{Proc, Residency};
use super::rank::Rank;
use super::reclaim::Reclaim;
use super::short::{Shortfall, Sink};
use super::stats::PlannerStats;
use super::wait::{EntryKey, WaitKind, Waiter};
use super::{ProcessId, exec};

/// The fixed state sets a working set holds, resting or running
/// (`state-chunk` decision 4). The copy-on-write set a lane's write takes
/// while a fork or snapshot still reads the first is no part of it: the
/// fire that writes it asks for it with the rest of its demand, and once
/// held it counts against the seats ([`ResidencyPlanner::state_seats`]).
pub(super) const FIXED_SETS_PER_WORKING_SET: u32 = 1;

pub struct ResidencyPlanner {
    pub(super) inner: parking_lot::Mutex<Inner>,
    /// The processes whose held fires were taken back
    /// ([`Self::take_back_a_held_fire`]).
    pub(super) took_back: parking_lot::Mutex<super::in_flight::TookBack>,
    /// The head's need read this pass ([`Self::head_room`]), by the pass,
    /// the head and the pages gathered: the step, the map, the wants and
    /// the stall line read it once a pass, not once each.
    #[allow(clippy::type_complexity)]
    pub(super) need_cache: parking_lot::Mutex<Option<(u64, EntryKey, u32, Option<RunNeed>)>>,
    /// Events that can change a pass's answer the pool's own counts do not
    /// show: an arrival, a departure, a landing, a policy answer, each a
    /// poke ([`Self::poke`]). Part of [`Self::generation`].
    pub(super) events: AtomicU64,
    /// The last pass settled with a waiting head and nothing in flight
    /// (the progress invariant broken, [`Self::dump_stall`]): the next
    /// pass plans the head's need as if its placement did not stand, in
    /// chunks only moves empty, never a wait.
    pub(super) force_moves: AtomicBool,
    /// [`Inner::moves_ended`] as the running pass began: a wait it chose on
    /// something in flight is no quiet wait where one ended meanwhile.
    pub(super) pass_moved: AtomicU64,
    /// The generation the last pass ended on where it took no step (it
    /// ended where it began): a wake on that generation plans nothing new,
    /// and is skipped, counted ([`super::stats::PlannerStats::skipped_wakes`]).
    pub(super) settled_at: parking_lot::Mutex<Option<u64>>,
    /// The occupancy map last built, by the generation and the candidates
    /// it was built for: the same pool and candidates read the same map.
    pub(super) map_cache: parking_lot::Mutex<Option<(u64, Vec<ProcessId>, super::pool::ChunkMap)>>,
    /// The last restriction read of it, by generation and candidates: a
    /// list read again in the same generation is no new restriction.
    pub(super) restricted_cache:
        parking_lot::Mutex<Option<(u64, Vec<ProcessId>, super::pool::ChunkMap)>>,
    pub(super) pause_due: AtomicBool,
    pub(super) nonresident: AtomicUsize,
    /// Room grants give back as they drop, the queue's length and the drain
    /// task's wake: shared with every reservation handed out.
    pub(super) returns: Arc<RoomReturns>,
    /// The runtime the planner was made on: where a tiers sweep asked from
    /// off it (the policy port's thread) runs.
    runtime: Option<tokio::runtime::Handle>,
    /// A tiers sweep asked of this planner off any runtime, made off one
    /// too: its next plan, on a runtime, runs it.
    pub(super) sweep_deferred: AtomicBool,
    /// How many times idle cache had appeared ([`retention::idle_cache_count`])
    /// when this planner last swept for it: each planner sweeps for what
    /// appeared since its own last look, whichever planned first.
    ///
    /// [`retention::idle_cache_count`]: crate::policy::retention::idle_cache_count
    pub(super) idle_cache_seen: std::sync::atomic::AtomicU64,
    idle_reclaim_exhausted: std::sync::atomic::AtomicBool,
    /// How often idle cache was let go and pages packed for the head they
    /// name, short of whole chunks ([`Self::note_made`]).
    pub(super) made: parking_lot::Mutex<(Option<EntryKey>, [u32; 2])>,
    /// One reclaim at a time: one under way on another thread is not idle
    /// cache found out.
    idle_reclaim: parking_lot::Mutex<()>,
    /// What had landed (fires, evictions, restores) when the pages gathered
    /// for the heads were last packed again ([`Self::repack_gathered`]).
    pub(super) repacked_at: AtomicU64,
    /// The last eviction pass found no swap room for a victim: the head
    /// waits on swap slots coming free ([`Self::publish_wants`]).
    pub(super) swap_bound: AtomicBool,
    pub(super) port: Arc<dyn PoolPort>,
    pub(super) stats: PlannerStats,
    /// Held while an uncontended claim reads the rings' free room, weighs it
    /// against the seated lanes' growth and takes its grant, so prompts seated
    /// at once each see the others' pages gone.
    pub(super) seating: parking_lot::Mutex<()>,
    /// Told when the state pool may seat another: a process left or was
    /// paused, the schedule changed, a set was let go, or the pool backed
    /// more slots.
    seat_room: Notify,
    /// What its waiters lack that only the policy can free.
    pub(super) short: parking_lot::Mutex<Shortfall>,
    /// Where that is said (`pressure::raise`, for this planner's engine).
    sink: Sink,
}

/// How long a process waits at admission before it says why, and again
/// after each such span: what a stall at the gates is read from.
pub(super) const ADMIT_SAYS_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// Waits on `wait` for [`ADMIT_SAYS_AFTER`] at most: `false` once that
/// passed, for the caller to say why it waits and look again. With no
/// timer to wait on (a future polled outside a runtime), waits it out.
async fn waits_said(wait: impl std::future::Future<Output = ()>) -> bool {
    if tokio::runtime::Handle::try_current().is_err() {
        wait.await;
        return true;
    }
    crate::rt::time::timeout(ADMIT_SAYS_AFTER, wait)
        .await
        .is_ok()
}

impl ResidencyPlanner {
    pub fn new(port: Arc<dyn PoolPort>) -> Self {
        let sink = super::short::sink(port.locus().1);
        // Device room coming free on any path (a release, a fire's epoch
        // retiring, a sequence ending, an eviction's pages let go) wakes the
        // planner as a dropped grant does: lock-free, never planning in the
        // release itself.
        let returns: Arc<RoomReturns> = Arc::default();
        let signal = Arc::clone(&returns);
        returns.want_nothing();
        port.set_room_signal(crate::store::slots::RoomSignal(Arc::new(move |count| {
            signal.slots_freed(count);
        })));
        Self {
            inner: parking_lot::Mutex::new(Inner::default()),
            took_back: parking_lot::Mutex::default(),
            need_cache: parking_lot::Mutex::new(None),
            events: AtomicU64::new(0),
            force_moves: AtomicBool::new(false),
            pass_moved: AtomicU64::new(0),
            settled_at: parking_lot::Mutex::new(None),
            map_cache: parking_lot::Mutex::new(None),
            restricted_cache: parking_lot::Mutex::new(None),
            pause_due: AtomicBool::new(false),
            nonresident: AtomicUsize::new(0),
            returns,
            runtime: tokio::runtime::Handle::try_current().ok(),
            sweep_deferred: AtomicBool::new(false),
            idle_cache_seen: std::sync::atomic::AtomicU64::new(
                crate::policy::retention::idle_cache_count(),
            ),
            idle_reclaim_exhausted: std::sync::atomic::AtomicBool::new(false),
            made: parking_lot::Mutex::default(),
            idle_reclaim: parking_lot::Mutex::new(()),
            repacked_at: AtomicU64::new(u64::MAX),
            swap_bound: AtomicBool::new(false),
            port,
            stats: PlannerStats::default(),
            seating: parking_lot::Mutex::new(()),
            seat_room: Notify::new(),
            short: parking_lot::Mutex::new(Shortfall::default()),
            sink,
        }
    }

    /// What `units` take, in bytes, at this engine's scale; a unit of
    /// unknown size counts as a byte, so a shortfall never reads as none.
    pub(super) fn bytes_of(&self, units: Reclaim) -> u64 {
        let scale = crate::policy::pressure::scale_of(self.port.locus().1);
        let page = scale.kv_page_bytes.max(1);
        let slot = scale.state_slot_bytes.max(1);
        u64::from(units.pages)
            .saturating_add(u64::from(units.rs.pages))
            .saturating_mul(page)
            .saturating_add(u64::from(units.rs.slots).saturating_mul(slot))
    }

    /// The host rows one set's state takes, which a new ask leaves free for
    /// a restore: a set parked on the host comes back by parking another in
    /// its place, which needs that much room while both stand.
    pub(super) fn restore_reserve(&self) -> RsUnits {
        let (_, total) = self.port.rs_host_stats();
        let wbuf = total.wbuf.min(1);
        RsUnits {
            slots: total.slots.min(1),
            pages: total.pages.saturating_sub(total.wbuf).min(1) + wbuf,
            wbuf,
        }
    }

    /// Waiter `key` lacks `device` bytes on the device and `host` on the
    /// host that the planner's own moves cannot give it; both 0 once it
    /// lacks nothing the policy must free.
    pub(super) fn note_short(&self, key: EntryKey, device: u64, host: u64) {
        self.short.lock().note(key.1, [device, host]);
    }

    /// The head is short of room only the policy can make, and there is
    /// something the policy could let go: idle cache, a checkpoint, or a
    /// handle at rest on the device. A starved fleet then waits on the
    /// policy instead of restarting anyone.
    pub(super) fn waits_on_policy(&self) -> bool {
        let Some((head, resting)) = self.with_inner(|inner| {
            let (head, _) = inner.unmet_head()?;
            let resting = inner
                .procs
                .values()
                .any(|proc| proc.holder && proc.state == Residency::Resident);
            Some((head, resting))
        }) else {
            return false;
        };
        if !self.short.lock().is_short(head.1) {
            return false;
        }
        // The host short or the device: the policy frees it by letting a
        // set at rest go, idle cache or a checkpoint, and the head waits
        // until one does, where there is one to let go. With none, no
        // answer of the policy's frees anything: no wait on it (every tier
        // full and nothing runnable is then a named failure,
        // [`Self::fail_tiers_full`], never a wait on an answer that
        // cannot come).
        // Idle cache and checkpoints are what the planner's own reclaim
        // lets go: once it found none to let go since room last moved
        // ([`Self::reclaim_idle_once`]), no wait on them is a wait on
        // anything (a stall's one tier full of checkpoints no reclaim
        // drops waited on the policy for good).
        if resting {
            return true;
        }
        if self.idle_reclaim_exhausted.load(Ordering::Acquire) {
            return false;
        }
        let (model, engine) = self.port.locus();
        self.port.idle_room() > 0
            || crate::store::registry::try_get(model, engine)
                .is_some_and(|stores| stores.rs.lock().unwrap().holds_checkpoints())
    }

    /// Says how short each tier is now, for the waiters still waiting:
    /// again while a shortfall stands (the gauge tells the policy again
    /// only when it has stood a while), and once as it clears.
    pub fn report_short(&self) {
        if self.short.lock().quiet() {
            return;
        }
        let waiting: HashSet<u64> = self.with_inner(|inner| {
            inner
                .queue
                .iter()
                .filter(|(_, waiter)| waiter.is_unmet())
                .map(|(key, _)| key.1)
                .collect()
        });
        let said = {
            let mut short = self.short.lock();
            short.retain(|id| waiting.contains(&id));
            short.take_said()
        };
        for (tier, bytes) in said {
            (self.sink)(tier, bytes);
        }
    }

    /// The error waiter `key` is refused with where its need could never
    /// fit the device pool, even with nothing else resident: its kv pages
    /// and the pages that free the runs of whole chunks it asks (a bind's,
    /// or a restore's for its roles or the bind that suspended it), together
    /// past the pool's total ([`super::PlannerError::PastDevice`]). `None`
    /// for every other need, however short and for however long: it waits
    /// (its owner parked) while the planner suspends and evicts by its
    /// victim choice and the chunk map, and room given back, an eviction
    /// landed or a completion wakes it. Over-demand is served slower, never
    /// failed; no clock and no answer of the policy refuses a need that fits.
    /// The device's room for state as pages, one figure for every
    /// never-fits check (restores, binds, a fire's unit alone): the state
    /// room at the narrowest rung, the lent span included
    /// ([`super::pool::PoolPort::state_chunks_most`]); the kv pool's pages
    /// where the kv pages are a pool of their own.
    pub(super) fn device_pages_most(&self) -> u32 {
        match self.port.state_chunks_most() {
            u32::MAX => self.port.device_stats().1,
            most => self.port.chunks_as_pages(most),
        }
    }

    /// [`super::pool::PoolPort::chunk_occupants`] of `pids`, the pass
    /// counted as one that built the occupancy map
    /// ([`super::stats::PlannerStats::map_passes`]).
    pub(super) fn occupants(&self, pids: &[ProcessId]) -> super::pool::ChunkMap {
        if !pids.is_empty() {
            self.stats.map_built.store(true, Ordering::Relaxed);
        }
        if pids.is_empty() {
            return self.port.chunk_occupants(pids);
        }
        // One map a generation, over every process the planner knows and
        // those asked: each candidate list (the eviction plan's, the stall
        // line's, the parked map's) reads its own restriction of it, so a
        // pass builds it once, not once per list.
        let generation = self.generation();
        if let Some((at, of, map)) = self.restricted_cache.lock().as_ref()
            && *at == generation
            && of == pids
        {
            self.stats.map_cache_hits.fetch_add(1, Ordering::Relaxed);
            return map.clone();
        }
        let mut all: Vec<ProcessId> =
            self.with_inner(|inner| inner.procs.keys().copied().collect());
        all.extend(pids.iter().copied());
        all.sort_unstable();
        all.dedup();
        let cached = self.map_cache.lock().as_ref().and_then(|(at, of, map)| {
            (*at == generation && pids.iter().all(|pid| of.binary_search(pid).is_ok()))
                .then(|| map.restricted(pids))
        });
        let restricted = match cached {
            Some(map) => {
                self.stats.map_cache_hits.fetch_add(1, Ordering::Relaxed);
                map
            }
            None => {
                let map = self.port.chunk_occupants(&all);
                let restricted = map.restricted(pids);
                *self.map_cache.lock() = Some((generation, all, map));
                restricted
            }
        };
        *self.restricted_cache.lock() = Some((generation, pids.to_vec(), restricted.clone()));
        restricted
    }

    /// One count of everything a pass reads that can change its answer:
    /// the pool's changes (every take, give and move of slots, room given
    /// back, [`PoolPort::room_changes`]), slots come free on any tier, grants
    /// returned unspent, fires landed, the planner's events (each poke), and
    /// the planner's own book: its queue, gathered pages, moves in flight,
    /// and each process's residency and fires. Unmoved, a pass reads what
    /// the last read, and its answer is the same.
    pub(super) fn generation(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = rustc_hash::FxHasher::default();
        self.port.room_changes().hash(&mut hasher);
        self.returns.freed_count().hash(&mut hasher);
        self.returns.epoch().hash(&mut hasher);
        self.stats
            .fires_landed
            .load(Ordering::Acquire)
            .hash(&mut hasher);
        self.events.load(Ordering::Acquire).hash(&mut hasher);
        self.with_inner(|inner| inner.book_print())
            .hash(&mut hasher);
        hasher.finish()
    }

    pub(super) fn never_fits(&self, key: EntryKey) -> Option<super::PlannerError> {
        // One device figure on every path: the state room at the narrowest
        // rung, lent span included, so no two paths read figures the lent
        // chunks apart.
        let most = self.port.state_chunks_most();
        let total = self.device_pages_most();
        // Its runs, its unpark's and its state's chunks together past every
        // chunk state may take: with every other process evicted and all
        // parked state moved down it still would not fit, and it is refused
        // by name, never waited on.
        if most != u32::MAX
            && let Some(room) = self.head_room_within(key, false, true)
            && room.chunks() > u64::from(most)
        {
            let pages = |chunks: u64| {
                self.port
                    .chunks_as_pages(u32::try_from(chunks).unwrap_or(u32::MAX))
            };
            return Some(super::PlannerError::PastDevice {
                need: pages(room.chunks()),
                total,
                runs: room.longest(),
                lacks: (self.port).pages_bytes(pages(room.chunks()).saturating_sub(total)),
            });
        }
        // A run longer than any segment lays for state is never laid,
        // whatever moves: refused by name, never waited on (waited on, the
        // planner finds no step for it without end).
        let longest = self.port.longest_run_most();
        if longest != u32::MAX
            && let Some(room) = self.head_room_within(key, false, true)
            && let Some(&(run, _)) = room.entries().iter().find(|&&(run, _)| run > longest)
        {
            return Some(super::PlannerError::RunPastPool { run, longest });
        }
        let (need, runs) = self.with_inner(|inner| {
            let waiter = inner.queue.get(&key)?;
            let runs = match waiter.kind {
                WaitKind::BindRoom { run, pieces, .. } => Some((run, pieces)),
                WaitKind::Restore { .. } => inner
                    .procs
                    .get(&waiter.pid)
                    .and_then(|proc| proc.bind_room.map(|need| (need.run, need.pieces))),
                WaitKind::Allocation { .. } => None,
            };
            Some((
                waiter.kv_need().saturating_add(inner.room_pages(waiter)),
                runs,
            ))
        })?;
        (need > total).then_some(super::PlannerError::PastDevice {
            need,
            total,
            runs,
            lacks: self.port.pages_bytes(need.saturating_sub(total)),
        })
    }

    pub fn arm_drain_task(self: &Arc<Self>) {
        if !crate::rt::has_runtime() {
            return;
        };
        let notify = Arc::new(Notify::new());
        if self.returns.drain.set(notify.clone()).is_err() {
            return;
        }
        let planner = self.clone();
        crate::rt::spawn(async move {
            loop {
                // With no one queued it sleeps until a poke (an enqueue
                // pokes, so the first waiter is seen at once).
                // Nor with fires held for room, which wait in no queue.
                if planner.returns.waiters.load(Ordering::Acquire) == 0
                    && !planner.with_inner(|inner| inner.procs.values().any(|p| p.room_held > 0))
                {
                    notify.notified().await;
                    planner.plan();
                    continue;
                }
                // Not on the policy's answer of nothing freed: nothing
                // changed, and a pass taken on it would say the shortfall
                // again, draw the next such answer and plan again, with
                // nothing to issue. What the policy does
                // free comes back through the pool's room signal.
                tokio::select! {
                    () = notify.notified() => planner.plan(),
                    _ = crate::rt::time::timeout(
                        crate::policy::pressure::AGAIN,
                        std::future::pending::<()>(),
                    ) => planner.tick(),
                }
            }
        });
    }

    /// Asks the device again for the segments it refused the pool, where
    /// the queue's head is short, or a fire held for room, and it is time to
    /// ([`super::pool::PoolPort::ask_again`]): for the head's need and the
    /// pages out past the pool's total, granted before the refusal, which the
    /// shard has no chunk for. Whether an answer is out: nobody fails for want
    /// of room before it.
    pub(super) fn ask_device_again(self: &Arc<Self>) -> bool {
        let (head, held) = self.with_inner(|inner| {
            let head = inner.unmet_head().map(|(key, waiter)| {
                let gathered = inner.accum.len() as u32;
                let kv = waiter.kv_need().saturating_sub(gathered);
                (key, kv, waiter.rs_need())
            });
            (head, inner.procs.values().any(|proc| proc.room_held > 0))
        });
        if head.is_none() && !held {
            return false;
        }
        if self.port.ask_again() {
            // A restore's room counts its pages and state itself.
            let (room, kv, rs) = match head {
                Some((key, kv, rs)) => match self.head_room(key) {
                    Some(need) => (need.chunks(), 0, RsUnits::default()),
                    None => (0, kv, rs),
                },
                None => (0, 0, RsUnits::default()),
            };
            let (_, total) = self.port.device_stats();
            let past = self.port.device_out().saturating_sub(total);
            let planner = Arc::downgrade(self);
            self.port.back_more(
                room,
                kv.saturating_add(past),
                rs,
                Box::new(move || {
                    if let Some(planner) = planner.upgrade() {
                        planner.poke();
                    }
                }),
            );
        }
        self.port.asking()
    }

    /// The drain task's beat while anyone waits, once a
    /// [`crate::policy::pressure::AGAIN`] for the whole planner, never one
    /// per waiter: a shortfall that stands is said again, fires stood
    /// unsettled past their window are noted (a fleet that stalls so is
    /// planned for), a waiter whose need the pool shrank under is woken to
    /// be refused, and a stall that goes on is said again. It plans nothing
    /// on the clock: events plan.
    pub(super) fn tick(self: &Arc<Self>) {
        // The backstop, never the main path: room that came free since the
        // last pass began and now meets what the head lacks (a free that
        // raced that pass, or a path that woke no one) is planned on within
        // a beat; frees that meet nothing plan nothing.
        let beat = || {
            self.returns
                .wake_cause
                .store(super::grant::WAKE_BEAT, Ordering::Release);
        };
        if self.returns.freed_since_plan() && self.wants_met_now() {
            beat();
            self.plan();
        } else if self.quiet_unplanned() {
            beat();
            self.plan();
            // Read after the pass: room its own steps took and gave back is
            // the room it planned on, never a change that plans again.
            self.quiet_unplanned();
        }
        self.ask_device_again();
        self.take_back_a_held_fire();
        self.say_held_in_flight();
        self.report_short();
        self.note_lapsed_fires();
        // One read of the queue, as `never_fits` reads each need.
        let (_, total) = self.port.device_stats();
        let past: Vec<Arc<Notify>> = self.with_inner(|inner| {
            inner
                .queue
                .values()
                .filter(|waiter| waiter.is_unmet())
                .filter_map(|waiter| match &waiter.kind {
                    WaitKind::Allocation { notify, .. }
                        if waiter.kv_need().saturating_add(inner.room_pages(waiter)) > total =>
                    {
                        Some(notify.clone())
                    }
                    _ => None,
                })
                .collect()
        });
        for notify in past {
            notify.notify_waiters();
        }
        if !self.force_moves.load(Ordering::Acquire) {
            self.dump_stall();
        }
    }

    /// Whether the queue's head waits unserved with nothing in flight on
    /// room no pass has planned it on since the fleet went quiet: the fleet
    /// going quiet is an event no store tells (the last fire landing, an
    /// eviction settling), and with no pass after it a restore head left
    /// unfunded while fires were in flight would wait for good. Once per
    /// head and room: the same
    /// room plans nothing again. Records the room it reads.
    fn quiet_unplanned(&self) -> bool {
        let room = [
            self.port.room_gives(),
            u64::from(self.port.free_chunks()),
            u64::from(self.port.device_stats().0),
            u64::from(self.raw_swap_free()),
        ];
        self.with_inner(|inner| {
            let Some((key, _)) = inner.unmet_head() else {
                inner.quiet_planned = None;
                return false;
            };
            if !inner.nothing_in_flight() || inner.quiet_planned == Some((key, room)) {
                return false;
            }
            inner.quiet_planned = Some((key, room));
            true
        })
    }

    /// A head unserved past [`super::plan::STALL_SAYS_AGAIN`], spinning or
    /// quiet: what is in flight and whose slots hold the opened chunks are
    /// said, once per head each such span, so a head waiting on something
    /// is never left unnamed after its first stall line.
    fn say_held_in_flight(&self) {
        let gives = self.port.room_gives();
        let held = self.with_inner(|inner| {
            let (key, pid, kind) = inner
                .unmet_head()
                .map(|(key, waiter)| (key, waiter.pid, waiter.kind_name()))?;
            // Once per head each STALL_SAYS_AGAIN, spinning or quiet: a
            // head re-planned continuously never goes quiet, and its line
            // would never be said otherwise.
            let now = crate::rt::Instant::now();
            match inner.held_in_flight {
                Some((at, _, since, _)) if at == key => {
                    if since.elapsed() < super::plan::STALL_SAYS_AGAIN {
                        return None;
                    }
                    inner.held_in_flight = Some((key, gives, now, true));
                }
                _ => {
                    inner.held_in_flight = Some((key, gives, now, false));
                    return None;
                }
            }
            let firing: Vec<ProcessId> = inner
                .procs
                .iter()
                .filter(|(_, proc)| proc.firing())
                .map(|(pid, _)| *pid)
                .collect();
            let moving: Vec<(ProcessId, Residency)> = inner
                .procs
                .iter()
                .filter(|(_, proc)| {
                    matches!(proc.state, Residency::Evicting | Residency::Restoring)
                })
                .map(|(pid, proc)| (*pid, proc.state))
                .collect();
            let (plan, blocked) = inner.plan_fields(key);
            Some((
                plan,
                blocked,
                pid,
                kind,
                firing.len(),
                firing.into_iter().take(4).collect::<Vec<_>>(),
                moving,
                inner.evicting.keys().copied().collect::<Vec<_>>(),
                inner.kill_in_flight(),
            ))
        });
        if let Some((plan, blocked, pid, kind, firing, some_firing, moving, evicting, killing)) =
            held
        {
            let quiet = self.with_inner(|inner| inner.nothing_in_flight());
            let held_by = self.held_by_state();
            let store = self.store_holders();
            tracing::warn!(
                %pid,
                kind,
                quiet,
                %plan,
                %blocked,
                swap = ?self.swap_stats(),
                %store,
                %held_by,
                firing,
                ?some_firing,
                ?moving,
                ?evicting,
                killing,
                "planner: the queue's head stays unserved: what is in flight and whose slots \
                 hold the opened chunks"
            );
        }
    }

    /// Publishes what the queue's head lacks for room coming free to be
    /// weighed against without a lock ([`RoomReturns::met`]): the free
    /// chunks its runs take, the kv list slots its pages take, the swap
    /// slots its victims' moves wait on. A head whose lack none of those
    /// measures (state slots, a gate) is woken by any chunk coming free.
    pub(super) fn publish_wants(&self) {
        // No one waits: nothing to weigh, nothing read.
        if self.returns.waiters.load(Ordering::Acquire) == 0 {
            self.returns.want_nothing();
            return;
        }
        let head = self.with_inner(|inner| {
            inner.unmet_head().map(|(key, waiter)| {
                (
                    key,
                    waiter.kv_need().saturating_sub(inner.accum.len() as u32),
                    waiter.rs_need(),
                )
            })
        });
        let Some((key, kv_missing, rs_need)) = head else {
            self.returns.want_nothing();
            return;
        };
        let rs_short = !rs_need.is_zero() && !self.port.rs_fits(self.port.rs_stats().0, rs_need);
        // What it lacks, as the pass's step reads it (kv, then state slots,
        // then runs): said with its wait if that runs long.
        self.with_inner(|inner| {
            let bind = inner
                .queue
                .get(&key)
                .and_then(|waiter| inner.procs.get(&waiter.pid))
                .is_some_and(|proc| proc.bind_room.is_some());
            if let Some(waiter) = inner.queue.get_mut(&key) {
                waiter.lacked = match waiter.kind {
                    WaitKind::BindRoom { .. } => "bind room",
                    _ if kv_missing > 0 => "kv pages",
                    _ if rs_short => "state slots",
                    _ if bind => "its bind's runs",
                    _ => "nothing the pool lacks",
                };
            }
        });
        let mut want_chunks = self.head_room(key).map_or(u64::MAX, |need| need.chunks());
        let want_list = if kv_missing > 0 {
            u64::from(kv_missing)
        } else {
            u64::MAX
        };
        let want_swap = if self.swap_bound.load(Ordering::Acquire) {
            u64::from(self.raw_swap_free()).saturating_add(1)
        } else {
            u64::MAX
        };
        // Short of state slots (records, rs list or window slots): slots of
        // those shapes given back fill no chunk and move no kv slot, so no
        // count the signal carries measures them; any room given back wakes
        // it. Left to the free chunks' count, a restore short of its state
        // would wait for a fire landing's poke.
        if rs_short {
            want_chunks = 0;
        }
        if want_chunks == u64::MAX && want_list == u64::MAX && want_swap == u64::MAX {
            want_chunks = u64::from(self.port.free_chunks()).saturating_add(1);
        }
        let (free_chunks, free_pages) = (self.port.free_chunks(), self.port.device_stats().0);
        self.with_inner(|inner| {
            if let Some(waiter) = inner.queue.get_mut(&key) {
                waiter.wanted = (
                    [want_chunks, want_list, want_swap],
                    [free_chunks, free_pages],
                );
            }
        });
        self.returns
            .want_chunks
            .store(want_chunks, Ordering::Release);
        self.returns.want_list.store(want_list, Ordering::Release);
        self.returns.want_swap.store(want_swap, Ordering::Release);
    }

    /// Whether the pool as it stands meets what the head lacks
    /// ([`Self::publish_wants`]).
    pub(super) fn wants_met_now(&self) -> bool {
        // Only the counts a want is set for are read: each takes a store's
        // lock, and this runs at the end of plan passes on the fire path.
        let want = |field: &AtomicU64| field.load(Ordering::Acquire);
        let chunks = want(&self.returns.want_chunks);
        if chunks != u64::MAX && u64::from(self.port.free_chunks()) >= chunks {
            return true;
        }
        let list = want(&self.returns.want_list);
        if list != u64::MAX && u64::from(self.port.device_stats().0) >= list {
            return true;
        }
        let swap = want(&self.returns.want_swap);
        swap != u64::MAX && u64::from(self.raw_swap_free()) >= swap
    }

    /// The free slots below the device.
    pub(super) fn raw_swap_free(&self) -> u32 {
        self.port.host_stats().0
    }

    /// The retention table changed: a sweep is wanted at the next plan.
    pub fn sweep_wanted(self: &Arc<Self>) {
        self.poke();
    }

    pub(super) fn poke(self: &Arc<Self>) {
        self.events.fetch_add(1, Ordering::AcqRel);
        self.wake_planner();
    }

    /// Wakes the planner on no event of its own: a parked waiter's wake on
    /// room given back, a rung moved or guest state given back, whose
    /// change the generation already reads (the pool's counts, the grant
    /// returns). A wake whose generation the last no-step pass ended on
    /// plans nothing ([`Self::settled_at`]): waking each parked KV-short
    /// restore on every poke costs passes that plan nothing.
    pub(super) fn wake_planner(self: &Arc<Self>) {
        self.returns
            .wake_cause
            .store(super::grant::WAKE_POKE, Ordering::Release);
        match self.returns.drain.get() {
            Some(notify) => notify.notify_one(),
            None => self.plan(),
        }
    }

    /// The device kv pages the planner counts free and in all, the pages
    /// its evictions in flight are expected to free, and its waiters: for
    /// a refusal's diagnosis.
    pub fn pool_line(&self) -> String {
        let (free, total) = self.port.device_stats();
        let expected = self.with_inner(|inner| inner.expected_reclaim());
        let waiting = self.with_inner(|inner| inner.queue.len());
        format!(
            "planner free_pages={free} total_pages={total} evicting_pages={} waiters={waiting}",
            expected.pages
        )
    }

    /// Drops idle cache for what the head is `short` of, past what earlier
    /// reclaims freed that is still returning, and no more
    /// ([`super::pool::PoolPort::reclaim_idle`]).
    pub(super) fn reclaim_idle_once(&self, short: super::pool::IdleShort) -> IdleOutcome {
        let _one = self.idle_reclaim.lock();
        if self.idle_reclaim_exhausted.load(Ordering::Acquire) {
            return IdleOutcome::Nothing;
        }
        let reclaim = self.port.reclaim_idle(short);
        if reclaim.freed > 0 {
            return IdleOutcome::Freed;
        }
        if reclaim.returning > 0 {
            return IdleOutcome::Returning;
        }
        // Asked for whole idle chunks alone, it says nothing of the pages: they
        // are asked for once things are quiet ([`Self::idle_for_chunks`]), and
        // nothing need land or be freed before that.
        if short.kv_pages > 0 || short.chunks == 0 || !self.port.packs_kv() {
            self.idle_reclaim_exhausted.store(true, Ordering::Release);
        }
        IdleOutcome::Nothing
    }

    /// Makes room for an ask of `pages` from idle cache at once: an ask idle cache covers parks
    /// no one and is no demand that waits for room.
    pub(super) fn take_idle_room(self: &Arc<Self>, pages: u32) {
        let short = pages.saturating_sub(self.port.device_stats().0);
        if short == 0 || pages > self.device_pages_most() || !self.port.holds_idle() {
            return;
        }
        loop {
            let short = pages.saturating_sub(self.port.device_stats().0);
            if short == 0 {
                return;
            }
            let short = super::pool::IdleShort {
                kv_pages: short,
                ..Default::default()
            };
            if self.reclaim_idle_once(short) != IdleOutcome::Freed {
                return;
            }
        }
    }

    /// The retention table changed: idle cache its tiers rows allow
    /// nowhere it is goes now, and an idle process whose row keeps its kv
    /// off the device is paused, with no waiter's want.
    pub(super) fn sweep_tiers(self: &Arc<Self>) {
        self.port.restate_movable();
        // Nothing lies where a row could keep it off: cache on the device
        // alone, and every row lets it there.
        if !crate::policy::retention::keeps_off_device() {
            return;
        }
        // A move runs on the runtime: called off it, the sweep goes there,
        // or (a planner made off any runtime) waits for the next plan that
        // runs on one.
        if !crate::rt::has_runtime() {
            match &self.runtime {
                Some(runtime) => {
                    let planner = self.clone();
                    runtime.spawn(async move { planner.sweep_tiers() });
                }
                None => self.sweep_deferred.store(true, Ordering::Release),
            }
            return;
        }
        tracing::debug!(target: "pie::retention", "tiers sweep");
        // A process waiting on its client whose row keeps its KV off the
        // device is paused, its KV moved down for the wait.
        let off: Vec<ProcessId> = self.with_inner(|inner| {
            inner
                .procs
                .iter()
                .filter(|(pid, proc)| proc.idle && Self::kept_off_device(**pid))
                .map(|(pid, _)| *pid)
                .collect()
        });
        let idle = self.with_inner(|inner| inner.procs.values().filter(|proc| proc.idle).count());
        tracing::debug!(target: "pie::retention", idle, off = off.len(), "tiers sweep: idle processes");
        if !off.is_empty() {
            self.pause(off, |proc| proc.idle);
        }
        if self.port.drop_disallowed() > 0 {
            self.re_arm_idle_reclaim();
            self.poke();
        }
    }

    /// Whether `pid`'s own working set may not sit on the device.
    fn kept_off_device(pid: ProcessId) -> bool {
        use crate::policy::retention::{DEVICE, Installed, Keys};
        Installed.tiers_at(Some(pid), 0) & DEVICE == 0
    }

    /// The runs of whole chunks the head `key`'s step takes when it runs,
    /// `(run, pieces)`: a bind waiting for room, its runs; the restore of a
    /// process evicted under such a wait, that bind's runs. One reading for
    /// the stall record, the census, the chunk map's ask and the step: read
    /// apart, the map asked less than the step took and moved no one. `None`
    /// for a head short of kv alone.
    pub(super) fn head_room(&self, key: EntryKey) -> Option<RunNeed> {
        // Read once a step of a pass: outside a pass (the wants published
        // after it, a test, a report) it is read as it stands.
        if !self.returns.planning.load(Ordering::Acquire) {
            return self.head_room_within(key, true, true);
        }
        let pass = self.stats.plan_passes.load(Ordering::Relaxed);
        let gathered = self.with_inner(|inner| inner.accum.len() as u32);
        if let Some((at, head, pages, need)) = self.need_cache.lock().as_ref()
            && (*at, *head, *pages) == (pass, key, gathered)
        {
            return need.clone();
        }
        let need = self.head_room_within(key, true, true);
        *self.need_cache.lock() = Some((pass, key, gathered, need.clone()));
        need
    }

    /// [`Self::head_room`], `capped` to the pool's state chunks or not:
    /// uncapped, what the head's step takes whole, for whether it ever
    /// fits alone ([`Self::never_fits`]). Without its `state` for the
    /// placement, which takes that itself ([`Self::head_placement`]).
    pub(super) fn head_room_within(
        &self,
        key: EntryKey,
        capped: bool,
        state: bool,
    ) -> Option<RunNeed> {
        let (need, singles, kv_missing, rs) = self.with_inner(|inner| {
            let waiter = inner.queue.get(&inner.locate(key)?)?;
            match &waiter.kind {
                WaitKind::BindRoom {
                    run,
                    pieces,
                    singles,
                    ..
                } => Some(((*run, *pieces), *singles, 0, RsUnits::default())),
                WaitKind::Restore { .. } => {
                    let bind = inner.procs.get(&waiter.pid)?.bind_room?;
                    // Its kv pages not yet gathered take chunks of the same
                    // free pool as its runs, and so does its state (records,
                    // rs list slots) its serve takes.
                    let kv_missing = waiter.kv_need().saturating_sub(inner.accum.len() as u32);
                    let need = (bind.run, bind.pieces);
                    Some((need, bind.singles, kv_missing, waiter.rs_need()))
                }
                WaitKind::Allocation { .. } => None,
            }
        })?;
        let mut room = RunNeed::one(need.0, need.1);
        room.add(1, singles);
        // A restore's step gathers its kv pages, then lays its runs: the
        // chunks the pages still need are asked in runs of its longest
        // length, laid after the runs (they need not be adjacent; asked so,
        // no page gathered first breaks a run the need counts on). Read as
        // the runs alone, fitting runs stand, the pages break them as they
        // are gathered. Its state the serve takes first is asked the same way.
        let state = if state { self.port.rs_as_pages(rs) } else { 0 };
        let pages = kv_missing.saturating_add(state);
        let per_chunk = self.port.chunks_as_pages(1);
        // As single chunks beside its runs, never runs of their own: asked
        // as runs of the longest length, a restore with many pages to
        // gather would ask runs no pool of this size holds, and nothing is
        // moved.
        // Where its gathered pages break runs the map stood, the store's
        // placement (its kv taken first) places them first, and the map
        // lays its runs in what they leave ([`Self::head_placement`]).
        if per_chunk > 0 && pages > 0 {
            room.add(1, pages.div_ceil(per_chunk));
        }
        if !capped {
            return Some(room);
        }
        Some(room.within(self.port.state_chunks(), Some(need)))
    }

    /// Whether `pid` is to be sent once whatever its placement reads (a
    /// disagreement with nothing to move), taken as read.
    pub(super) fn take_send_regardless(&self, pid: ProcessId) -> bool {
        self.with_inner(|inner| {
            inner
                .procs
                .get_mut(&pid)
                .is_some_and(|proc| std::mem::take(&mut proc.send_regardless))
        })
    }

    /// What has landed: fires, evictions and restores, hashed.
    pub(super) fn landed(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = rustc_hash::FxHasher::default();
        self.stats
            .fires_landed
            .load(Ordering::Acquire)
            .hash(&mut hasher);
        self.stats
            .evictions
            .load(Ordering::Acquire)
            .hash(&mut hasher);
        self.stats
            .restores
            .load(Ordering::Acquire)
            .hash(&mut hasher);
        hasher.finish()
    }

    pub(super) fn re_arm_idle_reclaim(&self) {
        self.idle_reclaim_exhausted.store(false, Ordering::Release);
    }

    pub fn locus(&self) -> (usize, usize) {
        self.port.locus()
    }

    pub(super) fn with_inner<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        let mut inner = self.lock_inner();
        let result = f(&mut inner);
        self.returns
            .waiters
            .store(inner.queue.len(), Ordering::Release);
        self.nonresident
            .store(inner.nonresident_count(), Ordering::Release);
        inner.admit_unpreempted();
        result
    }

    /// [`Self::with_inner`] for `f` that touches no process's residency,
    /// rank or parking and no queue: what `with_inner` refreshes after it
    /// (the waiters, the nonresident count, the admissions a preemption
    /// held back) reads all the processes, and a fire's own count moves
    /// twice a lane a step.
    pub(super) fn with_counts<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> R {
        f(&mut self.lock_inner())
    }

    pub fn register(&self, pid: ProcessId) {
        self.with_inner(|inner| {
            let seq = inner.next_seq;
            inner.next_seq += 1;
            let mut proc = Proc::new(seq);
            proc.key = crate::policy::schedule::key(pid);
            proc.held = crate::policy::schedule::held(pid);
            inner.procs.insert(pid, proc);
        });
    }

    /// Registers what holds a handle's working set between processes: idle
    /// from the start, so the first to want its pages takes them. It ranks
    /// past every process, the longest parked last of all: a turn resumes
    /// what it just left, so the handle left longest goes first, where the
    /// youngest process would. `parked` is what it owes the device, for a set
    /// that comes already evicted.
    pub fn register_holder(self: &Arc<Self>, pid: ProcessId, parked: Option<Demand>) {
        self.with_inner(|inner| {
            let seq = inner.next_seq;
            inner.next_seq += 1;
            let mut proc = Proc::new(0);
            proc.rest(seq);
            proc.kept = holder_key(pid);
            proc.holder = true;
            proc.admitted = true;
            proc.idle = true;
            if let Some(demand) = parked {
                proc.state = Residency::Evicted;
                proc.resident.store(false, Ordering::Release);
                proc.parked = Some(demand);
            }
            inner.procs.insert(pid, proc);
        });
        self.re_arm_idle_reclaim();
        self.poke();
    }

    /// Reads each holder's retention key again, of those `only` names (by
    /// PLEX id) or all: the table has changed.
    pub fn rekey_holders(&self, only: Option<&std::collections::HashSet<ProcessId>>) {
        self.with_inner(|inner| {
            for (pid, proc) in inner.procs.iter_mut().filter(|(pid, proc)| {
                proc.holder
                    && only
                        .is_none_or(|only| only.contains(&crate::policy::schedule::plex_id(**pid)))
            }) {
                proc.kept = holder_key(*pid);
            }
        });
    }

    /// Whether a holder's state is on the device, if it is one here.
    pub fn holder_resident(&self, pid: ProcessId) -> Option<bool> {
        self.with_inner(|inner| {
            let proc = inner.procs.get(&pid).filter(|proc| proc.holder)?;
            Some(proc.state == Residency::Resident)
        })
    }

    /// A launch is taking this holder's set: no one's victim from here.
    pub fn claim_holder(&self, pid: ProcessId) {
        self.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.idle = false;
            }
        });
    }

    /// The launch did not happen.
    pub fn unclaim_holder(self: &Arc<Self>, pid: ProcessId) {
        self.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.idle = true;
            }
        });
        self.poke();
    }

    /// Whether an eviction has this holder's set in hand.
    /// Waits until `pid` is not being moved off the device: its eviction
    /// ends (or rolls back) and tells its signal. At once where it is not.
    pub async fn wait_not_moving(&self, pid: ProcessId) {
        loop {
            let Some(signal) = self
                .lock_inner()
                .procs
                .get(&pid)
                .map(|proc| proc.signal.clone())
            else {
                return;
            };
            let notified = signal.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !self.holder_moving(pid) {
                return;
            }
            notified.await;
        }
    }

    pub fn holder_moving(&self, pid: ProcessId) -> bool {
        self.lock_inner()
            .procs
            .get(&pid)
            .is_some_and(|proc| proc.state == Residency::Evicting)
    }

    /// `pid` took sets that are off the device: it restores them before it
    /// runs, as if it had been evicted with them.
    pub fn owe(self: &Arc<Self>, pid: ProcessId, demand: Demand) {
        self.with_inner(|inner| {
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return;
            };
            proc.state = Residency::Evicted;
            // Held below the schedule's floor: parked with what it owes,
            // restored once the policy lifts it.
            if proc.held {
                let owed = proc.parked.take().unwrap_or_default();
                proc.parked = Some(Demand {
                    kv_pages: owed.kv_pages.saturating_add(demand.kv_pages),
                    rs: owed.rs.add(demand.rs),
                });
                return;
            }
            inner.enqueue(pid, WaitKind::Restore { demand });
        });
        self.poke();
    }

    pub fn register_with_seq(&self, pid: ProcessId, seq: u64) {
        self.with_inner(|inner| {
            let mut proc = Proc::new(seq);
            proc.key = crate::policy::schedule::key(pid);
            proc.held = crate::policy::schedule::held(pid);
            proc.respawn = inner
                .killing
                .iter()
                .any(|killed| inner.procs.get(killed).is_some_and(|p| p.seq == seq));
            inner.procs.insert(pid, proc);
        });
    }

    pub fn spawn_seq(&self, pid: ProcessId) -> Option<u64> {
        self.lock_inner().procs.get(&pid).map(|proc| proc.seq)
    }

    /// Holds `pid` back from starting while an older process is preempted,
    /// so new work does not take the pages that process needs to come back.
    pub async fn admit(&self, pid: ProcessId) {
        loop {
            let notify = self.with_inner(|inner| {
                let rank = inner.procs.get(&pid)?.rank();
                if inner.preempted_floor().is_none_or(|floor| rank <= floor) {
                    return None;
                }
                let notify = Arc::new(Notify::new());
                inner.admitting.insert((rank, pid), notify.clone());
                Some(notify)
            });
            match notify {
                Some(notify) => {
                    if !waits_said(notify.notified()).await {
                        let holders: Vec<String> = self.with_inner(|inner| {
                            inner
                                .procs
                                .iter()
                                .filter(|(holder, proc)| {
                                    (proc.state != Residency::Resident && proc.parked.is_none())
                                        || proc.respawn
                                        || inner.killing.contains(holder)
                                })
                                .map(|(holder, proc)| format!("{holder}: {:?}", proc.state))
                                .collect()
                        });
                        tracing::warn!(
                            %pid,
                            ?holders,
                            "a process waits at admission behind a preempted one"
                        );
                    }
                }
                None => break,
            }
        }
        Self::wait_for_state(Some(self), pid, true).await;
    }

    /// The processes the state pool runs at once: each holds
    /// [`FIXED_SETS_PER_WORKING_SET`] fixed sets, and the sets an admitted
    /// process holds past those (a fork's copy-on-write sets, a second
    /// context's) seat no one else while held. At least one runs. `None`
    /// where the model keeps no fixed state.
    pub(super) fn state_seats(&self) -> Option<usize> {
        let (_, total) = self.port.rs_stats();
        if total.slots == 0 {
            return None;
        }
        let (model, engine) = self.port.locus();
        let charged: Vec<ProcessId> = self.with_inner(|inner| {
            inner
                .procs
                .iter()
                .filter(|(_, proc)| proc.charged)
                .map(|(&pid, _)| pid)
                .collect()
        });
        // Read off the planner's lock: the holdings take the store's.
        let past: u32 = charged
            .into_iter()
            .map(|pid| {
                held_rs_units(pid, model, engine)
                    .slots
                    .saturating_sub(FIXED_SETS_PER_WORKING_SET)
            })
            .sum();
        Some((total.slots.saturating_sub(past) / FIXED_SETS_PER_WORKING_SET).max(1) as usize)
    }

    pub(crate) async fn wait_for_state(
        planner: Option<&Self>,
        pid: ProcessId,
        ready: bool,
    ) -> bool {
        use crate::policy::schedule;
        let notify = planner.map_or(&schedule::CHANGED, |p| &p.seat_room);
        loop {
            let mut changed = std::pin::pin!(notify.notified());
            changed.as_mut().enable();
            let state = planner.map_or_else(
                || Some(!schedule::held(pid)),
                |p| p.check_state(pid, |_| {}),
            );
            match state {
                Some(now) if now == ready => return true,
                None => return false,
                _ => changed.await,
            }
        }
    }

    pub(crate) fn start_state(&self, pid: ProcessId) -> bool {
        let _seating = self.seating.lock();
        self.check_state(pid, |proc| proc.charged = true) == Some(true)
    }

    fn check_state(&self, pid: ProcessId, start: impl FnOnce(&mut Proc)) -> Option<bool> {
        let seats = self.state_seats();
        let mut inner = self.lock_inner();
        let schedule = crate::policy::schedule::lock_current();
        let held = |pid| schedule.as_ref().is_some_and(|s| s.held(pid));
        let proc = inner.procs.get(&pid)?;
        let takes_slot = |&(&other, p): &(&ProcessId, &Proc)| {
            p.charged && (!held(other) || p.state != Residency::Evicted)
        };
        let full = !proc.charged
            && seats.is_some_and(|n| inner.procs.iter().filter(takes_slot).take(n).count() == n);
        let ready = !held(pid) && !full;
        if ready {
            start(inner.procs.get_mut(&pid).unwrap());
        }
        Some(ready)
    }

    /// What `pid` holds once `demand` lands, kept as its peak.
    pub fn note_peak(&self, pid: ProcessId, demand: Demand) {
        let (model, engine) = self.port.locus();
        let kv = held_page_count(pid, model, engine) + demand.kv_pages;
        // A write to state it shares with a holder outside it (a checkpoint
        // of its prompt) copies that state to a slot of its own, in place of
        // the shared one: what it holds does not grow by it, and the planner
        // drops the checkpoint rather than copy where the pool is short.
        let grows = if demand.rs.is_zero() {
            demand.rs
        } else {
            demand
                .rs
                .sub(super::holdings::shared_rs_units(pid, model, engine))
        };
        let rs = super::holdings::held_rs_units(pid, model, engine).add(grows);
        if let Some(proc) = self.lock_inner().procs.get_mut(&pid) {
            proc.peak = (
                proc.peak.0.max(kv),
                RsUnits {
                    slots: proc.peak.1.slots.max(rs.slots),
                    pages: proc.peak.1.pages.max(rs.pages),
                    ..RsUnits::default()
                },
            );
        }
    }

    /// What this planner has learned of its processes' footprints: the
    /// lanes its pools hold to their end at once (`None` until one has
    /// finished), and whether its pool has no host tier, so a lane run
    /// short restarts its process rather than parking below
    /// (`pie/starts-spread`). Facts a policy paces starts by; the planner
    /// gates nothing on them.
    pub fn to_end_facts(&self) -> (Option<u64>, bool) {
        let (_, kv_total) = self.port.device_stats();
        let (_, rs_total) = self.port.rs_stats();
        let (_, host_total) = self.port.host_stats();
        let (_, rs_host_total) = self.port.rs_host_stats();
        let (lanes, peak) = self.with_inner(|inner| {
            (
                inner.to_end.lanes_to_end(kv_total, rs_total),
                inner.to_end.peak(),
            )
        });
        // In a shared pool a lane's state takes chunks its kv would take:
        // its state, as pages, adds to its kv, and the pages hold no more
        // lanes than that sum fits (each pool counted alone held every
        // chunk, and the bound came out near twice what the device holds).
        let lanes = match peak {
            Some((kv, rs)) => {
                let state = self.port.rs_as_pages(rs);
                if state > 0 {
                    let shared = u64::from(kv_total) / u64::from(kv.saturating_add(state).max(1));
                    lanes.map(|lanes| lanes.min(shared))
                } else {
                    lanes
                }
            }
            None => lanes,
        };
        // Told when it moves, not at every read.
        static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
        let now = lanes.unwrap_or(u64::MAX - 1);
        if TOLD.swap(now, std::sync::atomic::Ordering::Relaxed) != now {
            tracing::debug!(
                target: "pie::to_end",
                lanes = ?lanes,
                kv_total,
                rs_total = %rs_total,
                peak = ?peak,
                "the lanes the pools hold to their end"
            );
        }
        (lanes, host_total == 0 && rs_host_total.is_zero())
    }

    /// The device pages one lane's state takes beside its kv in a shared
    /// pool (a record), 0 where the pool keeps none: what a policy adds to
    /// a request's own tokens while no lane has finished to learn from.
    pub fn lane_state_pages(&self) -> u64 {
        let (_, rs_total) = self.port.rs_stats();
        if rs_total.slots == 0 {
            return 0;
        }
        u64::from(self.port.rs_as_pages(RsUnits {
            slots: 1,
            ..RsUnits::default()
        }))
    }

    /// Queues the restore of a parked `pid` because a message for it is on
    /// its way. It stays idle until it reads the message, so a process
    /// restored early remains the first victim and never pins pages.
    pub fn wake(self: &Arc<Self>, pid: ProcessId) {
        let queued = self.with_inner(|inner| {
            let proc = inner.procs.get_mut(&pid)?;
            if proc.held || proc.seatless {
                return None;
            }
            let demand = proc.parked.take()?;
            inner.enqueue(pid, WaitKind::Restore { demand });
            Some(())
        });
        if queued.is_some() {
            self.poke();
        }
    }

    /// Marks `pid` as waiting at a bind for room, or past it
    /// ([`super::proc::Proc::bind_waiting`]): waiting, it is a victim as an
    /// idle process is, and the planner looks again for a head it may now
    /// fund.
    pub fn set_bind_waiting(self: &Arc<Self>, pid: ProcessId, waiting: bool) {
        let (changed, released) = self.with_inner(|inner| {
            let changed = inner.procs.get_mut(&pid).is_some_and(|proc| {
                let was = proc.bind_waiting;
                proc.bind_waiting = waiting;
                // Resident and binding again: the room an eviction taken
                // back left pending is its bind's own again, taken or
                // asked anew.
                if !waiting && proc.state == Residency::Resident {
                    proc.bind_room = None;
                }
                was != waiting
            });
            inner.moves_ended += u64::from(changed && waiting);
            // The suspended bind it was restored for waits for room again:
            // its restore is over, and the next bind-suspended restore may
            // go. Held for it, every other one would wait on a bind that
            // waits behind them, every thread parked.
            let released = waiting && inner.bind_restoring == Some(pid);
            if released {
                inner.bind_restoring = None;
            }
            (changed, released)
        });
        if (changed && waiting) || released {
            self.poke();
        }
    }

    /// Marks `pid` as waiting on its client, or as awake again. Waking a
    /// parked process queues its restore, ahead of its next fire.
    pub fn set_idle(self: &Arc<Self>, pid: ProcessId, idle: bool) {
        self.with_inner(|inner| {
            // Its request ended, or a new one: it arrives.
            if idle {
                inner.request_ended(pid);
            } else {
                inner.arrived(pid);
            }
            let Some(proc) = inner.procs.get_mut(&pid) else {
                return;
            };
            proc.idle = idle;
            if idle {
                // A tiers row may keep its working set off the device while
                // it waits.
                crate::policy::retention::idle_cache_appeared();
            }
            let parked = if idle || proc.held || proc.seatless {
                None
            } else {
                proc.parked.take()
            };
            if let Some(demand) = parked {
                inner.enqueue(pid, WaitKind::Restore { demand });
            }
        });
        self.poke();
    }

    pub fn reschedule(self: &Arc<Self>) {
        self.reschedule_only(None);
    }

    /// [`Self::reschedule`] for the processes `only` names (by PLEX id), or
    /// all: nothing else is read again, and a change that moves no key and
    /// no hold here reorders nothing.
    pub fn reschedule_only(self: &Arc<Self>, only: Option<&std::collections::HashSet<ProcessId>>) {
        let schedule = crate::policy::schedule::current();
        let changed = self.with_inner(|inner| {
            inner.reschedule(only, |pid| {
                schedule
                    .as_ref()
                    .map_or((0, false), |s| (s.key(*pid), s.held(*pid)))
            })
        });
        if !changed {
            return;
        }
        self.vacate_held_seats();
        self.pause_due.store(true, Ordering::Release);
        self.poke();
    }

    /// A paused process must not keep out one the schedule chose.
    pub(super) fn vacate_held_seats(&self) {
        self.seat_room.notify_waiters();
        if !crate::inferlet::process::seats_capped() {
            return;
        }
        self.with_inner(|inner| {
            inner
                .procs
                .iter_mut()
                .filter(|(_, p)| {
                    p.held && !p.seatless && p.state == Residency::Evicted && p.parked.is_some()
                })
                .for_each(|(pid, p)| {
                    p.seatless = crate::inferlet::process::vacate_seat(
                        *pid,
                        crate::inferlet::process::BindRelease::Immediate,
                    );
                });
        });
    }

    pub(super) fn reseat_released(self: &Arc<Self>) {
        let pids: Vec<ProcessId> = self.with_inner(|inner| {
            inner
                .procs
                .iter_mut()
                .filter(|(_, p)| {
                    p.seatless
                        && !p.reseating
                        && !p.held
                        && p.state == Residency::Evicted
                        && p.parked.is_some()
                })
                .map(|(pid, p)| {
                    p.reseating = true;
                    *pid
                })
                .collect()
        });
        for pid in pids {
            exec::spawn_reseat(self.clone(), pid);
        }
    }

    pub(super) fn reseated(self: &Arc<Self>, pid: ProcessId, seat: crate::inferlet::process::Seat) {
        let queued = self.with_inner(|inner| {
            let proc = inner.procs.get_mut(&pid)?;
            proc.reseating = false;
            if crate::policy::schedule::held(pid) || proc.state != Residency::Evicted {
                return None;
            }
            let demand = proc.parked.take()?;
            proc.seatless = false;
            inner.enqueue(pid, WaitKind::Restore { demand });
            crate::inferlet::process::reseat(pid, seat);
            Some(())
        });
        if queued.is_some() {
            self.poke();
        }
    }

    /// The next plan tries again; poking here would recurse off the runtime.
    pub(super) fn reseat_failed(&self, pid: ProcessId) {
        self.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.reseating = false;
            }
        });
    }

    /// Preempts active resident Inferlets in Worker PLEX victim order when a
    /// shard reports active-pin debt (`pinned_pages > target_capacity_pages`,
    /// Rev 7 §2.4 / Phase 2 Track D).
    ///
    /// Selects the lowest-priority victims via [`Self::quote_and_pick`] for
    /// the debt that evictions already under way do not cover, and evicts
    /// them as every eviction goes (`exec::evict`): fenced, its fires
    /// waited for, then `UnpinPages { mode: UnpinMode::Preserve }` through
    /// the engine's [`crate::store::vm::VmTracker`], so the shard swaps
    /// their pages to host/disk without losing computed state. A victim's
    /// fire on its way (sealed into a frame beside other lanes') reads its
    /// pages and records: unpinned under it, the shard refuses the whole
    /// launch, and every lane of the frame fails.
    pub fn preempt_for_pin_debt(self: &Arc<Self>, debt_pages: u32) -> Vec<ProcessId> {
        let (candidates, covered): (Vec<(ProcessId, Rank)>, u32) = self.with_inner(|inner| {
            let candidates = inner
                .procs
                .iter()
                .filter(|&(&pid, proc)| {
                    proc.admitted
                        && proc.state == Residency::Resident
                        && !inner.killing.contains(&pid)
                        && !inner.evicting.contains_key(&pid)
                        // An eviction of its found nothing to move, or no
                        // room below for it: no victim again until the
                        // room changes, as for a pause.
                        && !inner.host_swap_blocked.contains(&pid)
                        && !inner.prepare_blocked.contains(&pid)
                        // As any victim: none whose fire is held for room,
                        // which its eviction would wait for and be taken back
                        // ([`Self::give_way`] is theirs), and none brought
                        // back that has not fired since.
                        && proc.room_held == 0
                        && !inner.unfired_protects(pid)
                })
                .map(|(&pid, proc)| (pid, proc.rank()))
                .collect();
            let covered = inner
                .evicting
                .values()
                .fold(0u32, |sum, reclaim| sum.saturating_add(reclaim.pages));
            (candidates, covered)
        });
        let debt_pages = debt_pages.saturating_sub(covered);
        if debt_pages == 0 || candidates.is_empty() {
            return Vec::new();
        }
        let (model, engine) = self.port.locus();
        let deficit = Reclaim {
            pages: debt_pages,
            rs: RsUnits::default(),
        };
        let room = Reclaim {
            pages: u32::MAX,
            rs: RsUnits {
                slots: u32::MAX,
                pages: u32::MAX,
                ..RsUnits::default()
            },
        };
        let (picks, _) = self.quote_and_pick(candidates, deficit, room, 0, model, engine);
        let (wake, preempted) = self.with_inner(|inner| {
            let (mut wake, mut preempted) = (Vec::new(), Vec::new());
            for (pid, expected) in picks {
                if !inner.procs.get(&pid).is_some_and(|proc| {
                    proc.state == Residency::Resident && !inner.killing.contains(&pid)
                }) {
                    continue;
                }
                wake.extend(inner.begin_eviction(pid, expected));
                preempted.push(pid);
            }
            (wake, preempted)
        });
        for &pid in &preempted {
            tracing::info!(
                %pid,
                engine,
                debt_pages,
                "planner: Worker PLEX evicts a victim for active-pin debt (UnpinPages Preserve once its fires land)"
            );
        }
        self.start_evictions(wake, preempted.clone());
        preempted
    }

    /// The handler a shard's active-pin debt is told to
    /// ([`crate::store::vm::VmTracker::set_debt_handler`]). The shard tells
    /// it from its own thread; the evictions it starts are this runtime's
    /// tasks, so it enters the runtime it was made on. Outside it, none
    /// would start: each victim's eviction failed as it began, the victim
    /// stood resident again, and the next tick picked it again.
    pub fn pin_debt_handler(self: &Arc<Self>) -> crate::store::vm::VmDebtHandler {
        let planner = Arc::clone(self);
        let runtime = crate::rt::Context::current();
        Arc::new(move |debt, _update| {
            let _entered = runtime.enter();
            let _ = planner.preempt_for_pin_debt(debt);
        })
    }

    /// A worker with no host or disk tier leaves it running.
    pub(super) fn pause_held(self: &Arc<Self>) {
        let held: Vec<ProcessId> = self.with_inner(|inner| {
            inner
                .procs
                .iter()
                .filter(|(_, proc)| proc.held)
                .map(|(pid, _)| *pid)
                .collect()
        });
        self.pause(held, |proc| proc.held);
    }

    /// Suspends those of `pids` that are running and a lower tier can hold.
    fn pause(self: &Arc<Self>, pids: Vec<ProcessId>, still: fn(&Proc) -> bool) {
        if !self.port.suspend_capable() {
            tracing::debug!("pause: cannot suspend");
            return;
        }
        let pausable: Vec<(ProcessId, Rank)> = self.with_inner(|inner| {
            pids.iter()
                .filter_map(|pid| {
                    let proc = inner.procs.get(pid)?;
                    (proc.admitted
                        && proc.state == Residency::Resident
                        && !inner.host_swap_blocked.contains(pid)
                        && !inner.prepare_blocked.contains(pid))
                    .then(|| (*pid, proc.rank()))
                })
                .collect()
        });
        tracing::debug!("pause candidates={}", pausable.len());
        if pausable.is_empty() {
            return;
        }
        let (model, engine) = self.port.locus();
        let everything = Reclaim {
            pages: u32::MAX,
            rs: RsUnits {
                slots: u32::MAX,
                pages: u32::MAX,
                ..RsUnits::default()
            },
        };
        let (picks, unhostable) =
            self.quote_and_pick(pausable, everything, self.swap_room(), 0, model, engine);
        // No tier takes them: they keep running.
        tracing::debug!(
            "pause picks={} unhostable={} room={:?}",
            picks.len(),
            unhostable.len(),
            self.swap_room()
        );
        let (wake, spawned) = self.with_inner(|inner| {
            let (mut wake, mut spawned) = (Vec::new(), Vec::new());
            for (pid, expected) in picks {
                if !inner
                    .procs
                    .get(&pid)
                    .is_some_and(|proc| still(proc) && proc.state == Residency::Resident)
                {
                    continue;
                }
                wake.extend(inner.begin_eviction(pid, expected));
                spawned.push(pid);
            }
            (wake, spawned)
        });
        self.start_evictions(wake, spawned);
    }

    pub(super) fn start_evictions(self: &Arc<Self>, wake: Vec<Arc<Notify>>, pids: Vec<ProcessId>) {
        for notify in wake {
            notify.notify_waiters();
        }
        for pid in pids {
            self.stats.evictions_started.fetch_add(1, Ordering::Relaxed);
            exec::spawn_evict(self.clone(), pid);
        }
    }

    pub fn note_admitted(&self, pid: ProcessId) {
        self.with_inner(|inner| {
            if let Some(proc) = inner.procs.get_mut(&pid) {
                proc.admitted = true;
                proc.respawn = false;
            }
        });
    }

    /// The hold `pid` keeps on its place here past its exit (see
    /// [`Departure`]): the same one for every holder while any lives, none
    /// once `pid` has left.
    pub fn departure(self: &Arc<Self>, pid: ProcessId) -> Option<Arc<Departure>> {
        self.with_inner(|inner| {
            let proc = inner.procs.get_mut(&pid)?;
            if let Some(departure) = proc.departure.upgrade() {
                return Some(departure);
            }
            let departure = Arc::new(Departure::new(self, pid));
            proc.departure = Arc::downgrade(&departure);
            Some(departure)
        })
    }

    /// `pid`'s last hold dropped: what its working sets held is back.
    pub(super) fn departed(self: &Arc<Self>, pid: ProcessId) {
        let settled = self.with_inner(|inner| {
            let settled = !inner.procs.contains_key(&pid) && inner.evicting.remove(&pid).is_some();
            inner.moves_ended += u64::from(settled);
            settled
        });
        if settled {
            self.re_arm_idle_reclaim();
            self.poke();
        }
    }

    /// `pid` leaves: its client has heard, its seat and asks go now. What
    /// its working sets hold stays on its way back, as an eviction's would,
    /// until its last [`Departure`] hold drops (each set's release drops its
    /// own, however long a fire leases it), so the fleet is not read as
    /// wedged for pages no one registered holds.
    pub fn unregister(self: &Arc<Self>, pid: ProcessId) {
        // What was held for its restore goes back with it.
        let (model, engine) = self.port.locus();
        let held = held_page_count(pid, model, engine);
        let held_rs = held_rs_units(pid, model, engine);
        let (signal, removed) = self.with_inner(|inner| {
            inner.failed.remove(&pid);
            inner.handed.remove(&pid);
            let departed = inner.procs.remove(&pid);
            inner.moves_ended += u64::from(departed.is_some());
            inner.arrived(pid);
            inner.request_ended(pid);
            if inner.bind_restoring == Some(pid) {
                inner.bind_restoring = None;
            }
            if departed.is_some() {
                inner.admitting.retain(|(_, waiting), _| *waiting != pid);
            }
            // What a finished process held at most and at its prompt: the
            // footprint `pie/lanes-to-end` is read from.
            if let Some(proc) = departed.as_ref().filter(|proc| {
                proc.admitted
                    && proc.state == Residency::Resident
                    && !proc.respawn
                    && proc.peak.0 > 0
            }) {
                inner.to_end.learn(proc.peak);
            }
            if departed.as_ref().is_some_and(|proc| {
                proc.admitted && !proc.holder && proc.state == Residency::Resident
            }) {
                inner.completion_credit = inner.completion_credit.saturating_add(1);
            }
            inner.settle_eviction(pid);
            // Its holds outlive it only while one lives; the last one's drop
            // settles this, and cannot have run before it is put here.
            // Its state is on its way back as its pages are: a pool dry of
            // the slots its sets still hold is not wedged.
            if (held > 0 || !held_rs.is_zero())
                && departed
                    .as_ref()
                    .is_some_and(|proc| proc.departure.strong_count() > 0)
            {
                inner.evicting.insert(
                    pid,
                    Reclaim {
                        pages: held,
                        rs: held_rs,
                    },
                );
            }
            let signal = departed.map(|proc| proc.signal);
            inner.killing.remove(&pid);
            inner.host_swap_blocked.clear();
            inner.prepare_blocked.clear();
            let keys: Vec<EntryKey> = inner
                .queue
                .iter()
                .filter(|(_, waiter)| waiter.pid == pid)
                .map(|(key, _)| *key)
                .collect();
            let removed: Vec<Waiter> = keys
                .iter()
                .filter_map(|key| inner.queue.remove(key))
                .collect();
            (signal, removed)
        });
        crate::inferlet::process::vacate_seat(
            pid,
            crate::inferlet::process::BindRelease::RespectBatchHold,
        );
        for waiter in &removed {
            if let WaitKind::Allocation { notify, .. } = &waiter.kind {
                notify.notify_waiters();
            }
        }
        if let Some(signal) = signal {
            self.seat_room.notify_waiters();
            signal.notify_waiters();
        }
        drop(removed);
        self.re_arm_idle_reclaim();
        self.poke();
    }

    /// Whether a process's demand waits for room: a kv allocation, a
    /// restore or a guest bind, unmet.
    #[must_use]
    pub fn demand_waits(&self) -> bool {
        self.with_inner(|inner| inner.queue.values().any(super::wait::Waiter::is_unmet))
    }

    pub fn pages_freed(self: &Arc<Self>) {
        self.port.freed();
        // A set let go or a segment backed: admission reads its seats again.
        self.seat_room.notify_waiters();
        self.re_arm_idle_reclaim();
        if self.returns.waiters.load(Ordering::Acquire) != 0 {
            self.poke();
        }
    }

    pub(super) fn try_reserve(&self, demand: Demand) -> Option<AllocationGrant> {
        let kv = if demand.kv_pages > 0 {
            let pages = self.port.reserve_device(demand.kv_pages)?;
            DevicePageReservation::new(pages, self.port.clone(), self.returns.clone())
        } else {
            DevicePageReservation::empty()
        };
        let rs = self.reserve_rs_slots(demand.rs)?;
        Some(AllocationGrant::new(kv, rs))
    }

    pub(super) fn reserve_rs_slots(&self, need: RsUnits) -> Option<RsSlotReservation> {
        if need.is_zero() {
            return Some(RsSlotReservation::empty());
        }
        let grant = self.port.reserve_rs(need)?;
        Some(RsSlotReservation::new(
            grant,
            self.port.clone(),
            self.returns.clone(),
        ))
    }

    pub(super) fn absorb_free(&self, count: u32) -> bool {
        let pages = self.port.reserve_device_up_to(count);
        if pages.is_empty() {
            return false;
        }
        let reservation =
            DevicePageReservation::new(pages, self.port.clone(), self.returns.clone());
        self.with_inner(|inner| inner.accum.absorb(reservation));
        true
    }
}

/// What a holder ranks by as a victim. Moving it whole takes its state
/// too (on a shared pool its record, rs list and window slots), which every
/// token it keeps reads: so it ranks by the highest key on its set, the
/// key on its head where a policy keeps one (`Retain::upto`). A tail the
/// head's key does not cover goes first by itself ([`holder_head`], the
/// sweep), its pages at the whole set's key.
fn holder_key(pid: ProcessId) -> i64 {
    use crate::policy::retention::{Installed, Keys};
    Installed.key_at(Some(pid), 0)
}

/// What one idle reclaim came to ([`ResidencyPlanner::reclaim_idle_once`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IdleOutcome {
    /// Something went: the head looks again in what it left.
    Freed,
    /// Nothing more went: pages earlier reclaims freed cover what is short
    /// and wait on a fire's retirement. The head waits for it (the settle
    /// that retires them wakes the planner), never on a clock, and nothing
    /// else is taken for it meanwhile.
    Returning,
    /// Nothing went and nothing is returning.
    Nothing,
}
