use super::ProcessId;
use std::collections::HashSet;

use crate::store::rs::{RsStore, RsUnits};

/// The device's chunks by slot shape, each free and in all. In the
/// degenerate mode a chunk is one slot of a pinned shape: a kv page (the list
/// shape), a state slot, a buffer or window-ring page.
/// What a waiter is short of that dropping idle cache may give:
/// [`PoolPort::reclaim_idle`] frees that, and no more than the last group it
/// reaches holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdleShort {
    /// Device pages of kv (on a shared pool, the chunks short state takes
    /// counted as pages too).
    pub kv_pages: u32,
    /// Whether state is short too: one owner's checkpoints at one key go.
    pub rs: bool,
    /// Whole chunks short, where pages freed anywhere are no room: idle
    /// cache that opens them goes first
    /// ([`crate::store::kv::KvStore::reclaim_chunks`]).
    pub chunks: u32,
}

/// What [`PoolPort::reclaim_idle`] did: pages and slots it freed, and the
/// device pages reclaims freed that still wait on a fire's retirement
/// (returning: they count toward the shortfall, and the waiter waits for
/// the retirement, which wakes the planner).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdleReclaim {
    pub freed: u32,
    pub returning: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChunkStats {
    /// The kv pages', `(free, total)`.
    pub pages: (u32, u32),
    /// The state slots' and buffer (or ring) pages', `(free, total)`.
    pub rs: (RsUnits, RsUnits),
}

/// Physical chunks of a shared pool by what holds them
/// ([`PoolPort::chunk_occupants`]).
/// The runs of adjacent chunks a head's step lays, one entry per run
/// length, the longest first: `(run, pieces)`. Read as one length, a
/// restore whose unpark lays a run of two and fourteen single chunks would
/// be asked sixteen single chunks, the map stand them, and the unpark be
/// refused the run of two.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunNeed(Vec<(u32, u32)>);

impl RunNeed {
    /// `pieces` runs of `run` chunks.
    #[must_use]
    pub fn one(run: u32, pieces: u32) -> Self {
        let mut need = Self::default();
        need.add(run, pieces);
        need
    }

    /// Each `(run, pieces)` of `entries`, summed by length.
    #[must_use]
    pub fn of(entries: impl IntoIterator<Item = (u32, u32)>) -> Self {
        let mut need = Self::default();
        for (run, pieces) in entries {
            need.add(run, pieces);
        }
        need
    }

    /// `pieces` more runs of `run` chunks.
    pub fn add(&mut self, run: u32, pieces: u32) {
        self.entry(run, |had| had.saturating_add(pieces), pieces);
    }

    /// At least `pieces` runs of `run` chunks.
    pub fn at_least(&mut self, run: u32, pieces: u32) {
        self.entry(run, |had| had.max(pieces), pieces);
    }

    fn entry(&mut self, run: u32, with: impl Fn(u32) -> u32, fresh: u32) {
        if fresh == 0 {
            return;
        }
        let run = run.max(1);
        match self.0.iter_mut().find(|(at, _)| *at == run) {
            Some((_, pieces)) => *pieces = with(*pieces),
            None => {
                self.0.push((run, fresh));
                self.0.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            }
        }
    }

    /// Its entries, the longest run first.
    #[must_use]
    pub fn entries(&self) -> &[(u32, u32)] {
        &self.0
    }

    /// Its longest runs' entry.
    #[must_use]
    pub fn longest(&self) -> Option<(u32, u32)> {
        self.0.first().copied()
    }

    /// The chunks it asks in all.
    #[must_use]
    pub fn chunks(&self) -> u64 {
        self.0
            .iter()
            .map(|&(run, pieces)| u64::from(run) * u64::from(pieces))
            .sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Never more chunks than `most` (the pool's state chunks), the longest
    /// runs kept first; `floor`'s entry (what a refusal named) kept whole.
    #[must_use]
    pub fn within(self, most: u32, floor: Option<(u32, u32)>) -> Self {
        let mut left = most;
        let mut need = Self::default();
        for (run, pieces) in self.0 {
            let pieces = pieces.min(left / run);
            left -= pieces * run;
            need.add(run, pieces);
        }
        if let Some((run, pieces)) = floor {
            need.at_least(run, pieces);
        }
        need
    }
}

/// A restore head's whole restore as the store's takes place it
/// ([`PoolPort::restore_placement`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RestorePlacement {
    /// The free physical chunks its serve's state opens: no room for what is
    /// still to lay ([`Self::short`]).
    pub opened: Vec<u32>,
    /// What does not stand once that state is placed. Empty: it stands.
    pub short: RunNeed,
}

impl RestorePlacement {
    /// Whether the whole restore stands now.
    #[must_use]
    pub fn stands(&self) -> bool {
        self.short.is_empty()
    }

    /// `map` with the chunks its state opens taken out, and out of the
    /// budget's headroom: the room what is short is laid in.
    pub fn lay(&self, map: &mut ChunkMap) {
        map.free.retain(|chunk| !self.opened.contains(chunk));
        map.headroom = (map.headroom).map(|room| room.saturating_sub(self.opened.len() as u32));
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChunkMap {
    /// Each chunk some candidate's pages lie in: the slots it holds in
    /// all, and each candidate's pages there that would leave the device
    /// with it.
    pub held: Vec<ChunkHeld>,
    /// The chunks free now that state may take: open, below the activation
    /// the rung lends and the ceiling.
    pub free: Vec<u32>,
    /// How many chunks state may open now within the budget
    /// ([`crate::store::slots::SlotPool::headroom`]); `None`: no bound.
    /// A free chunk opened takes one; a chunk emptied gives one back.
    pub headroom: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChunkHeld {
    pub chunk: u32,
    pub used: u32,
    pub by: Vec<(ProcessId, u32)>,
}

impl ChunkHeld {
    /// Whether evicting its candidates empties it: every slot it holds is
    /// theirs to move (no cache entry's, no running set's but theirs).
    #[must_use]
    pub fn emptiable(&self) -> bool {
        self.by.iter().map(|&(_, pages)| pages).sum::<u32>() >= self.used
    }

    fn pages(&self) -> u32 {
        self.by.iter().map(|&(_, pages)| pages).sum()
    }
}

/// The `pieces` disjoint windows of `run` adjacent chunks, each from
/// `windows` (`(cost, first chunk)`), whose costs sum least, as `(cost,
/// first)`; `None` where no `pieces` of them are disjoint. A line of chunks
/// takes them exactly: the least cost of `k` windows within the chunks
/// below each position, built up position by position.
fn cheapest_disjoint(windows: &[(u32, u32)], run: u32, pieces: u32) -> Option<Vec<(u32, u32)>> {
    if pieces == 0 {
        return Some(Vec::new());
    }
    let cost: std::collections::HashMap<u32, u32> =
        windows.iter().map(|&(sum, first)| (first, sum)).collect();
    let end = windows.iter().map(|&(_, first)| first + run).max()? as usize;
    let run = run as usize;
    let pieces = pieces as usize;
    if pieces.saturating_mul(run) > end {
        return None;
    }
    // best[k][i]: the least cost of `k` windows inside chunks `0..i`.
    let mut best = vec![vec![u64::MAX; end + 1]; pieces + 1];
    best[0].fill(0);
    for k in 1..=pieces {
        for i in 1..=end {
            let mut least = best[k][i - 1];
            if i >= run
                && let Some(&sum) = cost.get(&((i - run) as u32))
                && best[k - 1][i - run] != u64::MAX
            {
                least = least.min(best[k - 1][i - run] + u64::from(sum));
            }
            best[k][i] = least;
        }
    }
    if best[pieces][end] == u64::MAX {
        return None;
    }
    let mut taken = Vec::with_capacity(pieces);
    let (mut k, mut i) = (pieces, end);
    while k > 0 {
        if best[k][i] == best[k][i - 1] {
            i -= 1;
            continue;
        }
        let first = (i - run) as u32;
        taken.push((cost[&first], first));
        i -= run;
        k -= 1;
    }
    Some(taken)
}

impl ChunkMap {
    /// The map as read for `pids` alone: each chunk's holders among them,
    /// a chunk none of them holds left out. One map built for every
    /// process serves every candidate list in a generation.
    #[must_use]
    pub fn restricted(&self, pids: &[ProcessId]) -> ChunkMap {
        let wanted: std::collections::HashSet<ProcessId> = pids.iter().copied().collect();
        ChunkMap {
            held: self
                .held
                .iter()
                .filter_map(|chunk| {
                    let by: Vec<(ProcessId, u32)> = chunk
                        .by
                        .iter()
                        .copied()
                        .filter(|(pid, _)| wanted.contains(pid))
                        .collect();
                    (!by.is_empty()).then_some(ChunkHeld {
                        chunk: chunk.chunk,
                        used: chunk.used,
                        by,
                    })
                })
                .collect(),
            free: self.free.clone(),
            headroom: self.headroom,
        }
    }

    /// `other`'s chunks counted in as well: a chunk both hold has the
    /// occupants of each, a pid in both its slots summed.
    pub fn merge(&mut self, other: ChunkMap) {
        for chunk in other.held {
            match self.held.iter_mut().find(|held| held.chunk == chunk.chunk) {
                Some(held) => {
                    held.used = held.used.max(chunk.used);
                    for (pid, slots) in chunk.by {
                        match held.by.iter_mut().find(|(by, _)| *by == pid) {
                            Some((_, count)) => *count += slots,
                            None => held.by.push((pid, slots)),
                        }
                    }
                }
                None => self.held.push(chunk),
            }
        }
        self.held.sort_unstable_by_key(|held| held.chunk);
        self.free.extend(other.free);
        self.free.sort_unstable();
        self.free.dedup();
        self.headroom = match (self.headroom, other.headroom) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }

    /// Why runs of `run` adjacent chunks do or do not stand in this map,
    /// in one line: free chunks, held ones emptiable by the candidates and
    /// not, the headroom, the longest stretch of free-or-emptiable chunks,
    /// and the cheapest
    /// window's cost.
    #[must_use]
    pub fn explain(&self, run: u32) -> String {
        let run = run.max(1);
        let free: std::collections::BTreeSet<u32> = self.free.iter().copied().collect();
        let emptiable: std::collections::BTreeSet<u32> = self
            .held
            .iter()
            .filter(|chunk| chunk.emptiable())
            .map(|chunk| chunk.chunk)
            .collect();
        let stuck = self.held.len() - emptiable.len();
        let candidates: std::collections::BTreeSet<ProcessId> = self
            .held
            .iter()
            .flat_map(|chunk| chunk.by.iter().map(|&(pid, _)| pid))
            .collect();
        let (mut longest, mut stretch, mut last) = (0u32, 0u32, None::<u32>);
        for &chunk in free.union(&emptiable) {
            stretch = if last == Some(chunk.wrapping_sub(1)) {
                stretch + 1
            } else {
                1
            };
            longest = longest.max(stretch);
            last = Some(chunk);
        }
        // Free chunks alone: the longest stretch and the disjoint runs of
        // `run` they hold.
        let (mut longest_free, mut free_runs) = (0u32, 0u32);
        let (mut stretch, mut last) = (0u32, None::<u32>);
        for &chunk in &free {
            if last == Some(chunk.wrapping_sub(1)) {
                stretch += 1;
            } else {
                free_runs += stretch / run;
                stretch = 1;
            }
            longest_free = longest_free.max(stretch);
            last = Some(chunk);
        }
        free_runs += stretch / run;
        // Of those, what the state budget's headroom lets be opened: the
        // pool's own take reads runs so (`SlotPool::chunk_runs_for`). Runs
        // standing open past it are no room until chunks elsewhere empty.
        let usable_runs = self
            .headroom
            .map_or(free_runs, |headroom| free_runs.min(headroom / run));
        // What opening those runs takes of the budget's headroom.
        let headroom_short = self.headroom.is_some_and(|headroom| headroom < run);
        format!(
            "map (scope: chunks a state shape may open, and chunks holding eviction \
             candidates or parked state): run={run} open_for_state={} \
             candidate_or_parked_held={} emptiable={} stuck={stuck} candidates={} \
             headroom={:?} longest_usable_stretch={longest} \
             longest_free_stretch={longest_free} free_runs={free_runs} \
             runs_within_headroom={usable_runs} \
             headroom_short_for_one_run={headroom_short} \
             cheapest_one_run_moves={:?}",
            free.len(),
            self.held.len(),
            emptiable.len(),
            candidates.len(),
            self.headroom,
            self.cheapest_runs(run, 1).map(|pids| pids.len()),
        )
    }

    /// The disjoint free runs of `run` adjacent chunks it holds, no more
    /// than its headroom opens: the map's figure for the room a refusal read
    /// at that run ([`super::ResidencyPlanner::dump_stall`]).
    #[must_use]
    pub fn free_runs(&self, run: u32) -> u32 {
        let run = run.max(1);
        let mut free = self.free.clone();
        free.sort_unstable();
        let (mut runs, mut stretch, mut last) = (0u32, 0u32, None::<u32>);
        for chunk in free {
            stretch = if last == Some(chunk.wrapping_sub(1)) {
                stretch + 1
            } else {
                1
            };
            if stretch == run {
                runs += 1;
                stretch = 0;
            }
            last = Some(chunk);
        }
        self.headroom
            .map_or(runs, |headroom| runs.min(headroom / run))
    }

    /// The processes whose eviction empties the cheapest `pieces` disjoint
    /// runs of `run` adjacent chunks, each chunk free or emptiable
    /// ([`ChunkHeld::emptiable`]), cost the pages moved; `None` where no
    /// such runs stand.
    #[must_use]
    pub fn cheapest_runs(&self, run: u32, pieces: u32) -> Option<Vec<ProcessId>> {
        self.cheapest_need(&RunNeed::one(run, pieces))
    }

    /// As [`Self::cheapest_runs`], for every entry of `need` at once: its
    /// longest runs laid first, each shorter length in the chunks left
    /// beside them, and the budget's headroom read against every chunk
    /// they open together. Asked one length at a time, each fit the
    /// headroom alone and runs of two were laid where single chunks had
    /// been counted.
    #[must_use]
    pub fn cheapest_need(&self, need: &RunNeed) -> Option<Vec<ProcessId>> {
        self.cheapest_need_by(need, &|_| (0, 0))
    }

    /// [`Self::cheapest_need`], its occupants' `priority` read first (the
    /// policy's, higher kept longer): of the runs that serve the need, those
    /// whose highest-priority occupant is lowest, then the cheapest among
    /// them. A free chunk has no occupant. Equal priorities leave the
    /// cheapest runs, as [`Self::cheapest_need`] lays them.
    #[must_use]
    pub fn cheapest_need_by(
        &self,
        need: &RunNeed,
        priority: &dyn Fn(ProcessId) -> (i64, i64),
    ) -> Option<Vec<ProcessId>> {
        let free: std::collections::BTreeSet<u32> = self.free.iter().copied().collect();
        let held: std::collections::BTreeMap<u32, &ChunkHeld> = self
            .held
            .iter()
            .filter(|chunk| chunk.emptiable())
            .map(|chunk| (chunk.chunk, chunk))
            .collect();
        // Each emptiable chunk's highest-priority occupant.
        let top: std::collections::BTreeMap<u32, (i64, i64)> = held
            .iter()
            .map(|(&chunk, held)| {
                let top = held.by.iter().map(|&(pid, _)| priority(pid)).max();
                (chunk, top.unwrap_or((i64::MIN, i64::MIN)))
            })
            .collect();
        let mut levels: Vec<(i64, i64)> = top.values().copied().collect();
        levels.sort_unstable();
        levels.dedup();
        // The lowest ceiling of occupants' priority under which the need is
        // served: the cheapest runs within it.
        if levels.len() > 1 {
            for &level in &levels[..levels.len() - 1] {
                if let Some(pids) = self.cheapest_within(need, &free, &held, &top, Some(level)) {
                    return Some(pids);
                }
            }
        }
        self.cheapest_within(need, &free, &held, &top, None)
    }

    /// The cheapest runs of `need` among chunks free or emptiable whose
    /// highest-priority occupant is at most `ceiling` (`None`: any).
    fn cheapest_within(
        &self,
        need: &RunNeed,
        free: &std::collections::BTreeSet<u32>,
        held: &std::collections::BTreeMap<u32, &ChunkHeld>,
        top: &std::collections::BTreeMap<u32, (i64, i64)>,
        ceiling: Option<(i64, i64)>,
    ) -> Option<Vec<ProcessId>> {
        let within = |chunk: u32| {
            ceiling.is_none_or(|ceiling| top.get(&chunk).is_none_or(|&t| t <= ceiling))
        };
        let cost = |chunk: u32| -> Option<u32> {
            if free.contains(&chunk) {
                Some(0)
            } else if within(chunk) {
                held.get(&chunk).map(|held| held.pages())
            } else {
                None
            }
        };
        let starts: std::collections::BTreeSet<u32> =
            free.iter().chain(held.keys()).copied().collect();
        let mut in_runs: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for &(run, pieces) in need.entries() {
            let run = run.max(1);
            // Every window of `run` adjacent chunks each free or emptiable
            // and not laid for a longer run, by its cost; then the cheapest
            // disjoint ones.
            let windows: Vec<(u32, u32)> = starts
                .iter()
                .filter_map(|&first| {
                    (first..first + run)
                        .map(|chunk| {
                            if in_runs.contains(&chunk) {
                                None
                            } else {
                                cost(chunk)
                            }
                        })
                        .try_fold(0u32, |sum, cost| cost.map(|cost| sum + cost))
                        .map(|sum| (sum, first))
                })
                .collect();
            // The cheapest `pieces` disjoint windows, chosen exactly: taking the
            // cheapest window first could leave no room for the rest where a
            // costlier set of them fits (free runs at 1-3 and 6-8 of eleven
            // chunks, a third run asked: the two free ones taken, nothing fit
            // beside them, and no one was moved, though moving one occupant
            // stood three runs at 0, 3 and 6).
            let taken = cheapest_disjoint(&windows, run, pieces)?;
            in_runs.extend(taken.iter().flat_map(|&(_, first)| first..first + run));
        }
        // The free chunks the runs open take the budget's headroom; past
        // it, each needs a chunk emptied elsewhere (its slots leave, and
        // the budget it held comes back). Counted as costless, a free run
        // the budget could not open was waited on with no one moved.
        let opened = in_runs.iter().filter(|chunk| free.contains(chunk)).count() as u32;
        let short = opened.saturating_sub(self.headroom.unwrap_or(u32::MAX));
        let mut elsewhere: Vec<&ChunkHeld> = held
            .values()
            .filter(|chunk| !in_runs.contains(&chunk.chunk) && within(chunk.chunk))
            .copied()
            .collect();
        elsewhere.sort_unstable_by_key(|chunk| {
            (top.get(&chunk.chunk).copied(), chunk.pages(), chunk.chunk)
        });
        if (elsewhere.len() as u32) < short {
            return None;
        }
        let mut pids: Vec<ProcessId> = in_runs
            .iter()
            .filter_map(|chunk| held.get(chunk).copied())
            .chain(elsewhere.into_iter().take(short as usize))
            .flat_map(|held| held.by.iter().map(|&(pid, _)| pid))
            .collect();
        pids.sort_unstable();
        pids.dedup();
        Some(pids)
    }
}

pub trait PoolPort: Send + Sync + 'static {
    /// The device's chunks by shape.
    fn chunk_stats(&self) -> ChunkStats;
    fn device_stats(&self) -> (u32, u32) {
        self.chunk_stats().pages
    }
    /// Device pages handed out. A target below the pool is room the target
    /// can rise into, so this is not `device_stats`' complement there.
    fn device_out(&self) -> u32 {
        let (free, total) = self.device_stats();
        total.saturating_sub(free)
    }
    fn host_stats(&self) -> (u32, u32);
    fn rs_stats(&self) -> (RsUnits, RsUnits) {
        self.chunk_stats().rs
    }
    fn rs_short_chunks(&self, _need: RsUnits) -> u32 {
        0
    }
    fn rs_fits(&self, free: RsUnits, need: RsUnits) -> bool {
        free.covers(need) && self.rs_short_chunks(need) == 0
    }
    fn rs_host_stats(&self) -> (RsUnits, RsUnits);
    /// The state every set and checkpoint holds on the device.
    fn rs_held(&self) -> RsUnits {
        let (free, total) = self.rs_stats();
        total.sub(free)
    }
    /// Drops idle cache for what a waiter is `short` of, and no more,
    /// lowest retention key first, then least recently used: the planner
    /// runs it once a demote had nothing to move.
    fn reclaim_idle(&self, short: IdleShort) -> IdleReclaim;
    /// Called until it frees nothing, without freeing them.
    fn reclaimable_idle(&self) -> u32;
    /// The most chunks that would come free with every process but `pid` gone,
    /// idle cache and guest state too: `u32::MAX` where that is not known.
    fn others_chunks_most(&self, pid: ProcessId) -> u32 {
        let _ = pid;
        u32::MAX
    }
    /// Takes `pid`'s fires held for room back out of their batches, what its
    /// pipelines queued behind them too, their leases given back; they go
    /// again once it is resident again. How many, 0 where none was held.
    fn give_back_held(
        &self,
        pid: ProcessId,
    ) -> std::pin::Pin<Box<dyn Future<Output = usize> + Send>> {
        let _ = pid;
        Box::pin(std::future::ready(0))
    }
    /// Whether idle cache may hold device room, read without counting it.
    fn holds_idle(&self) -> bool {
        self.reclaimable_idle() > 0
    }
    /// A reader outside the fleet (a peer's read, an export, a snapshot)
    /// holds pages of the kv store: its end gives them back, and is told
    /// ([`Self::set_room_signal`]).
    fn readers_hold(&self) -> bool {
        false
    }
    /// The device room a reclaim could make now as kv pages, counted now:
    /// what the kv cache alone holds, and on a shared pool the chunks
    /// checkpoints alone hold (their slots' whole chunks).
    fn idle_room(&self) -> u32 {
        self.reclaimable_idle()
    }
    fn suspend_capable(&self) -> bool;
    fn locus(&self) -> (usize, usize);
    /// Room was freed or a fire retired: what waits on it beside the
    /// planner's own waiters (the rung, the segment walk) looks
    /// again.
    fn freed(&self) {}
    /// The device pages that, parked whole, make room for `rs` of the state
    /// shapes: a shared pool opens any chunk for any shape, so a state
    /// shortfall is met by moving kv out. 0 where state has pools of its
    /// own, which no kv move frees.
    fn rs_as_pages(&self, rs: RsUnits) -> u32 {
        let _ = rs;
        0
    }
    /// Whether `pieces` free runs of `run` adjacent chunks stand for a
    /// guest's state now: what a bind short of room waits on
    /// ([`super::wait::WaitKind::BindRoom`]). None where the pool keeps
    /// no guest state.
    fn guest_room_free(&self, run: u32, pieces: u32) -> bool {
        let _ = (run, pieces);
        false
    }
    /// The free runs of `run` adjacent chunks a guest's state could take
    /// now ([`Self::guest_room_free`] counted): what a restore head short of
    /// them watches change.
    fn guest_free_runs(&self, run: u32) -> u32 {
        u32::from(self.guest_room_free(run, 1))
    }
    /// Whether every entry of `need` stands free together once `state` (a
    /// restore's state, taken by its serve before its unpark) is placed, as
    /// the takes lay them: the state's single slots where the store puts
    /// them, then the longest runs first, each shorter length beside them,
    /// the budget's headroom spent by all of them. The store's own
    /// placement ([`crate::store::slots::SlotPool::chunk_runs_beside`]), so
    /// what stands here is what the unpark finds. Where the pool lays
    /// nothing apart, each entry read on its own.
    fn guest_need_free(&self, need: &RunNeed, state: RsUnits) -> bool {
        let _ = state;
        need.entries()
            .iter()
            .all(|&(run, pieces)| self.guest_room_free(run, pieces))
    }
    /// A restore placed by the store's takes: its serve's `state`, then
    /// `need`'s runs in what that leaves.
    fn restore_placement(&self, need: &RunNeed, state: RsUnits) -> RestorePlacement {
        RestorePlacement {
            opened: self.serve_opens(state),
            short: if self.guest_need_free(need, state) {
                RunNeed::default()
            } else {
                need.clone()
            },
        }
    }
    /// The free physical chunks a restore's `state` would open as its serve
    /// takes it, lowest first after the shapes' partly filled chunks
    /// ([`crate::store::slots::SlotPool::opens_for`]): chunks the map must
    /// not lay the head's runs in. Empty where the pool keeps no chunks.
    fn serve_opens(&self, state: RsUnits) -> Vec<u32> {
        let _ = state;
        Vec::new()
    }
    /// The pool's census for a head short of runs of `run` chunks
    /// ([`crate::store::slots::SlotPool::census`]); empty where the pool
    /// keeps no guest state.
    fn chunk_census(&self, run: u32) -> String {
        let _ = run;
        String::new()
    }
    /// Where the occupancy map's attribution of `pid` comes from, by
    /// source and physical chunk: its movable kv pages, its guest items
    /// (each item's owner, tier, parts and the chunks they lie in), and
    /// its state's private device slots with each chunk's slots in use.
    /// What a quiet wait's warn sets beside the map's attribution.
    fn occupancy_sources(&self, pid: ProcessId) -> String {
        let _ = pid;
        String::new()
    }
    /// The device pages that, moved out whole, free `chunks` chunks for a
    /// guest's state, as [`Self::rs_as_pages`] for state.
    fn chunks_as_pages(&self, chunks: u32) -> u32 {
        let _ = chunks;
        0
    }
    /// The bytes of the whole chunks `pages` device kv pages lie in; 0 where
    /// the pool keeps no chunks.
    fn pages_bytes(&self, pages: u32) -> u64 {
        let _ = pages;
        0
    }
    /// Which of `pids` hold device kv pages in which physical chunk of a
    /// shared pool, and the chunks free now ([`ChunkMap`]): what a bind
    /// short of whole chunks finds emptiable by evicting them. Empty where
    /// the pool keeps no chunks.
    fn chunk_occupants(&self, pids: &[ProcessId]) -> ChunkMap {
        let _ = pids;
        ChunkMap::default()
    }
    /// Has `signal` called each time device slots come free, whatever path
    /// gives them back (`SlotPool::set_room_signal`): how the planner hears
    /// of room it did not free itself. None where the pool keeps no slots.
    fn set_room_signal(&self, signal: crate::store::slots::RoomSignal) {
        let _ = signal;
    }
    /// Free chunks of the device pool a state shape may open now: what a
    /// head's runs are weighed against before the planner is woken.
    fn free_chunks(&self) -> u32 {
        self.chunk_stats().pages.0
    }
    /// The chunks the device pool holds for kv and state at most (its
    /// chunks past the reserved and the activation's): the most runs of
    /// any length a need can ask. `u32::MAX` where the pool keeps no
    /// chunks.
    fn state_chunks(&self) -> u32 {
        u32::MAX
    }
    /// [`crate::store::shared::SharedPool::state_chunks_most`]: the one
    /// device figure a never-fits check reads. `u32::MAX` where the kv
    /// pages are a pool of their own.
    fn state_chunks_most(&self) -> u32 {
        u32::MAX
    }
    /// The chunks `demand` lacks beside `pid`'s own state were nothing else
    /// on the device: what its sets hold and what it asks, packed whole, past
    /// every chunk state may ever take. 0 where the pool keeps no chunks.
    fn chunks_past_device(&self, pid: ProcessId, demand: super::Demand) -> u32 {
        let _ = (pid, demand);
        0
    }
    /// The whole chunks that come free as the kv pages are counted where a
    /// shard that packs them lays them ([`crate::store::kv::KvStore::pack_room`]).
    fn pack_kv(&self) -> u32 {
        0
    }
    /// Whether [`Self::pack_kv`] may lay the pages held together now, so that
    /// room freed among them comes to whole chunks.
    fn packs_kv(&self) -> bool {
        true
    }
    /// The longest run of adjacent chunks any arrangement of the pool lays
    /// for state ([`crate::store::slots::SlotPool::longest_run_most`]);
    /// `u32::MAX` where the pool keeps no chunks.
    fn longest_run_most(&self) -> u32 {
        u32::MAX
    }
    /// The guest state and tables `pid`'s binds took, as pages counted as
    /// [`CapacityCensus::held`] counts them; 0 where the pool keeps none.
    fn guest_pages_of(&self, pid: ProcessId) -> u64 {
        let _ = pid;
        0
    }
    /// [`Self::guest_pages_of`]'s share still on the device: what a park
    /// of `pid` moves below (or leaves where it lies, no tier taking it).
    fn guest_device_pages_of(&self, pid: ProcessId) -> u64 {
        self.guest_pages_of(pid)
    }
    /// The closes so far of guest state a shard placed
    /// ([`crate::store::vm::VmTracker::guest_closes`]).
    fn guest_closes(&self) -> u64 {
        0
    }
    /// Whether the device refused the pool a segment and is asked for it
    /// again now, a need being short; it is asked by [`Self::back_more`].
    fn ask_again(&self) -> bool {
        false
    }
    /// Whether the device was so asked and has not answered.
    fn asking(&self) -> bool {
        false
    }
    /// Whether the pool ends short of what it was stated because this
    /// engine's device refused it a segment.
    fn device_refuses(&self) -> bool {
        false
    }
    /// Asks it for the room of a need short of `room` whole chunks, `kv`
    /// pages and `rs`, and calls `then` once it answered.
    fn back_more(&self, room: u64, kv: u32, rs: RsUnits, then: Box<dyn FnOnce() + Send>) {
        let _ = (room, kv, rs, then);
    }
    /// [`Self::guest_device_pages_of`]'s share no park moves: guest state a
    /// shard placed itself, which leaves the device as its instances close.
    /// `None` where it holds none; 0 where all it holds lies in chunks
    /// others opened.
    fn guest_fixed_pages_of(&self, pid: ProcessId) -> Option<u64> {
        let _ = pid;
        None
    }
    /// Whether every chunk of guest state a shard placed itself is `pid`'s:
    /// no other process's close, nor one under way, gives any back.
    fn guest_state_all_of(&self, pid: ProcessId) -> bool {
        let _ = pid;
        false
    }
    /// The device pool's count of room given back (a chunk opened for
    /// state, [`crate::store::slots::SlotPool::room_gives`]): moved since
    /// a read, room has come free since.
    fn room_gives(&self) -> u64 {
        0
    }
    /// The device pool's count of every change to what it holds: room
    /// given back ([`Self::room_gives`]), and each take, give and move of
    /// slots. Unmoved, every placement and map read on it reads the same:
    /// part of the planner's generation ([`super::ResidencyPlanner::generation`]).
    /// Where the pool keeps no chunks, its gives and its free pages.
    fn room_changes(&self) -> u64 {
        self.room_gives()
            .wrapping_add(u64::from(self.device_stats().0) << 32)
    }
    /// How a shared pool's chunks divide for good: what the weights, the
    /// activation and the reserved chunks hold, and what is left for kv and
    /// state. `None` where the kv pages are a pool of their own.
    fn room(&self) -> Option<crate::store::shared::PoolRoom> {
        None
    }
    fn reserve_device(
        &self,
        count: u32,
    ) -> Option<Vec<crate::store::kv::page_table::PhysicalKvPageId>>;
    fn reserve_device_up_to(
        &self,
        count: u32,
    ) -> Vec<crate::store::kv::page_table::PhysicalKvPageId>;
    fn release_device(&self, pages: Vec<crate::store::kv::page_table::PhysicalKvPageId>);
    /// Device pages the planner holds unwritten (gathered for a head),
    /// given back and taken again at once, the fullest partly filled list
    /// chunks first ([`crate::store::kv::KvStore::repack_reserved`]): no
    /// copy, and the chunks only they held stand free whole. As they were
    /// where the pool keeps no chunks.
    fn repack_device(
        &self,
        pages: Vec<crate::store::kv::page_table::PhysicalKvPageId>,
    ) -> Vec<crate::store::kv::page_table::PhysicalKvPageId> {
        pages
    }
    fn reserve_rs(&self, need: RsUnits) -> Option<crate::store::rs::RsGrant>;
    fn release_rs(&self, grant: crate::store::rs::RsGrant);
    /// Drops the checkpoints sharing state with `working_sets` that their
    /// retention keys let go unasked, so the sets' next write lands in
    /// place; returns how many were dropped.
    fn reclaim_sharing(&self, working_sets: &[crate::store::rs::RsWorkingSetId]) -> usize;
    /// States which idle cache its rows let on the host, to an engine that
    /// moves it there itself; nothing where the stores move it.
    fn restate_movable(&self) {}
    /// Idle cache a `retention/tiers` row allows nowhere it is, dropped now.
    fn drop_disallowed(&self) -> usize;
}

pub struct RegistryPool {
    model: usize,
    engine: usize,
    suspend_capable: bool,
    /// Shard-autonomous VM swap capacity (pages), when `VmPool` manages swap tiers.
    vm_swap_pages: u32,
}

impl RegistryPool {
    /// The fewest chunks `pid`'s own state takes on the device, wherever
    /// it lies: per shape, the slots of its kv pages that leave with it,
    /// its state's (records, lists, windows), packed
    /// whole, with the slots `beside` them. No arrangement of the pool lays
    /// them in fewer, so a need counted beside them is one no move under it
    /// ever meets.
    fn own_chunks(
        &self,
        stores: &crate::store::registry::Stores,
        shared: &crate::store::shared::Shared,
        pid: ProcessId,
        beside: &[(crate::store::slots::ShapeId, u64)],
    ) -> u32 {
        let sets = crate::inferlet::process::residency::kv_working_sets_for(
            &[pid],
            self.model,
            self.engine,
        );
        // Read before the pools' locks: the state store takes the shared
        // pool's lock itself.
        let state_sets =
            crate::inferlet::process::residency::rs_working_set_ids(pid, self.model, self.engine);
        let state = if state_sets.is_empty() {
            Vec::new()
        } else {
            stores.rs.lock().unwrap().private_slot_refs(&state_sets)
        };
        crate::store::registry::with_kv_lock(&stores.kv, "planner-own", |kv| {
            let pool = shared.lock().unwrap();
            let mut slots: std::collections::BTreeMap<crate::store::slots::ShapeId, u64> =
                Default::default();
            if let Some(list) = pool.list() {
                let groups: Vec<HashSet<_>> = sets.into_iter().flatten().collect();
                let pages: usize = kv
                    .movable_resident_pages_each(&groups)
                    .iter()
                    .map(Vec::len)
                    .sum();
                *slots.entry(list.pool).or_default() += pages as u64;
            }
            for (engine, refs) in &state {
                if let Some(shape) = pool.pool_shape(*engine) {
                    *slots.entry(shape).or_default() += refs.len() as u64;
                }
            }
            for &(shape, asked) in beside {
                *slots.entry(shape).or_default() += asked;
            }
            let chunks: u64 = slots
                .into_iter()
                .map(|(shape, slots)| {
                    let per = pool
                        .pool()
                        .shape(shape)
                        .map_or(1, |shape| shape.slots_per_chunk.max(1));
                    slots.div_ceil(u64::from(per))
                })
                .sum();
            u32::try_from(chunks).unwrap_or(u32::MAX)
        })
    }

    pub fn new(model: usize, engine: usize, suspend_capable: bool) -> Self {
        Self {
            model,
            engine,
            suspend_capable,
            vm_swap_pages: 0,
        }
    }

    pub fn with_vm_swap_pages(mut self, vm_swap_pages: u32) -> Self {
        self.vm_swap_pages = vm_swap_pages;
        self
    }

    fn with_kv_tagged<R>(
        &self,
        tag: &'static str,
        operation: impl FnOnce(&mut crate::store::kv::KvStore) -> R,
    ) -> R {
        let stores = crate::store::registry::get(self.model, self.engine);
        crate::store::registry::with_kv_lock(&stores.kv, tag, operation)
    }

    fn with_kv_take<R>(
        &self,
        tag: &'static str,
        operation: impl FnOnce(&mut crate::store::kv::KvStore) -> R,
    ) -> R {
        crate::store::vm::take_pages(self.engine, || self.with_kv_tagged(tag, operation))
    }

    fn with_rs<R>(&self, operation: impl FnOnce(&mut crate::store::rs::RsStore) -> R) -> R {
        let stores = crate::store::registry::get(self.model, self.engine);
        let mut store = stores.rs.lock().unwrap();
        operation(&mut store)
    }

    /// What `of` counts of the kv store: nothing where no engine is served,
    /// so a program still starts there.
    fn count_kv<R: Default>(
        &self,
        tag: &'static str,
        of: impl FnOnce(&mut crate::store::kv::KvStore) -> R,
    ) -> R {
        crate::store::registry::try_get(self.model, self.engine).map_or_else(R::default, |stores| {
            crate::store::registry::with_kv_lock(&stores.kv, tag, of)
        })
    }

    /// [`Self::count_kv`] of the state store.
    fn count_rs<R: Default>(&self, of: impl FnOnce(&mut RsStore) -> R) -> R {
        crate::store::registry::try_get(self.model, self.engine)
            .map_or_else(R::default, |stores| of(&mut stores.rs.lock().unwrap()))
    }

    fn with_rs_take<R>(&self, operation: impl FnOnce(&mut RsStore) -> R) -> R {
        crate::store::vm::take_pages(self.engine, || self.with_rs(operation))
    }
}

impl PoolPort for RegistryPool {
    /// The pool's pages keep their ids across a move (the shard swaps them):
    /// a fire held out of the engine finds its pages and records where it left
    /// them once its process is back.
    fn give_back_held(
        &self,
        pid: ProcessId,
    ) -> std::pin::Pin<Box<dyn Future<Output = usize> + Send>> {
        Box::pin(crate::scheduler::give_back_held(self.engine, pid))
    }

    fn chunk_stats(&self) -> ChunkStats {
        ChunkStats {
            pages: self.device_stats(),
            rs: self.rs_stats(),
        }
    }

    /// On a shared pool the kv pages' total is what is left once the
    /// weights' pinned chunks, the activation and the reserved chunks are
    /// set aside: the list shape's own capacity counts every state chunk,
    /// those the weights hold for good included.
    fn device_stats(&self) -> (u32, u32) {
        let (free, capacity) = self.count_kv("planner-device-stats", |kv| {
            (kv.available_pages() as u32, kv.capacity_pages())
        });
        let total = self
            .room()
            .map_or(capacity, |room| capacity.min(room.list_slots));
        (free, total)
    }

    fn room(&self) -> Option<crate::store::shared::PoolRoom> {
        let stores = crate::store::registry::try_get(self.model, self.engine)?;
        let room = stores.shared.as_ref()?.lock().unwrap().room();
        (room.list_tokens > 0).then_some(room)
    }

    fn device_out(&self) -> u32 {
        self.count_kv("planner-device-out", |kv| kv.pages_out())
    }

    fn host_stats(&self) -> (u32, u32) {
        if self.vm_swap_pages > 0 {
            let used = self.count_kv("planner-host-stats", |kv| {
                u32::try_from(kv.vm_suspended_total()).unwrap_or(u32::MAX)
            });
            return (self.vm_swap_pages.saturating_sub(used), self.vm_swap_pages);
        }
        (0, 0)
    }

    fn rs_stats(&self) -> (RsUnits, RsUnits) {
        self.count_rs(|rs| (rs.free(), rs.capacity()))
    }

    fn rs_held(&self) -> RsUnits {
        self.count_rs(|rs| rs.held_by_all())
    }

    fn rs_short_chunks(&self, need: RsUnits) -> u32 {
        if need.is_zero() {
            return 0;
        }
        crate::store::registry::try_get(self.model, self.engine)
            .map_or(0, |stores| stores.rs.lock().unwrap().short_chunks(need))
    }

    fn rs_host_stats(&self) -> (RsUnits, RsUnits) {
        self.count_rs(|rs| rs.vm_swap_units(self.vm_swap_pages))
    }

    fn guest_room_free(&self, run: u32, pieces: u32) -> bool {
        self.guest_free_runs(run) >= pieces
    }

    fn guest_need_free(&self, need: &RunNeed, state: RsUnits) -> bool {
        use crate::store::slots::OwnPiece;
        let Some((last, laid)) = need.entries().split_last() else {
            return true;
        };
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .is_some_and(|shared| {
                let shared = shared.lock().unwrap();
                let own: Vec<OwnPiece> = shared
                    .state_takes(state)
                    .into_iter()
                    .map(|(shape, slots)| OwnPiece::Take { shape, slots })
                    .chain(
                        laid.iter()
                            .map(|&(run, pieces)| OwnPiece::Chunks { run, pieces }),
                    )
                    .collect();
                shared.pool().chunk_runs_beside(&own, last.0, last.1)
            })
    }

    fn serve_opens(&self, state: RsUnits) -> Vec<u32> {
        if state.is_zero() {
            return Vec::new();
        }
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .and_then(|shared| {
                let shared = shared.lock().unwrap();
                shared.pool().opens_for(&shared.state_takes(state))
            })
            .unwrap_or_default()
    }

    fn guest_free_runs(&self, run: u32) -> u32 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(0, |shared| {
                shared.lock().unwrap().pool().free_chunk_runs(run)
            })
    }

    fn occupancy_sources(&self, pid: ProcessId) -> String {
        let Some(stores) = crate::store::registry::try_get(self.model, self.engine) else {
            return String::new();
        };
        let Some(shared) = stores.shared.clone() else {
            return String::new();
        };
        let kv_sets = crate::inferlet::process::residency::kv_working_sets_for(
            &[pid],
            self.model,
            self.engine,
        );
        let rs_sets =
            crate::inferlet::process::residency::rs_working_set_ids(pid, self.model, self.engine);
        let rs = if rs_sets.is_empty() {
            Vec::new()
        } else {
            stores.rs.lock().unwrap().private_slot_refs(&rs_sets)
        };
        let kv = crate::store::registry::with_kv_lock(&stores.kv, "planner-sources", |kv| {
            let groups: Vec<_> = kv_sets.into_iter().flatten().collect();
            kv.movable_resident_pages_each(&groups)
                .into_iter()
                .map(|pages| pages.len())
                .sum::<usize>()
        });
        let pool = shared.lock().unwrap();
        let rs: Vec<String> = rs
            .iter()
            .flat_map(|(engine, refs)| {
                let shape = pool.pool_shape(*engine);
                let pool = &pool;
                refs.iter().filter_map(move |&slot_ref| {
                    let shape = shape?;
                    let slot = pool.slot(shape, slot_ref);
                    let physical = slot.chunk;
                    Some(format!(
                        "shape {engine:?} chunk {physical} (used {})",
                        pool.pool().chunk_used(slot.chunk)
                    ))
                })
            })
            .collect();
        format!("kv_movable_pages={kv} rs_private=[{}]", rs.join(", "))
    }

    fn chunk_census(&self, run: u32) -> String {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map(|shared| {
                let shared = shared.lock().unwrap();
                format!(
                    "{} {}",
                    shared.pool().census(run),
                    shared.pool().budget_line()
                )
            })
            .unwrap_or_default()
    }

    fn free_chunks(&self) -> u32 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or_else(
                || self.device_stats().0,
                |shared| shared.lock().unwrap().pool().free_chunks(),
            )
    }

    fn set_room_signal(&self, signal: crate::store::slots::RoomSignal) {
        let Some(stores) = crate::store::registry::try_get(self.model, self.engine) else {
            return;
        };
        if let Some(shared) = &stores.shared {
            let shared = shared.lock().unwrap();
            let list = shared.list().map(|list| list.pool);
            shared.pool().set_room_signal(
                signal.clone(),
                crate::store::slots::RoomTier::Device,
                list,
            );
        }
        crate::store::registry::with_kv_lock(&stores.kv, "planner-room-signal", |kv| {
            kv.set_room_signal(signal);
        });
    }

    fn state_chunks(&self) -> u32 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(u32::MAX, |shared| {
                shared.lock().unwrap().state_chunks_most()
            })
    }

    fn others_chunks_most(&self, pid: ProcessId) -> u32 {
        let Some(stores) = crate::store::registry::try_get(self.model, self.engine) else {
            return u32::MAX;
        };
        let Some(shared) = stores.shared.clone() else {
            return u32::MAX;
        };
        // Its own as they pack at best, and the guest state a shard states
        // less the chunks opened for its own: neither figure says too little
        // is others'.
        let own = self.own_chunks(&stores, &shared, pid, &[]);
        let used = shared.lock().unwrap().used_state_chunks();
        let guest = crate::store::vm::tracker(self.engine).map_or(0, |tracker| {
            let own = tracker.guest_chunks_of(pid).unwrap_or(0);
            tracker.stated().1.saturating_sub(own)
        });
        used.saturating_sub(own).saturating_add(guest)
    }

    fn state_chunks_most(&self) -> u32 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(u32::MAX, |shared| {
                shared.lock().unwrap().state_chunks_most()
            })
    }

    fn chunks_past_device(&self, pid: ProcessId, demand: super::Demand) -> u32 {
        let Some(stores) = crate::store::registry::try_get(self.model, self.engine) else {
            return 0;
        };
        let Some(shared) = stores.shared.clone() else {
            return 0;
        };
        let asks = {
            let pool = shared.lock().unwrap();
            let mut asks = pool.state_takes(demand.rs);
            asks.extend(pool.list().map(|list| (list.pool, demand.kv_pages.into())));
            asks
        };
        self.own_chunks(&stores, &shared, pid, &asks)
            .saturating_sub(self.state_chunks_most())
    }

    fn pack_kv(&self) -> u32 {
        self.with_kv_take("planner-pack", |kv| kv.pack_room())
    }

    fn packs_kv(&self) -> bool {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .is_none_or(|shared| shared.lock().unwrap().packs_now())
    }

    fn longest_run_most(&self) -> u32 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(u32::MAX, |shared| {
                shared.lock().unwrap().pool().longest_run_most()
            })
    }

    fn guest_pages_of(&self, pid: ProcessId) -> u64 {
        self.guest_fixed_pages_of(pid).unwrap_or(0)
    }

    fn guest_device_pages_of(&self, pid: ProcessId) -> u64 {
        self.guest_fixed_pages_of(pid).unwrap_or(0)
    }

    fn guest_closes(&self) -> u64 {
        crate::store::vm::tracker(self.engine).map_or(0, |tracker| tracker.guest_closes())
    }

    fn guest_state_all_of(&self, pid: ProcessId) -> bool {
        crate::store::vm::tracker(self.engine).is_some_and(|tracker| {
            tracker.guest_open() <= tracker.guest_chunks_of(pid).unwrap_or(0)
        })
    }

    fn ask_again(&self) -> bool {
        crate::rt::has_runtime()
            && crate::store::vm::tracker(self.engine).is_some_and(|tracker| tracker.ask_again())
    }

    fn asking(&self) -> bool {
        crate::store::vm::tracker(self.engine).is_some_and(|tracker| tracker.asking())
    }

    fn device_refuses(&self) -> bool {
        crate::store::vm::tracker(self.engine).is_some_and(|tracker| tracker.device_refuses())
    }

    fn back_more(&self, room: u64, kv: u32, rs: RsUnits, then: Box<dyn FnOnce() + Send>) {
        let state = crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(0, |shared| shared.lock().unwrap().chunks_for(rs));
        let kv = u64::from(kv.div_ceil(self.chunks_as_pages(1).max(1)));
        let chunks = u32::try_from(room + state + kv).unwrap_or(u32::MAX);
        let engine = self.engine;
        crate::rt::spawn(async move {
            let ask = vec![::engine::wire::ShardMutation::BackMore { chunks }];
            if let Err(why) = crate::scheduler::pin_vm(engine, ask).await {
                tracing::warn!(%why, chunks, "the device was not asked for the segments it refused");
            }
            if let Some(tracker) = crate::store::vm::tracker(engine) {
                tracker.answered();
            }
            then();
        });
    }

    fn guest_fixed_pages_of(&self, pid: ProcessId) -> Option<u64> {
        let chunks = crate::store::vm::tracker(self.engine)?.guest_chunks_of(pid)?;
        Some(u64::from(self.chunks_as_pages(chunks)))
    }

    fn room_gives(&self) -> u64 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(0, |shared| shared.lock().unwrap().pool().room_gives())
    }

    fn room_changes(&self) -> u64 {
        let shared = crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared);
        match shared {
            Some(shared) => {
                let shared = shared.lock().unwrap();
                shared
                    .pool()
                    .room_gives()
                    .wrapping_add(shared.pool().room_changes())
            }
            None => self
                .room_gives()
                .wrapping_add(u64::from(self.device_stats().0) << 32),
        }
    }

    fn chunk_occupants(&self, pids: &[ProcessId]) -> ChunkMap {
        let Some(stores) = crate::store::registry::try_get(self.model, self.engine) else {
            return ChunkMap::default();
        };
        let Some(shared) = stores.shared.clone() else {
            return ChunkMap::default();
        };
        let sets =
            crate::inferlet::process::residency::kv_working_sets_for(pids, self.model, self.engine);
        // Their state's slots (records, its lists and windows): every slot of
        // every shape a candidate holds empties with it. Read before the
        // pools' locks, as the state store takes the shared pool's itself.
        #[allow(clippy::type_complexity)]
        let state: Vec<(ProcessId, Vec<(::engine::chunk::ShapeId, Vec<u32>)>)> = pids
            .iter()
            .map(|&pid| {
                let sets = crate::inferlet::process::residency::rs_working_set_ids(
                    pid,
                    self.model,
                    self.engine,
                );
                let refs = if sets.is_empty() {
                    Vec::new()
                } else {
                    stores.rs.lock().unwrap().private_slot_refs(&sets)
                };
                (pid, refs)
            })
            .collect();
        // The kv lock first, then the shared pool's: the order kv takes.
        crate::store::registry::with_kv_lock(&stores.kv, "planner-chunks", |kv| {
            let pool = shared.lock().unwrap();
            let Some(list) = pool.list() else {
                return ChunkMap::default();
            };
            let mut by: std::collections::BTreeMap<u32, (u32, Vec<(ProcessId, u32)>)> =
                std::collections::BTreeMap::new();
            // Every process's movable pages read in one walk of the
            // running sets' pages ([`crate::store::kv::KvStore::movable_resident_pages_each`]).
            let (named, groups): (Vec<ProcessId>, Vec<std::collections::HashSet<_>>) = pids
                .iter()
                .zip(sets)
                .filter_map(|(&pid, sets)| sets.map(|sets| (pid, sets)))
                .unzip();
            let movable = kv.movable_resident_pages_each(&groups);
            // Counted by physical chunk in one table the pool's size, its
            // touched chunks reset after each process: no map per page.
            let total = pool.pool().total_chunks() as usize;
            let mut counts = vec![0u32; total];
            let mut used = vec![0u32; total];
            let mut touched: Vec<u32> = Vec::new();
            for (pid, pages) in named.iter().zip(movable) {
                for page in pages {
                    let Some(credit) = kv.credit_ref(page) else {
                        continue;
                    };
                    let slot = pool.slot(list.pool, credit);
                    let physical = slot.chunk;
                    let at = physical as usize;
                    if counts[at] == 0 {
                        touched.push(physical);
                        used[at] = pool.pool().chunk_used(slot.chunk);
                    }
                    counts[at] += 1;
                }
                for physical in touched.drain(..) {
                    let at = physical as usize;
                    by.entry(physical)
                        .or_insert_with(|| (used[at], Vec::new()))
                        .1
                        .push((*pid, counts[at]));
                    counts[at] = 0;
                }
            }
            for (pid, refs) in &state {
                let mut counts: std::collections::BTreeMap<u32, u32> = Default::default();
                for (engine, refs) in refs {
                    let Some(shape) = pool.pool_shape(*engine) else {
                        continue;
                    };
                    for &slot_ref in refs {
                        let slot = pool.slot(shape, slot_ref);
                        let physical = slot.chunk;
                        *counts.entry(physical).or_default() += 1;
                        by.entry(physical)
                            .or_insert_with(|| (pool.pool().chunk_used(slot.chunk), Vec::new()));
                    }
                }
                for (physical, slots) in counts {
                    let entry = by.get_mut(&physical).expect("entered");
                    match entry.1.iter_mut().find(|(held, _)| held == pid) {
                        Some((_, count)) => *count += slots,
                        None => entry.1.push((*pid, slots)),
                    }
                }
            }
            ChunkMap {
                held: by
                    .into_iter()
                    .map(|(chunk, (used, by))| ChunkHeld { chunk, used, by })
                    .collect(),
                free: pool.pool().state_open_chunks(),
                headroom: Some(pool.pool().headroom()),
            }
        })
    }

    fn chunks_as_pages(&self, chunks: u32) -> u32 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(0, |shared| {
                let slots = shared.lock().unwrap().list_slots_for_chunks(chunks);
                u32::try_from(slots).unwrap_or(u32::MAX)
            })
    }

    fn pages_bytes(&self, pages: u32) -> u64 {
        crate::store::registry::try_get(self.model, self.engine)
            .and_then(|stores| stores.shared)
            .map_or(0, |shared| {
                let shared = shared.lock().unwrap();
                let chunk = shared.list_slots_for_chunks(1).max(1);
                u64::from(pages).div_ceil(chunk) * shared.pool().chunk_bytes()
            })
    }

    fn rs_as_pages(&self, rs: RsUnits) -> u32 {
        if rs.is_zero() {
            return 0;
        }
        let stores = crate::store::registry::get(self.model, self.engine);
        let Some(shared) = stores.shared.as_ref() else {
            return 0;
        };
        let slots = shared.lock().unwrap().list_slots_for(rs);
        u32::try_from(slots).unwrap_or(u32::MAX)
    }

    fn reclaim_idle(&self, short: IdleShort) -> IdleReclaim {
        if short.chunks > 0 {
            let freed = self.with_kv_tagged("planner-reclaim-chunks", |kv| {
                kv.reclaim_chunks(short.chunks, crate::policy::retention::Installed)
            });
            if freed > 0 {
                return IdleReclaim {
                    freed: freed as u32,
                    returning: 0,
                };
            }
        }
        let (pages, returning, shared) = if short.kv_pages > 0 {
            self.with_kv_tagged("planner-reclaim-idle", |kv| {
                let pages =
                    kv.reclaim_cache(short.kv_pages as usize, crate::policy::retention::Installed);
                (pages, kv.reclaim_returning(), kv.page_pool().is_shared())
            })
        } else {
            (0, 0, false)
        };
        // On a shared pool state's chunks are kv's too: what kv's cache
        // left short, its checkpoints may give.
        let covered = pages.max(returning);
        let slots = if short.rs || (shared && covered < short.kv_pages as usize) {
            self.with_rs(|rs| rs.reclaim_cache(crate::policy::retention::Installed))
        } else {
            0
        };
        IdleReclaim {
            freed: (pages + slots) as u32,
            returning: returning as u32,
        }
    }

    fn reclaimable_idle(&self) -> u32 {
        self.with_kv_tagged("planner-reclaimable-idle", |kv| {
            kv.reclaimable_cache_pages()
        })
    }

    fn holds_idle(&self) -> bool {
        self.with_kv_tagged("planner-holds-idle", |kv| kv.holds_cache())
            || self.with_rs(|rs| rs.holds_checkpoints())
    }

    fn readers_hold(&self) -> bool {
        self.with_kv_tagged("planner-readers", |kv| kv.readers_hold())
    }

    fn idle_room(&self) -> u32 {
        let pages = self.with_kv_tagged("planner-idle-room", |kv| kv.reclaimable_cache_pages_now());
        let state = self.with_rs(|rs| rs.cache_only());
        pages.saturating_add(self.rs_as_pages(state))
    }

    fn suspend_capable(&self) -> bool {
        self.suspend_capable
    }

    fn locus(&self) -> (usize, usize) {
        (self.model, self.engine)
    }

    fn reserve_device(
        &self,
        count: u32,
    ) -> Option<Vec<crate::store::kv::page_table::PhysicalKvPageId>> {
        self.with_kv_take("planner-reserve", |kv| {
            kv.reserve_device_pages(count as usize)
        })
    }

    fn freed(&self) {
        crate::store::shared::room_changed(self.engine);
    }

    fn reserve_device_up_to(
        &self,
        count: u32,
    ) -> Vec<crate::store::kv::page_table::PhysicalKvPageId> {
        self.with_kv_take("planner-reserve-up-to", |kv| {
            let take = (kv.free_committed() as u32).min(count);
            if take == 0 {
                return Vec::new();
            }
            kv.reserve_device_pages(take as usize).unwrap_or_default()
        })
    }

    fn release_device(&self, pages: Vec<crate::store::kv::page_table::PhysicalKvPageId>) {
        self.with_kv_tagged("planner-release", |kv| {
            kv.release_device_reservation(pages);
        });
    }

    fn repack_device(
        &self,
        pages: Vec<crate::store::kv::page_table::PhysicalKvPageId>,
    ) -> Vec<crate::store::kv::page_table::PhysicalKvPageId> {
        if crate::store::registry::try_get(self.model, self.engine)
            .is_none_or(|stores| stores.shared.is_none())
        {
            return pages;
        }
        self.with_kv_take("planner-repack", |kv| kv.repack_reserved(pages))
    }

    fn reserve_rs(&self, need: RsUnits) -> Option<crate::store::rs::RsGrant> {
        self.with_rs_take(|rs| rs.reserve(need))
    }

    fn release_rs(&self, grant: crate::store::rs::RsGrant) {
        self.with_rs(|rs| rs.release_reservation(grant));
    }

    fn reclaim_sharing(&self, working_sets: &[crate::store::rs::RsWorkingSetId]) -> usize {
        self.with_rs(|rs| rs.reclaim_sharing(working_sets))
    }

    fn restate_movable(&self) {
        if crate::store::vm::tracker(self.engine).is_none() {
            return;
        }
        let keys = &crate::policy::retention::Installed;
        self.with_kv_tagged("planner-movable", |kv| kv.restate_movable(keys));
        self.with_rs(|rs| rs.restate_movable(keys));
    }

    fn drop_disallowed(&self) -> usize {
        use crate::policy::retention::Installed;
        let tracker = crate::store::vm::tracker(self.engine);
        let slots = tracker
            .as_ref()
            .map_or(0, |_| self.with_rs(|rs| rs.drop_disallowed(Installed)));
        let dropped =
            slots + self.with_kv_tagged("planner-tiers", |kv| kv.drop_disallowed(Installed));
        if let Some(tracker) = tracker.filter(|_| dropped > 0) {
            tracker
                .release_idle
                .store(true, std::sync::atomic::Ordering::Release);
        }
        dropped
    }
}
