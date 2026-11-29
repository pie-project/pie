//! $P$ independent wait-all cohort quorums for pipeline-parallel scheduling
//! (Rev 7 §2.5, Phase 2 Track D).
//!
//! `CohortScheduler` is the single canonical frame scheduler inside
//! [`super::worker::BatchScheduler`]:
//! - When `pp == 1` (`W == 1`), `CohortScheduler` holds a single `Cohort 0`
//!   backed directly by [`FramePolicy`], delegating 1-to-1 with **zero
//!   divergence** from `main`.
//! - When `pp > 1` (`W = pp`), sequences are partitioned across `W` persistent
//!   cohorts (`Cohort 0 .. W-1`) mapped to `WaveSlot(0 .. W-1)`:
//!   - Autoregressive decode enforces `F_lane = 1` (at most 1 decode step in flight
//!     per sequence until Stage `P-1` `StepSettled` commits its token).
//!   - Chunked prefill is exempted (`F_lane = W`): non-final chunks of a single
//!     long prompt occupy up to `W` concurrent `WaveSlot`s across Stages `0..P-1`
//!     without waiting for Stage `P-1` settlement between chunks.
//!   - At `StepSettled` / departure boundaries, idle sequences rebalance from
//!     overloaded cohorts to underloaded cohorts at zero data-movement cost.
//!   - Mid-pipeline faults isolate only the failing `WaveSlot`, leaving the
//!     remaining `W - 1` cohorts unaffected.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Duration;

use engine::wire::{CohortId, WaveSlot};

use super::ProcessId;
use super::frame::{FramePlan, FramePolicy, FrameStamp, QueuedFireIds};
use super::stats::SchedulerStats;
use crate::engine::WorkItemCompletion;
use crate::rt::Instant;

/// Whether a submitted step is autoregressive decode (`F_lane = 1` under `P > 1`)
/// or a non-final prefill chunk (`F_lane = W` pipelining exemption under `P > 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    /// Autoregressive decode (or final prefill chunk that produces sampled token).
    Decode,
    /// Non-final chunked prefill micro-batch (no autoregressive dependency on Stage `P-1`).
    PrefillChunk,
}

/// Multi-cohort pipeline scheduler wrapping `W` independent [`FramePolicy`] quorums.
pub struct CohortScheduler {
    pp_size: u32,
    wave_depth: u32,
    cohorts: Vec<FramePolicy>,
    /// Persistent assignment of each admitted lane to its cohort (`0..wave_depth`).
    lane_cohort: BTreeMap<ProcessId, u32>,
    /// Owning guest process of each admitted lane (distinct from pipeline `lane` ID).
    lane_owner: BTreeMap<ProcessId, ProcessId>,
    /// Lanes with an active decode step in flight (`F_lane = 1` gate under `P > 1`).
    decode_in_flight: BTreeSet<ProcessId>,
    /// Number of concurrent non-final prefill chunks in flight per lane (`<= wave_depth`).
    prefill_in_flight: BTreeMap<ProcessId, u32>,
    /// Per-cohort currently in-flight flag (at most 1 active wave per `WaveSlot` at a time).
    cohort_in_flight: Vec<bool>,
    /// Round-robin cursor for framed cohort dispatch across `0..wave_depth`.
    dispatch_cursor: usize,
    /// Round-robin cursor for chunked prefill waves across `0..wave_depth`.
    prefill_cursor: u32,
}

impl CohortScheduler {
    /// Creates a [`CohortScheduler`] for `pp_size` pipeline stages.
    ///
    /// When `pp_size <= 1`, creates exactly 1 cohort (`W = 1`) reducing identically
    /// to bare [`FramePolicy`].
    #[must_use]
    pub fn new(pp_size: u32, k: usize, max_wave_rows: usize, max_wave_tokens: usize) -> Self {
        Self::with_stats(pp_size, k, max_wave_rows, max_wave_tokens, 0, None)
    }

    /// Creates a [`CohortScheduler`] wired with scheduler stats and readout bounds.
    #[must_use]
    pub(crate) fn with_stats(
        pp_size: u32,
        k: usize,
        max_wave_rows: usize,
        max_wave_tokens: usize,
        max_wave_readouts: usize,
        stats: Option<Arc<SchedulerStats>>,
    ) -> Self {
        let pp = pp_size.max(1);
        let wave_depth = pp;
        let cohorts = (0..wave_depth)
            .map(|_| {
                let mut policy = FramePolicy::new(k, max_wave_rows, max_wave_tokens, stats.clone());
                if max_wave_readouts > 0 {
                    policy = policy.with_max_wave_readouts(max_wave_readouts);
                }
                policy
            })
            .collect();
        Self {
            pp_size: pp,
            wave_depth,
            cohorts,
            lane_cohort: BTreeMap::new(),
            lane_owner: BTreeMap::new(),
            decode_in_flight: BTreeSet::new(),
            prefill_in_flight: BTreeMap::new(),
            cohort_in_flight: vec![false; wave_depth as usize],
            dispatch_cursor: 0,
            prefill_cursor: 0,
        }
    }

    #[must_use]
    pub const fn pp_size(&self) -> u32 {
        self.pp_size
    }

    #[must_use]
    pub const fn wave_depth(&self) -> u32 {
        self.wave_depth
    }

    #[must_use]
    pub fn cohort_of(&self, lane: ProcessId) -> Option<CohortId> {
        self.lane_cohort.get(&lane).copied().map(CohortId)
    }

    #[must_use]
    pub fn cohort_sizes(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.wave_depth as usize];
        for &c in self.lane_cohort.values() {
            counts[c as usize] += 1;
        }
        counts
    }

    /// Admits `lane` into the least-loaded cohort (`Cohort 0` always when `P = 1`).
    pub fn admit_lane(&mut self, lane: ProcessId) -> CohortId {
        if let Some(&existing) = self.lane_cohort.get(&lane) {
            return CohortId(existing);
        }
        let target = if self.wave_depth == 1 {
            0
        } else {
            let sizes = self.cohort_sizes();
            sizes
                .iter()
                .enumerate()
                .min_by_key(|&(idx, &count)| (count, idx))
                .map_or(0, |(idx, _)| idx as u32)
        };
        self.lane_cohort.insert(lane, target);
        CohortId(target)
    }

    /// Removes `lane` on departure and triggers zero-copy cohort rebalancing.
    pub fn remove_lane(&mut self, lane: ProcessId) {
        self.lane_cohort.remove(&lane);
        self.lane_owner.remove(&lane);
        self.decode_in_flight.remove(&lane);
        self.prefill_in_flight.remove(&lane);
        self.rebalance_idle_lanes();
    }

    /// Checks whether `lane` may submit a step of `kind` under Rev 7 §2.5 runahead rules:
    /// - `P = 1`: unrestricted (delegated to `FramePolicy` identical to `main`).
    /// - `P > 1, StepKind::Decode`: `F_lane = 1` (blocked while a decode step is in flight).
    /// - `P > 1, StepKind::PrefillChunk`: `F_lane = W` (up to `wave_depth` chunks concurrently).
    #[must_use]
    pub fn can_admit_step(&self, lane: ProcessId, kind: StepKind) -> bool {
        if self.pp_size <= 1 {
            return true;
        }
        match kind {
            StepKind::Decode => !self.decode_in_flight.contains(&lane),
            StepKind::PrefillChunk => {
                let in_flight = self.prefill_in_flight.get(&lane).copied().unwrap_or(0);
                in_flight < self.wave_depth
            }
        }
    }

    /// Allocates a [`WaveSlot`] for one step of `lane` (returning `None` if runahead
    /// ceiling or wave-slot occupancy prevents dispatch right now).
    pub fn start_step(&mut self, lane: ProcessId, kind: StepKind) -> Option<(CohortId, WaveSlot)> {
        if !self.can_admit_step(lane, kind) {
            return None;
        }
        let assigned = self.admit_lane(lane);
        if self.pp_size <= 1 {
            return Some((CohortId(0), WaveSlot(0)));
        }
        match kind {
            StepKind::Decode => {
                let c = assigned.0 as usize;
                if self.cohort_in_flight[c] {
                    return None;
                }
                self.decode_in_flight.insert(lane);
                self.cohort_in_flight[c] = true;
                Some((assigned, WaveSlot(assigned.0)))
            }
            StepKind::PrefillChunk => {
                // Chunked prefill may claim any free wave slot across 0..W!
                for offset in 0..self.wave_depth {
                    let slot = (self.prefill_cursor + offset) % self.wave_depth;
                    if !self.cohort_in_flight[slot as usize] {
                        self.cohort_in_flight[slot as usize] = true;
                        self.prefill_cursor = (slot + 1) % self.wave_depth;
                        *self.prefill_in_flight.entry(lane).or_insert(0) += 1;
                        return Some((CohortId(slot), WaveSlot(slot)));
                    }
                }
                None
            }
        }
    }

    /// Marks `wave_slot` settled at Stage `P-1` `StepSettled`, releasing `lanes`
    /// and rebalancing any idle sequences across cohorts at zero data-movement cost.
    pub fn on_wave_settled(&mut self, wave_slot: WaveSlot, settled_lanes: &[(ProcessId, StepKind)]) {
        if let Some(flag) = self.cohort_in_flight.get_mut(wave_slot.0 as usize) {
            *flag = false;
        }
        for &(lane, kind) in settled_lanes {
            match kind {
                StepKind::Decode => {
                    self.decode_in_flight.remove(&lane);
                }
                StepKind::PrefillChunk => {
                    if let Some(count) = self.prefill_in_flight.get_mut(&lane) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            self.prefill_in_flight.remove(&lane);
                        }
                    }
                }
            }
        }
        self.rebalance_idle_lanes();
    }

    /// Isolates a mid-pipeline stage fault on `wave_slot`: clears only `wave_slot`'s
    /// in-flight state and affected lanes while leaving all other `W - 1` cohorts intact.
    pub fn on_wave_fault(&mut self, wave_slot: WaveSlot, faulted_lanes: &[ProcessId]) {
        if let Some(flag) = self.cohort_in_flight.get_mut(wave_slot.0 as usize) {
            *flag = false;
        }
        for &lane in faulted_lanes {
            self.decode_in_flight.remove(&lane);
            self.prefill_in_flight.remove(&lane);
        }
    }

    /// Rebalances idle (not-in-flight) sequences from overloaded cohorts to
    /// underloaded cohorts whenever `max - min >= 2` (Rev 7 §2.5).
    ///
    /// Returns the number of sequences migrated.
    pub fn rebalance_idle_lanes(&mut self) -> usize {
        if self.wave_depth <= 1 {
            return 0;
        }
        let mut moved = 0usize;
        loop {
            let sizes = self.cohort_sizes();
            let Some((min_c, &min_n)) = sizes.iter().enumerate().min_by_key(|&(_, n)| n) else {
                break;
            };
            // Consider overloaded cohorts in descending size order so one busy cohort
            // does not block rebalancing from another eligible overloaded cohort.
            let mut overloaded: Vec<(usize, usize)> = sizes
                .iter()
                .enumerate()
                .filter(|&(_, &n)| n.saturating_sub(min_n) >= 2)
                .map(|(idx, &n)| (idx, n))
                .collect();
            overloaded.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut migrated = false;
            for (src_c, _) in overloaded {
                if self.cohorts[src_c].has_queued_frames() {
                    continue;
                }
                let candidate = self
                    .lane_cohort
                    .iter()
                    .find(|&(&lane, &c)| {
                        c == src_c as u32
                            && !self.decode_in_flight.contains(&lane)
                            && !self.prefill_in_flight.contains_key(&lane)
                    })
                    .map(|(&lane, _)| lane);
                let Some(lane) = candidate else {
                    continue;
                };
                self.cohorts[src_c].on_lane_leave(lane, None, true);
                self.lane_cohort.insert(lane, min_c as u32);
                if let Some(&owner) = self.lane_owner.get(&lane) {
                    self.cohorts[min_c].on_lane_open(lane, owner);
                }
                moved += 1;
                migrated = true;
                break;
            }
            if !migrated {
                break;
            }
        }
        moved
    }

    // -------------------------------------------------------------------------
    // Canonical `BatchScheduler` lifecycle interface (W=1 delegates 1-to-1 to
    // `cohorts[0]`; W>1 coordinates `W` independent wait-all cohort quorums).
    // -------------------------------------------------------------------------

    #[inline]
    fn cohort_index_for_lane(&self, lane: ProcessId) -> usize {
        if self.wave_depth <= 1 {
            0
        } else {
            self.lane_cohort
                .get(&lane)
                .map_or(0, |&c| (c as usize) % self.cohorts.len())
        }
    }

    pub(crate) fn preload_free_slots(&mut self, slots: usize) {
        for c in &mut self.cohorts {
            c.preload_free_slots(slots);
        }
    }

    #[must_use]
    pub(crate) fn single_slot(&self) -> bool {
        self.cohorts[0].single_slot()
    }

    #[must_use]
    pub(crate) fn has_pending_binds(&self) -> bool {
        self.cohorts.iter().any(FramePolicy::has_pending_binds)
    }

    #[must_use]
    pub(crate) fn queued_widest(&self) -> usize {
        self.cohorts
            .iter()
            .map(FramePolicy::queued_widest)
            .max()
            .unwrap_or(0)
    }

    #[must_use]
    pub(crate) fn sealed_widest(&self) -> usize {
        self.cohorts
            .iter()
            .map(FramePolicy::sealed_widest)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn cap_fires(&mut self, rows: usize) {
        for c in &mut self.cohorts {
            c.cap_fires(rows);
        }
    }

    pub(crate) fn refuse_held(&mut self, owner: ProcessId) -> Vec<u64> {
        if self.wave_depth <= 1 {
            return self.cohorts[0].refuse_held(owner);
        }
        let mut fires = Vec::new();
        for c in &mut self.cohorts {
            fires.extend(c.refuse_held(owner));
        }
        fires
    }

    #[must_use]
    pub(crate) fn cut_owed_by(&self) -> (usize, Option<ProcessId>) {
        if self.wave_depth <= 1 {
            return self.cohorts[0].cut_owed_by();
        }
        self.cohorts
            .iter()
            .map(FramePolicy::cut_owed_by)
            .max_by_key(|&(rows, _)| rows)
            .unwrap_or((0, None))
    }

    #[must_use]
    pub(crate) fn is_joining(&self) -> bool {
        self.cohorts.iter().any(FramePolicy::is_joining)
    }

    #[must_use]
    pub(crate) fn has_queued_frames(&self) -> bool {
        self.cohorts.iter().any(FramePolicy::has_queued_frames)
    }

    #[must_use]
    pub(crate) fn debug_summary(&self) -> String {
        if self.wave_depth <= 1 {
            return self.cohorts[0].debug_summary();
        }
        let mut out = format!(
            "cohorts={} in_flight={:?} sizes={:?}\n",
            self.wave_depth,
            self.cohort_in_flight,
            self.cohort_sizes()
        );
        for (idx, c) in self.cohorts.iter().enumerate() {
            out.push_str(&format!("[cohort {idx}] {}\n", c.debug_summary()));
        }
        out
    }

    pub(crate) fn record_rider_wave(&mut self, wave_slot: WaveSlot) {
        let idx = (wave_slot.0 as usize) % self.cohorts.len();
        self.cohorts[idx].record_rider_wave();
    }

    pub(crate) fn on_execution_slot_released(&mut self, pid: ProcessId) {
        for c in &mut self.cohorts {
            c.on_execution_slot_released(pid);
        }
    }

    pub(crate) fn on_execution_slot_consumed(&mut self, pid: ProcessId) {
        for c in &mut self.cohorts {
            c.on_execution_slot_consumed(pid);
        }
    }

    pub(crate) fn on_admission_queued(&mut self, pid: ProcessId) {
        for c in &mut self.cohorts {
            c.on_admission_queued(pid);
        }
    }

    pub(crate) fn on_admission_dequeued(&mut self, pid: ProcessId) {
        for c in &mut self.cohorts {
            c.on_admission_dequeued(pid);
        }
    }

    pub(crate) fn on_slotted_terminate(&mut self, pid: ProcessId) {
        for c in &mut self.cohorts {
            c.on_slotted_terminate(pid);
        }
    }

    pub(crate) fn on_process_suspend(&mut self, owner: ProcessId) {
        for c in &mut self.cohorts {
            c.on_process_suspend(owner);
        }
    }

    pub(crate) fn on_process_resume(&mut self, owner: ProcessId) {
        for c in &mut self.cohorts {
            c.on_process_resume(owner);
        }
    }

    pub(crate) fn on_process_leave(&mut self, owner: ProcessId) {
        for c in &mut self.cohorts {
            c.on_process_leave(owner);
        }
        let mut owned: Vec<ProcessId> = self
            .lane_owner
            .iter()
            .filter_map(|(&lane, &o)| (o == owner).then_some(lane))
            .collect();
        if self.lane_cohort.contains_key(&owner) && !owned.contains(&owner) {
            owned.push(owner);
        }
        for lane in owned {
            self.lane_cohort.remove(&lane);
            self.lane_owner.remove(&lane);
            self.decode_in_flight.remove(&lane);
            self.prefill_in_flight.remove(&lane);
        }
        self.rebalance_idle_lanes();
    }

    pub(crate) fn on_owner_waits(&mut self, owner: ProcessId) {
        for c in &mut self.cohorts {
            c.on_owner_waits(owner);
        }
    }

    pub(crate) fn on_owner_unblocked(&mut self, owner: ProcessId) {
        for c in &mut self.cohorts {
            c.on_owner_unblocked(owner);
        }
    }

    pub(crate) fn on_owner_away(&mut self, owner: ProcessId) {
        for c in &mut self.cohorts {
            c.on_owner_away(owner);
        }
    }

    pub(crate) fn on_bind_enqueued(&mut self, pid: Option<ProcessId>) {
        for c in &mut self.cohorts {
            c.on_bind_enqueued(pid);
        }
    }

    pub(crate) fn on_bind_completed(&mut self, pid: Option<ProcessId>) {
        for c in &mut self.cohorts {
            c.on_bind_completed(pid);
        }
    }

    pub(crate) fn on_lane_open(&mut self, lane: ProcessId, owner: ProcessId) {
        self.lane_owner.insert(lane, owner);
        let idx = if self.wave_depth <= 1 {
            0
        } else {
            self.admit_lane(lane).0 as usize
        };
        self.cohorts[idx].on_lane_open(lane, owner);
    }

    pub(crate) fn on_lane_park(&mut self, lane: ProcessId, seq: u64) {
        let idx = self.cohort_index_for_lane(lane);
        self.cohorts[idx].on_lane_park(lane, seq);
    }

    pub(crate) fn on_lane_waits(&mut self, lane: ProcessId, completion: WorkItemCompletion) {
        let idx = self.cohort_index_for_lane(lane);
        self.cohorts[idx].on_lane_waits(lane, completion);
    }

    pub(crate) fn on_frame_truncated(&mut self, lane: ProcessId, seq: u64, submitted: u32) {
        let idx = self.cohort_index_for_lane(lane);
        self.cohorts[idx].on_frame_truncated(lane, seq, submitted);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_fire_reading(
        &mut self,
        stamp: FrameStamp,
        owner: Option<ProcessId>,
        fire_id: u64,
        tokens: usize,
        rows: usize,
        readouts: usize,
        rung_rows: usize,
        program: u64,
    ) {
        if let Some(o) = owner {
            self.lane_owner.insert(stamp.lane, o);
        }
        let idx = if self.wave_depth <= 1 {
            0
        } else {
            self.admit_lane(stamp.lane).0 as usize
        };
        self.cohorts[idx].on_fire_reading(
            stamp, owner, fire_id, tokens, rows, readouts, rung_rows, program,
        );
    }

    pub(crate) fn on_fire_rejected_at_admission(
        &mut self,
        stamp: FrameStamp,
        owner: Option<ProcessId>,
    ) {
        let idx = self.cohort_index_for_lane(stamp.lane);
        self.cohorts[idx].on_fire_rejected_at_admission(stamp, owner);
    }

    pub(crate) fn on_lane_leave(
        &mut self,
        lane: ProcessId,
        owner: Option<ProcessId>,
        purge_queued: bool,
    ) {
        let idx = self.cohort_index_for_lane(lane);
        self.cohorts[idx].on_lane_leave(lane, owner, purge_queued);
        if purge_queued {
            self.remove_lane(lane);
        }
    }

    pub(crate) fn admit_post(&mut self, pipeline: ProcessId, fire: u64) -> Result<(), u64> {
        let idx = self.cohort_index_for_lane(pipeline);
        self.cohorts[idx].admit_post(pipeline, fire)
    }

    /// Plans the next cohort wave dispatch across `0..W`.
    ///
    /// When `W == 1`, delegates directly to `cohorts[0].plan_dispatch` with
    /// zero divergence from `main`.
    pub(crate) fn plan_dispatch_wave(
        &mut self,
        queued: &QueuedFireIds,
        blocked_lanes: &HashSet<ProcessId>,
        executing: bool,
        now: Instant,
    ) -> (WaveSlot, FramePlan) {
        if self.wave_depth <= 1 {
            return (
                WaveSlot(0),
                self.cohorts[0].plan_dispatch(queued, blocked_lanes, executing, now),
            );
        }
        // Enforce `F_lane = 1` for autoregressive decode under `P > 1`: lanes with
        // an in-flight decode step cannot be dispatched again until Stage `P-1` settles.
        let combined_blocked;
        let effective_blocked = if self.decode_in_flight.is_empty() {
            blocked_lanes
        } else {
            combined_blocked = blocked_lanes
                .iter()
                .copied()
                .chain(self.decode_in_flight.iter().copied())
                .collect();
            &combined_blocked
        };
        let w = self.cohorts.len();
        let mut min_hold: Option<Duration> = None;
        for offset in 0..w {
            let c = (self.dispatch_cursor + offset) % w;
            if self.cohort_in_flight[c] {
                continue;
            }
            match self.cohorts[c].plan_dispatch(queued, effective_blocked, executing, now) {
                FramePlan::Dispatch(waves) => {
                    self.dispatch_cursor = (c + 1) % w;
                    return (WaveSlot(c as u32), FramePlan::Dispatch(waves));
                }
                FramePlan::Hold(d) => {
                    min_hold = Some(min_hold.map_or(d, |old| old.min(d)));
                }
                FramePlan::Park => {}
            }
        }
        let plan = min_hold.map_or(FramePlan::Park, FramePlan::Hold);
        (WaveSlot(0), plan)
    }

    /// Claims a free [`WaveSlot`] for an unframed/rider wave (such as chunked prefill
    /// under `P > 1`, where `F_lane = W` allows up to `W` concurrent chunks).
    /// Returns `None` when all `W` wave slots are currently in flight.
    pub(crate) fn claim_rider_wave_slot(&mut self) -> Option<WaveSlot> {
        if self.wave_depth <= 1 {
            return Some(WaveSlot(0));
        }
        for offset in 0..self.wave_depth {
            let slot = (self.prefill_cursor + offset) % self.wave_depth;
            if !self.cohort_in_flight[slot as usize] {
                self.prefill_cursor = (slot + 1) % self.wave_depth;
                return Some(WaveSlot(slot));
            }
        }
        None
    }

    /// Records that a frame was posted on `wave_slot`.
    pub(crate) fn on_frame_posted_wave(
        &mut self,
        wave_slot: WaveSlot,
        framed_lanes: impl IntoIterator<Item = ProcessId>,
        all_lanes: &[(ProcessId, StepKind)],
        now: Instant,
    ) {
        let idx = (wave_slot.0 as usize) % self.cohorts.len();
        self.cohorts[idx].on_frame_posted(framed_lanes, now);
        if self.wave_depth > 1 {
            self.cohort_in_flight[idx] = true;
            for &(lane, kind) in all_lanes {
                match kind {
                    StepKind::Decode => {
                        self.decode_in_flight.insert(lane);
                    }
                    StepKind::PrefillChunk => {
                        *self.prefill_in_flight.entry(lane).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    /// Records that a frame posted on `wave_slot` retired (normally via Stage `P-1`
    /// `StepSettled`, or with `faulted == true` on a mid-pipeline fault).
    pub(crate) fn on_frame_retired_wave(
        &mut self,
        wave_slot: WaveSlot,
        lanes: &[(ProcessId, StepKind)],
        faulted: bool,
    ) {
        let idx = (wave_slot.0 as usize) % self.cohorts.len();
        self.cohorts[idx].on_frame_retired(lanes.iter().map(|(l, _)| *l));
        if self.wave_depth > 1 {
            if faulted {
                let pids: Vec<ProcessId> = lanes.iter().map(|(l, _)| *l).collect();
                self.on_wave_fault(wave_slot, &pids);
            } else {
                self.on_wave_settled(wave_slot, lanes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn p1_reduces_identically_to_single_frame_policy() {
        let mut sched = CohortScheduler::new(1, 2, 64, 4096);
        assert_eq!(sched.pp_size(), 1);
        assert_eq!(sched.wave_depth(), 1);
        let mut bare = FramePolicy::new(2, 64, 4096, None);
        let now = Instant::now();

        let l1 = ProcessId::new_v4();
        let l2 = ProcessId::new_v4();
        assert_eq!(sched.admit_lane(l1), CohortId(0));
        assert_eq!(sched.admit_lane(l2), CohortId(0));

        // Identical empty-queue plan.
        let q = QueuedFireIds::default();
        let blocked = HashSet::new();
        let (slot, plan) = sched.plan_dispatch_wave(&q, &blocked, false, now);
        let b = bare.plan_dispatch(&q, &blocked, false, now);
        assert_eq!(slot, WaveSlot(0));
        assert_eq!(format!("{plan:?}"), format!("{b:?}"));
    }

    #[test]
    fn claim_rider_wave_slot_returns_none_when_all_slots_in_flight_and_process_leave_cleans_owned_lanes() {
        let mut sched = CohortScheduler::new(2, 1, 64, 4096);
        let owner = ProcessId::new_v4();
        let lane_a = ProcessId::new_v4();
        let lane_b = ProcessId::new_v4();
        let lane_c = ProcessId::new_v4();
        sched.on_lane_open(lane_a, owner);
        sched.on_lane_open(lane_b, owner);
        sched.on_lane_open(lane_c, ProcessId::new_v4());
        assert_eq!(sched.cohort_sizes().iter().sum::<usize>(), 3);

        // Mark both wave slots in flight via posted waves.
        let now = Instant::now();
        let s0 = sched.claim_rider_wave_slot().expect("slot 0 free");
        sched.on_frame_posted_wave(s0, [], &[(lane_a, StepKind::PrefillChunk)], now);
        let s1 = sched.claim_rider_wave_slot().expect("slot 1 free");
        sched.on_frame_posted_wave(s1, [], &[(lane_b, StepKind::PrefillChunk)], now);
        assert!(
            sched.claim_rider_wave_slot().is_none(),
            "must return None when all W wave slots are in flight"
        );

        // Process departure MUST remove lanes whose owner != lane_id!
        sched.on_process_leave(owner);
        assert!(sched.cohort_of(lane_a).is_none());
        assert!(sched.cohort_of(lane_b).is_none());
        assert!(sched.cohort_of(lane_c).is_some());
    }

    #[test]
    fn pp_decode_enforces_f_lane_1_while_chunked_prefill_fills_all_w_slots() {
        let mut sched = CohortScheduler::new(4, 1, 64, 4096);
        let prompt_lane = ProcessId::new_v4();

        // Single long prompt's non-final prefill chunks occupy all W=4 WaveSlots concurrently!
        let mut claimed = Vec::new();
        for _ in 0..4 {
            let (c, ws) = sched
                .start_step(prompt_lane, StepKind::PrefillChunk)
                .expect("chunked prefill claims free wave slot");
            claimed.push((c, ws));
        }
        assert_eq!(
            claimed.iter().map(|(_, ws)| ws.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        // 5th chunk waits until one WaveSlot settles.
        assert!(sched.start_step(prompt_lane, StepKind::PrefillChunk).is_none());

        // Settle WaveSlot 0 -> chunk 5 immediately claims WaveSlot 0!
        sched.on_wave_settled(WaveSlot(0), &[(prompt_lane, StepKind::PrefillChunk)]);
        let (_, ws5) = sched
            .start_step(prompt_lane, StepKind::PrefillChunk)
            .expect("slot 0 freed");
        assert_eq!(ws5, WaveSlot(0));

        // Drain prefill chunks and test autoregressive decode F_lane = 1.
        for s in 0..4 {
            sched.on_wave_settled(WaveSlot(s), &[(prompt_lane, StepKind::PrefillChunk)]);
        }
        let decode_lane = ProcessId::new_v4();
        let (c0, ws0) = sched
            .start_step(decode_lane, StepKind::Decode)
            .expect("first decode step admitted");
        assert!(!sched.can_admit_step(decode_lane, StepKind::Decode));
        assert!(sched.start_step(decode_lane, StepKind::Decode).is_none());

        // Settling restores F_lane = 1 slot for the next token.
        sched.on_wave_settled(ws0, &[(decode_lane, StepKind::Decode)]);
        let (c1, _) = sched
            .start_step(decode_lane, StepKind::Decode)
            .expect("next decode step admitted after settle");
        assert_eq!(c0, c1);
    }

    #[test]
    fn dynamic_rebalancing_and_fault_isolation_keep_cohorts_balanced() {
        let mut sched = CohortScheduler::new(3, 1, 64, 4096);
        let lanes: Vec<ProcessId> = (0..6).map(|_| ProcessId::new_v4()).collect();
        for &l in &lanes {
            sched.admit_lane(l);
        }
        assert_eq!(sched.cohort_sizes(), vec![2, 2, 2]);

        // Both lanes in Cohort 0 depart -> sizes become [0, 2, 2] -> auto-rebalance to [1, 1, 2] or [2, 1, 1]!
        let c0_lanes: Vec<ProcessId> = lanes
            .iter()
            .copied()
            .filter(|&l| sched.cohort_of(l) == Some(CohortId(0)))
            .collect();
        for l in c0_lanes {
            sched.remove_lane(l);
        }
        let sizes = sched.cohort_sizes();
        let max_n = *sizes.iter().max().unwrap();
        let min_n = *sizes.iter().min().unwrap();
        assert!(
            max_n - min_n <= 1,
            "rebalancing must keep cohorts within 1 sequence, got {sizes:?}"
        );

        // Fault on WaveSlot 1 isolates only WaveSlot 1; WaveSlot 2 remains active.
        let active_lanes: Vec<ProcessId> = lanes
            .into_iter()
            .filter(|l| sched.cohort_of(*l).is_some())
            .collect();
        let l_c1 = active_lanes
            .iter()
            .copied()
            .find(|&l| sched.cohort_of(l) == Some(CohortId(1)))
            .unwrap();
        let l_c2 = active_lanes
            .iter()
            .copied()
            .find(|&l| sched.cohort_of(l) == Some(CohortId(2)))
            .unwrap();
        assert!(sched.start_step(l_c1, StepKind::Decode).is_some());
        assert!(sched.start_step(l_c2, StepKind::Decode).is_some());

        sched.on_wave_fault(WaveSlot(1), &[l_c1]);
        assert!(sched.can_admit_step(l_c1, StepKind::Decode));
        assert!(!sched.can_admit_step(l_c2, StepKind::Decode));
    }
}
