//! $P$ independent wait-all cohort quorums for pipeline-parallel scheduling
//! (Rev 7 §2.5, Phase 2 Track D).
//!
//! - When `pp == 1` (`W == 1`), `CohortScheduler` holds a single `Cohort 0`
//!   backed directly by `FramePolicy`, guaranteeing **100% identical** scheduling
//!   decisions to `main`.
//! - When `pp > 1` (`W = pp`), sequences are partitioned across `W` persistent
//!   cohorts (`Cohort 0 .. W-1`) mapped to `WaveSlot(0 .. W-1)`:
//!   - Autoregressive decode enforces `F_lane = 1` (at most 1 decode step in flight
//!     per sequence until Stage `P-1` `StepSettled` commits its token).
//!   - Chunked prefill is exempted (`F_lane = W`): non-final chunks of a single
//!     long prompt occupy up to `W` concurrent `WaveSlot`s across Stages `0..P-1`
//!     without waiting for Stage `P-1` settlement between chunks.
//!   - At `StepSettled` / departure boundaries, idle sequences rebalance from
//!     overloaded cohorts to underloaded cohorts at zero data-movement cost.

use std::collections::{BTreeMap, BTreeSet};

use engine::wire::{CohortId, WaveSlot};

use super::ProcessId;
use super::frame::{FramePlan, FramePolicy, QueuedFireIds};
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

/// One cohort's scheduled dispatch decision paired with its [`CohortId`] and [`WaveSlot`].
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct CohortDispatch {
    pub cohort: CohortId,
    pub wave_slot: WaveSlot,
    pub plan: FramePlan,
}

/// Multi-cohort pipeline scheduler wrapping `W` independent [`FramePolicy`] quorums.
pub struct CohortScheduler {
    pp_size: u32,
    wave_depth: u32,
    cohorts: Vec<FramePolicy>,
    /// Persistent assignment of each admitted lane to its cohort (`0..wave_depth`).
    lane_cohort: BTreeMap<ProcessId, u32>,
    /// Lanes with an active decode step in flight (`F_lane = 1` gate under `P > 1`).
    decode_in_flight: BTreeSet<ProcessId>,
    /// Number of concurrent non-final prefill chunks in flight per lane (`<= wave_depth`).
    prefill_in_flight: BTreeMap<ProcessId, u32>,
    /// Per-cohort currently in-flight flag (at most 1 active wave per `WaveSlot` at a time).
    cohort_in_flight: Vec<bool>,
    /// Round-robin cursor for chunked prefill waves across `0..wave_depth`.
    prefill_cursor: u32,
}

impl CohortScheduler {
    /// Creates a [`CohortScheduler`] for `pp_size` pipeline stages.
    ///
    /// When `pp_size <= 1`, creates exactly 1 cohort (`W = 1`) reducing identically
    /// to bare [`FramePolicy`].
    #[must_use]
    pub fn new(
        pp_size: u32,
        k: usize,
        max_wave_tokens: usize,
        max_wave_rows: usize,
    ) -> Self {
        let pp = pp_size.max(1);
        let wave_depth = pp;
        let cohorts = (0..wave_depth)
            .map(|_| FramePolicy::new(k, max_wave_tokens, max_wave_rows, None))
            .collect();
        Self {
            pp_size: pp,
            wave_depth,
            cohorts,
            lane_cohort: BTreeMap::new(),
            decode_in_flight: BTreeSet::new(),
            prefill_in_flight: BTreeMap::new(),
            cohort_in_flight: vec![false; wave_depth as usize],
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
            let Some((max_c, &max_n)) = sizes.iter().enumerate().max_by_key(|&(_, n)| n) else {
                break;
            };
            let Some((min_c, &min_n)) = sizes.iter().enumerate().min_by_key(|&(_, n)| n) else {
                break;
            };
            if max_n.saturating_sub(min_n) < 2 {
                break;
            }
            // Pick a deterministic idle lane in `max_c` (not in flight in decode or prefill).
            let candidate = self
                .lane_cohort
                .iter()
                .find(|&(&lane, &c)| {
                    c == max_c as u32
                        && !self.decode_in_flight.contains(&lane)
                        && !self.prefill_in_flight.contains_key(&lane)
                })
                .map(|(&lane, _)| lane);
            let Some(lane) = candidate else {
                break;
            };
            self.lane_cohort.insert(lane, min_c as u32);
            moved += 1;
        }
        moved
    }

    /// Direct access to Cohort `c`'s underlying [`FramePolicy`].
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn policy_mut(&mut self, cohort: CohortId) -> Option<&mut FramePolicy> {
        self.cohorts.get_mut(cohort.0 as usize)
    }

    /// Evaluates `FramePolicy::plan_dispatch` on Cohort `cohort` with `queued` fires.
    #[allow(dead_code)]
    pub(crate) fn plan_cohort(
        &mut self,
        cohort: CohortId,
        queued: &QueuedFireIds,
        blocked_lanes: &std::collections::HashSet<ProcessId>,
        executing: bool,
        now: Instant,
    ) -> Option<CohortDispatch> {
        let policy = self.cohorts.get_mut(cohort.0 as usize)?;
        let plan = policy.plan_dispatch(queued, blocked_lanes, executing, now);
        Some(CohortDispatch {
            cohort,
            wave_slot: WaveSlot(cohort.0 % self.wave_depth),
            plan,
        })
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
        assert!(sched.policy_mut(CohortId(0)).is_some());
        let mut bare = FramePolicy::new(2, 64, 4096, None);
        let now = Instant::now();

        let l1 = ProcessId::new_v4();
        let l2 = ProcessId::new_v4();
        assert_eq!(sched.admit_lane(l1), CohortId(0));
        assert_eq!(sched.admit_lane(l2), CohortId(0));

        // Identical empty-queue plan.
        let q = QueuedFireIds::default();
        let blocked = HashSet::new();
        let d = sched.plan_cohort(CohortId(0), &q, &blocked, false, now).unwrap();
        let b = bare.plan_dispatch(&q, &blocked, false, now);
        assert_eq!(d.cohort, CohortId(0));
        assert_eq!(d.wave_slot, WaveSlot(0));
        assert_eq!(format!("{:?}", d.plan), format!("{b:?}"));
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
