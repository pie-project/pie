//! Stage-scoped distributed EP rendezvous state machine and client trait (Rev 7 §3.4).
//!
//! Replaces the single-process `Mutex`/`Condvar` `Rendezvous` in
//! `engine-cuda/src/lockstep.rs` with a transport-agnostic, stage-scoped
//! state machine that composes with PP and TP and prevents straggler deadlocks
//! via bounded grace-window demotion (`busy[r] = arrived[r].is_some()`).

use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::{CommError, CommResult};

/// Configuration for one stage-scoped expert-parallel rendezvous group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EpRendezvousConfig {
    pub comm: CommId,
    pub stage: u32,
    pub ep_size: u32,
    /// Maximum microseconds to wait for remaining `busy` ranks after the first
    /// arrival before demoting stragglers and firing idle rounds.
    pub straggler_grace_us: u64,
}

/// Agreed step parameters returned to every rank in an EP group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RendezvousDecision {
    pub step_seq: u64,
    /// Common token bucket (`max(arrived_tokens)`) executed across all EP ranks
    /// so `Dispatch`/`Combine` collective buffers match identically.
    pub agreed_bucket: u32,
    /// Ranks that arrived with work in this step (all other ranks execute an
    /// idle collective round with 0 active tokens).
    pub active_ranks: Vec<u32>,
    /// True if at least one rank did not contribute live tokens and must fire
    /// an idle collective participant round.
    pub has_idle_ranks: bool,
}

impl RendezvousDecision {
    /// Returns whether `rank` should execute an idle collective participation
    /// round (`true`) or fire its own live tokens (`false`).
    #[must_use]
    pub fn fire_idle_for(&self, rank: u32) -> bool {
        !self.active_ranks.contains(&rank)
    }
}

/// Pure deterministic state machine for stage-scoped EP rendezvous (Rev 7 §3.4).
///
/// Maintains a `busy` mask and per-step `arrived` token counts. A step closes
/// immediately once every `busy` rank has arrived, or upon straggler timeout
/// (`close_on_timeout`), which demotes absent ranks (`busy[r] = arrived[r].is_some()`)
/// so stalled ranks never wedge the EP collective.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageRendezvous {
    config: EpRendezvousConfig,
    busy: Vec<bool>,
    arrived: Vec<Option<u32>>,
    step_seq: u64,
}

impl StageRendezvous {
    pub fn new(config: EpRendezvousConfig) -> CommResult<Self> {
        if config.ep_size == 0 {
            return Err(CommError::InvalidConfig(
                "EP rendezvous ep_size must be > 0".into(),
            ));
        }
        let n = config.ep_size as usize;
        Ok(Self {
            config,
            busy: vec![false; n],
            arrived: vec![None; n],
            step_seq: 0,
        })
    }

    #[must_use]
    pub fn config(&self) -> EpRendezvousConfig {
        self.config
    }

    #[must_use]
    pub fn step_seq(&self) -> u64 {
        self.step_seq
    }

    #[must_use]
    pub fn is_busy(&self, rank: u32) -> bool {
        self.busy.get(rank as usize).copied().unwrap_or(false)
    }

    #[must_use]
    pub fn arrived_count(&self) -> usize {
        self.arrived.iter().filter(|a| a.is_some()).count()
    }

    /// Updates whether `rank` currently has pending work (`busy[rank]`).
    ///
    /// If un-marking a rank as busy causes all remaining busy ranks to have
    /// already arrived (with at least one arrival), closes the step immediately.
    pub fn announce(&mut self, rank: u32, is_busy: bool) -> CommResult<Option<RendezvousDecision>> {
        let idx = self.check_rank(rank)?;
        self.busy[idx] = is_busy;
        Ok(self.try_close())
    }

    /// Records `rank`'s arrival with `local_tokens` for the current step.
    ///
    /// Automatically marks `busy[rank] = true` if `local_tokens > 0`. Returns
    /// `Some(RendezvousDecision)` as soon as every currently busy rank has arrived.
    pub fn arrive(
        &mut self,
        rank: u32,
        local_tokens: u32,
    ) -> CommResult<Option<RendezvousDecision>> {
        let idx = self.check_rank(rank)?;
        if local_tokens > 0 {
            self.busy[idx] = true;
        }
        self.arrived[idx] = Some(local_tokens);
        Ok(self.try_close())
    }

    /// Forces the current step to close after `straggler_grace_us` elapses.
    ///
    /// Every rank that failed to arrive is demoted (`busy[r] = arrived[r].is_some()`)
    /// so subsequent steps proceed without waiting on the straggler until it
    /// re-announces or arrives again. Returns `None` if zero ranks arrived.
    pub fn close_on_timeout(&mut self) -> Option<RendezvousDecision> {
        if self.arrived_count() == 0 {
            return None;
        }
        for (busy, arrived) in self.busy.iter_mut().zip(self.arrived.iter()) {
            *busy = arrived.is_some();
        }
        Some(self.finalize_step())
    }

    fn check_rank(&self, rank: u32) -> CommResult<usize> {
        if rank >= self.config.ep_size {
            return Err(CommError::RankOutOfRange {
                rank,
                world: self.config.ep_size,
            });
        }
        Ok(rank as usize)
    }

    fn try_close(&mut self) -> Option<RendezvousDecision> {
        if self.arrived_count() == 0 {
            return None;
        }
        let all_busy_arrived = self
            .busy
            .iter()
            .zip(self.arrived.iter())
            .all(|(&is_busy, arrived)| !is_busy || arrived.is_some());
        if all_busy_arrived {
            Some(self.finalize_step())
        } else {
            None
        }
    }

    fn finalize_step(&mut self) -> RendezvousDecision {
        self.step_seq += 1;
        let mut agreed_bucket = 0u32;
        let mut active_ranks = Vec::new();
        for (idx, slot) in self.arrived.iter_mut().enumerate() {
            if let Some(tokens) = slot.take() {
                agreed_bucket = agreed_bucket.max(tokens);
                if tokens > 0 {
                    active_ranks.push(idx as u32);
                }
            }
        }
        let has_idle_ranks = active_ranks.len() < self.config.ep_size as usize;
        RendezvousDecision {
            step_seq: self.step_seq,
            agreed_bucket,
            active_ranks,
            has_idle_ranks,
        }
    }
}

/// Transport-agnostic client trait for stage-scoped EP rendezvous.
pub trait EpRendezvousClient: Send + Sync {
    fn announce(&self, comm: CommId, rank: u32, is_busy: bool) -> CommResult<()>;
    fn arrive(&self, comm: CommId, rank: u32, local_tokens: u32) -> CommResult<RendezvousDecision>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(ep_size: u32) -> EpRendezvousConfig {
        EpRendezvousConfig {
            comm: CommId(10),
            stage: 1,
            ep_size,
            straggler_grace_us: 250,
        }
    }

    #[test]
    fn all_busy_ranks_close_with_max_bucket() {
        let mut rdv = StageRendezvous::new(cfg(4)).unwrap();
        for r in 0..4 {
            assert!(rdv.announce(r, true).unwrap().is_none());
        }
        assert!(rdv.arrive(0, 12).unwrap().is_none());
        assert!(rdv.arrive(1, 32).unwrap().is_none());
        assert!(rdv.arrive(2, 8).unwrap().is_none());
        let decision = rdv.arrive(3, 16).unwrap().expect("4th rank closes step");
        assert_eq!(decision.step_seq, 1);
        assert_eq!(decision.agreed_bucket, 32);
        assert_eq!(decision.active_ranks, vec![0, 1, 2, 3]);
        assert!(!decision.has_idle_ranks);
        for r in 0..4 {
            assert!(!decision.fire_idle_for(r));
        }
    }

    #[test]
    fn straggler_demotion_prevents_deadlock_and_recovers() {
        let mut rdv = StageRendezvous::new(cfg(3)).unwrap();
        rdv.announce(0, true).unwrap();
        rdv.announce(1, true).unwrap();
        rdv.announce(2, true).unwrap();

        assert!(rdv.arrive(0, 16).unwrap().is_none());
        assert!(rdv.arrive(2, 24).unwrap().is_none());

        // Rank 1 stalls past straggler_grace_us -> demoted to not-busy.
        let dec = rdv.close_on_timeout().expect("timeout closes step");
        assert_eq!(dec.step_seq, 1);
        assert_eq!(dec.agreed_bucket, 24);
        assert_eq!(dec.active_ranks, vec![0, 2]);
        assert!(dec.has_idle_ranks);
        assert!(dec.fire_idle_for(1));
        assert!(!rdv.is_busy(1));

        // Next step closes immediately with just ranks 0 and 2 (no wait for demoted rank 1).
        assert!(rdv.arrive(0, 4).unwrap().is_none());
        let dec2 = rdv.arrive(2, 8).unwrap().expect("closes without rank 1");
        assert_eq!(dec2.step_seq, 2);
        assert_eq!(dec2.agreed_bucket, 8);
        assert!(dec2.fire_idle_for(1));

        // Rank 1 recovers by arriving with live tokens -> becomes busy again.
        assert!(rdv.arrive(1, 64).unwrap().is_none());
        assert!(rdv.is_busy(1));
        assert!(rdv.arrive(0, 1).unwrap().is_none());
        let dec3 = rdv.arrive(2, 2).unwrap().expect("all 3 ranks participate");
        assert_eq!(dec3.agreed_bucket, 64);
        assert!(!dec3.has_idle_ranks);
    }

    #[test]
    fn decision_roundtrips_json() {
        let dec = RendezvousDecision {
            step_seq: 7,
            agreed_bucket: 128,
            active_ranks: vec![0, 3],
            has_idle_ranks: true,
        };
        let json = serde_json::to_string(&dec).unwrap();
        let back: RendezvousDecision = serde_json::from_str(&json).unwrap();
        assert_eq!(back, dec);
    }
}
