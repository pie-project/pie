//! Frozen multi-shard `ShardGroup` contract for `1 Runtime Process = 1 Model Replica`
//! across `PP x TP` topologies (Rev 7 §2.1, §2.3, §2.4).
//!
//! Pure `wasm32`-clean topology validation, sole Stage `P-1` Rank 0 Eta ownership
//! enforcement, wave-slot/cohort mapping, and heterogeneous capacity aggregation
//! (`effective_capacity_pages = min_i(target_capacity_pages_i)`).

use std::collections::{BTreeMap, HashSet};

use engine::error::{Error, Result};
use engine::wire::{
    CohortId, MeshDims, PipelineRole, ShardCoord, ShardGroupPlan, WaveSlot,
};

/// One member shard within a validated [`ShardGroupSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardMemberSpec {
    pub shard_id: u32,
    pub coord: ShardCoord,
    pub role: PipelineRole,
    pub owns_eta: bool,
    pub backend_kind: String,
}

/// Ordered TP roster for one pipeline stage (`0..pp_size`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageRoster {
    pub pp_stage: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub members: Vec<ShardMemberSpec>,
}

/// Latest VM memory capacity report received from one member shard via
/// `ShardEvent::CapacityChanged`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardCapacity {
    pub shard_id: u32,
    pub target_capacity_pages: u32,
    pub pinned_pages: u32,
    pub max_fire_tokens: u32,
    pub pressure: f32,
    pub host_room: Option<i64>,
}

/// Validated immutable topology of one `ShardGroup` (one model replica).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardGroupSpec {
    pub replica_id: u32,
    pub mesh: MeshDims,
    pub wave_depth: u32,
    pub stages: Vec<StageRoster>,
    eta_owner_shard_id: u32,
}

impl ShardGroupSpec {
    /// Builds and validates a [`ShardGroupSpec`] from a declarative [`ShardGroupPlan`].
    ///
    /// Enforces:
    /// - Valid `MeshDims` (`dp, ep, pp, tp >= 1`) and `wave_depth >= pp`.
    /// - Unique `shard_id` across every stage and TP rank.
    /// - Strictly ONE Eta owner across the entire replica: `Stage P-1, TP Rank 0`.
    pub fn from_plan(plan: &ShardGroupPlan) -> Result<Self> {
        plan.validate()?;
        let mut seen_ids = HashSet::new();
        let mut stages = Vec::with_capacity(plan.stages.len());
        let mut eta_owners = Vec::new();

        for stage in &plan.stages {
            let role = PipelineRole::from_stage(stage.pp_stage, plan.mesh.pp);
            let mut members = Vec::with_capacity(stage.shard_ids.len());
            for (tp_idx, &shard_id) in stage.shard_ids.iter().enumerate() {
                if !seen_ids.insert(shard_id) {
                    return Err(Error::Invalid(format!(
                        "duplicate shard_id {shard_id} in ShardGroupPlan"
                    )));
                }
                let coord = ShardCoord {
                    dp_rank: plan.replica_id,
                    ep_rank: 0,
                    ep_size: plan.mesh.ep,
                    pp_stage: stage.pp_stage,
                    pp_size: plan.mesh.pp,
                    tp_rank: tp_idx as u32,
                    tp_size: stage.tp_size,
                };
                let owns_eta = coord.owns_eta();
                if owns_eta {
                    eta_owners.push(shard_id);
                }
                members.push(ShardMemberSpec {
                    shard_id,
                    coord,
                    role,
                    owns_eta,
                    backend_kind: stage.backend_kind.clone(),
                });
            }
            stages.push(StageRoster {
                pp_stage: stage.pp_stage,
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                members,
            });
        }

        if eta_owners.len() != 1 {
            return Err(Error::Invalid(format!(
                "ShardGroup must have exactly 1 Eta owner (Stage P-1 Rank 0), found {}",
                eta_owners.len()
            )));
        }

        Ok(Self {
            replica_id: plan.replica_id,
            mesh: plan.mesh,
            wave_depth: plan.wave_depth,
            stages,
            eta_owner_shard_id: eta_owners[0],
        })
    }

    /// True for a single-shard replica (`PP == 1 && TP == 1`).
    #[must_use]
    pub fn is_solo(&self) -> bool {
        self.mesh.pp == 1 && self.stages.first().is_some_and(|s| s.members.len() == 1)
    }

    /// Total number of member shards across all stages in this replica.
    #[must_use]
    pub fn member_count(&self) -> usize {
        self.stages.iter().map(|s| s.members.len()).sum()
    }

    /// The sole Eta/sampling owner shard (`Stage P-1, TP Rank 0`).
    #[must_use]
    pub fn eta_owner(&self) -> &ShardMemberSpec {
        self.member(self.eta_owner_shard_id)
            .expect("validated ShardGroupSpec always contains eta_owner")
    }

    /// Looks up a member shard by `shard_id`.
    #[must_use]
    pub fn member(&self, shard_id: u32) -> Option<&ShardMemberSpec> {
        self.stages
            .iter()
            .flat_map(|s| s.members.iter())
            .find(|m| m.shard_id == shard_id)
    }

    /// Deterministic mapping from a micro-batch [`CohortId`] to its per-shard
    /// `StepControl[wave_slot]` ring slot (`cohort % wave_depth`).
    #[must_use]
    pub const fn wave_slot_for(&self, cohort: CohortId) -> WaveSlot {
        WaveSlot(cohort.0 % self.wave_depth)
    }
}

/// Live aggregated capacity view across all member shards of a `ShardGroup` (Rev 7 §2.4).
///
/// Heterogeneous pipelines (e.g., discrete CUDA + unified-memory Metal) report
/// per-shard logical page capacities independently; `Runtime` schedules against
/// the replica-wide bottleneck `min_i(target_capacity_pages_i)` and
/// `min_i(max_fire_tokens_i)`.
#[derive(Debug, Clone)]
pub struct ShardGroupCapacity {
    spec: ShardGroupSpec,
    per_shard: BTreeMap<u32, ShardCapacity>,
}

impl ShardGroupCapacity {
    #[must_use]
    pub fn new(spec: ShardGroupSpec) -> Self {
        Self {
            spec,
            per_shard: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn spec(&self) -> &ShardGroupSpec {
        &self.spec
    }

    /// Records an updated capacity report from a member shard.
    pub fn update(&mut self, cap: ShardCapacity) -> Result<()> {
        if self.spec.member(cap.shard_id).is_none() {
            return Err(Error::Invalid(format!(
                "capacity update for unknown shard_id {}",
                cap.shard_id
            )));
        }
        self.per_shard.insert(cap.shard_id, cap);
        Ok(())
    }

    /// True once every shard in the group has reported initial capacity.
    #[must_use]
    pub fn all_reported(&self) -> bool {
        self.per_shard.len() == self.spec.member_count()
    }

    /// Replica-wide logical page capacity (`min_i(target_capacity_pages_i)`).
    #[must_use]
    pub fn effective_capacity_pages(&self) -> u32 {
        self.per_shard
            .values()
            .map(|c| c.target_capacity_pages)
            .min()
            .unwrap_or(0)
    }

    /// Replica-wide fire token ceiling (`min_i(max_fire_tokens_i)`).
    #[must_use]
    pub fn effective_max_fire_tokens(&self) -> u32 {
        self.per_shard
            .values()
            .map(|c| c.max_fire_tokens)
            .min()
            .unwrap_or(0)
    }

    /// Maximum pinned logical page count across all shards.
    #[must_use]
    pub fn effective_pinned_pages(&self) -> u32 {
        self.per_shard
            .values()
            .map(|c| c.pinned_pages)
            .max()
            .unwrap_or(0)
    }

    /// Highest memory pressure ratio (`0.0..=1.0+`) across member shards.
    #[must_use]
    pub fn max_pressure(&self) -> f32 {
        self.per_shard
            .values()
            .map(|c| c.pressure)
            .fold(0.0f32, f32::max)
    }

    /// Remaining logical pages available before hitting the bottleneck shard's
    /// target capacity.
    #[must_use]
    pub fn free_logical_pages(&self) -> u32 {
        self.effective_capacity_pages()
            .saturating_sub(self.effective_pinned_pages())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::wire::StageAssignment;

    fn sample_pp_plan() -> ShardGroupPlan {
        ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 3,
                tp: 2,
            },
            stages: vec![
                StageAssignment {
                    pp_stage: 0,
                    tp_size: 2,
                    layer_start: 0,
                    layer_end: 10,
                    shard_ids: vec![0, 1],
                    backend_kind: "cuda".into(),
                },
                StageAssignment {
                    pp_stage: 1,
                    tp_size: 2,
                    layer_start: 10,
                    layer_end: 20,
                    shard_ids: vec![2, 3],
                    backend_kind: "cuda".into(),
                },
                StageAssignment {
                    pp_stage: 2,
                    tp_size: 2,
                    layer_start: 20,
                    layer_end: 32,
                    shard_ids: vec![4, 5],
                    backend_kind: "metal".into(),
                },
            ],
            wave_depth: 3,
            comm: comm::CommConfig::default(),
        }
    }

    #[test]
    fn validates_pp_tp_sole_eta_owner_and_wave_slots() {
        let spec = ShardGroupSpec::from_plan(&sample_pp_plan()).unwrap();
        assert!(!spec.is_solo());
        assert_eq!(spec.member_count(), 6);
        assert_eq!(spec.eta_owner().shard_id, 4);
        assert_eq!(spec.eta_owner().coord.pp_stage, 2);
        assert_eq!(spec.eta_owner().coord.tp_rank, 0);
        assert_eq!(spec.wave_slot_for(CohortId(0)), WaveSlot(0));
        assert_eq!(spec.wave_slot_for(CohortId(4)), WaveSlot(1));
    }

    #[test]
    fn aggregates_heterogeneous_capacity_by_bottleneck_min() {
        let spec = ShardGroupSpec::from_plan(&sample_pp_plan()).unwrap();
        let mut cap = ShardGroupCapacity::new(spec);
        assert!(!cap.all_reported());

        for (id, pages, fire, press) in [
            (0, 4000, 8192, 0.4),
            (1, 4000, 8192, 0.4),
            (2, 3000, 4096, 0.6),
            (3, 3000, 4096, 0.6),
            (4, 1500, 2048, 0.85),
            (5, 1600, 2048, 0.8),
        ] {
            cap.update(ShardCapacity {
                shard_id: id,
                target_capacity_pages: pages,
                pinned_pages: 500,
                max_fire_tokens: fire,
                pressure: press,
                host_room: None,
            })
            .unwrap();
        }
        assert!(cap.all_reported());
        assert_eq!(cap.effective_capacity_pages(), 1500);
        assert_eq!(cap.effective_max_fire_tokens(), 2048);
        assert_eq!(cap.free_logical_pages(), 1000);
        assert!((cap.max_pressure() - 0.85).abs() < 1e-6);
    }

    #[test]
    fn rejects_duplicate_shard_ids_and_insufficient_wave_depth() {
        let mut dup = sample_pp_plan();
        dup.stages[1].shard_ids[0] = 0;
        assert!(ShardGroupSpec::from_plan(&dup).is_err());

        let mut shallow = sample_pp_plan();
        shallow.wave_depth = 2;
        assert!(ShardGroupSpec::from_plan(&shallow).is_err());
    }
}
