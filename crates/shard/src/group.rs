//! Frozen multi-shard `ShardGroup` contract and live coordinator for
//! `1 Runtime Process = 1 Model Replica` across `PP x TP` topologies
//! (Rev 7 §2.1, §2.3, §2.4, Phase 2 Track D).
//!
//! Pure `wasm32`-clean topology validation, sole Stage `P-1` Rank 0 Eta ownership
//! enforcement, wave-slot/cohort mapping, heterogeneous capacity aggregation
//! (`effective_capacity_pages = min_i(target_capacity_pages_i)`), transactional
//! `Pin`/`Unpin` across shards, and mid-pipeline fault isolation.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};

use engine::{CompletionSink, EvictionSink};
use engine::error::{Error, Result};
use engine::wire::{
    ApplyResult, CohortId, FrameAck, FramePacket, MeshDims, PageKind, PipelineRole, ShardCoord,
    ShardEvent, ShardFacts, ShardGroupPlan, ShardLoadPlan, ShardMutation, UnpinMode, WaveSlot,
};

use crate::Shard;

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

/// Recorded fault isolated to a specific member shard and pipeline stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardFaultRecord {
    pub shard_id: u32,
    pub pp_stage: u32,
    pub tp_rank: u32,
    pub reason: String,
}

/// Result of firing one pipeline wave across all member shards of a [`ShardGroup`].
#[derive(Debug, Clone)]
pub struct WaveResult {
    pub cohort: CohortId,
    pub wave_slot: WaveSlot,
    /// Acknowledgement from Stage `P-1` Rank 0 (the sole Eta/readout owner).
    pub tail_ack: FrameAck,
    /// Per-shard acknowledgements keyed by `shard_id`.
    pub shard_acks: BTreeMap<u32, FrameAck>,
}

struct GroupEvents {
    capacity: ShardGroupCapacity,
    evictions: Vec<(u32, PageKind, Vec<u32>)>,
    faults: Vec<ShardFaultRecord>,
    eviction_sink: Option<EvictionSink>,
    completion_sink: Option<CompletionSink>,
}

/// Live multi-shard coordinator owning all `PP x TP` [`Shard`] endpoints of one
/// model replica (Rev 7 §2.1, §2.4, Phase 2 Track D).
pub struct ShardGroup {
    spec: ShardGroupSpec,
    shards: BTreeMap<u32, Shard>,
    facts: BTreeMap<u32, ShardFacts>,
    events: Arc<Mutex<GroupEvents>>,
}

impl ShardGroup {
    /// Validates `plan`, wires server-push event aggregators onto every shard,
    /// and opens all `PP x TP` member shards with their projected [`ShardLoadPlan`]s.
    pub fn open(
        plan: &ShardGroupPlan,
        mut shard_plans: BTreeMap<u32, ShardLoadPlan>,
        mut shards: BTreeMap<u32, Shard>,
    ) -> Result<Self> {
        let spec = ShardGroupSpec::from_plan(plan)?;
        if shards.len() != spec.member_count() {
            return Err(Error::Invalid(format!(
                "ShardGroup::open got {} shards, plan requires {}",
                shards.len(),
                spec.member_count()
            )));
        }

        let events = Arc::new(Mutex::new(GroupEvents {
            capacity: ShardGroupCapacity::new(spec.clone()),
            evictions: Vec::new(),
            faults: Vec::new(),
            eviction_sink: None,
            completion_sink: None,
        }));

        // Wire each shard's event sink into the replica-wide capacity/eviction/fault aggregator.
        for stage in &spec.stages {
            for member in &stage.members {
                let shard = shards.get_mut(&member.shard_id).ok_or_else(|| {
                    Error::Invalid(format!("missing shard {}", member.shard_id))
                })?;
                let ev_ref = Arc::clone(&events);
                let shard_id = member.shard_id;
                let pp_stage = member.coord.pp_stage;
                let tp_rank = member.coord.tp_rank;
                let owns_eta = member.owns_eta;
                shard.set_event_sink(Arc::new(move |ev| {
                    let (evict_cb, comp_cb) = {
                        let mut guard = ev_ref.lock().unwrap();
                        match &ev {
                            ShardEvent::CapacityChanged {
                                target_capacity_pages,
                                pinned_pages,
                                max_fire_tokens,
                                pressure,
                                host_room,
                            } => {
                                let _ = guard.capacity.update(ShardCapacity {
                                    shard_id,
                                    target_capacity_pages: *target_capacity_pages,
                                    pinned_pages: *pinned_pages,
                                    max_fire_tokens: *max_fire_tokens,
                                    pressure: *pressure,
                                    host_room: *host_room,
                                });
                                (None, None)
                            }
                            ShardEvent::EvictedDroppable { kind, pages } => {
                                guard.evictions.push((shard_id, *kind, pages.clone()));
                                (
                                    guard
                                        .eviction_sink
                                        .clone()
                                        .map(|cb| (cb, *kind, pages.clone())),
                                    None,
                                )
                            }
                            ShardEvent::Fault(reason) => {
                                guard.faults.push(ShardFaultRecord {
                                    shard_id,
                                    pp_stage,
                                    tp_rank,
                                    reason: reason.clone(),
                                });
                                (None, None)
                            }
                            ShardEvent::StepSettled { done, outcome, .. } if owns_eta => (
                                None,
                                guard
                                    .completion_sink
                                    .clone()
                                    .map(|cb| (cb, *done, outcome.clone())),
                            ),
                            _ => (None, None),
                        }
                    };
                    if let Some((cb, kind, pages)) = evict_cb {
                        cb(kind, pages);
                    }
                    if let Some((cb, done, outcome)) = comp_cb {
                        cb(done, outcome);
                    }
                }));
            }
        }

        // Open every shard (sequentially to keep borrow/ownership simple; Open is cold-path).
        let mut facts = BTreeMap::new();
        for (&shard_id, shard) in &mut shards {
            let load_plan = shard_plans.remove(&shard_id).ok_or_else(|| {
                Error::Invalid(format!("missing ShardLoadPlan for shard {shard_id}"))
            })?;
            let shard_facts = shard.open(load_plan)?;
            facts.insert(shard_id, shard_facts);
        }

        Ok(Self {
            spec,
            shards,
            facts,
            events,
        })
    }

    #[must_use]
    pub fn spec(&self) -> &ShardGroupSpec {
        &self.spec
    }

    #[must_use]
    pub fn facts(&self, shard_id: u32) -> Option<&ShardFacts> {
        self.facts.get(&shard_id)
    }

    /// Registers an eviction listener invoked whenever ANY member shard drops
    /// `Unpinned(Droppable)` prefix-cache pages.
    pub fn on_evict(&self, sink: EvictionSink) {
        self.events.lock().unwrap().eviction_sink = Some(sink);
    }

    /// Waits for `frame_id` to settle on Stage `P-1` Rank 0 (the sole Eta/readout
    /// owner) and returns its settled [`engine::fire::FireTicket`]s.
    pub fn settle_frame(&self, frame_id: engine::fire::FrameId) -> Result<Vec<engine::fire::FireTicket>> {
        let eta_id = self.spec.eta_owner().shard_id;
        let eta_shard = self
            .shards
            .get(&eta_id)
            .ok_or_else(|| Error::Device(format!("missing Eta owner shard {eta_id}")))?;
        let ack = eta_shard.apply(vec![ShardMutation::SettleFrame(frame_id)])?;
        match ack.results.into_iter().next() {
            Some(ApplyResult::SettledFrame(steps)) => Ok(steps),
            _ => Ok(Vec::new()),
        }
    }

    /// Registers a completion listener invoked when Stage `P-1` Rank 0 emits `StepSettled`.
    pub fn on_completion(&self, sink: CompletionSink) {
        self.events.lock().unwrap().completion_sink = Some(sink);
    }

    /// Snapshot of aggregated heterogeneous capacity across all shards.
    #[must_use]
    pub fn capacity(&self) -> ShardGroupCapacity {
        self.events.lock().unwrap().capacity.clone()
    }

    /// Drains all recorded `(shard_id, PageKind, pages)` droppable eviction events.
    pub fn drain_evictions(&self) -> Vec<(u32, PageKind, Vec<u32>)> {
        std::mem::take(&mut self.events.lock().unwrap().evictions)
    }

    /// Drains all isolated mid-pipeline fault records.
    pub fn drain_faults(&self) -> Vec<ShardFaultRecord> {
        std::mem::take(&mut self.events.lock().unwrap().faults)
    }

    /// Allocates fresh logical pages in `Pinned` state across all member shards.
    pub fn alloc_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::AllocPages {
                kind,
                pages: pages.to_vec(),
            }])?;
        }
        Ok(())
    }

    /// Unpins logical pages across all member shards (`Preserve` or `Droppable`).
    pub fn unpin_pages(&self, kind: PageKind, pages: &[u32], mode: UnpinMode) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::UnpinPages {
                kind,
                pages: pages.to_vec(),
                mode,
            }])?;
        }
        Ok(())
    }

    /// Transactionally pins `pages` across every member shard before `Fire` (Rev 7 §2.4).
    ///
    /// If ANY shard fails (e.g. `Exhausted` after autonomous `EvictedDroppable`
    /// reclamation), every shard that already succeeded is immediately reverted to
    /// `UnpinPages { mode: UnpinMode::Preserve }` so zero partial pins leak.
    pub fn pin_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        let mut pinned_shards = Vec::with_capacity(self.shards.len());
        for (&shard_id, shard) in &self.shards {
            match shard.apply(vec![ShardMutation::PinPages {
                kind,
                pages: pages.to_vec(),
            }]) {
                Ok(_) => pinned_shards.push(shard_id),
                Err(err) => {
                    for rollback_id in pinned_shards {
                        if let Some(s) = self.shards.get(&rollback_id) {
                            let _ = s.apply(vec![ShardMutation::UnpinPages {
                                kind,
                                pages: pages.to_vec(),
                                mode: UnpinMode::Preserve,
                            }]);
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Frees logical pages across all member shards.
    pub fn free_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::FreePages {
                kind,
                pages: pages.to_vec(),
            }])?;
        }
        Ok(())
    }

    /// Allocates a fixed-size recurrent/windowed record across all member shards.
    pub fn alloc_record(&self, record: u32) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::AllocRecord(record)])?;
        }
        Ok(())
    }

    /// Transactionally pins records across all member shards (reverts already-pinned
    /// shards to `UnpinRecords { mode: UnpinMode::Preserve }` on any failure).
    pub fn pin_records(&self, records: &[u32]) -> Result<()> {
        let mut pinned_shards = Vec::with_capacity(self.shards.len());
        for (&shard_id, shard) in &self.shards {
            match shard.apply(vec![ShardMutation::PinRecords(records.to_vec())]) {
                Ok(_) => pinned_shards.push(shard_id),
                Err(err) => {
                    for rollback_id in pinned_shards {
                        if let Some(s) = self.shards.get(&rollback_id) {
                            let _ = s.apply(vec![ShardMutation::UnpinRecords {
                                records: records.to_vec(),
                                mode: UnpinMode::Preserve,
                            }]);
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Unpins records across all member shards.
    pub fn unpin_records(&self, records: &[u32], mode: UnpinMode) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::UnpinRecords {
                records: records.to_vec(),
                mode,
            }])?;
        }
        Ok(())
    }

    /// Reserves at least `min_tokens` activation headroom across all shards,
    /// returning the bottleneck `min_i(max_fire_tokens_i)`.
    pub fn ensure_fire_tokens(&self, min_tokens: u32) -> Result<u32> {
        let mut min_ceiling = u32::MAX;
        for shard in self.shards.values() {
            let ack = shard.apply(vec![ShardMutation::EnsureFireTokens(min_tokens)])?;
            if let Some(ApplyResult::U32(n)) = ack.results.first() {
                min_ceiling = min_ceiling.min(*n);
            }
        }
        Ok(if min_ceiling == u32::MAX {
            0
        } else {
            min_ceiling
        })
    }

    /// Updates memory budget on a single target shard (for heterogeneous memory pressure).
    pub fn update_shard_budget(
        &self,
        shard_id: u32,
        device_bytes: Option<u64>,
        yield_ratio: f32,
    ) -> Result<()> {
        let shard = self
            .shards
            .get(&shard_id)
            .ok_or_else(|| Error::Invalid(format!("unknown shard_id {shard_id}")))?;
        shard.apply(vec![ShardMutation::UpdateBudget {
            device_bytes,
            yield_ratio,
        }])?;
        Ok(())
    }

    /// Fires a pipeline wave for `cohort` concurrently across all `PP x TP` member shards.
    ///
    /// - Stamps `packet.wave_slot = self.spec.wave_slot_for(cohort)`.
    /// - Isolates any mid-pipeline stage fault into [`ShardFaultRecord`]s so callers
    ///   can identify the exact failing `(shard_id, pp_stage, tp_rank)` without panicking.
    /// - Returns Stage `P-1` Rank 0's [`FrameAck`] (sole Eta owner) in `tail_ack`.
    pub fn fire_wave(&mut self, cohort: CohortId, mut packet: FramePacket) -> Result<WaveResult> {
        let wave_slot = self.spec.wave_slot_for(cohort);
        packet.wave_slot = wave_slot;

        #[cfg(not(target_arch = "wasm32"))]
        let outcomes: Vec<(u32, Result<FrameAck>)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.shards.len());
            for (&shard_id, shard) in &mut self.shards {
                let pkt = packet.clone();
                handles.push(scope.spawn(move || (shard_id, shard.fire(pkt))));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| (u32::MAX, Err(Error::Device("shard worker panicked".into()))))
                })
                .collect()
        });

        #[cfg(target_arch = "wasm32")]
        let outcomes: Vec<(u32, Result<FrameAck>)> = self
            .shards
            .iter_mut()
            .map(|(&shard_id, shard)| (shard_id, shard.fire(packet.clone())))
            .collect();

        let mut shard_acks = BTreeMap::new();
        let mut first_err: Option<Error> = None;

        for (shard_id, res) in outcomes {
            match res {
                Ok(ack) => {
                    shard_acks.insert(shard_id, ack);
                }
                Err(err) => {
                    if let Some(member) = self.spec.member(shard_id) {
                        self.events.lock().unwrap().faults.push(ShardFaultRecord {
                            shard_id,
                            pp_stage: member.coord.pp_stage,
                            tp_rank: member.coord.tp_rank,
                            reason: err.to_string(),
                        });
                    }
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        let eta_id = self.spec.eta_owner().shard_id;
        let tail_ack = shard_acks.get(&eta_id).cloned().ok_or_else(|| {
            Error::Device(format!(
                "missing FrameAck from Eta owner shard {eta_id}"
            ))
        })?;

        Ok(WaveResult {
            cohort,
            wave_slot,
            tail_ack,
            shard_acks,
        })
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
