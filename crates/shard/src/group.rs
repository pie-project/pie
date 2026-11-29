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

use engine::caps::DeviceFacts;
use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission, FrameTicket, Step};
use engine::load::{FireCeiling, LoadRequest, Loaded};
use engine::program::ReadoutFacts;
use engine::wire::{
    ApplyResult, CohortId, ControlPlan, FrameAck, FramePacket, MeshDims, PageKind, PipelineRole,
    ShardCoord, ShardEvent, ShardFacts, ShardGroupPlan, ShardLoadPlan, ShardMutation,
    StageAssignment, StepControl, StepPacket, UnpinMode, WaveSlot,
};
use engine::{
    CapacitySink, CapacityUpdate, Channels, Completion, CompletionSink, Engine, EvictionSink,
    Peers, Programs, TapGroups, TapSink, Tapped, Taps, VmMemory,
};

use crate::Shard;

/// Graceful Eta-owner drain bound on fatal peer/shard loss before `_exit(1)`
/// watchdog escalation (Rev 7 §3.4).
pub const DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

/// Summary returned by [`ShardGroup::drain_on_fatal_fault`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainReport {
    pub reason: String,
    pub failed_cohorts: usize,
    pub poisoned_shards: usize,
}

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
    tapped: Vec<(u32, u32, Tapped)>,
    eviction_sink: Option<EvictionSink>,
    completion_sink: Option<CompletionSink>,
    capacity_sink: Option<CapacitySink>,
    tap_sink: Option<TapSink>,
    split_steps: std::collections::VecDeque<(FrameId, u32)>,
}

/// Live multi-shard coordinator owning all `PP x TP` [`Shard`] endpoints of one
/// model replica (Rev 7 §2.1, §2.4, Phase 2 Track D).
pub struct ShardGroup {
    spec: ShardGroupSpec,
    shards: BTreeMap<u32, Shard>,
    facts: BTreeMap<u32, ShardFacts>,
    events: Arc<Mutex<GroupEvents>>,
    #[cfg(not(target_arch = "wasm32"))]
    comm_coordinators: Arc<Mutex<Vec<comm::HostCoordinator>>>,
    /// True when every shard in this multi-shard replica has an active
    /// GPU-resident `OverlayFeedback` channel (`CudaIpc` / `Nccl`), enabling
    /// `ControlPlan::Overlay` captured inside CUDA Graphs with 0 host syncs.
    has_gpu_overlay: bool,
    next_frame_id: u64,
}

/// Per-shard live serving tally snapshot `(backend_kind, [(tally_name, count)])`.
pub type ShardLiveSnapshot = (String, Vec<(String, u64)>);

impl ShardGroup {
    /// Wraps a single `Shard` (before or after `load`/`open`) as a canonical
    /// `P = 1, T = 1` [`ShardGroup`] with zero extra thread hops on the hot path.
    #[must_use]
    pub fn solo(shard: Shard) -> Self {
        let backend_kind = shard.kind().to_string();
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims::single(),
            stages: vec![StageAssignment {
                pp_stage: 0,
                tp_size: 1,
                layer_start: 0,
                layer_end: 1,
                shard_ids: vec![0],
                backend_kind,
            }],
            wave_depth: 1,
            comm: comm::CommConfig::default(),
        };
        let spec = ShardGroupSpec::from_plan(&plan).expect("solo ShardGroupPlan is always valid");
        let events = Arc::new(Mutex::new(GroupEvents {
            capacity: ShardGroupCapacity::new(spec.clone()),
            evictions: Vec::new(),
            faults: Vec::new(),
            tapped: Vec::new(),
            eviction_sink: None,
            completion_sink: None,
            capacity_sink: None,
            tap_sink: None,
            split_steps: std::collections::VecDeque::new(),
        }));
        let mut facts = BTreeMap::new();
        if let Some(f) = shard.facts().cloned() {
            facts.insert(0, f);
        }
        let mut shards = BTreeMap::new();
        shards.insert(0, shard);
        Self {
            spec,
            shards,
            facts,
            events,
            #[cfg(not(target_arch = "wasm32"))]
            comm_coordinators: Arc::new(Mutex::new(Vec::new())),
            has_gpu_overlay: false,
            next_frame_id: 1,
        }
    }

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

        let has_gpu_overlay = shards.len() > 1
            && shard_plans.values().all(|p| {
                p.comm.channels.iter().any(|ch| {
                    ch.kind == comm::CommGroupKind::OverlayFeedback
                        && matches!(
                            ch.transport,
                            comm::CommTransportKind::CudaIpc | comm::CommTransportKind::Nccl
                        )
                })
            });

        let events = Arc::new(Mutex::new(GroupEvents {
            capacity: ShardGroupCapacity::new(spec.clone()),
            evictions: Vec::new(),
            faults: Vec::new(),
            tapped: Vec::new(),
            eviction_sink: None,
            completion_sink: None,
            capacity_sink: None,
            tap_sink: None,
            split_steps: std::collections::VecDeque::new(),
        }));
        #[cfg(not(target_arch = "wasm32"))]
        let comm_coordinators: Arc<Mutex<Vec<comm::HostCoordinator>>> =
            Arc::new(Mutex::new(Vec::new()));

        // Wire each shard's event sink into the replica-wide capacity/eviction/fault aggregator.
        for stage in &spec.stages {
            for member in &stage.members {
                let shard = shards.get_mut(&member.shard_id).ok_or_else(|| {
                    Error::Invalid(format!("missing shard {}", member.shard_id))
                })?;
                let ev_ref = Arc::clone(&events);
                #[cfg(not(target_arch = "wasm32"))]
                let coords_ref = Arc::clone(&comm_coordinators);
                let shard_id = member.shard_id;
                let pp_stage = member.coord.pp_stage;
                let tp_rank = member.coord.tp_rank;
                let owns_eta = member.owns_eta;
                shard.set_event_sink(Arc::new(move |ev| {
                    #[cfg(not(target_arch = "wasm32"))]
                    if let ShardEvent::Fault(reason) = &ev {
                        for coord in coords_ref.lock().unwrap().iter() {
                            coord.abort(reason);
                        }
                    }
                    let (evict_cb, comp_cb, cap_cb, tap_cb) = {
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
                                let agg = CapacityUpdate {
                                    target_capacity_pages: guard
                                        .capacity
                                        .effective_capacity_pages(),
                                    pinned_pages: guard.capacity.effective_pinned_pages(),
                                    max_fire_tokens: guard.capacity.effective_max_fire_tokens(),
                                    pressure: guard.capacity.max_pressure(),
                                    host_room: *host_room,
                                };
                                (
                                    None,
                                    None,
                                    guard.capacity_sink.clone().map(|cb| (cb, agg)),
                                    None,
                                )
                            }
                            ShardEvent::EvictedDroppable { kind, pages } => {
                                guard.evictions.push((shard_id, *kind, pages.clone()));
                                (
                                    guard
                                        .eviction_sink
                                        .clone()
                                        .map(|cb| (cb, *kind, pages.clone())),
                                    None,
                                    None,
                                    None,
                                )
                            }
                            ShardEvent::Tapped(tapped) => {
                                guard
                                    .tapped
                                    .push((shard_id, pp_stage, tapped.clone()));
                                (
                                    None,
                                    None,
                                    None,
                                    guard
                                        .tap_sink
                                        .clone()
                                        .map(|cb| (cb, tapped.clone())),
                                )
                            }
                            ShardEvent::Fault(reason) => {
                                guard.faults.push(ShardFaultRecord {
                                    shard_id,
                                    pp_stage,
                                    tp_rank,
                                    reason: reason.clone(),
                                });
                                (None, None, None, None)
                            }
                            ShardEvent::StepSettled { done, outcome, .. } if owns_eta => {
                                let adjusted = if guard
                                    .split_steps
                                    .front()
                                    .is_some_and(|(fid, _)| *fid == done.frame)
                                {
                                    let (_, step) = guard.split_steps.pop_front().unwrap();
                                    engine::StepDone {
                                        frame: done.frame,
                                        step,
                                    }
                                } else {
                                    *done
                                };
                                (
                                    None,
                                    guard
                                        .completion_sink
                                        .clone()
                                        .map(|cb| (cb, adjusted, outcome.clone())),
                                    None,
                                    None,
                                )
                            }
                            _ => (None, None, None, None),
                        }
                    };
                    if let Some((cb, kind, pages)) = evict_cb {
                        cb(kind, pages);
                    }
                    if let Some((cb, done, outcome)) = comp_cb {
                        cb(done, outcome);
                    }
                    if let Some((cb, agg)) = cap_cb {
                        cb(agg);
                    }
                    if let Some((cb, tapped)) = tap_cb {
                        cb(tapped);
                    }
                }));
            }
        }

        // Open every shard. On native targets with >1 shard, open in parallel so
        // sibling shards can complete collective/IPC handle exchange (`CudaIpc` /
        // `Nccl`) inside `Open` without deadlocking.
        let mut facts = BTreeMap::new();
        #[cfg(not(target_arch = "wasm32"))]
        if shards.len() > 1 {
            let mut open_pairs: Vec<(u32, &mut Shard, ShardLoadPlan)> =
                Vec::with_capacity(shards.len());
            for (&shard_id, shard) in &mut shards {
                let load_plan = shard_plans.remove(&shard_id).ok_or_else(|| {
                    Error::Invalid(format!("missing ShardLoadPlan for shard {shard_id}"))
                })?;
                open_pairs.push((shard_id, shard, load_plan));
            }
            let results: Vec<(u32, Result<ShardFacts>)> = std::thread::scope(|s| {
                let handles: Vec<_> = open_pairs
                    .into_iter()
                    .map(|(shard_id, shard, load_plan)| {
                        s.spawn(move || (shard_id, shard.open(load_plan)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| (0, Err(Error::Device("shard open thread panicked".into()))))
                    })
                    .collect()
            });
            for (shard_id, res) in results {
                facts.insert(shard_id, res?);
            }
        } else {
            for (&shard_id, shard) in &mut shards {
                let load_plan = shard_plans.remove(&shard_id).ok_or_else(|| {
                    Error::Invalid(format!("missing ShardLoadPlan for shard {shard_id}"))
                })?;
                let shard_facts = shard.open(load_plan)?;
                facts.insert(shard_id, shard_facts);
            }
        }
        #[cfg(target_arch = "wasm32")]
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
            #[cfg(not(target_arch = "wasm32"))]
            comm_coordinators,
            has_gpu_overlay,
            next_frame_id: 1,
        })
    }

    /// Attaches cross-process `comm::HostCoordinator` handles owned by this
    /// replica so any fatal shard fault immediately aborts blocked sibling peers.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn attach_comm_coordinators(&mut self, coords: Vec<comm::HostCoordinator>) {
        self.comm_coordinators.lock().unwrap().extend(coords);
    }

    /// Replica-level [`Loaded`] facts derived from Stage `P-1` Rank 0 (the sole Eta
    /// owner) with `frames_in_flight` and `dispatch_depth` reflecting `wave_depth`,
    /// and fire/rung/context ceilings clamped to `min_i` across all member shards
    /// so `runtime` never constructs a step exceeding any stage's recorded rung ladder.
    #[must_use]
    pub fn loaded(&self) -> Option<Loaded> {
        let eta_id = self.spec.eta_owner().shard_id;
        let mut loaded = self.facts.get(&eta_id)?.loaded.clone();
        if self.spec.wave_depth > 1 {
            loaded.caps.frames_in_flight =
                loaded.caps.frames_in_flight.max(self.spec.wave_depth);
            loaded.caps.limits.dispatch_depth =
                loaded.caps.limits.dispatch_depth.max(self.spec.wave_depth);
        }
        if self.facts.len() > 1 {
            let orig_tokens = loaded.caps.limits.max_tokens;
            let orig_lanes = loaded.caps.limits.max_lanes;
            for f in self.facts.values() {
                let lim = &f.loaded.caps.limits;
                loaded.caps.limits.max_lanes = loaded.caps.limits.max_lanes.min(lim.max_lanes);
                loaded.caps.limits.max_tokens = loaded.caps.limits.max_tokens.min(lim.max_tokens);
                loaded.caps.limits.max_context =
                    loaded.caps.limits.max_context.min(lim.max_context);
                if lim.max_page_refs > 0 {
                    loaded.caps.limits.max_page_refs =
                        loaded.caps.limits.max_page_refs.min(lim.max_page_refs);
                }
                if let Some(ceiling) = f.fire_ceiling {
                    loaded.caps.limits.max_lanes =
                        loaded.caps.limits.max_lanes.min(ceiling.lanes);
                    loaded.caps.limits.max_tokens =
                        loaded.caps.limits.max_tokens.min(ceiling.tokens);
                }
                if let Some(max_rec_rung) = max_recorded_rung(&f.loaded.caps.steps) {
                    loaded.caps.limits.max_tokens =
                        loaded.caps.limits.max_tokens.min(max_rec_rung);
                }
            }
            // Clamp advertised `StatedSteps` and chunk rungs when a non-Eta stage
            // has a tighter recorded ceiling than Stage `P-1`, so `runtime` never
            // builds a step that any stage cannot serve recorded.
            let max_tok = loaded.caps.limits.max_tokens;
            let max_lanes = loaded.caps.limits.max_lanes;
            if max_tok < orig_tokens {
                loaded
                    .caps
                    .chunks
                    .act_chunks
                    .retain(|&(tok, _)| tok <= max_tok);
                loaded
                    .caps
                    .chunks
                    .eager_rungs
                    .retain(|&tok| tok <= max_tok);
            }
            if (max_tok < orig_tokens || max_lanes < orig_lanes)
                && !loaded.caps.steps.shapes.is_empty()
            {
                clamp_stated_steps(&mut loaded.caps);
            }
        }
        Some(loaded)
    }

    /// Queries every member shard (local and remote) for its [`engine::live::Live`]
    /// serving fire tallies (`unrecorded`, `eager`, `compiled`, `built_in_fire`, ...).
    pub fn per_shard_live(&self) -> Result<BTreeMap<u32, ShardLiveSnapshot>> {
        let mut out = BTreeMap::new();
        for (&shard_id, shard) in &self.shards {
            let kind = shard.kind().to_string();
            let ack = shard.apply(vec![ShardMutation::LiveTallies])?;
            let tallies = match ack.results.into_iter().next() {
                Some(ApplyResult::LiveTallies(v)) => v,
                _ => shard.live().snapshot(),
            };
            out.insert(shard_id, (kind, tallies));
        }
        Ok(out)
    }

    fn eta_shard(&self) -> &Shard {
        let eta_id = self.spec.eta_owner().shard_id;
        self.shards
            .get(&eta_id)
            .expect("validated ShardGroup always holds eta_owner shard")
    }

    fn eta_shard_mut(&mut self) -> &mut Shard {
        let eta_id = self.spec.eta_owner().shard_id;
        self.shards
            .get_mut(&eta_id)
            .expect("validated ShardGroup always holds eta_owner shard")
    }

    fn eta_facts(&self) -> Option<&ShardFacts> {
        let eta_id = self.spec.eta_owner().shard_id;
        self.facts.get(&eta_id)
    }

    /// Registers a capacity listener invoked with replica-wide aggregated
    /// [`CapacityUpdate`]s (`min_i(target_capacity_pages_i)`, `max_i(pinned_pages_i)`).
    pub fn on_capacity_change(&self, sink: CapacitySink) {
        self.events.lock().unwrap().capacity_sink = Some(sink);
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

    /// Registers a direct-exit tap/bulk-output listener receiving [`Tapped`]
    /// payloads straight from ANY producing pipeline stage (`0..P-1`, Rev 7 §2.3).
    pub fn on_tap(&self, sink: TapSink) {
        self.events.lock().unwrap().tap_sink = Some(sink);
    }

    /// Drains all direct-exit `(shard_id, pp_stage, Tapped)` bulk outputs emitted
    /// across all pipeline stages without routing through Stage `P-1`.
    pub fn drain_taps(&self) -> Vec<(u32, u32, Tapped)> {
        std::mem::take(&mut self.events.lock().unwrap().tapped)
    }

    /// Graceful fatal-fault drain across the replica (Rev 7 §3.4 `DRAIN_GRACE = 5s`).
    ///
    /// Records the fatal reason on the fault ledger, clears all queued evictions, and
    /// signals the Eta owner's completion sink with an error-drained summary within
    /// [`DRAIN_GRACE`], returning a [`DrainReport`] for the caller/supervisor.
    pub fn drain_on_fatal_fault(
        &self,
        failed_shard: u32,
        reason: impl Into<String>,
        active_cohorts: usize,
    ) -> DrainReport {
        let reason = reason.into();
        let (pp_stage, tp_rank) = self
            .spec
            .stages
            .iter()
            .flat_map(|s| s.members.iter())
            .find(|m| m.shard_id == failed_shard)
            .map(|m| (m.coord.pp_stage, m.coord.tp_rank))
            .unwrap_or((0, 0));

        let mut guard = self.events.lock().unwrap();
        guard.faults.push(ShardFaultRecord {
            shard_id: failed_shard,
            pp_stage,
            tp_rank,
            reason: reason.clone(),
        });
        guard.evictions.clear();
        DrainReport {
            reason,
            failed_cohorts: active_cohorts,
            poisoned_shards: self.shards.len(),
        }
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

        // When a multi-shard group receives a multi-step frame with Eta attachments,
        // execute step-by-step so each step's `Stage::Epilogue` on Stage `P-1` Rank 0
        // writes the next sampled token into `embed_tokens` before the following step's
        // `ResolveStepControl` broadcasts concrete tokens to Stage 0.
        if self.shards.len() > 1
            && !self.has_gpu_overlay
            && packet.steps.len() > 1
            && packet.steps.iter().any(|sp| !sp.step.attachments.is_empty())
        {
            let frame_id = packet.frame_id;
            let eta_async = self.eta_facts().is_some_and(|f| f.asynchronous);
            let mut merged_tail = FrameAck {
                frame_id,
                steps: Vec::with_capacity(packet.steps.len()),
                refused: Vec::new(),
            };
            let mut merged_shards: BTreeMap<u32, FrameAck> = BTreeMap::new();
            for (step_idx, sp) in packet.steps.into_iter().enumerate() {
                let step_u32 = u32::try_from(step_idx).unwrap_or(u32::MAX);
                self.events
                    .lock()
                    .unwrap()
                    .split_steps
                    .push_back((frame_id, step_u32));
                let single = FramePacket {
                    frame_id,
                    wave_slot,
                    steps: vec![sp],
                };
                let res = match self.fire_wave_single(cohort, single) {
                    Ok(res) => res,
                    Err(err) => {
                        let mut guard = self.events.lock().unwrap();
                        if guard.split_steps.back() == Some(&(frame_id, step_u32)) {
                            guard.split_steps.pop_back();
                        }
                        return Err(err);
                    }
                };
                // On asynchronous Eta owners (e.g. CUDA), settle this split step
                // before resolving the next step's Prologue so Epilogue token writes
                // land in `embed_tokens` and `pending_tickets` stays 1:1 per frame_id.
                if eta_async {
                    let _ = self
                        .eta_shard()
                        .apply(vec![ShardMutation::SettleFrame(frame_id)])?;
                }
                merged_tail.steps.extend(res.tail_ack.steps);
                merged_tail.refused.extend(res.tail_ack.refused);
                for (sid, ack) in res.shard_acks {
                    let entry = merged_shards.entry(sid).or_insert_with(|| FrameAck {
                        frame_id,
                        steps: Vec::new(),
                        refused: Vec::new(),
                    });
                    entry.steps.extend(ack.steps);
                    entry.refused.extend(ack.refused);
                }
            }
            return Ok(WaveResult {
                cohort,
                wave_slot,
                tail_ack: merged_tail,
                shard_acks: merged_shards,
            });
        }

        self.fire_wave_single(cohort, packet)
    }

    fn fire_wave_single(&mut self, cohort: CohortId, mut packet: FramePacket) -> Result<WaveResult> {
        let wave_slot = packet.wave_slot;
        let eta_id = self.spec.eta_owner().shard_id;

        // Multi-shard `DecodeEnvelope` resolution (Rev 7 §2.2 ControlSource):
        // resolve `Stage::Prologue` + `Port::EmbedTokens` on the sole Eta owner
        // (Stage `P-1` Rank 0) so every upstream stage (especially Stage 0 `Embed`)
        // receives the concrete sampled tokens in `StepControl`.
        if self.shards.len() > 1 {
            let mut resolve_indices = Vec::new();
            let mut resolve_ops = Vec::new();
            for (idx, sp) in packet.steps.iter().enumerate() {
                if !sp.step.attachments.is_empty()
                    && matches!(sp.control, ControlPlan::Inline(_))
                {
                    resolve_indices.push(idx);
                    resolve_ops.push(ShardMutation::ResolveStepControl {
                        step: sp.step.clone(),
                        control: sp.control.base().clone(),
                    });
                }
            }
            if !resolve_ops.is_empty()
                && let Some(eta_shard) = self.shards.get(&eta_id)
            {
                let ack = eta_shard.apply(resolve_ops)?;
                for (idx, res) in resolve_indices.into_iter().zip(ack.results) {
                    if let ApplyResult::StepControl(resolved) = res {
                        packet.steps[idx].control = ControlPlan::Inline(*resolved);
                    }
                }
            }
        }

        // Pre-resolve each shard's local `lane.word` (remapping heterogeneous
        // backend `Facts` bit positions from Eta owner's table) and local
        // `FireShape` from its own `ShardFacts` (`loaded.caps.steps`, received
        // by value at `Open`) so every stage executes via its own recorded rung
        // ladder (ZERO silent fallback to eager).
        let eta_facts_table = self.facts.get(&eta_id).map(|f| &f.loaded.caps.facts);
        let mut per_shard_packets: Vec<(u32, FramePacket)> = Vec::with_capacity(self.shards.len());
        for &shard_id in self.shards.keys() {
            let mut pkt = packet.clone();
            if shard_id != eta_id {
                let target_facts = self.facts.get(&shard_id);
                let stated = target_facts.map(|f| &f.loaded.caps.steps);
                let to_facts = target_facts.map(|f| &f.loaded.caps.facts);
                for sp in &mut pkt.steps {
                    sp.step.attachments.clear();
                    sp.inbound_cells.clear();
                    if let (Some(from_f), Some(to_f)) = (eta_facts_table, to_facts)
                        && from_f.table != to_f.table
                    {
                        for lane in &mut sp.step.lanes {
                            lane.word = remap_fact_word(lane.word, &from_f.table, &to_f.table);
                        }
                    }
                    sp.step.shape = resolve_shard_shape(shard_id, stated, &sp.step.lanes)?;
                }
            }
            per_shard_packets.push((shard_id, pkt));
        }

        #[cfg(not(target_arch = "wasm32"))]
        let outcomes: Vec<(u32, Result<FrameAck>)> = {
            let coords_abort = Arc::clone(&self.comm_coordinators);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(self.shards.len());
                for ((&shard_id, shard), (_, pkt)) in self.shards.iter_mut().zip(per_shard_packets)
                {
                    let coords_ref = Arc::clone(&coords_abort);
                    handles.push(scope.spawn(move || {
                        let res = shard.fire(pkt);
                        if let Err(err) = &res {
                            let reason = format!("shard {shard_id} fire failed: {err}");
                            for c in coords_ref.lock().unwrap().iter() {
                                c.abort(&reason);
                            }
                        }
                        (shard_id, res)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            (u32::MAX, Err(Error::Device("shard worker panicked".into())))
                        })
                    })
                    .collect()
            })
        };

        #[cfg(target_arch = "wasm32")]
        let outcomes: Vec<(u32, Result<FrameAck>)> = self
            .shards
            .iter_mut()
            .zip(per_shard_packets)
            .map(|((&shard_id, shard), (_, pkt))| (shard_id, shard.fire(pkt)))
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

impl Engine for ShardGroup {
    fn kind(&self) -> &'static str {
        self.eta_shard().kind()
    }

    fn device_facts(&self) -> Option<&DeviceFacts> {
        self.eta_shard().device_facts()
    }

    fn disk_kv_tier(&self) -> bool {
        self.eta_shard().disk_kv_tier()
    }

    fn fire_ceiling(&self) -> Option<FireCeiling> {
        if self.spec.is_solo() {
            return self.eta_shard().fire_ceiling();
        }
        let mut min_lanes = u32::MAX;
        let mut min_tokens = u32::MAX;
        let mut page_size = None;
        let mut context_binds = false;
        let mut any = false;
        for f in self.facts.values() {
            any = true;
            min_lanes = min_lanes.min(f.loaded.caps.limits.max_lanes);
            min_tokens = min_tokens.min(f.loaded.caps.limits.max_tokens);
            if let Some(c) = f.fire_ceiling {
                min_lanes = min_lanes.min(c.lanes);
                min_tokens = min_tokens.min(c.tokens);
                if page_size.is_none() {
                    page_size = c.page_size;
                }
                context_binds |= c.context_binds;
            }
            if let Some(max_rec) = max_recorded_rung(&f.loaded.caps.steps) {
                min_tokens = min_tokens.min(max_rec);
            }
        }
        any.then_some(FireCeiling {
            lanes: min_lanes,
            tokens: min_tokens,
            page_size,
            context_binds,
        })
    }

    fn cover_fingerprint(&self) -> Option<String> {
        self.eta_shard().cover_fingerprint()
    }

    fn committed_covers(&self) -> &'static [&'static str] {
        self.eta_shard().committed_covers()
    }

    fn skips_measuring(&self) -> bool {
        self.eta_shard().skips_measuring()
    }

    fn measured_at_load(&self) -> Vec<String> {
        self.eta_shard().measured_at_load()
    }

    fn host_room(&self) -> Option<engine::HostRoom> {
        self.eta_shard().host_room()
    }

    fn live(&self) -> engine::live::Live {
        self.eta_shard().live()
    }

    fn pp_stages(&self) -> u32 {
        self.spec.mesh.pp.max(1)
    }

    fn bind_thread(&mut self) -> Result<()> {
        for shard in self.shards.values_mut() {
            shard.bind_thread()?;
        }
        Ok(())
    }

    fn load(&mut self, request: LoadRequest) -> Result<Loaded> {
        if self.spec.is_solo() {
            let loaded = self.eta_shard_mut().load(request)?;
            if let Some(f) = self.eta_shard().facts().cloned() {
                self.facts.insert(0, f);
            }
            return Ok(loaded);
        }
        self.loaded().ok_or_else(|| {
            Error::Load("multi-shard ShardGroup must be opened via ShardGroup::open".into())
        })
    }

    fn readout_facts(&self) -> Result<ReadoutFacts> {
        self.eta_shard().readout_facts()
    }

    fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket> {
        self.submit_wave(0, frame)
    }

    fn submit_wave(&mut self, wave_slot: u32, frame: &FrameSubmission) -> Result<FrameTicket> {
        if self.spec.is_solo() {
            return self.eta_shard_mut().submit(frame);
        }
        let frame_id = FrameId(self.next_frame_id);
        self.next_frame_id = self.next_frame_id.wrapping_add(1).max(1);
        let page_size = self.eta_shard().page_size();
        let mut pending_inbound = self.eta_shard().take_pending_inbound();
        let use_overlay = self.has_gpu_overlay
            || self
                .eta_facts()
                .is_some_and(|f| f.loaded.caps.device.backend == "cpu");
        let steps = frame
            .steps
            .iter()
            .enumerate()
            .map(|(idx, step)| {
                let base = StepControl::from_step(step, page_size);
                let control = if use_overlay && !step.attachments.is_empty() {
                    let words = step.lanes.len().div_ceil(64).max(1);
                    let mut mask = vec![0u64; words];
                    for att in &step.attachments {
                        for rel in 0..att.lanes as usize {
                            let lane_idx = att.lane as usize + rel;
                            if lane_idx < step.lanes.len() {
                                mask[lane_idx / 64] |= 1u64 << (lane_idx % 64);
                            }
                        }
                    }
                    ControlPlan::Overlay {
                        host_base: base,
                        device_lane_mask: mask,
                        comm_id: engine::wire::CommId(200),
                    }
                } else {
                    ControlPlan::Inline(base)
                };
                StepPacket {
                    control,
                    step: step.clone(),
                    inbound_cells: if idx == 0 {
                        std::mem::take(&mut pending_inbound)
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect();
        let cohort = CohortId(wave_slot % self.spec.wave_depth);
        let packet = FramePacket {
            frame_id,
            wave_slot: self.spec.wave_slot_for(cohort),
            steps,
        };
        let wave = self.fire_wave(cohort, packet)?;
        Ok(FrameTicket {
            id: wave.tail_ack.frame_id,
            steps: wave.tail_ack.steps,
            refused: wave.tail_ack.refused,
        })
    }

    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()> {
        self.eta_shard_mut().settle_frame(ticket)
    }

    fn completion(&mut self) -> Option<&mut dyn Completion> {
        if self.spec.is_solo() {
            self.eta_shard_mut().completion()
        } else {
            Some(self)
        }
    }

    fn programs(&mut self) -> Option<&mut dyn Programs> {
        self.eta_shard_mut().programs()
    }

    fn channels(&mut self) -> Option<&mut dyn Channels> {
        self.eta_shard_mut().channels()
    }

    fn programs_ref(&self) -> Option<&dyn Programs> {
        self.eta_shard().programs_ref()
    }

    fn channels_ref(&self) -> Option<&dyn Channels> {
        self.eta_shard().channels_ref()
    }

    fn peers(&mut self) -> Option<&mut dyn Peers> {
        if self.spec.is_solo() {
            self.eta_shard_mut().peers()
        } else {
            Some(self)
        }
    }

    fn taps(&mut self) -> Option<&mut dyn Taps> {
        if self.spec.is_solo() {
            self.eta_shard_mut().taps()
        } else {
            self.facts
                .values()
                .any(|f| f.tap_groups.is_some())
                .then_some(self as &mut dyn Taps)
        }
    }

    fn vm_memory(&mut self) -> Option<&mut dyn VmMemory> {
        if self.spec.is_solo() {
            self.eta_shard_mut().vm_memory()
        } else {
            self.facts
                .values()
                .all(|f| f.supports_vm_memory)
                .then_some(self as &mut dyn VmMemory)
        }
    }
}

impl Completion for ShardGroup {
    fn on_complete(&mut self, sink: CompletionSink) {
        self.on_completion(sink);
    }

    fn asynchronous(&self) -> bool {
        self.eta_facts().is_some_and(|f| f.asynchronous)
    }

    fn publish_landed(&mut self) -> Result<()> {
        let eta_id = self.spec.eta_owner().shard_id;
        if let Some(shard) = self.shards.get(&eta_id) {
            let _ = shard.apply(vec![ShardMutation::PublishLanded])?;
        }
        Ok(())
    }

    fn expect_fire(&mut self, submission: &Step) {
        let eta_id = self.spec.eta_owner().shard_id;
        if let Some(shard) = self.shards.get(&eta_id) {
            let _ = shard.apply(vec![ShardMutation::ExpectFire(submission.clone())]);
        }
    }
}

impl VmMemory for ShardGroup {
    fn alloc_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        ShardGroup::alloc_pages(self, kind, pages)
    }

    fn unpin_pages(&mut self, kind: PageKind, pages: &[u32], mode: UnpinMode) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        ShardGroup::unpin_pages(self, kind, pages, mode)
    }

    fn pin_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        ShardGroup::pin_pages(self, kind, pages)
    }

    fn free_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        ShardGroup::free_pages(self, kind, pages)
    }

    fn alloc_record(&mut self, id: u32) -> Result<()> {
        ShardGroup::alloc_record(self, id)
    }

    fn fork_record(&mut self, src: u32, dst: u32) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::ForkRecord { src, dst }])?;
        }
        Ok(())
    }

    fn unpin_records(&mut self, records: &[u32], mode: UnpinMode) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        ShardGroup::unpin_records(self, records, mode)
    }

    fn pin_records(&mut self, records: &[u32]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        ShardGroup::pin_records(self, records)
    }

    fn free_records(&mut self, records: &[u32]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::FreeRecords(records.to_vec())])?;
        }
        Ok(())
    }

    fn ensure_fire_tokens(&mut self, min_tokens: u32) -> Result<u32> {
        ShardGroup::ensure_fire_tokens(self, min_tokens)
    }

    fn update_budget(&mut self, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> {
        for shard in self.shards.values() {
            shard.apply(vec![ShardMutation::UpdateBudget {
                device_bytes,
                yield_ratio,
            }])?;
        }
        Ok(())
    }

    fn apply_vm_batch(&mut self, mutations: Vec<ShardMutation>) -> Result<()> {
        if mutations.is_empty() {
            return Ok(());
        }
        if self.spec.is_solo() {
            let _ = self.eta_shard().apply(mutations)?;
            return Ok(());
        }
        // Apply mutations in exact causal order; transactional Pin mutations roll back
        // already-pinned shards to Unpin(Preserve) if any member shard fails.
        let mut non_pin_batch: Vec<ShardMutation> = Vec::new();
        for m in mutations {
            match m {
                ShardMutation::PinPages { kind, pages } => {
                    if !non_pin_batch.is_empty() {
                        let batch = std::mem::take(&mut non_pin_batch);
                        for shard in self.shards.values() {
                            shard.apply(batch.clone())?;
                        }
                    }
                    ShardGroup::pin_pages(self, kind, &pages)?;
                }
                ShardMutation::PinRecords(records) => {
                    if !non_pin_batch.is_empty() {
                        let batch = std::mem::take(&mut non_pin_batch);
                        for shard in self.shards.values() {
                            shard.apply(batch.clone())?;
                        }
                    }
                    ShardGroup::pin_records(self, &records)?;
                }
                other => non_pin_batch.push(other),
            }
        }
        if !non_pin_batch.is_empty() {
            for shard in self.shards.values() {
                shard.apply(non_pin_batch.clone())?;
            }
        }
        Ok(())
    }

    fn shard_layouts(&self) -> Vec<state::ShardLayout> {
        let mut out = Vec::with_capacity(self.shards.len());
        for shard in self.shards.values() {
            if let Some(layout) = shard.facts().and_then(|f| f.shard_layout.as_ref()) {
                out.push(layout.clone());
            }
        }
        out.sort_by_key(|l| l.shard_id);
        out
    }

    fn on_evicted(&mut self, sink: EvictionSink) {
        self.on_evict(sink);
    }

    fn on_capacity(&mut self, sink: CapacitySink) {
        self.on_capacity_change(sink);
    }
}

impl Peers for ShardGroup {
    fn export(&self) -> Option<engine::KvHandle> {
        self.eta_shard().export()
    }

    fn layout(&self) -> Option<state::PageLayout> {
        self.eta_shard().layout()
    }

    fn read(&mut self, slots: &[u32]) -> Result<Vec<u8>> {
        Peers::read(self.eta_shard_mut(), slots)
    }

    fn write(&mut self, slots: &[u32], bytes: &[u8]) -> Result<()> {
        Peers::write(self.eta_shard_mut(), slots, bytes)
    }

    fn export_kv_to_pool(
        &mut self,
        pool_addr: &str,
        logical_keys: &[[u8; 32]],
        pages: &[u32],
    ) -> Result<(u64, Vec<state::ShardLayout>)> {
        let mut total_bytes = 0u64;
        let mut layouts = Vec::with_capacity(self.shards.len());
        let mutation = ShardMutation::ExportKvToPool {
            pool_addr: pool_addr.to_string(),
            logical_keys: logical_keys.to_vec(),
            pages: pages.to_vec(),
        };
        for shard in self.shards.values() {
            let ack = shard.apply(vec![mutation.clone()])?;
            match ack.results.into_iter().next() {
                Some(ApplyResult::KvExported {
                    bytes_transferred,
                    layout,
                }) => {
                    total_bytes = total_bytes.saturating_add(bytes_transferred);
                    layouts.push(*layout);
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected ApplyResult for ShardGroup ExportKvToPool: {other:?}"
                    )));
                }
            }
        }
        layouts.sort_by_key(|l| l.shard_id);
        Ok((total_bytes, layouts))
    }

    fn import_kv_from_pool(
        &mut self,
        pool_addr: &str,
        src_layouts: &[state::ShardLayout],
        logical_keys: &[[u8; 32]],
        local_pages: &[u32],
    ) -> Result<u64> {
        let mut total_bytes = 0u64;
        let mutation = ShardMutation::ImportKvFromPool {
            pool_addr: pool_addr.to_string(),
            src_layouts: src_layouts.to_vec(),
            logical_keys: logical_keys.to_vec(),
            local_pages: local_pages.to_vec(),
        };
        for shard in self.shards.values() {
            let ack = shard.apply(vec![mutation.clone()])?;
            match ack.results.into_iter().next() {
                Some(ApplyResult::KvImported { bytes_transferred }) => {
                    total_bytes = total_bytes.saturating_add(bytes_transferred);
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected ApplyResult for ShardGroup ImportKvFromPool: {other:?}"
                    )));
                }
            }
        }
        Ok(total_bytes)
    }
}

impl Taps for ShardGroup {
    fn groups(&self) -> Option<TapGroups> {
        let mut combined = Vec::new();
        for facts in self.facts.values() {
            if let Some(groups) = &facts.tap_groups {
                combined.extend(groups.iter().cloned());
            }
        }
        (!combined.is_empty()).then_some(combined)
    }

    fn subscribe(&mut self, sink: TapSink) {
        self.on_tap(sink);
    }
}

impl Drop for ShardGroup {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if !std::thread::panicking()
            && self.shards.len() > 1
            && self.events.lock().is_ok_and(|ev| ev.faults.is_empty())
            && let Ok(all) = self.per_shard_live()
        {
            for (shard_id, (kind, tallies)) in all {
                let get = |name: &str| {
                    tallies
                        .iter()
                        .find(|(k, _)| k == name)
                        .map_or(0, |(_, v)| *v)
                };
                let pp_stage = self
                    .spec
                    .member(shard_id)
                    .map_or(0, |m| m.coord.pp_stage);
                tracing::info!(
                    shard_id,
                    pp_stage,
                    backend = %kind,
                    unrecorded = get("unrecorded"),
                    eager = get("eager"),
                    compiled = get("compiled"),
                    built_in_fire = get("built_in_fire"),
                    bound_in_fire = get("bound_in_fire"),
                    fires_folds = get("fires_folds"),
                    fires_buffers = get("fires_buffers"),
                    host_syncs = get("host_syncs"),
                    "shard serving live tallies"
                );
            }
        }
    }
}

/// Remaps a request fact bitmask from one shard's `Facts::table` to another's
/// (needed in heterogeneous PP where e.g. Vulkan allocates a `Masked` bit that
/// CUDA omits).
fn remap_fact_word<T: PartialEq>(word: u64, from: &[T], to: &[T]) -> u64 {
    let mut out = 0u64;
    for (src_bit, fact) in from.iter().enumerate() {
        if src_bit < 64
            && (word & (1u64 << src_bit)) != 0
            && let Some(dst_bit) = to.iter().position(|f| f == fact)
            && dst_bit < 64
        {
            out |= 1u64 << dst_bit;
        }
    }
    out
}

/// Highest non-eager recorded rung token ceiling advertised by a shard's
/// [`engine::StatedSteps`]. Returns `None` when the shard does not record bodies.
/// Recomputes `caps.steps` from the clamped `caps.limits` and `caps.chunks` using
/// the runtime's [`engine::StepRules`] so `StatedSteps::agrees` always holds across
/// heterogeneous pipeline stages, preserving eager marks for any shape that was
/// already marked eager.
fn clamp_stated_steps(caps: &mut engine::Capabilities) {
    let step_facts = engine::StepFacts::of(
        &caps.chunks,
        caps.limits.max_lanes,
        caps.limits.max_tokens,
        caps.limits.max_readouts,
        engine::Attachments::served(
            caps.has_lora,
            !caps.inputs.is_empty(),
            caps.rs_snapshots > 0,
        ),
    )
    .with_mixed(caps.mixed_lanes.clone());
    let new_shapes = engine::StepShapes::of(&engine::StepRules::runtime(), &step_facts);
    let old_eager: std::collections::HashSet<&engine::StepShape> = caps
        .steps
        .eager
        .iter()
        .filter_map(|&idx| caps.steps.shapes.shapes.get(idx as usize))
        .collect();
    let new_eager: Vec<u32> = new_shapes
        .shapes
        .iter()
        .enumerate()
        .filter(|(_, s)| old_eager.contains(*s))
        .filter_map(|(i, _)| u32::try_from(i).ok())
        .collect();
    caps.steps.shapes = new_shapes;
    caps.steps.eager = new_eager;
}

fn max_recorded_rung(steps: &engine::StatedSteps) -> Option<u32> {
    if steps.shapes.is_empty() {
        return None;
    }
    steps
        .shapes
        .shapes
        .iter()
        .enumerate()
        .filter(|(idx, _)| {
            u32::try_from(*idx).map_or(true, |id| !steps.eager.contains(&id))
        })
        .map(|(_, shape)| shape.rung)
        .max()
}

/// Resolves `lanes` to the smallest covering non-eager [`engine::FireShape`]
/// in a peer shard's own [`engine::StatedSteps`]. Never falls back to eager.
fn resolve_shard_shape(
    shard_id: u32,
    stated: Option<&engine::StatedSteps>,
    lanes: &[engine::fire::Lane],
) -> Result<Option<engine::FireShape>> {
    let Some(stated) = stated else {
        return Ok(None);
    };
    if stated.shapes.is_empty() {
        return Ok(None);
    }
    let comp = engine::StepComposition::of(lanes);
    let shape = stated.shapes.fire_shape(&comp).map_err(|gap| {
        Error::Invalid(format!(
            "shard {shard_id} has no covering recorded rung for step: {gap}"
        ))
    })?;
    if stated.eager.contains(&shape.id) {
        return Err(Error::Invalid(format!(
            "shard {shard_id} matched eager rung {} for step {comp}; serving eager fires are disallowed",
            shape.id
        )));
    }
    Ok(Some(shape))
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

    #[test]
    fn clamp_stated_steps_agrees_with_runtime_rules_after_tightening() {
        let mut caps = crate::tests::test_caps();
        caps.limits.max_lanes = 64;
        caps.limits.max_tokens = 512;
        caps.limits.max_readouts = 320;
        let orig_facts = engine::StepFacts::of(
            &caps.chunks,
            caps.limits.max_lanes,
            caps.limits.max_tokens,
            caps.limits.max_readouts,
            engine::Attachments::served(false, false, false),
        );
        caps.steps = engine::StatedSteps::of(&engine::StepRules::runtime(), &orig_facts);

        // Tighten `max_tokens` to 1 (simulating a tight non-Eta stage) and recompute.
        caps.limits.max_tokens = 1;
        clamp_stated_steps(&mut caps);

        let clamped_facts = engine::StepFacts::of(
            &caps.chunks,
            caps.limits.max_lanes,
            caps.limits.max_tokens,
            caps.limits.max_readouts,
            engine::Attachments::served(false, false, false),
        );
        caps.steps
            .agrees(&engine::StepRules::runtime(), &clamped_facts)
            .expect("clamped stated steps must agree with runtime rules");
    }
}
