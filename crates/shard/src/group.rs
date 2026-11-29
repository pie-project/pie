//! Multi-shard `ShardGroup` coordinator for `1 Runtime Process = 1 Model Replica`
//! across `PP x TP` topologies (Rev 7 §2.1, §2.3, §2.4).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use engine::caps::DeviceFacts;
use engine::chunk::{ShapeId, SlotCopy};
use engine::error::{Error, Result};
use engine::fire::{FireTicket, FrameId, FrameSubmission, FrameTicket, Step};
use engine::load::{FireCeiling, LoadRequest, Loaded};
use engine::program::ReadoutFacts;
use engine::transfer::{KvCopy, StateCopy};
use engine::wire::{
    ApplyResult, CohortId, ControlPlan, FrameAck, FramePacket, MeshDims, PageKind, PipelineRole,
    ShardCoord, ShardEvent, ShardFacts, ShardGroupPlan, ShardLoadPlan, ShardMutation,
    StageAssignment, StepControl, StepPacket, UnpinMode, WaveSlot,
};
use engine::{
    CapacitySink, CapacityUpdate, Channels, Completion, CompletionSink, Engine, EvictionSink,
    LandingSink, Peers, Programs, TapGroups, TapSink, Tapped, Taps, Tiers, VmMemory,
};

use crate::Shard;

pub const DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainReport {
    pub reason: String,
    pub failed_cohorts: usize,
    pub poisoned_shards: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardMemberSpec {
    pub shard_id: u32,
    pub coord: ShardCoord,
    pub role: PipelineRole,
    pub owns_eta: bool,
    pub backend_kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageRoster {
    pub pp_stage: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub members: Vec<ShardMemberSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardCapacity {
    pub shard_id: u32,
    pub target_capacity_pages: u32,
    pub pinned_pages: u32,
    pub max_fire_tokens: u32,
    pub pressure: f32,
    pub host_room: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardGroupSpec {
    pub replica_id: u32,
    pub mesh: MeshDims,
    pub wave_depth: u32,
    pub stages: Vec<StageRoster>,
    eta_owner_shard_id: u32,
}

impl ShardGroupSpec {
    pub fn from_plan(plan: &ShardGroupPlan) -> Result<Self> {
        plan.validate()?;
        let (mut seen_ids, mut stages, mut eta_owners) = (HashSet::new(), Vec::with_capacity(plan.stages.len()), Vec::new());
        for stage in &plan.stages {
            let role = PipelineRole::from_stage(stage.pp_stage, plan.mesh.pp);
            let mut members = Vec::with_capacity(stage.shard_ids.len());
            for (tp_idx, &shard_id) in stage.shard_ids.iter().enumerate() {
                if !seen_ids.insert(shard_id) {
                    return Err(Error::Invalid(format!("duplicate shard_id {shard_id} in ShardGroupPlan")));
                }
                let coord = ShardCoord {
                    dp_rank: plan.replica_id, ep_rank: 0, ep_size: plan.mesh.ep,
                    pp_stage: stage.pp_stage, pp_size: plan.mesh.pp, tp_rank: tp_idx as u32, tp_size: stage.tp_size,
                };
                let owns_eta = coord.owns_eta();
                if owns_eta { eta_owners.push(shard_id); }
                members.push(ShardMemberSpec { shard_id, coord, role, owns_eta, backend_kind: stage.backend_kind.clone() });
            }
            stages.push(StageRoster { pp_stage: stage.pp_stage, layer_start: stage.layer_start, layer_end: stage.layer_end, members });
        }
        if eta_owners.len() != 1 {
            return Err(Error::Invalid(format!("ShardGroup must have 1 Eta owner, found {}", eta_owners.len())));
        }
        Ok(Self { replica_id: plan.replica_id, mesh: plan.mesh, wave_depth: plan.wave_depth, stages, eta_owner_shard_id: eta_owners[0] })
    }

    #[must_use] pub fn is_solo(&self) -> bool { self.mesh.pp == 1 && self.stages.first().is_some_and(|s| s.members.len() == 1) }
    #[must_use] pub fn member_count(&self) -> usize { self.stages.iter().map(|s| s.members.len()).sum() }
    #[must_use] pub fn eta_owner(&self) -> &ShardMemberSpec { self.member(self.eta_owner_shard_id).expect("validated spec has eta_owner") }
    #[must_use] pub fn member(&self, shard_id: u32) -> Option<&ShardMemberSpec> { self.stages.iter().flat_map(|s| s.members.iter()).find(|m| m.shard_id == shard_id) }
    #[must_use] pub const fn wave_slot_for(&self, cohort: CohortId) -> WaveSlot { WaveSlot(cohort.0 % self.wave_depth) }
}

#[derive(Debug, Clone)]
pub struct ShardGroupCapacity {
    spec: ShardGroupSpec,
    per_shard: BTreeMap<u32, ShardCapacity>,
}

impl ShardGroupCapacity {
    #[must_use] pub fn new(spec: ShardGroupSpec) -> Self { Self { spec, per_shard: BTreeMap::new() } }
    #[must_use] pub fn spec(&self) -> &ShardGroupSpec { &self.spec }
    pub fn update(&mut self, cap: ShardCapacity) -> Result<()> {
        if self.spec.member(cap.shard_id).is_none() {
            return Err(Error::Invalid(format!("capacity update for unknown shard_id {}", cap.shard_id)));
        }
        self.per_shard.insert(cap.shard_id, cap);
        Ok(())
    }
    #[must_use] pub fn all_reported(&self) -> bool { self.per_shard.len() == self.spec.member_count() }
    #[must_use] pub fn effective_capacity_pages(&self) -> u32 { self.per_shard.values().map(|c| c.target_capacity_pages).min().unwrap_or(0) }
    #[must_use] pub fn effective_max_fire_tokens(&self) -> u32 { self.per_shard.values().map(|c| c.max_fire_tokens).min().unwrap_or(0) }
    #[must_use] pub fn effective_pinned_pages(&self) -> u32 { self.per_shard.values().map(|c| c.pinned_pages).max().unwrap_or(0) }
    #[must_use] pub fn max_pressure(&self) -> f32 { self.per_shard.values().map(|c| c.pressure).fold(0.0f32, f32::max) }
    #[must_use] pub fn free_logical_pages(&self) -> u32 { self.effective_capacity_pages().saturating_sub(self.effective_pinned_pages()) }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardFaultRecord {
    pub shard_id: u32,
    pub pp_stage: u32,
    pub tp_rank: u32,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct WaveResult {
    pub cohort: CohortId,
    pub wave_slot: WaveSlot,
    pub tail_ack: FrameAck,
    pub shard_acks: BTreeMap<u32, FrameAck>,
}

const MAX_BUFFERED_EVENTS: usize = 256;

fn push_bounded<T>(buf: &mut VecDeque<T>, item: T) {
    if buf.len() >= MAX_BUFFERED_EVENTS {
        buf.pop_front();
    }
    buf.push_back(item);
}

struct GroupEvents {
    capacity: ShardGroupCapacity,
    evictions: VecDeque<(u32, PageKind, Vec<u32>)>,
    faults: VecDeque<ShardFaultRecord>,
    tapped: VecDeque<(u32, u32, Tapped)>,
    eviction_sink: Option<EvictionSink>,
    completion_sink: Option<CompletionSink>,
    capacity_sink: Option<CapacitySink>,
    tap_sink: Option<TapSink>,
    split_steps: VecDeque<(FrameId, u32)>,
    in_flight_steps: Vec<(engine::StepDone, u32)>,
}

impl GroupEvents {
    fn new(spec: ShardGroupSpec) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            capacity: ShardGroupCapacity::new(spec),
            evictions: VecDeque::new(), faults: VecDeque::new(), tapped: VecDeque::new(),
            eviction_sink: None, completion_sink: None, capacity_sink: None, tap_sink: None,
            split_steps: VecDeque::new(),
            in_flight_steps: Vec::new(),
        }))
    }
}

enum PendingCallback {
    Evict(EvictionSink, PageKind, Vec<u32>),
    Complete(CompletionSink, engine::StepDone, engine::StepOutcome),
    FaultComplete(CompletionSink, Vec<(engine::StepDone, u32)>, String),
    Capacity(CapacitySink, CapacityUpdate),
    Tap(TapSink, Tapped),
}

pub type ShardLiveSnapshot = (String, Vec<(String, u64)>);

/// Live multi-shard coordinator owning all `PP x TP` [`Shard`] endpoints of one model replica.
pub struct ShardGroup {
    spec: ShardGroupSpec,
    shards: BTreeMap<u32, Shard>,
    facts: BTreeMap<u32, ShardFacts>,
    events: Arc<Mutex<GroupEvents>>,
    #[cfg(not(target_arch = "wasm32"))]
    comm_coordinators: Arc<Mutex<Vec<comm::HostCoordinator>>>,
    has_gpu_overlay: bool,
    next_frame_id: u64,
}

impl ShardGroup {
    #[must_use]
    pub fn solo(shard: Shard) -> Self {
        let plan = ShardGroupPlan {
            replica_id: 0, mesh: MeshDims::single(), wave_depth: 1, comm: comm::CommConfig::default(),
            stages: vec![StageAssignment { pp_stage: 0, tp_size: 1, layer_start: 0, layer_end: 1, shard_ids: vec![0], backend_kind: shard.kind().to_string() }],
        };
        let spec = ShardGroupSpec::from_plan(&plan).expect("solo plan valid");
        let events = GroupEvents::new(spec.clone());
        let facts = shard.facts().cloned().into_iter().map(|f| (0, f)).collect();
        let shards = [(0, shard)].into_iter().collect();
        Self {
            spec, shards, facts, events,
            #[cfg(not(target_arch = "wasm32"))]
            comm_coordinators: Arc::new(Mutex::new(Vec::new())),
            has_gpu_overlay: false, next_frame_id: 1,
        }
    }

    pub fn open(
        plan: &ShardGroupPlan,
        mut shard_plans: BTreeMap<u32, ShardLoadPlan>,
        mut shards: BTreeMap<u32, Shard>,
    ) -> Result<Self> {
        let spec = ShardGroupSpec::from_plan(plan)?;
        if shards.len() != spec.member_count() {
            return Err(Error::Invalid(format!("ShardGroup::open got {} shards, plan requires {}", shards.len(), spec.member_count())));
        }
        let has_gpu_overlay = shards.len() > 1 && shard_plans.values().all(|p| {
            p.comm.channels.iter().any(|ch| {
                ch.kind == comm::CommGroupKind::OverlayFeedback
                    && matches!(ch.transport, comm::CommTransportKind::CudaIpc | comm::CommTransportKind::Nccl)
            })
        });
        let events = GroupEvents::new(spec.clone());
        #[cfg(not(target_arch = "wasm32"))]
        let comm_coordinators: Arc<Mutex<Vec<comm::HostCoordinator>>> = Arc::new(Mutex::new(Vec::new()));

        for member in spec.stages.iter().flat_map(|s| &s.members) {
            let shard = shards.get_mut(&member.shard_id).ok_or_else(|| Error::Invalid(format!("missing shard {}", member.shard_id)))?;
            let (ev_ref, shard_id, pp_stage, tp_rank, owns_eta) = (
                Arc::clone(&events), member.shard_id, member.coord.pp_stage, member.coord.tp_rank, member.owns_eta,
            );
            #[cfg(not(target_arch = "wasm32"))]
            let coords_ref = Arc::clone(&comm_coordinators);
            shard.set_event_sink(Arc::new(move |ev| {
                #[cfg(not(target_arch = "wasm32"))]
                if let ShardEvent::Fault(reason) = &ev {
                    for coord in coords_ref.lock().unwrap().iter() { coord.abort(reason); }
                }
                let cb = {
                    let mut g = ev_ref.lock().unwrap();
                    match &ev {
                        ShardEvent::CapacityChanged { target_capacity_pages, pinned_pages, max_fire_tokens, pressure, host_room } => {
                            let _ = g.capacity.update(ShardCapacity {
                                shard_id, target_capacity_pages: *target_capacity_pages, pinned_pages: *pinned_pages,
                                max_fire_tokens: *max_fire_tokens, pressure: *pressure, host_room: *host_room,
                            });
                            let agg = CapacityUpdate {
                                target_capacity_pages: g.capacity.effective_capacity_pages(),
                                pinned_pages: g.capacity.effective_pinned_pages(),
                                max_fire_tokens: g.capacity.effective_max_fire_tokens(),
                                pressure: g.capacity.max_pressure(),
                                host_room: *host_room,
                            };
                            g.capacity_sink.clone().map(|s| PendingCallback::Capacity(s, agg))
                        }
                        ShardEvent::EvictedDroppable { kind, pages } => {
                            push_bounded(&mut g.evictions, (shard_id, *kind, pages.clone()));
                            g.eviction_sink.clone().map(|s| PendingCallback::Evict(s, *kind, pages.clone()))
                        }
                        ShardEvent::Tapped(t) => {
                            push_bounded(&mut g.tapped, (shard_id, pp_stage, t.clone()));
                            g.tap_sink.clone().map(|s| PendingCallback::Tap(s, t.clone()))
                        }
                        ShardEvent::Fault(reason) => {
                            push_bounded(&mut g.faults, ShardFaultRecord { shard_id, pp_stage, tp_rank, reason: reason.clone() });
                            let lost = std::mem::take(&mut g.in_flight_steps);
                            if lost.is_empty() {
                                None
                            } else {
                                let msg = format!("shard {shard_id} (pp={pp_stage} tp={tp_rank}) faulted: {reason}");
                                g.completion_sink.clone().map(|s| PendingCallback::FaultComplete(s, lost, msg))
                            }
                        }
                        ShardEvent::StepSettled { done, outcome, .. } if owns_eta => {
                            let adjusted = if g.split_steps.front().is_some_and(|(fid, _)| *fid == done.frame) {
                                engine::StepDone { frame: done.frame, step: g.split_steps.pop_front().unwrap().1 }
                            } else { *done };
                            g.in_flight_steps.retain(|(d, _)| *d != adjusted);
                            g.completion_sink.clone().map(|s| PendingCallback::Complete(s, adjusted, outcome.clone()))
                        }
                        _ => None,
                    }
                };
                match cb {
                    Some(PendingCallback::Evict(s, k, p)) => s(k, p),
                    Some(PendingCallback::Complete(s, d, o)) => s(d, o),
                    Some(PendingCallback::FaultComplete(s, lost, msg)) => {
                        for (done, lanes) in lost {
                            s(done, engine::StepOutcome::lost(lanes, msg.clone()));
                        }
                    }
                    Some(PendingCallback::Capacity(s, a)) => s(a),
                    Some(PendingCallback::Tap(s, t)) => s(t),
                    None => {}
                }
            }));
        }

        let mut facts = BTreeMap::new();
        #[allow(unused_mut)]
        let mut open_pairs: Vec<_> = shards.iter_mut().map(|(&id, sh)| {
            let lp = shard_plans.remove(&id).ok_or_else(|| Error::Invalid(format!("missing ShardLoadPlan for shard {id}")))?;
            Ok((id, sh, lp))
        }).collect::<Result<_>>()?;

        #[cfg(not(target_arch = "wasm32"))]
        if open_pairs.len() > 1 {
            let results: Vec<_> = std::thread::scope(|s| {
                open_pairs.into_iter().map(|(id, sh, lp)| s.spawn(move || (id, sh.open(lp)))).collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| (0, Err(Error::Device("shard open thread panicked".into())))))
                    .collect()
            });
            for (id, res) in results { facts.insert(id, res?); }
            open_pairs = Vec::new();
        }
        for (id, sh, lp) in open_pairs { facts.insert(id, sh.open(lp)?); }

        Ok(Self {
            spec, shards, facts, events,
            #[cfg(not(target_arch = "wasm32"))]
            comm_coordinators,
            has_gpu_overlay, next_frame_id: 1,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn attach_comm_coordinators(&mut self, coords: Vec<comm::HostCoordinator>) {
        self.comm_coordinators.lock().unwrap().extend(coords);
    }

    #[must_use]
    pub fn loaded(&self) -> Option<Loaded> {
        let mut loaded = self.facts.get(&self.spec.eta_owner().shard_id)?.loaded.clone();
        if self.spec.wave_depth > 1 {
            loaded.caps.frames_in_flight = loaded.caps.frames_in_flight.max(self.spec.wave_depth);
            loaded.caps.limits.dispatch_depth = loaded.caps.limits.dispatch_depth.max(self.spec.wave_depth);
        }
        if self.facts.len() > 1 {
            let (orig_tok, orig_lanes) = (loaded.caps.limits.max_tokens, loaded.caps.limits.max_lanes);
            for f in self.facts.values() {
                let lim = &f.loaded.caps.limits;
                loaded.caps.limits.max_lanes = loaded.caps.limits.max_lanes.min(lim.max_lanes);
                loaded.caps.limits.max_tokens = loaded.caps.limits.max_tokens.min(lim.max_tokens);
                loaded.caps.limits.max_context = loaded.caps.limits.max_context.min(lim.max_context);
                if lim.max_page_refs > 0 { loaded.caps.limits.max_page_refs = loaded.caps.limits.max_page_refs.min(lim.max_page_refs); }
                if let Some(c) = f.fire_ceiling {
                    loaded.caps.limits.max_lanes = loaded.caps.limits.max_lanes.min(c.lanes);
                    loaded.caps.limits.max_tokens = loaded.caps.limits.max_tokens.min(c.tokens);
                }
                if let Some(max_rec) = max_recorded_rung(&f.loaded.caps.steps) {
                    loaded.caps.limits.max_tokens = loaded.caps.limits.max_tokens.min(max_rec);
                }
            }
            let (max_tok, max_lanes) = (loaded.caps.limits.max_tokens, loaded.caps.limits.max_lanes);
            if max_tok < orig_tok {
                loaded.caps.chunks.act_chunks.retain(|&(tok, _)| tok <= max_tok);
                loaded.caps.chunks.eager_rungs.retain(|&tok| tok <= max_tok);
            }
            if (max_tok < orig_tok || max_lanes < orig_lanes) && !loaded.caps.steps.shapes.is_empty() {
                clamp_stated_steps(&mut loaded.caps);
            }
        }
        Some(loaded)
    }

    pub fn per_shard_live(&self) -> Result<BTreeMap<u32, ShardLiveSnapshot>> {
        let mut out = BTreeMap::new();
        for (&id, sh) in &self.shards {
            let tallies = match sh.apply(vec![ShardMutation::LiveTallies])?.results.into_iter().next() {
                Some(ApplyResult::LiveTallies(v)) => v,
                _ => sh.live().snapshot(),
            };
            out.insert(id, (sh.kind().to_string(), tallies));
        }
        Ok(out)
    }

    fn eta_shard(&self) -> &Shard { self.shards.get(&self.spec.eta_owner().shard_id).expect("eta_owner shard") }
    fn eta_shard_mut(&mut self) -> &mut Shard { self.shards.get_mut(&self.spec.eta_owner().shard_id).expect("eta_owner shard") }
    fn eta_facts(&self) -> Option<&ShardFacts> { self.facts.get(&self.spec.eta_owner().shard_id) }

    fn apply_all(&self, m: ShardMutation) -> Result<()> {
        for sh in self.shards.values() { sh.apply(vec![m.clone()])?; }
        Ok(())
    }

    fn apply_all_transactional(&self, m: ShardMutation, rollback: ShardMutation) -> Result<()> {
        let mut done = Vec::with_capacity(self.shards.len());
        for (&id, sh) in &self.shards {
            match sh.apply(vec![m.clone()]) {
                Ok(_) => done.push(id),
                Err(err) => {
                    for rid in done { if let Some(s) = self.shards.get(&rid) { let _ = s.apply(vec![rollback.clone()]); } }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    #[must_use] pub fn spec(&self) -> &ShardGroupSpec { &self.spec }
    #[must_use] pub fn facts(&self, shard_id: u32) -> Option<&ShardFacts> { self.facts.get(&shard_id) }
    pub fn on_capacity_change(&self, sink: CapacitySink) { self.events.lock().unwrap().capacity_sink = Some(sink); }
    pub fn on_evict(&self, sink: EvictionSink) { self.events.lock().unwrap().eviction_sink = Some(sink); }
    pub fn on_completion(&self, sink: CompletionSink) { self.events.lock().unwrap().completion_sink = Some(sink); }
    pub fn on_tap(&self, sink: TapSink) { self.events.lock().unwrap().tap_sink = Some(sink); }
    #[must_use] pub fn capacity(&self) -> ShardGroupCapacity { self.events.lock().unwrap().capacity.clone() }
    pub fn drain_evictions(&self) -> Vec<(u32, PageKind, Vec<u32>)> { std::mem::take(&mut self.events.lock().unwrap().evictions).into() }
    pub fn drain_faults(&self) -> Vec<ShardFaultRecord> { std::mem::take(&mut self.events.lock().unwrap().faults).into() }
    pub fn drain_taps(&self) -> Vec<(u32, u32, Tapped)> { std::mem::take(&mut self.events.lock().unwrap().tapped).into() }

    pub fn settle_frame(&self, frame_id: FrameId) -> Result<Vec<FireTicket>> {
        let ack = self.eta_shard().apply(vec![ShardMutation::SettleFrame(frame_id)])?;
        Ok(match ack.results.into_iter().next() { Some(ApplyResult::SettledFrame(s)) => s, _ => Vec::new() })
    }

    pub fn drain_on_fatal_fault(&self, failed_shard: u32, reason: impl Into<String>, active_cohorts: usize) -> DrainReport {
        let reason = reason.into();
        let (pp_stage, tp_rank) = self.spec.member(failed_shard).map_or((0, 0), |m| (m.coord.pp_stage, m.coord.tp_rank));
        let mut g = self.events.lock().unwrap();
        push_bounded(&mut g.faults, ShardFaultRecord { shard_id: failed_shard, pp_stage, tp_rank, reason: reason.clone() });
        g.evictions.clear();
        DrainReport { reason, failed_cohorts: active_cohorts, poisoned_shards: self.shards.len() }
    }

    pub fn alloc_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> { self.apply_all(ShardMutation::AllocPages { kind, pages: pages.to_vec() }) }
    pub fn unpin_pages(&self, kind: PageKind, pages: &[u32], mode: UnpinMode) -> Result<()> { self.apply_all(ShardMutation::UnpinPages { kind, pages: pages.to_vec(), mode }) }
    pub fn free_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> { self.apply_all(ShardMutation::FreePages { kind, pages: pages.to_vec() }) }
    pub fn pin_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        self.apply_all_transactional(
            ShardMutation::PinPages { kind, pages: pages.to_vec() },
            ShardMutation::UnpinPages { kind, pages: pages.to_vec(), mode: UnpinMode::Preserve },
        )
    }
    pub fn alloc_record(&self, record: u32) -> Result<()> { self.apply_all(ShardMutation::AllocRecord(record)) }
    pub fn unpin_records(&self, records: &[u32], mode: UnpinMode) -> Result<()> { self.apply_all(ShardMutation::UnpinRecords { records: records.to_vec(), mode }) }
    pub fn pin_records(&self, records: &[u32]) -> Result<()> {
        self.apply_all_transactional(
            ShardMutation::PinRecords(records.to_vec()),
            ShardMutation::UnpinRecords { records: records.to_vec(), mode: UnpinMode::Preserve },
        )
    }

    pub fn ensure_fire_tokens(&self, min_tokens: u32) -> Result<u32> {
        let mut min_ceiling = u32::MAX;
        for sh in self.shards.values() {
            if let Some(ApplyResult::U32(n)) = sh.apply(vec![ShardMutation::EnsureFireTokens(min_tokens)])?.results.first() {
                min_ceiling = min_ceiling.min(*n);
            }
        }
        Ok(if min_ceiling == u32::MAX { 0 } else { min_ceiling })
    }

    pub fn update_shard_budget(&self, shard_id: u32, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> {
        let sh = self.shards.get(&shard_id).ok_or_else(|| Error::Invalid(format!("unknown shard_id {shard_id}")))?;
        sh.apply(vec![ShardMutation::UpdateBudget { device_bytes, yield_ratio }])?;
        Ok(())
    }

    pub fn fire_wave(&mut self, cohort: CohortId, mut packet: FramePacket) -> Result<WaveResult> {
        let wave_slot = self.spec.wave_slot_for(cohort);
        packet.wave_slot = wave_slot;

        if self.shards.len() > 1 && !self.has_gpu_overlay && packet.steps.len() > 1 && packet.steps.iter().any(|sp| !sp.step.attachments.is_empty()) {
            let (frame_id, eta_async) = (packet.frame_id, self.eta_facts().is_some_and(|f| f.asynchronous));
            let mut merged_tail = FrameAck { frame_id, steps: Vec::with_capacity(packet.steps.len()), refused: Vec::new() };
            let mut merged_shards: BTreeMap<u32, FrameAck> = BTreeMap::new();
            for (idx, sp) in packet.steps.into_iter().enumerate() {
                let step_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
                self.events.lock().unwrap().split_steps.push_back((frame_id, step_u32));
                let res = match self.fire_wave_single(cohort, FramePacket { frame_id, wave_slot, steps: vec![sp] }) {
                    Ok(r) => r,
                    Err(err) => {
                        let mut g = self.events.lock().unwrap();
                        if g.split_steps.back() == Some(&(frame_id, step_u32)) { g.split_steps.pop_back(); }
                        return Err(err);
                    }
                };
                if eta_async { let _ = self.eta_shard().apply(vec![ShardMutation::SettleFrame(frame_id)])?; }
                merged_tail.steps.extend(res.tail_ack.steps);
                merged_tail.refused.extend(res.tail_ack.refused);
                for (sid, ack) in res.shard_acks {
                    let e = merged_shards.entry(sid).or_insert_with(|| FrameAck { frame_id, ..Default::default() });
                    e.steps.extend(ack.steps);
                    e.refused.extend(ack.refused);
                }
            }
            return Ok(WaveResult { cohort, wave_slot, tail_ack: merged_tail, shard_acks: merged_shards });
        }
        self.fire_wave_single(cohort, packet)
    }

    fn fire_wave_single(&mut self, cohort: CohortId, mut packet: FramePacket) -> Result<WaveResult> {
        let (wave_slot, eta_id) = (packet.wave_slot, self.spec.eta_owner().shard_id);
        {
            let g = self.events.lock().unwrap();
            if let Some(f) = g.faults.front() {
                return Err(Error::Disconnected(format!(
                    "ShardGroup poisoned by shard {} fault: {}",
                    f.shard_id, f.reason
                )));
            }
        }
        if self.shards.len() > 1 {
            let (mut idxs, mut ops) = (Vec::new(), Vec::new());
            for (idx, sp) in packet.steps.iter().enumerate() {
                if !sp.step.attachments.is_empty() && matches!(sp.control, ControlPlan::Inline(_)) {
                    idxs.push(idx);
                    ops.push(ShardMutation::ResolveStepControl { step: sp.step.clone(), control: sp.control.base().clone() });
                }
            }
            if !ops.is_empty() && let Some(eta) = self.shards.get(&eta_id) {
                for (idx, res) in idxs.into_iter().zip(eta.apply(ops)?.results) {
                    if let ApplyResult::StepControl(resolved) = res { packet.steps[idx].control = ControlPlan::Inline(*resolved); }
                }
            }
        }

        let eta_facts_table = self.facts.get(&eta_id).map(|f| &f.loaded.caps.facts);
        let mut per_shard_packets = Vec::with_capacity(self.shards.len());
        for &shard_id in self.shards.keys() {
            let mut pkt = packet.clone();
            if shard_id != eta_id {
                let tf = self.facts.get(&shard_id);
                let (stated, to_facts) = (tf.map(|f| &f.loaded.caps.steps), tf.map(|f| &f.loaded.caps.facts));
                for sp in &mut pkt.steps {
                    sp.step.attachments.clear();
                    sp.inbound_cells.clear();
                    if let (Some(ff), Some(tf)) = (eta_facts_table, to_facts) && ff.table != tf.table {
                        for lane in &mut sp.step.lanes { lane.word = remap_fact_word(lane.word, &ff.table, &tf.table); }
                    }
                    sp.step.shape = resolve_shard_shape(shard_id, stated, &sp.step.lanes)?;
                }
            }
            per_shard_packets.push((shard_id, pkt));
        }

        let tracked_steps: Vec<(engine::StepDone, u32)> = {
            let mut g = self.events.lock().unwrap();
            let split_step = g.split_steps.back().filter(|(fid, _)| *fid == packet.frame_id).map(|(_, s)| *s);
            let entries: Vec<(engine::StepDone, u32)> = packet.steps.iter().enumerate().map(|(idx, sp)| {
                let step = if packet.steps.len() == 1 { split_step.unwrap_or(idx as u32) } else { idx as u32 };
                (engine::StepDone { frame: packet.frame_id, step }, u32::try_from(sp.step.lanes.len()).unwrap_or(u32::MAX))
            }).collect();
            g.in_flight_steps.extend(entries.iter().copied());
            entries
        };

        #[cfg(not(target_arch = "wasm32"))]
        let outcomes: Vec<(u32, Result<FrameAck>)> = {
            let coords_abort = Arc::clone(&self.comm_coordinators);
            std::thread::scope(|scope| {
                self.shards.iter_mut().zip(per_shard_packets).map(|((&id, sh), (_, pkt))| {
                    let coords_ref = Arc::clone(&coords_abort);
                    scope.spawn(move || {
                        let res = sh.fire(pkt);
                        if let Err(err) = &res {
                            let reason = format!("shard {id} fire failed: {err}");
                            for c in coords_ref.lock().unwrap().iter() { c.abort(&reason); }
                        }
                        (id, res)
                    })
                }).collect::<Vec<_>>().into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| (u32::MAX, Err(Error::Device("shard worker panicked".into())))))
                    .collect()
            })
        };
        #[cfg(target_arch = "wasm32")]
        let outcomes: Vec<(u32, Result<FrameAck>)> = self.shards.iter_mut().zip(per_shard_packets)
            .map(|((&id, sh), (_, pkt))| (id, sh.fire(pkt))).collect();

        let (mut shard_acks, mut first_err) = (BTreeMap::new(), None);
        for (shard_id, res) in outcomes {
            match res {
                Ok(ack) => { shard_acks.insert(shard_id, ack); }
                Err(err) => {
                    if let Some(m) = self.spec.member(shard_id) {
                        push_bounded(&mut self.events.lock().unwrap().faults, ShardFaultRecord {
                            shard_id, pp_stage: m.coord.pp_stage, tp_rank: m.coord.tp_rank, reason: err.to_string(),
                        });
                    }
                    first_err.get_or_insert(err);
                }
            }
        }
        if let Some(err) = first_err {
            let (sink, prior_lost) = {
                let mut g = self.events.lock().unwrap();
                // Remove steps from the current failing submission (caller receives Err(err)),
                // and settle any *earlier* in-flight frames as lost so callers never hang.
                g.in_flight_steps.retain(|(d, _)| !tracked_steps.iter().any(|(td, _)| td == d));
                (g.completion_sink.clone(), std::mem::take(&mut g.in_flight_steps))
            };
            if let Some(cb) = sink {
                let msg = format!("ShardGroup fire failed: {err}");
                for (done, lanes) in prior_lost {
                    cb(done, engine::StepOutcome::lost(lanes, msg.clone()));
                }
            }
            return Err(err);
        }
        let tail_ack = shard_acks.get(&eta_id).cloned().ok_or_else(|| Error::Device(format!("missing FrameAck from Eta owner shard {eta_id}")))?;
        if tail_ack.steps.len() < tracked_steps.len() {
            let mut g = self.events.lock().unwrap();
            for (d, _) in &tracked_steps[tail_ack.steps.len()..] {
                g.in_flight_steps.retain(|(cur, _)| cur != d);
            }
        }
        Ok(WaveResult { cohort, wave_slot, tail_ack, shard_acks })
    }
}

impl Engine for ShardGroup {
    fn kind(&self) -> &'static str { self.eta_shard().kind() }
    fn device_facts(&self) -> Option<&DeviceFacts> { self.eta_shard().device_facts() }
    fn disk_kv_tier(&self) -> bool { self.eta_shard().disk_kv_tier() }
    fn cover_fingerprint(&self) -> Option<String> { self.eta_shard().cover_fingerprint() }
    fn committed_covers(&self) -> &'static [&'static str] { self.eta_shard().committed_covers() }
    fn skips_measuring(&self) -> bool { self.eta_shard().skips_measuring() }
    fn measured_at_load(&self) -> Vec<String> { self.eta_shard().measured_at_load() }
    fn host_room(&self) -> Option<engine::HostRoom> { self.eta_shard().host_room() }
    fn live(&self) -> engine::live::Live { self.eta_shard().live() }
    fn pp_stages(&self) -> u32 { self.spec.mesh.pp.max(1) }
    fn readout_facts(&self) -> Result<ReadoutFacts> { self.eta_shard().readout_facts() }
    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()> { self.eta_shard_mut().settle_frame(ticket) }
    fn programs(&mut self) -> Option<&mut dyn Programs> { self.eta_shard_mut().programs() }
    fn channels(&mut self) -> Option<&mut dyn Channels> { self.eta_shard_mut().channels() }
    fn programs_ref(&self) -> Option<&dyn Programs> { self.eta_shard().programs_ref() }
    fn channels_ref(&self) -> Option<&dyn Channels> { self.eta_shard().channels_ref() }

    fn fire_ceiling(&self) -> Option<FireCeiling> {
        if self.spec.is_solo() { return self.eta_shard().fire_ceiling(); }
        if self.facts.is_empty() { return None; }
        let (mut lanes, mut tokens, mut page_size, mut context_binds) = (u32::MAX, u32::MAX, None, false);
        for f in self.facts.values() {
            lanes = lanes.min(f.loaded.caps.limits.max_lanes);
            tokens = tokens.min(f.loaded.caps.limits.max_tokens);
            if let Some(c) = f.fire_ceiling {
                lanes = lanes.min(c.lanes);
                tokens = tokens.min(c.tokens);
                page_size = page_size.or(c.page_size);
                context_binds |= c.context_binds;
            }
            if let Some(r) = max_recorded_rung(&f.loaded.caps.steps) { tokens = tokens.min(r); }
        }
        Some(FireCeiling { lanes, tokens, page_size, context_binds })
    }

    fn bind_thread(&mut self) -> Result<()> {
        for sh in self.shards.values_mut() { sh.bind_thread()?; }
        Ok(())
    }

    fn load(&mut self, request: LoadRequest) -> Result<Loaded> {
        if self.spec.is_solo() {
            let loaded = self.eta_shard_mut().load(request)?;
            if let Some(f) = self.eta_shard().facts().cloned() { self.facts.insert(0, f); }
            return Ok(loaded);
        }
        self.loaded().ok_or_else(|| Error::Load("multi-shard ShardGroup must be opened via ShardGroup::open".into()))
    }

    fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket> { self.submit_wave(0, frame) }

    fn submit_wave(&mut self, wave_slot: u32, frame: &FrameSubmission) -> Result<FrameTicket> {
        if self.spec.is_solo() { return self.eta_shard_mut().submit(frame); }
        let frame_id = FrameId(self.next_frame_id);
        self.next_frame_id = self.next_frame_id.wrapping_add(1).max(1);
        let page_size = self.eta_shard().page_size();
        let mut pending = self.eta_shard().take_pending_inbound();
        let use_overlay = self.has_gpu_overlay || self.eta_facts().is_some_and(|f| f.loaded.caps.device.backend == "cpu");
        let steps = frame.steps.iter().enumerate().map(|(idx, step)| {
            let base = StepControl::from_step(step, page_size);
            let control = if use_overlay && !step.attachments.is_empty() {
                let mut mask = vec![0u64; step.lanes.len().div_ceil(64).max(1)];
                for att in &step.attachments {
                    for rel in 0..att.lanes as usize {
                        let li = att.lane as usize + rel;
                        if li < step.lanes.len() { mask[li / 64] |= 1u64 << (li % 64); }
                    }
                }
                ControlPlan::Overlay { host_base: base, device_lane_mask: mask, comm_id: engine::wire::CommId(200) }
            } else {
                ControlPlan::Inline(base)
            };
            StepPacket { control, step: step.clone(), inbound_cells: if idx == 0 { std::mem::take(&mut pending) } else { Vec::new() } }
        }).collect();
        let cohort = CohortId(wave_slot % self.spec.wave_depth);
        let wave = self.fire_wave(cohort, FramePacket { frame_id, wave_slot: self.spec.wave_slot_for(cohort), steps })?;
        Ok(FrameTicket { id: wave.tail_ack.frame_id, steps: wave.tail_ack.steps, refused: wave.tail_ack.refused })
    }

    fn completion(&mut self) -> Option<&mut dyn Completion> { if self.spec.is_solo() { self.eta_shard_mut().completion() } else { Some(self) } }
    fn peers(&mut self) -> Option<&mut dyn Peers> { if self.spec.is_solo() { self.eta_shard_mut().peers() } else { Some(self) } }
    fn taps(&mut self) -> Option<&mut dyn Taps> {
        if self.spec.is_solo() { self.eta_shard_mut().taps() }
        else { self.facts.values().any(|f| f.tap_groups.is_some()).then_some(self as &mut dyn Taps) }
    }
    fn tiers(&mut self) -> Option<&mut dyn Tiers> {
        if self.spec.is_solo() { self.eta_shard_mut().tiers() }
        else { self.facts.values().all(|f| f.supports_tiers).then_some(self as &mut dyn Tiers) }
    }
    fn vm_memory(&mut self) -> Option<&mut dyn VmMemory> {
        if self.spec.is_solo() { self.eta_shard_mut().vm_memory() }
        else { self.facts.values().all(|f| f.supports_vm_memory).then_some(self as &mut dyn VmMemory) }
    }
}

impl Completion for ShardGroup {
    fn on_complete(&mut self, sink: CompletionSink) { self.on_completion(sink); }
    fn asynchronous(&self) -> bool { self.eta_facts().is_some_and(|f| f.asynchronous) }
    fn publish_landed(&mut self) -> Result<()> { let _ = self.eta_shard().apply(vec![ShardMutation::PublishLanded])?; Ok(()) }
    fn expect_fire(&mut self, s: &Step) { let _ = self.eta_shard().apply(vec![ShardMutation::ExpectFire(s.clone())]); }
}

impl VmMemory for ShardGroup {
    fn alloc_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> { if pages.is_empty() { Ok(()) } else { ShardGroup::alloc_pages(self, kind, pages) } }
    fn clone_pages(&mut self, kind: PageKind, pairs: &[(u32, u32)]) -> Result<()> {
        if pairs.is_empty() { Ok(()) } else { self.apply_all(ShardMutation::ClonePages { kind, pairs: pairs.to_vec() }) }
    }
    fn unpin_pages(&mut self, kind: PageKind, pages: &[u32], mode: UnpinMode) -> Result<()> { if pages.is_empty() { Ok(()) } else { ShardGroup::unpin_pages(self, kind, pages, mode) } }
    fn pin_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> { if pages.is_empty() { Ok(()) } else { ShardGroup::pin_pages(self, kind, pages) } }
    fn free_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> { if pages.is_empty() { Ok(()) } else { ShardGroup::free_pages(self, kind, pages) } }
    fn alloc_record(&mut self, id: u32) -> Result<()> { ShardGroup::alloc_record(self, id) }
    fn fork_record(&mut self, src: u32, dst: u32) -> Result<()> { self.apply_all(ShardMutation::ForkRecord { src, dst }) }
    fn unpin_records(&mut self, records: &[u32], mode: UnpinMode) -> Result<()> { if records.is_empty() { Ok(()) } else { ShardGroup::unpin_records(self, records, mode) } }
    fn pin_records(&mut self, records: &[u32]) -> Result<()> { if records.is_empty() { Ok(()) } else { ShardGroup::pin_records(self, records) } }
    fn free_records(&mut self, records: &[u32]) -> Result<()> { if records.is_empty() { Ok(()) } else { self.apply_all(ShardMutation::FreeRecords(records.to_vec())) } }
    fn ensure_fire_tokens(&mut self, min_tokens: u32) -> Result<u32> { ShardGroup::ensure_fire_tokens(self, min_tokens) }
    fn update_budget(&mut self, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> { self.apply_all(ShardMutation::UpdateBudget { device_bytes, yield_ratio }) }

    fn apply_vm_batch(&mut self, mutations: Vec<ShardMutation>) -> Result<()> {
        if mutations.is_empty() { return Ok(()); }
        if self.spec.is_solo() { let _ = self.eta_shard().apply(mutations)?; return Ok(()); }
        let mut batch = Vec::new();
        let flush = |shards: &BTreeMap<u32, Shard>, b: &mut Vec<ShardMutation>| -> Result<()> {
            if !b.is_empty() {
                let ops = std::mem::take(b);
                for sh in shards.values() { sh.apply(ops.clone())?; }
            }
            Ok(())
        };
        for m in mutations {
            match m {
                ShardMutation::PinPages { kind, pages } => { flush(&self.shards, &mut batch)?; ShardGroup::pin_pages(self, kind, &pages)?; }
                ShardMutation::PinRecords(records) => { flush(&self.shards, &mut batch)?; ShardGroup::pin_records(self, &records)?; }
                other => batch.push(other),
            }
        }
        flush(&self.shards, &mut batch)
    }

    fn shard_layouts(&self) -> Vec<state::ShardLayout> {
        let mut out: Vec<_> = self.shards.values().filter_map(|s| s.facts().and_then(|f| f.shard_layout.clone())).collect();
        out.sort_by_key(|l| l.shard_id);
        out
    }

    fn on_evicted(&mut self, sink: EvictionSink) { self.on_evict(sink); }
    fn on_capacity(&mut self, sink: CapacitySink) { self.on_capacity_change(sink); }
}

impl Peers for ShardGroup {
    fn export(&self) -> Option<engine::KvHandle> { self.eta_shard().export() }
    fn layout(&self) -> Option<state::PageLayout> { self.eta_shard().layout() }
    fn read(&mut self, slots: &[u32]) -> Result<Vec<u8>> { Peers::read(self.eta_shard_mut(), slots) }
    fn write(&mut self, slots: &[u32], bytes: &[u8]) -> Result<()> { Peers::write(self.eta_shard_mut(), slots, bytes) }

    fn export_kv_to_pool(&mut self, pool_addr: &str, logical_keys: &[[u8; 32]], pages: &[u32]) -> Result<(u64, Vec<state::ShardLayout>)> {
        let (mut total, mut layouts) = (0u64, Vec::with_capacity(self.shards.len()));
        let m = ShardMutation::ExportKvToPool { pool_addr: pool_addr.into(), logical_keys: logical_keys.to_vec(), pages: pages.to_vec() };
        for sh in self.shards.values() {
            match sh.apply(vec![m.clone()])?.results.into_iter().next() {
                Some(ApplyResult::KvExported { bytes_transferred, layout }) => { total = total.saturating_add(bytes_transferred); layouts.push(*layout); }
                other => return Err(Error::Invalid(format!("unexpected ExportKvToPool result: {other:?}"))),
            }
        }
        layouts.sort_by_key(|l| l.shard_id);
        Ok((total, layouts))
    }

    fn import_kv_from_pool(&mut self, pool_addr: &str, src_layouts: &[state::ShardLayout], logical_keys: &[[u8; 32]], local_pages: &[u32]) -> Result<u64> {
        let mut total = 0u64;
        let m = ShardMutation::ImportKvFromPool {
            pool_addr: pool_addr.into(), src_layouts: src_layouts.to_vec(), logical_keys: logical_keys.to_vec(), local_pages: local_pages.to_vec(),
        };
        for sh in self.shards.values() {
            match sh.apply(vec![m.clone()])?.results.into_iter().next() {
                Some(ApplyResult::KvImported { bytes_transferred }) => total = total.saturating_add(bytes_transferred),
                other => return Err(Error::Invalid(format!("unexpected ImportKvFromPool result: {other:?}"))),
            }
        }
        Ok(total)
    }
}

impl Taps for ShardGroup {
    fn groups(&self) -> Option<TapGroups> {
        let combined: Vec<_> = self.facts.values().filter_map(|f| f.tap_groups.as_ref()).flatten().cloned().collect();
        (!combined.is_empty()).then_some(combined)
    }
    fn subscribe(&mut self, sink: TapSink) { self.on_tap(sink); }
}

impl Tiers for ShardGroup {
    fn copy(&mut self, copy: &SlotCopy) -> Result<()> {
        self.apply_all(ShardMutation::CopySlots { copy: copy.clone(), token: None })
    }
    fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> Result<bool> {
        if self.spec.is_solo() {
            return Tiers::copy_landing(self.eta_shard_mut(), copy, token);
        }
        self.apply_all(ShardMutation::CopySlots { copy: copy.clone(), token: None })?;
        self.apply_all(ShardMutation::SettleCopies)?;
        Ok(true)
    }
    fn on_landed(&mut self, sink: LandingSink) {
        if self.spec.is_solo() {
            Tiers::on_landed(self.eta_shard_mut(), sink);
        }
    }
    fn settle(&mut self) -> Result<()> { self.apply_all(ShardMutation::SettleCopies) }
    fn read(&mut self, _slots: &[(ShapeId, Vec<u32>)]) -> Result<Vec<u8>> {
        Err(Error::unsupported(self.kind(), "read_tier_slots"))
    }
    fn write(&mut self, _slots: &[(ShapeId, Vec<u32>)], _bytes: &[u8]) -> Result<()> {
        Err(Error::unsupported(self.kind(), "write_tier_slots"))
    }
    fn copy_kv(&mut self, copy: &KvCopy) -> Result<()> { self.apply_all(ShardMutation::CopyKv(copy.clone())) }
    fn copy_state(&mut self, copy: &StateCopy) -> Result<()> { self.apply_all(ShardMutation::CopyState(copy.clone())) }
}

impl Drop for ShardGroup {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if !std::thread::panicking() && self.shards.len() > 1
            && self.events.lock().is_ok_and(|ev| ev.faults.is_empty())
            && let Ok(all) = self.per_shard_live()
        {
            for (shard_id, (kind, tallies)) in all {
                let get = |name: &str| tallies.iter().find(|(k, _)| k == name).map_or(0, |(_, v)| *v);
                let pp_stage = self.spec.member(shard_id).map_or(0, |m| m.coord.pp_stage);
                tracing::info!(
                    shard_id, pp_stage, backend = %kind,
                    unrecorded = get("unrecorded"), eager = get("eager"), compiled = get("compiled"),
                    built_in_fire = get("built_in_fire"), bound_in_fire = get("bound_in_fire"),
                    fires_folds = get("fires_folds"), fires_buffers = get("fires_buffers"), host_syncs = get("host_syncs"),
                    "shard serving live tallies"
                );
            }
        }
    }
}

fn remap_fact_word<T: PartialEq>(word: u64, from: &[T], to: &[T]) -> u64 {
    let mut out = 0u64;
    for (sb, fact) in from.iter().enumerate() {
        if sb < 64 && (word & (1u64 << sb)) != 0
            && let Some(db) = to.iter().position(|f| f == fact)
            && db < 64
        {
            out |= 1u64 << db;
        }
    }
    out
}

fn clamp_stated_steps(caps: &mut engine::Capabilities) {
    let step_facts = engine::StepFacts::of(
        &caps.chunks, caps.limits.max_lanes, caps.limits.max_tokens, caps.limits.max_readouts,
        engine::Attachments::served(caps.has_lora, !caps.inputs.is_empty(), caps.rs_snapshots > 0),
    ).with_mixed(caps.mixed_lanes.clone());
    let new_shapes = engine::StepShapes::of(&engine::StepRules::runtime(), &step_facts);
    let old_eager: HashSet<&engine::StepShape> = caps.steps.eager.iter().filter_map(|&i| caps.steps.shapes.shapes.get(i as usize)).collect();
    caps.steps.eager = new_shapes.shapes.iter().enumerate()
        .filter(|(_, s)| old_eager.contains(*s))
        .filter_map(|(i, _)| u32::try_from(i).ok()).collect();
    caps.steps.shapes = new_shapes;
}

fn max_recorded_rung(steps: &engine::StatedSteps) -> Option<u32> {
    if steps.shapes.is_empty() { return None; }
    steps.shapes.shapes.iter().enumerate()
        .filter(|(idx, _)| u32::try_from(*idx).map_or(true, |id| !steps.eager.contains(&id)))
        .map(|(_, s)| s.rung).max()
}

fn resolve_shard_shape(shard_id: u32, stated: Option<&engine::StatedSteps>, lanes: &[engine::fire::Lane]) -> Result<Option<engine::FireShape>> {
    let Some(stated) = stated else { return Ok(None); };
    if stated.shapes.is_empty() { return Ok(None); }
    let comp = engine::StepComposition::of(lanes);
    let shape = stated.shapes.fire_shape(&comp).map_err(|gap| Error::Invalid(format!("shard {shard_id} has no covering recorded rung: {gap}")))?;
    if stated.eager.contains(&shape.id) {
        return Err(Error::Invalid(format!("shard {shard_id} matched eager rung {} for step {comp}", shape.id)));
    }
    Ok(Some(shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pp_plan() -> ShardGroupPlan {
        ShardGroupPlan {
            replica_id: 0, mesh: MeshDims { dp: 1, ep: 1, pp: 3, tp: 2 }, wave_depth: 3, comm: comm::CommConfig::default(),
            stages: vec![
                StageAssignment { pp_stage: 0, tp_size: 2, layer_start: 0, layer_end: 10, shard_ids: vec![0, 1], backend_kind: "cuda".into() },
                StageAssignment { pp_stage: 1, tp_size: 2, layer_start: 10, layer_end: 20, shard_ids: vec![2, 3], backend_kind: "cuda".into() },
                StageAssignment { pp_stage: 2, tp_size: 2, layer_start: 20, layer_end: 32, shard_ids: vec![4, 5], backend_kind: "metal".into() },
            ],
        }
    }

    #[test]
    fn validates_pp_tp_sole_eta_owner_and_wave_slots() {
        let spec = ShardGroupSpec::from_plan(&sample_pp_plan()).unwrap();
        assert!(!spec.is_solo() && spec.member_count() == 6);
        assert_eq!((spec.eta_owner().shard_id, spec.eta_owner().coord.pp_stage, spec.eta_owner().coord.tp_rank), (4, 2, 0));
        assert_eq!((spec.wave_slot_for(CohortId(0)), spec.wave_slot_for(CohortId(4))), (WaveSlot(0), WaveSlot(1)));
    }

    #[test]
    fn aggregates_heterogeneous_capacity_by_bottleneck_min() {
        let mut cap = ShardGroupCapacity::new(ShardGroupSpec::from_plan(&sample_pp_plan()).unwrap());
        assert!(!cap.all_reported());
        for (shard_id, target_capacity_pages, max_fire_tokens, pressure) in [
            (0, 4000, 8192, 0.4), (1, 4000, 8192, 0.4), (2, 3000, 4096, 0.6),
            (3, 3000, 4096, 0.6), (4, 1500, 2048, 0.85), (5, 1600, 2048, 0.8),
        ] {
            cap.update(ShardCapacity { shard_id, target_capacity_pages, pinned_pages: 500, max_fire_tokens, pressure, host_room: None }).unwrap();
        }
        assert!(cap.all_reported());
        assert_eq!((cap.effective_capacity_pages(), cap.effective_max_fire_tokens(), cap.free_logical_pages()), (1500, 2048, 1000));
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
        let orig = engine::StepFacts::of(&caps.chunks, 64, 512, 320, engine::Attachments::served(false, false, false));
        caps.steps = engine::StatedSteps::of(&engine::StepRules::runtime(), &orig);
        caps.limits.max_tokens = 1;
        clamp_stated_steps(&mut caps);
        let clamped = engine::StepFacts::of(&caps.chunks, 64, 1, 320, engine::Attachments::served(false, false, false));
        caps.steps.agrees(&engine::StepRules::runtime(), &clamped).expect("clamped steps agree");
    }

    #[test]
    fn fault_on_eta_shard_settles_inflight_steps_as_lost() {
        struct AsyncSilentBackend {
            sink: Option<engine::wire::EventSink>,
        }
        impl engine::wire::Backend for AsyncSilentBackend {
            fn kind(&self) -> &str { "cpu" }
            fn open(&mut self, _plan: ShardLoadPlan) -> Result<ShardFacts> {
                let mut caps = crate::tests::test_caps();
                caps.frames_in_flight = 2;
                Ok(ShardFacts {
                    kind: "cpu".into(), page_size: 16,
                    loaded: engine::load::Loaded { caps, facts: engine::load::LoadFacts::default() },
                    device_facts: None, readout_facts: engine::program::ReadoutFacts::default(),
                    fire_ceiling: None, tap_groups: None, cover_fingerprint: None, committed_covers: Vec::new(),
                    skips_measuring: true, measured_at_load: Vec::new(), asynchronous: true, disk_kv_tier: false,
                    supports_programs: false, supports_channels: false, supports_peers: false,
                    supports_taps: false, supports_tiers: false, supports_vm_memory: false, shard_layout: None,
                })
            }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                Ok(engine::wire::ApplyAck { results: vec![ApplyResult::Unit; m.len()] })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                // Intentionally never emits StepSettled to simulate a peer killed mid-step.
                Ok(FrameAck { frame_id: p.frame_id, steps: vec![FireTicket::default(); p.steps.len()], refused: Vec::new() })
            }
            fn set_event_sink(&mut self, sink: engine::wire::EventSink) { self.sink = Some(sink); }
        }

        let plan = ShardGroupPlan {
            replica_id: 0, mesh: MeshDims { dp: 1, ep: 1, pp: 2, tp: 1 }, wave_depth: 2, comm: comm::CommConfig::default(),
            stages: vec![
                StageAssignment { pp_stage: 0, tp_size: 1, layer_start: 0, layer_end: 1, shard_ids: vec![0], backend_kind: "cpu".into() },
                StageAssignment { pp_stage: 1, tp_size: 1, layer_start: 1, layer_end: 2, shard_ids: vec![1], backend_kind: "cpu".into() },
            ],
        };
        let sink_slot: Arc<Mutex<Option<engine::wire::EventSink>>> = Arc::new(Mutex::new(None));
        struct TriggerBackend(Arc<Mutex<Option<engine::wire::EventSink>>>);
        impl engine::wire::Backend for TriggerBackend {
            fn kind(&self) -> &str { "cpu" }
            fn open(&mut self, p: ShardLoadPlan) -> Result<ShardFacts> { AsyncSilentBackend { sink: None }.open(p) }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                Ok(engine::wire::ApplyAck { results: vec![ApplyResult::Unit; m.len()] })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                Ok(FrameAck { frame_id: p.frame_id, steps: vec![FireTicket::default(); p.steps.len()], refused: Vec::new() })
            }
            fn set_event_sink(&mut self, sink: engine::wire::EventSink) { *self.0.lock().unwrap() = Some(sink); }
        }

        let mk_lp = |s| ShardLoadPlan {
            handshake: engine::wire::ShardHandshake::default(),
            coord: ShardCoord { pp_stage: s, pp_size: 2, ..ShardCoord::default() },
            request: LoadRequest {
                trace: poem_ir::Trace { name: "t".into(), platform: poem_ir::Platform::Cuda, params: vec![], caches: vec![], values: vec![], nodes: vec![], outputs: vec![], drafter: None, facts: poem_ir::Facts::default(), inputs: vec![] },
                checkpoint: engine::load::Checkpoint::None, budgets: engine::load::Budgets::default(),
                residency: engine::load::Residency::default(), ordinal: 0, frames_in_flight: 2, steps: engine::StepRules::default(),
            },
            comm: comm::CommConfig::default(), global_analysis: None,
        };
        let mut group = ShardGroup::open(
            &plan,
            BTreeMap::from([(0, mk_lp(0)), (1, mk_lp(1))]),
            BTreeMap::from([
                (0, Shard::local(Box::new(AsyncSilentBackend { sink: None }))),
                (1, Shard::local(Box::new(TriggerBackend(Arc::clone(&sink_slot))))),
            ]),
        ).unwrap();

        let settled = Arc::new(Mutex::new(Vec::new()));
        let settled_cb = Arc::clone(&settled);
        group.on_completion(Arc::new(move |done, outcome| {
            settled_cb.lock().unwrap().push((done, outcome));
        }));

        let step = Step { lanes: vec![engine::fire::Lane::default(), engine::fire::Lane::default()], ..Step::default() };
        let pkt = FramePacket {
            frame_id: FrameId(7), wave_slot: WaveSlot(0),
            steps: vec![StepPacket { control: ControlPlan::Inline(StepControl::from_step(&step, 16)), step, inbound_cells: vec![] }],
        };
        group.fire_wave(CohortId(0), pkt).unwrap();
        assert!(settled.lock().unwrap().is_empty());

        // Simulate Stage 1 (Eta owner) dying mid-step.
        let trigger = sink_slot.lock().unwrap().clone().expect("stage 1 event sink");
        trigger(ShardEvent::Fault("peer SIGKILL".into()));

        let got = settled.lock().unwrap();
        assert_eq!(got.len(), 1, "in-flight step must settle immediately on shard fault");
        assert_eq!(got[0].0, engine::StepDone { frame: FrameId(7), step: 0 });
        assert_eq!(got[0].1.faulted.len(), 2, "both lanes marked lost");
        assert!(got[0].1.faulted[0].reason.contains("peer SIGKILL"));
    }

    #[test]
    fn shard_group_eviction_buffer_is_bounded_under_sustained_evictions() {
        let mut buf = VecDeque::new();
        for i in 0..1000u32 {
            push_bounded(&mut buf, (0u32, PageKind::Kv, vec![i]));
        }
        assert_eq!(buf.len(), MAX_BUFFERED_EVENTS);
        assert_eq!(buf.front().unwrap().2, vec![1000 - MAX_BUFFERED_EVENTS as u32]);
        assert_eq!(buf.back().unwrap().2, vec![999]);
    }
}
