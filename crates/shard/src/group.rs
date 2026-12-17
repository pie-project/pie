//! Multi-shard `ShardGroup` coordinator for `1 Runtime Process = 1 Model Replica`
//! across `PP x TP` topologies (Rev 7 §2.1, §2.3, §2.4).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use engine::caps::DeviceFacts;
use engine::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission, FrameTicket};
use engine::load::{FireCeiling, LoadRequest, Loaded};
use engine::program::{
    BoundInstance, FireFacts, InstanceBinding, InstanceId, ProgramId, ProgramRegistration,
    ReadoutFacts,
};
use engine::wire::{
    ApplyResult, CohortId, ControlPlan, FrameAck, FramePacket, MeshDims, PageKind, PipelineRole,
    ShardCoord, ShardEvent, ShardFacts, ShardGroupPlan, ShardLoadPlan, ShardMutation,
    StageAssignment, StepControl, StepPacket, UnpinMode, WaveSlot,
};
use engine::{
    CapacitySink, CapacityUpdate, CompletionSink, EvictionSink, Prepared, ProgramCompile,
    TapGroups, TapSink, Tapped,
};

use crate::Shard;

pub const DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(5);
#[cfg(not(target_arch = "wasm32"))]
const LIVE_TALLY_LOG_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);
#[cfg(not(target_arch = "wasm32"))]
const LIVE_TALLY_CHECK_STRIDE: u64 = 256;

#[cfg(not(target_arch = "wasm32"))]
type FatalFaultHook = Arc<dyn Fn(String) + Send + Sync>;

#[cfg(not(target_arch = "wasm32"))]
static FATAL_FAULT_HOOKS: std::sync::OnceLock<Mutex<Vec<(u64, FatalFaultHook)>>> =
    std::sync::OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static NEXT_HOOK_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// RAII guard unregistering a process-level fatal shard fault hook on drop.
#[cfg(not(target_arch = "wasm32"))]
pub struct FatalFaultGuard(u64);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for FatalFaultGuard {
    fn drop(&mut self) {
        if let Some(hooks) = FATAL_FAULT_HOOKS.get()
            && let Ok(mut g) = hooks.lock()
        {
            g.retain(|(id, _)| *id != self.0);
        }
    }
}

/// Registers a callback invoked when any multi-shard `ShardGroup` observes a
/// fatal shard disconnect/fault, enabling the coordinator (`pie serve`) to
/// flush in-flight client error frames within [`DRAIN_GRACE`] and exit non-zero
/// so its supervisor warm-restarts the replica (Rev 7 §3.4.3).
#[cfg(not(target_arch = "wasm32"))]
pub fn on_fatal_shard_fault(hook: FatalFaultHook) -> FatalFaultGuard {
    let id = NEXT_HOOK_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let hooks = FATAL_FAULT_HOOKS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut g) = hooks.lock() {
        g.push((id, hook));
    }
    FatalFaultGuard(id)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn trigger_fatal_shard_fault(reason: impl Into<String>) {
    notify_fatal_shard_fault(reason.into());
}

#[cfg(not(target_arch = "wasm32"))]
fn notify_fatal_shard_fault(reason: String) {
    let snapshot: Vec<FatalFaultHook> = FATAL_FAULT_HOOKS
        .get()
        .and_then(|hooks| hooks.lock().ok())
        .map(|g| g.iter().map(|(_, h)| Arc::clone(h)).collect())
        .unwrap_or_default();
    for hook in snapshot {
        hook(reason.clone());
    }
}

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
        let (mut seen_ids, mut stages, mut eta_owners) = (
            HashSet::new(),
            Vec::with_capacity(plan.stages.len()),
            Vec::new(),
        );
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
                "ShardGroup must have 1 Eta owner, found {}",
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

    #[must_use]
    pub fn is_solo(&self) -> bool {
        self.mesh.pp == 1 && self.stages.first().is_some_and(|s| s.members.len() == 1)
    }
    #[must_use]
    pub fn member_count(&self) -> usize {
        self.stages.iter().map(|s| s.members.len()).sum()
    }
    #[must_use]
    pub fn eta_owner(&self) -> &ShardMemberSpec {
        self.member(self.eta_owner_shard_id)
            .expect("validated spec has eta_owner")
    }
    #[must_use]
    pub fn member(&self, shard_id: u32) -> Option<&ShardMemberSpec> {
        self.stages
            .iter()
            .flat_map(|s| s.members.iter())
            .find(|m| m.shard_id == shard_id)
    }
    #[must_use]
    pub const fn wave_slot_for(&self, cohort: CohortId) -> WaveSlot {
        WaveSlot(cohort.0 % self.wave_depth)
    }
}

#[derive(Debug, Clone)]
pub struct ShardGroupCapacity {
    spec: ShardGroupSpec,
    per_shard: BTreeMap<u32, ShardCapacity>,
    without_kv: HashSet<u32>,
}

impl ShardGroupCapacity {
    #[must_use]
    pub fn new(spec: ShardGroupSpec) -> Self {
        Self {
            spec,
            per_shard: BTreeMap::new(),
            without_kv: HashSet::new(),
        }
    }
    #[must_use]
    pub fn spec(&self) -> &ShardGroupSpec {
        &self.spec
    }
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
    #[must_use]
    pub fn all_reported(&self) -> bool {
        self.per_shard.len() == self.spec.member_count()
    }
    #[must_use]
    pub fn effective_capacity_pages(&self) -> u32 {
        self.reported_kv_capacity().unwrap_or(0)
    }

    fn reported_kv_capacity(&self) -> Option<u32> {
        self.per_shard
            .values()
            .filter(|c| !self.without_kv.contains(&c.shard_id))
            .map(|c| c.target_capacity_pages)
            .min()
    }
    #[must_use]
    pub fn effective_max_fire_tokens(&self) -> u32 {
        self.per_shard
            .values()
            .map(|c| c.max_fire_tokens)
            .min()
            .unwrap_or(0)
    }
    #[must_use]
    pub fn effective_pinned_pages(&self) -> u32 {
        self.per_shard
            .values()
            .map(|c| c.pinned_pages)
            .max()
            .unwrap_or(0)
    }
    #[must_use]
    pub fn max_pressure(&self) -> f32 {
        self.per_shard
            .values()
            .map(|c| c.pressure)
            .fold(0.0f32, f32::max)
    }
    #[must_use]
    pub fn free_logical_pages(&self) -> u32 {
        self.effective_capacity_pages()
            .saturating_sub(self.effective_pinned_pages())
    }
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
    /// The next tokens the eta's settled steps left each instance, taken by
    /// the instance's next step ([`ShardGroup::resolve_from_settled`]).
    next_tokens: HashMap<engine::InstanceId, engine::SettledTokens>,
    /// Told each time an eta step settles: a step whose tokens an earlier
    /// step of its frame leaves waits on it.
    settled: Arc<std::sync::Condvar>,
}

impl GroupEvents {
    fn new(spec: ShardGroupSpec) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            capacity: ShardGroupCapacity::new(spec),
            evictions: VecDeque::new(),
            faults: VecDeque::new(),
            tapped: VecDeque::new(),
            eviction_sink: None,
            completion_sink: None,
            capacity_sink: None,
            tap_sink: None,
            split_steps: VecDeque::new(),
            in_flight_steps: Vec::new(),
            next_tokens: HashMap::new(),
            settled: Arc::new(std::sync::Condvar::new()),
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
    /// Held while a step is posted to every shard, so each shard's worker
    /// runs the steps in the one order: the runtime's and the held steps'
    /// ([`HeldStep`]) alike.
    posting: Arc<Mutex<()>>,
    /// Where the steps held for an earlier step of their frame go
    /// ([`run_held`]), from the first one held.
    #[cfg(not(target_arch = "wasm32"))]
    held: Option<std::sync::mpsc::Sender<Vec<HeldStep>>>,
    next_frame_id: u64,
    #[cfg(not(target_arch = "wasm32"))]
    fires_since_tally: u64,
    #[cfg(not(target_arch = "wasm32"))]
    last_tally_log: std::time::Instant,
}

/// `sp`'s control with its next tokens filled as the eta's
/// `ResolveStepControl` would fill them, from the tokens its instances'
/// settled steps left ([`engine::StepOutcome::next_tokens`]), where every
/// instance it attaches left them and it carries no inbound cells (which
/// land before a resolve reads). Each instance's tokens serve one step:
/// they are taken whether they serve it or not. As step `step` of `frame`,
/// it waits for an earlier step of the frame still in flight to settle,
/// whose settling may tell them (an epilogue feeding another program's).
fn resolve_from_settled(
    events: &Mutex<GroupEvents>,
    sp: &StepPacket,
    frame: FrameId,
    step: u32,
) -> Option<StepControl> {
    let mut g = events.lock().unwrap();
    let attached: Vec<_> = sp
        .step
        .attachments
        .iter()
        .filter(|a| !a.adapter_only)
        .collect();
    // The tab cannot block its only thread, which would settle the step
    // waited on: it takes what has settled.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while g.faults.is_empty() && waits_on_frame(&g, sp, frame, step) {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let settled = Arc::clone(&g.settled);
            g = settled.wait_timeout(g, deadline - now).unwrap().0;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (frame, step);
    let taken: Vec<Option<engine::SettledTokens>> = attached
        .iter()
        .map(|a| g.next_tokens.remove(&a.instance))
        .collect();
    drop(g);
    if !sp.inbound_cells.is_empty()
        || taken.iter().any(Option::is_none)
        || attached.iter().zip(&taken).any(|(a, t)| {
            t.as_ref()
                .is_some_and(|t| t.lanes.len() < a.lanes.max(1) as usize)
        })
    {
        return None;
    }
    let mut control = sp.control.base().clone();
    for (attachment, tokens) in attached.iter().zip(taken.into_iter().flatten()) {
        let first = attachment.lane as usize;
        for (local, lane) in tokens.lanes.iter().enumerate() {
            let lane_idx = first + local;
            if lane_idx + 1 >= control.qo_indptr.len() {
                break;
            }
            let start = control.qo_indptr[lane_idx] as usize;
            let end = (control.qo_indptr[lane_idx + 1] as usize).min(control.tokens.len());
            if start >= end || lane.is_empty() {
                continue;
            }
            if tokens.first_only {
                control.tokens[start] = lane[0];
            } else if lane.len() == end - start {
                control.tokens[start..end].copy_from_slice(lane);
            }
        }
    }
    Some(control)
}

/// Whether step `step` of `frame` lacks tokens an earlier step of its frame,
/// still in flight, may yet tell.
#[cfg(not(target_arch = "wasm32"))]
fn waits_on_frame(g: &GroupEvents, sp: &StepPacket, frame: FrameId, step: u32) -> bool {
    sp.step
        .attachments
        .iter()
        .filter(|a| !a.adapter_only)
        .any(|a| !g.next_tokens.contains_key(&a.instance))
        && g.in_flight_steps
            .iter()
            .any(|(done, _)| done.frame == frame && done.step < step)
}

/// A step of a frame held back until the step before it settles, which
/// tells the tokens it reads, every shard's packet of it built.
#[cfg(not(target_arch = "wasm32"))]
struct HeldStep {
    frame: FrameId,
    step: u32,
    /// The eta's packet, whose attachments name the tokens its control
    /// reads; `None` where its control reads none.
    resolves: Option<StepPacket>,
    packets: Vec<(u32, FramePacket)>,
}

/// What [`run_held`] posts with.
#[cfg(not(target_arch = "wasm32"))]
struct Holder {
    events: Arc<Mutex<GroupEvents>>,
    posting: Arc<Mutex<()>>,
    posters: BTreeMap<u32, crate::Poster>,
    members: BTreeMap<u32, (u32, u32)>,
    eta_id: u32,
    coords: Arc<Mutex<Vec<comm::HostCoordinator>>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Holder {
    /// The group's failed fire of a held step, as [`ShardGroup::fire_wave_single`]
    /// fails one: its peers aborted, and every step in flight settled lost.
    fn fail(&self, shard_id: u32, err: &Error) {
        let reason = format!("shard {shard_id} fire failed: {err}");
        for c in self.coords.lock().unwrap().iter() {
            c.abort(&reason);
        }
        let (sink, lost) = {
            let mut g = self.events.lock().unwrap();
            if let Some(&(pp_stage, tp_rank)) = self.members.get(&shard_id) {
                push_bounded(
                    &mut g.faults,
                    ShardFaultRecord {
                        shard_id,
                        pp_stage,
                        tp_rank,
                        reason: err.to_string(),
                    },
                );
            }
            (
                g.completion_sink.clone(),
                std::mem::take(&mut g.in_flight_steps),
            )
        };
        if let Some(cb) = sink {
            let msg = format!("ShardGroup fire failed: {err}");
            for (done, lanes) in lost {
                cb(done, engine::StepOutcome::lost(lanes, msg.clone()));
            }
        }
    }

    fn post(&self, held: HeldStep) {
        if !self.events.lock().unwrap().faults.is_empty() {
            // The fault settled it lost with the rest in flight.
            return;
        }
        let control = match &held.resolves {
            None => None,
            Some(sp) => match resolve_from_settled(&self.events, sp, held.frame, held.step) {
                Some(control) => Some(control),
                None => {
                    let ops = vec![ShardMutation::ResolveStepControl {
                        step: sp.step.clone(),
                        control: sp.control.base().clone(),
                    }];
                    match self.posters[&self.eta_id].apply(ops) {
                        Ok(ack) => match ack.results.into_iter().next() {
                            Some(ApplyResult::StepControl(resolved)) => Some(*resolved),
                            _ => None,
                        },
                        Err(err) => {
                            self.fail(self.eta_id, &err);
                            return;
                        }
                    }
                }
            },
        };
        let _posting = self.posting.lock().unwrap();
        self.events
            .lock()
            .unwrap()
            .split_steps
            .push_back((held.frame, held.step));
        for (shard_id, mut packet) in held.packets {
            if let Some(control) = &control {
                for sp in &mut packet.steps {
                    sp.control = ControlPlan::Inline(control.clone());
                }
            }
            if let Err(err) = self.posters[&shard_id].post_noted(packet) {
                self.fail(shard_id, &err);
                return;
            }
        }
    }
}

/// Posts the held steps in the order they come, each once the step before
/// it in its frame told its tokens.
#[cfg(not(target_arch = "wasm32"))]
fn run_held(holder: Holder, steps: std::sync::mpsc::Receiver<Vec<HeldStep>>) {
    for frame in steps {
        for held in frame {
            holder.post(held);
        }
    }
}

impl ShardGroup {
    #[must_use]
    pub fn solo(mut shard: Shard) -> Self {
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims::single(),
            wave_depth: 1,
            comm: comm::CommConfig::default(),
            stages: vec![StageAssignment {
                pp_stage: 0,
                tp_size: 1,
                layer_start: 0,
                layer_end: 1,
                shard_ids: vec![0],
                backend_kind: shard.kind().to_string(),
            }],
        };
        let spec = ShardGroupSpec::from_plan(&plan).expect("solo plan valid");
        let events = GroupEvents::new(spec.clone());
        // A solo shard's fault is as fatal as a member's: what is in flight
        // will never settle (a device that died under its engine), so the
        // process takes the structured fatal exit instead of a wedge.
        let ev_ref = Arc::clone(&events);
        shard.on_fault(Arc::new(move |reason: String| {
            let mut g = ev_ref.lock().unwrap();
            push_bounded(
                &mut g.faults,
                ShardFaultRecord {
                    shard_id: 0,
                    pp_stage: 0,
                    tp_rank: 0,
                    reason: reason.clone(),
                },
            );
            drop(g);
            #[cfg(not(target_arch = "wasm32"))]
            notify_fatal_shard_fault(format!("shard 0 faulted: {reason}"));
        }));
        let facts = shard.facts().cloned().into_iter().map(|f| (0, f)).collect();
        let shards = [(0, shard)].into_iter().collect();
        Self {
            spec,
            shards,
            facts,
            events,
            #[cfg(not(target_arch = "wasm32"))]
            comm_coordinators: Arc::new(Mutex::new(Vec::new())),
            has_gpu_overlay: false,
            posting: Arc::new(Mutex::new(())),
            #[cfg(not(target_arch = "wasm32"))]
            held: None,
            next_frame_id: 1,
            #[cfg(not(target_arch = "wasm32"))]
            fires_since_tally: 0,
            #[cfg(not(target_arch = "wasm32"))]
            last_tally_log: std::time::Instant::now(),
        }
    }

    pub fn open(
        plan: &ShardGroupPlan,
        shard_plans: BTreeMap<u32, ShardLoadPlan>,
        shards: BTreeMap<u32, Shard>,
    ) -> Result<Self> {
        Self::open_with_coordinators(
            plan,
            shard_plans,
            shards,
            #[cfg(not(target_arch = "wasm32"))]
            Vec::new(),
        )
    }

    /// [`ShardGroup::open`] holding the group's comm coordinators from the
    /// start: a shard whose open fails aborts them, so a peer waiting in a
    /// GPU transport's rendezvous for it (a HIP or CUDA IPC handle exchange)
    /// is answered with the failure instead of waiting on it forever.
    pub fn open_with_coordinators(
        plan: &ShardGroupPlan,
        mut shard_plans: BTreeMap<u32, ShardLoadPlan>,
        mut shards: BTreeMap<u32, Shard>,
        #[cfg(not(target_arch = "wasm32"))] coords: Vec<comm::HostCoordinator>,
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
                            comm::CommTransportKind::CudaIpc
                                | comm::CommTransportKind::Nccl
                                | comm::CommTransportKind::HipIpc
                                | comm::CommTransportKind::Rccl
                                | comm::CommTransportKind::VkIpc
                        )
                })
            });
        let events = GroupEvents::new(spec.clone());
        #[cfg(not(target_arch = "wasm32"))]
        let comm_coordinators: Arc<Mutex<Vec<comm::HostCoordinator>>> =
            Arc::new(Mutex::new(coords));

        for member in spec.stages.iter().flat_map(|s| &s.members) {
            let shard = shards
                .get_mut(&member.shard_id)
                .ok_or_else(|| Error::Invalid(format!("missing shard {}", member.shard_id)))?;
            let (ev_ref, shard_id, pp_stage, tp_rank, owns_eta) = (
                Arc::clone(&events),
                member.shard_id,
                member.coord.pp_stage,
                member.coord.tp_rank,
                member.owns_eta,
            );
            #[cfg(not(target_arch = "wasm32"))]
            let coords_ref = Arc::clone(&comm_coordinators);
            shard.set_event_sink(Arc::new(move |ev| {
                // A step that faulted on a shard short of the eta settles
                // nothing the runtime waits on, and its peers wait on what it
                // never sent them: a fault of the group, as its failed fire is
                // where the group waits on every shard.
                let ev = match ev {
                    ShardEvent::StepSettled { done, outcome, .. }
                        if !owns_eta && !outcome.faulted.is_empty() =>
                    {
                        let first = &outcome.faulted[0];
                        ShardEvent::Fault(format!(
                            "step {} of frame {} faulted lane {}: {}",
                            done.step, done.frame.0, first.lane, first.reason
                        ))
                    }
                    other => other,
                };
                #[cfg(not(target_arch = "wasm32"))]
                let fatal_msg = if let ShardEvent::Fault(reason) = &ev {
                    for coord in coords_ref.lock().unwrap().iter() { coord.abort(reason); }
                    Some(format!("shard {shard_id} (pp={pp_stage} tp={tp_rank}) faulted: {reason}"))
                } else {
                    None
                };
                let cb = {
                    let mut g = ev_ref.lock().unwrap();
                    match &ev {
                        ShardEvent::CapacityChanged { target_capacity_pages, pinned_pages, max_fire_tokens, pressure, host_room } => {
                            let _ = g.capacity.update(ShardCapacity {
                                shard_id, target_capacity_pages: *target_capacity_pages, pinned_pages: *pinned_pages,
                                max_fire_tokens: *max_fire_tokens, pressure: *pressure, host_room: *host_room,
                            });
                            let agg = CapacityUpdate {
                                target_capacity_pages: g.capacity.reported_kv_capacity().unwrap_or(u32::MAX),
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
                            // Before the runtime hears the step, so its next
                            // step finds them.
                            for tokens in &outcome.next_tokens {
                                g.next_tokens.insert(tokens.instance, tokens.clone());
                            }
                            g.settled.notify_all();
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
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(msg) = fatal_msg {
                    notify_fatal_shard_fault(msg);
                }
            }));
        }

        let mut facts = BTreeMap::new();
        #[allow(unused_mut)]
        let mut open_pairs: Vec<_> = shards
            .iter_mut()
            .map(|(&id, sh)| {
                let lp = shard_plans.remove(&id).ok_or_else(|| {
                    Error::Invalid(format!("missing ShardLoadPlan for shard {id}"))
                })?;
                Ok((id, sh, lp))
            })
            .collect::<Result<_>>()?;

        #[cfg(not(target_arch = "wasm32"))]
        if open_pairs.len() > 1 {
            // The shard whose open failed first: the others' failures may be
            // only the abort it sent them, so its error is the one reported.
            let first_failed: Mutex<Option<u32>> = Mutex::new(None);
            // Each shard's open may wait on its peers' channels without a
            // deadline; a shard whose open fails ends the others' waits.
            let peer_aborts: Vec<(u32, crate::PeerAbort)> = open_pairs
                .iter()
                .map(|(id, sh, _)| (*id, sh.peer_abort()))
                .collect();
            let peer_aborts = &peer_aborts;
            let results: Vec<_> = std::thread::scope(|s| {
                open_pairs
                    .into_iter()
                    .map(|(id, sh, lp)| {
                        let coords = Arc::clone(&comm_coordinators);
                        let first_failed = &first_failed;
                        s.spawn(move || {
                            let res = sh.open(lp);
                            if let Err(err) = &res {
                                first_failed.lock().unwrap().get_or_insert(id);
                                let reason = format!("shard {id} open failed: {err}");
                                for c in coords.lock().unwrap().iter() {
                                    c.abort(&reason);
                                }
                                for (other, abort) in peer_aborts {
                                    if *other != id {
                                        abort(&reason);
                                    }
                                }
                            }
                            (id, res)
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            (0, Err(Error::Device("shard open thread panicked".into())))
                        })
                    })
                    .collect()
            });
            let first_failed = first_failed.into_inner().unwrap();
            let mut results = results;
            if let Some(first) = first_failed
                && let Some(at) = results
                    .iter()
                    .position(|(id, r)| *id == first && r.is_err())
            {
                results.rotate_left(at);
            }
            for (id, res) in results {
                facts.insert(id, res?);
            }
            open_pairs = Vec::new();
        }
        for (id, sh, lp) in open_pairs {
            facts.insert(id, sh.open(lp)?);
        }
        events.lock().unwrap().capacity.without_kv = facts
            .iter()
            .filter_map(|(&id, facts)| {
                (facts.supports_vm_memory && facts.loaded.caps.chunks.kv_list().is_none())
                    .then_some(id)
            })
            .collect();

        verify_kernel_consensus_digest(&spec, &facts)?;
        agree_weight_loans(&spec, &shards)?;

        Ok(Self {
            spec,
            shards,
            facts,
            events,
            #[cfg(not(target_arch = "wasm32"))]
            comm_coordinators,
            has_gpu_overlay,
            posting: Arc::new(Mutex::new(())),
            #[cfg(not(target_arch = "wasm32"))]
            held: None,
            next_frame_id: 1,
            #[cfg(not(target_arch = "wasm32"))]
            fires_since_tally: 0,
            #[cfg(not(target_arch = "wasm32"))]
            last_tally_log: std::time::Instant::now(),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn attach_comm_coordinators(&mut self, coords: Vec<comm::HostCoordinator>) {
        self.comm_coordinators.lock().unwrap().extend(coords);
    }

    #[must_use]
    pub fn loaded(&self) -> Option<Loaded> {
        let mut loaded = self
            .facts
            .get(&self.spec.eta_owner().shard_id)?
            .loaded
            .clone();
        if self.spec.wave_depth > 1 {
            loaded.caps.frames_in_flight = loaded.caps.frames_in_flight.max(self.spec.wave_depth);
            loaded.caps.limits.dispatch_depth =
                loaded.caps.limits.dispatch_depth.max(self.spec.wave_depth);
        }
        // A block drafter lies on the stage its head does (a pipeline's
        // last): the group drafts as that stage states, whichever shard owns
        // the plan.
        if loaded.caps.draft_block == 0
            && let Some(drafter) = self
                .facts
                .values()
                .map(|f| &f.loaded.caps)
                .find(|caps| caps.draft_block > 0)
        {
            loaded.caps.draft_block = drafter.draft_block;
            loaded.caps.draft_mask_token = drafter.draft_mask_token;
            loaded.caps.draft_proposals_from = drafter.draft_proposals_from;
        }
        if self.facts.len() > 1 {
            let (orig_tok, orig_lanes) =
                (loaded.caps.limits.max_tokens, loaded.caps.limits.max_lanes);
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
                let min_bound = |a: u32, b: u32| match (a, b) {
                    (0, x) | (x, 0) => x,
                    (x, y) => x.min(y),
                };
                loaded.caps.limits.max_images =
                    min_bound(loaded.caps.limits.max_images, lim.max_images);
                loaded.caps.limits.max_patch_rows =
                    min_bound(loaded.caps.limits.max_patch_rows, lim.max_patch_rows);
                loaded.caps.limits.max_clips =
                    min_bound(loaded.caps.limits.max_clips, lim.max_clips);
                loaded.caps.limits.max_voxel_rows =
                    min_bound(loaded.caps.limits.max_voxel_rows, lim.max_voxel_rows);
                if let Some(c) = f.fire_ceiling {
                    loaded.caps.limits.max_lanes = loaded.caps.limits.max_lanes.min(c.lanes);
                    loaded.caps.limits.max_tokens = loaded.caps.limits.max_tokens.min(c.tokens);
                }
                if let Some(max_rec) = max_recorded_rung(&f.loaded.caps.steps) {
                    loaded.caps.limits.max_tokens = loaded.caps.limits.max_tokens.min(max_rec);
                }
            }
            let (max_tok, max_lanes) =
                (loaded.caps.limits.max_tokens, loaded.caps.limits.max_lanes);
            if max_tok < orig_tok {
                keep_rungs_through(&mut loaded.caps.chunks, max_tok);
            }
            if (max_tok < orig_tok || max_lanes < orig_lanes)
                && !loaded.caps.steps.shapes.is_empty()
            {
                clamp_stated_steps(&mut loaded.caps);
            }
        }
        Some(loaded)
    }

    pub fn per_shard_live(&self) -> Result<BTreeMap<u32, ShardLiveSnapshot>> {
        let mut out = BTreeMap::new();
        for (&id, sh) in &self.shards {
            out.insert(id, (sh.kind().to_string(), sh.live_tallies_snapshot()));
        }
        Ok(out)
    }

    /// Emits one `tracing::info!` `"shard serving live tallies"` record per
    /// shard (both solo `P = 1` and multi-shard groups) and returns the
    /// captured snapshots. Safe to call on demand or at shutdown.
    pub fn log_live_tallies(&self) -> Result<BTreeMap<u32, ShardLiveSnapshot>> {
        let all = self.per_shard_live()?;
        #[cfg(not(target_arch = "wasm32"))]
        for (&shard_id, (kind, tallies)) in &all {
            let get = |name: &str| {
                tallies
                    .iter()
                    .find(|(k, _)| k == name)
                    .map_or(0, |(_, v)| *v)
            };
            let pp_stage = self.spec.member(shard_id).map_or(0, |m| m.coord.pp_stage);
            tracing::info!(
                shard_id, pp_stage, backend = %kind,
                unrecorded = get("unrecorded"), eager = get("eager"), compiled = get("compiled"),
                built_in_fire = get("built_in_fire"), bound_in_fire = get("bound_in_fire"),
                fires_folds = get("fires_folds"), fires_buffers = get("fires_buffers"), host_syncs = get("host_syncs"),
                "shard serving live tallies"
            );
        }
        Ok(all)
    }

    fn maybe_log_periodic_tallies(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fires_since_tally = self.fires_since_tally.wrapping_add(1);
            if self.fires_since_tally & (LIVE_TALLY_CHECK_STRIDE - 1) == 0
                && self.last_tally_log.elapsed() >= LIVE_TALLY_LOG_INTERVAL
            {
                self.last_tally_log = std::time::Instant::now();
                let _ = self.log_live_tallies();
            }
        }
    }

    fn eta_shard(&self) -> &Shard {
        self.shards
            .get(&self.spec.eta_owner().shard_id)
            .expect("eta_owner shard")
    }
    fn eta_shard_mut(&mut self) -> &mut Shard {
        self.shards
            .get_mut(&self.spec.eta_owner().shard_id)
            .expect("eta_owner shard")
    }
    fn eta_facts(&self) -> Option<&ShardFacts> {
        self.facts.get(&self.spec.eta_owner().shard_id)
    }

    fn apply_all(&self, m: ShardMutation) -> Result<()> {
        for sh in self.shards.values() {
            sh.apply(vec![m.clone()])?;
        }
        Ok(())
    }

    fn apply_all_transactional(&self, m: ShardMutation, rollback: ShardMutation) -> Result<()> {
        let mut done = Vec::with_capacity(self.shards.len());
        for (&id, sh) in &self.shards {
            match sh.apply(vec![m.clone()]) {
                Ok(_) => done.push(id),
                Err(err) => {
                    for rid in done {
                        if let Some(s) = self.shards.get(&rid) {
                            let _ = s.apply(vec![rollback.clone()]);
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn spec(&self) -> &ShardGroupSpec {
        &self.spec
    }
    #[must_use]
    pub fn facts(&self, shard_id: u32) -> Option<&ShardFacts> {
        self.facts.get(&shard_id)
    }
    pub fn on_capacity_change(&self, sink: CapacitySink) {
        self.events.lock().unwrap().capacity_sink = Some(sink);
    }
    pub fn on_evict(&self, sink: EvictionSink) {
        self.events.lock().unwrap().eviction_sink = Some(sink);
    }
    pub fn on_completion(&self, sink: CompletionSink) {
        self.events.lock().unwrap().completion_sink = Some(sink);
    }
    pub fn on_tap(&self, sink: TapSink) {
        self.events.lock().unwrap().tap_sink = Some(sink);
    }
    #[must_use]
    pub fn capacity(&self) -> ShardGroupCapacity {
        self.events.lock().unwrap().capacity.clone()
    }
    pub fn drain_evictions(&self) -> Vec<(u32, PageKind, Vec<u32>)> {
        std::mem::take(&mut self.events.lock().unwrap().evictions).into()
    }
    pub fn drain_faults(&self) -> Vec<ShardFaultRecord> {
        std::mem::take(&mut self.events.lock().unwrap().faults).into()
    }
    pub fn drain_taps(&self) -> Vec<(u32, u32, Tapped)> {
        std::mem::take(&mut self.events.lock().unwrap().tapped).into()
    }

    pub fn drain_on_fatal_fault(
        &self,
        failed_shard: u32,
        reason: impl Into<String>,
        active_cohorts: usize,
    ) -> DrainReport {
        let reason = reason.into();
        let (pp_stage, tp_rank) = self
            .spec
            .member(failed_shard)
            .map_or((0, 0), |m| (m.coord.pp_stage, m.coord.tp_rank));
        let mut g = self.events.lock().unwrap();
        push_bounded(
            &mut g.faults,
            ShardFaultRecord {
                shard_id: failed_shard,
                pp_stage,
                tp_rank,
                reason: reason.clone(),
            },
        );
        g.evictions.clear();
        DrainReport {
            reason,
            failed_cohorts: active_cohorts,
            poisoned_shards: self.shards.len(),
        }
    }

    pub fn alloc_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        self.apply_all(ShardMutation::AllocPages {
            kind,
            pages: pages.to_vec(),
        })
    }
    pub fn unpin_pages(&self, kind: PageKind, pages: &[u32], mode: UnpinMode) -> Result<()> {
        self.apply_all(ShardMutation::UnpinPages {
            kind,
            pages: pages.to_vec(),
            mode,
        })
    }
    pub fn free_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        self.apply_all(ShardMutation::FreePages {
            kind,
            pages: pages.to_vec(),
        })
    }
    pub fn pin_pages(&self, kind: PageKind, pages: &[u32]) -> Result<()> {
        self.apply_all_transactional(
            ShardMutation::PinPages {
                kind,
                pages: pages.to_vec(),
            },
            ShardMutation::UnpinPages {
                kind,
                pages: pages.to_vec(),
                mode: UnpinMode::Preserve,
            },
        )
    }
    pub fn alloc_record(&self, record: u32) -> Result<()> {
        self.alloc_pages(PageKind::Record, &[record])
    }
    pub fn unpin_records(&self, records: &[u32], mode: UnpinMode) -> Result<()> {
        self.unpin_pages(PageKind::Record, records, mode)
    }
    pub fn pin_records(&self, records: &[u32]) -> Result<()> {
        self.pin_pages(PageKind::Record, records)
    }

    pub fn ensure_fire_tokens(&self, min_tokens: u32) -> Result<u32> {
        let mut min_ceiling = u32::MAX;
        for sh in self.shards.values() {
            if let Some(ApplyResult::U32(n)) = sh
                .apply(vec![ShardMutation::EnsureFireTokens(min_tokens)])?
                .results
                .first()
            {
                min_ceiling = min_ceiling.min(*n);
            }
        }
        Ok(if min_ceiling == u32::MAX {
            0
        } else {
            min_ceiling
        })
    }

    pub fn update_shard_budget(
        &self,
        shard_id: u32,
        device_bytes: Option<u64>,
        yield_ratio: f32,
    ) -> Result<()> {
        let sh = self
            .shards
            .get(&shard_id)
            .ok_or_else(|| Error::Invalid(format!("unknown shard_id {shard_id}")))?;
        sh.apply(vec![ShardMutation::UpdateBudget {
            device_bytes,
            yield_ratio,
        }])?;
        Ok(())
    }

    pub fn fire_wave(&mut self, cohort: CohortId, mut packet: FramePacket) -> Result<WaveResult> {
        let wave_slot = self.spec.wave_slot_for(cohort);
        packet.wave_slot = wave_slot;
        self.maybe_log_periodic_tallies();

        if self.shards.len() > 1
            && !self.has_gpu_overlay
            && packet.steps.len() > 1
            && packet
                .steps
                .iter()
                .any(|sp| !sp.step.attachments.is_empty())
        {
            let (frame_id, eta_async, orig_barrier) = (
                packet.frame_id,
                self.eta_facts().is_some_and(|f| f.asynchronous),
                packet.barrier,
            );
            let mut merged_tail = FrameAck {
                frame_id,
                steps: Vec::with_capacity(packet.steps.len()),
                refused: Vec::new(),
                live_tallies: Vec::new(),
            };
            let mut merged_shards: BTreeMap<u32, FrameAck> = BTreeMap::new();
            // A later step that reads tokens an earlier step of the frame
            // still in flight leaves is held until that one settles, and
            // every step after it with it: the runtime meanwhile goes on to
            // another cohort's frame, which the stages run in between.
            #[cfg(not(target_arch = "wasm32"))]
            let holds = self.posts_waves();
            #[cfg(not(target_arch = "wasm32"))]
            let mut held: Vec<HeldStep> = Vec::new();
            for (idx, sp) in packet.steps.into_iter().enumerate() {
                let step_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
                #[cfg(not(target_arch = "wasm32"))]
                if holds
                    && idx > 0
                    && (!held.is_empty()
                        || waits_on_frame(&self.events.lock().unwrap(), &sp, frame_id, step_u32))
                {
                    held.push(self.hold_step(
                        FramePacket {
                            frame_id,
                            wave_slot,
                            steps: vec![sp],
                            barrier: orig_barrier || eta_async,
                        },
                        step_u32,
                    )?);
                    merged_tail.steps.push(engine::fire::FireTicket::default());
                    continue;
                }
                let posting = Arc::clone(&self.posting);
                let _posting = posting.lock().unwrap();
                self.events
                    .lock()
                    .unwrap()
                    .split_steps
                    .push_back((frame_id, step_u32));
                let res = match self.fire_wave_single(
                    cohort,
                    FramePacket {
                        frame_id,
                        wave_slot,
                        steps: vec![sp],
                        barrier: orig_barrier || eta_async,
                    },
                ) {
                    Ok(r) => r,
                    Err(err) => {
                        let mut g = self.events.lock().unwrap();
                        if g.split_steps.back() == Some(&(frame_id, step_u32)) {
                            g.split_steps.pop_back();
                        }
                        return Err(err);
                    }
                };
                merged_tail.steps.extend(res.tail_ack.steps);
                merged_tail.refused.extend(res.tail_ack.refused);
                if !res.tail_ack.live_tallies.is_empty() {
                    merged_tail.live_tallies = res.tail_ack.live_tallies;
                }
                for (sid, ack) in res.shard_acks {
                    let e = merged_shards.entry(sid).or_insert_with(|| FrameAck {
                        frame_id,
                        ..Default::default()
                    });
                    e.steps.extend(ack.steps);
                    e.refused.extend(ack.refused);
                    if !ack.live_tallies.is_empty() {
                        e.live_tallies = ack.live_tallies;
                    }
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if !held.is_empty() {
                self.send_held(held)?;
            }
            return Ok(WaveResult {
                cohort,
                wave_slot,
                tail_ack: merged_tail,
                shard_acks: merged_shards,
            });
        }
        let posting = Arc::clone(&self.posting);
        let _posting = posting.lock().unwrap();
        self.fire_wave_single(cohort, packet)
    }

    /// `packet`, step `step` of its frame, held: noted in flight on every
    /// shard and with the group, its packets built.
    #[cfg(not(target_arch = "wasm32"))]
    fn hold_step(&self, packet: FramePacket, step: u32) -> Result<HeldStep> {
        let eta = &packet.steps[0];
        let resolves = (!eta.step.attachments.is_empty()
            && matches!(eta.control, ControlPlan::Inline(_)))
        .then(|| eta.clone());
        let lanes = u32::try_from(eta.step.lanes.len()).unwrap_or(u32::MAX);
        let packets = self.shard_packets(&packet)?;
        for (shard_id, packet) in &packets {
            if let Some(shard) = self.shards.get(shard_id) {
                shard.note_posted(packet);
            }
        }
        self.events.lock().unwrap().in_flight_steps.push((
            engine::StepDone {
                frame: packet.frame_id,
                step,
            },
            lanes,
        ));
        Ok(HeldStep {
            frame: packet.frame_id,
            step,
            resolves,
            packets,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn send_held(&mut self, held: Vec<HeldStep>) -> Result<()> {
        if self.held.is_none() {
            let holder = Holder {
                events: Arc::clone(&self.events),
                posting: Arc::clone(&self.posting),
                posters: self
                    .shards
                    .iter()
                    .map(|(&id, sh)| (id, sh.poster()))
                    .collect(),
                members: self
                    .spec
                    .stages
                    .iter()
                    .flat_map(|s| &s.members)
                    .map(|m| (m.shard_id, (m.coord.pp_stage, m.coord.tp_rank)))
                    .collect(),
                eta_id: self.spec.eta_owner().shard_id,
                coords: Arc::clone(&self.comm_coordinators),
            };
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new()
                .name("shard-group-held".into())
                .spawn(move || run_held(holder, rx))
                .map_err(|err| Error::Device(format!("spawn held-step poster: {err}")))?;
            self.held = Some(tx);
        }
        self.held
            .as_ref()
            .and_then(|tx| tx.send(held).ok())
            .ok_or_else(|| Error::Disconnected("held-step poster exited".into()))
    }

    /// Each shard's packet of `packet`: a shard short of the eta neither
    /// attaches instances nor takes inbound cells, and reads lanes in its
    /// own fact words and shape.
    fn shard_packets(&self, packet: &FramePacket) -> Result<Vec<(u32, FramePacket)>> {
        let eta_id = self.spec.eta_owner().shard_id;
        let eta_facts_table = self.facts.get(&eta_id).map(|f| &f.loaded.caps.facts);
        let mut per_shard_packets = Vec::with_capacity(self.shards.len());
        for &shard_id in self.shards.keys() {
            let mut pkt = packet.clone();
            if shard_id != eta_id {
                let tf = self.facts.get(&shard_id);
                let (stated, to_facts) = (
                    tf.map(|f| &f.loaded.caps.steps),
                    tf.map(|f| &f.loaded.caps.facts),
                );
                for sp in &mut pkt.steps {
                    sp.step.attachments.clear();
                    sp.inbound_cells.clear();
                    if let (Some(ff), Some(tf)) = (eta_facts_table, to_facts)
                        && ff.table != tf.table
                    {
                        for lane in &mut sp.step.lanes {
                            lane.word = remap_fact_word(lane.word, &ff.table, &tf.table);
                        }
                    }
                    if let Some(shape) = resolve_shard_shape(shard_id, stated, &sp.step.lanes)? {
                        sp.step.shape = Some(shape);
                    }
                }
            }
            per_shard_packets.push((shard_id, pkt));
        }
        Ok(per_shard_packets)
    }

    fn fire_wave_single(
        &mut self,
        cohort: CohortId,
        mut packet: FramePacket,
    ) -> Result<WaveResult> {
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
            let split_step = {
                let g = self.events.lock().unwrap();
                g.split_steps
                    .back()
                    .filter(|(fid, _)| *fid == packet.frame_id)
                    .map(|(_, s)| *s)
            };
            let single = packet.steps.len() == 1;
            let (mut idxs, mut ops) = (Vec::new(), Vec::new());
            for (idx, sp) in packet.steps.iter_mut().enumerate() {
                if !sp.step.attachments.is_empty() && matches!(sp.control, ControlPlan::Inline(_)) {
                    let step = match split_step {
                        Some(step) if single => step,
                        _ => u32::try_from(idx).unwrap_or(u32::MAX),
                    };
                    if let Some(resolved) =
                        resolve_from_settled(&self.events, sp, packet.frame_id, step)
                    {
                        sp.control = ControlPlan::Inline(resolved);
                        continue;
                    }
                    idxs.push(idx);
                    ops.push(ShardMutation::ResolveStepControl {
                        step: sp.step.clone(),
                        control: sp.control.base().clone(),
                    });
                }
            }
            if !ops.is_empty()
                && let Some(eta) = self.shards.get(&eta_id)
            {
                for (idx, res) in idxs.into_iter().zip(eta.apply(ops)?.results) {
                    if let ApplyResult::StepControl(resolved) = res {
                        packet.steps[idx].control = ControlPlan::Inline(*resolved);
                    }
                }
            }
        }

        let per_shard_packets = self.shard_packets(&packet)?;

        let tracked_steps: Vec<(engine::StepDone, u32)> = {
            let mut g = self.events.lock().unwrap();
            let split_step = g
                .split_steps
                .back()
                .filter(|(fid, _)| *fid == packet.frame_id)
                .map(|(_, s)| *s);
            let entries: Vec<(engine::StepDone, u32)> = packet
                .steps
                .iter()
                .enumerate()
                .map(|(idx, sp)| {
                    let step = if packet.steps.len() == 1 {
                        split_step.unwrap_or(idx as u32)
                    } else {
                        idx as u32
                    };
                    (
                        engine::StepDone {
                            frame: packet.frame_id,
                            step,
                        },
                        u32::try_from(sp.step.lanes.len()).unwrap_or(u32::MAX),
                    )
                })
                .collect();
            g.in_flight_steps.extend(entries.iter().copied());
            entries
        };

        #[cfg(not(target_arch = "wasm32"))]
        let outcomes: Vec<(u32, Result<FrameAck>)> = if self.posts_waves() {
            // Each shard's worker runs the wave after its earlier ones, in
            // the order posted: a stage starts it once the one before it
            // sends, not once the last stage settled the wave before.
            self.shards
                .iter_mut()
                .zip(per_shard_packets)
                .map(|((&id, sh), (_, pkt))| {
                    let res = sh.post_fire(pkt);
                    if let Err(err) = &res {
                        let reason = format!("shard {id} fire failed: {err}");
                        for c in self.comm_coordinators.lock().unwrap().iter() {
                            c.abort(&reason);
                        }
                    }
                    (id, res)
                })
                .collect()
        } else {
            let coords_abort = Arc::clone(&self.comm_coordinators);
            std::thread::scope(|scope| {
                self.shards
                    .iter_mut()
                    .zip(per_shard_packets)
                    .map(|((&id, sh), (_, pkt))| {
                        let coords_ref = Arc::clone(&coords_abort);
                        scope.spawn(move || {
                            let res = sh.fire(pkt);
                            if let Err(err) = &res {
                                let reason = format!("shard {id} fire failed: {err}");
                                for c in coords_ref.lock().unwrap().iter() {
                                    c.abort(&reason);
                                }
                            }
                            (id, res)
                        })
                    })
                    .collect::<Vec<_>>()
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
            .map(|((&id, sh), (_, pkt))| (id, sh.fire(pkt)))
            .collect();

        let (mut shard_acks, mut first_err) = (BTreeMap::new(), None);
        for (shard_id, res) in outcomes {
            match res {
                Ok(ack) => {
                    shard_acks.insert(shard_id, ack);
                }
                Err(err) => {
                    if let Some(m) = self.spec.member(shard_id) {
                        push_bounded(
                            &mut self.events.lock().unwrap().faults,
                            ShardFaultRecord {
                                shard_id,
                                pp_stage: m.coord.pp_stage,
                                tp_rank: m.coord.tp_rank,
                                reason: err.to_string(),
                            },
                        );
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
                g.in_flight_steps
                    .retain(|(d, _)| !tracked_steps.iter().any(|(td, _)| td == d));
                (
                    g.completion_sink.clone(),
                    std::mem::take(&mut g.in_flight_steps),
                )
            };
            if let Some(cb) = sink {
                let msg = format!("ShardGroup fire failed: {err}");
                for (done, lanes) in prior_lost {
                    cb(done, engine::StepOutcome::lost(lanes, msg.clone()));
                }
            }
            return Err(err);
        }
        let tail_ack = shard_acks.get(&eta_id).cloned().ok_or_else(|| {
            Error::Device(format!("missing FrameAck from Eta owner shard {eta_id}"))
        })?;
        if tail_ack.steps.len() < tracked_steps.len() {
            let mut g = self.events.lock().unwrap();
            for (d, _) in &tracked_steps[tail_ack.steps.len()..] {
                g.in_flight_steps.retain(|(cur, _)| cur != d);
            }
        }
        Ok(WaveResult {
            cohort,
            wave_slot,
            tail_ack,
            shard_acks,
        })
    }
}

impl ShardGroup {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        self.eta_shard().kind()
    }
    #[must_use]
    pub fn device_facts(&self) -> Option<&DeviceFacts> {
        self.eta_shard().device_facts()
    }
    #[must_use]
    pub fn disk_kv_tier(&self) -> bool {
        self.eta_shard().disk_kv_tier()
    }
    #[must_use]
    pub fn cover_fingerprint(&self) -> Option<String> {
        self.eta_shard().cover_fingerprint()
    }
    #[must_use]
    pub fn committed_covers(&self) -> &'static [&'static str] {
        self.eta_shard().committed_covers()
    }
    #[must_use]
    pub fn skips_measuring(&self) -> bool {
        self.eta_shard().skips_measuring()
    }
    #[must_use]
    pub fn measured_at_load(&self) -> Vec<String> {
        self.eta_shard().measured_at_load()
    }
    #[must_use]
    pub fn host_room(&self) -> Option<engine::HostRoom> {
        self.eta_shard().host_room()
    }
    #[must_use]
    pub fn live(&self) -> engine::live::Live {
        self.eta_shard().live()
    }
    #[must_use]
    pub fn pp_stages(&self) -> u32 {
        self.spec.mesh.pp.max(1)
    }
    #[must_use]
    pub fn asynchronous(&self) -> bool {
        self.pipelined() || self.eta_shard().asynchronous()
    }

    /// Whether waves are posted to every shard's own worker without waiting
    /// on them, so stages overlap across waves: a group of shards that all
    /// post ([`Shard::posts`]).
    #[must_use]
    pub fn pipelined(&self) -> bool {
        self.shards.len() > 1 && self.shards.values().all(Shard::posts)
    }
    /// Whether a wave is posted and left in flight: the group pipelines and
    /// a completion sink takes what its stages settle. With no sink the
    /// caller reads the wave's readouts from its ack, so it fires through.
    #[cfg(not(target_arch = "wasm32"))]
    fn posts_waves(&self) -> bool {
        self.pipelined() && self.events.lock().unwrap().completion_sink.is_some()
    }
    #[must_use]
    pub fn supports_programs(&self) -> bool {
        self.eta_shard().supports_programs()
    }
    #[must_use]
    pub fn supports_channels(&self) -> bool {
        self.eta_shard().supports_channels()
    }
    #[must_use]
    pub fn supports_peers(&self) -> bool {
        if self.spec.is_solo() {
            self.eta_shard().supports_peers()
        } else {
            true
        }
    }
    #[must_use]
    pub fn supports_taps(&self) -> bool {
        if self.spec.is_solo() {
            self.eta_shard().supports_taps()
        } else {
            self.facts.values().any(|f| f.tap_groups.is_some())
        }
    }
    #[must_use]
    pub fn supports_vm_memory(&self) -> bool {
        if self.spec.is_solo() {
            self.eta_shard().supports_vm_memory()
        } else {
            self.facts.values().all(|f| f.supports_vm_memory)
        }
    }

    pub fn readout_facts(&self) -> Result<ReadoutFacts> {
        self.eta_shard().readout_facts()
    }
    pub fn drain_local_events(&mut self) {
        for shard in self.shards.values_mut().filter(|shard| !shard.posts()) {
            drop(shard.drain_events());
        }
    }
    pub fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()> {
        self.eta_shard_mut().settle_frame(ticket)
    }

    #[must_use]
    pub fn fire_ceiling(&self) -> Option<FireCeiling> {
        if self.spec.is_solo() {
            return self.eta_shard().fire_ceiling();
        }
        if self.facts.is_empty() {
            return None;
        }
        let (mut lanes, mut tokens, mut page_size) = (u32::MAX, u32::MAX, None);
        // The group binds a stated context where any shard does, and fits
        // one only where every shard does.
        let mut context: Option<engine::load::ContextRule> = None;
        for f in self.facts.values() {
            lanes = lanes.min(f.loaded.caps.limits.max_lanes);
            tokens = tokens.min(f.loaded.caps.limits.max_tokens);
            if let Some(c) = f.fire_ceiling {
                lanes = lanes.min(c.lanes);
                tokens = tokens.min(c.tokens);
                page_size = page_size.or(c.page_size);
                use engine::load::ContextRule;
                context = Some(match (context, c.context) {
                    (None, rule) => rule,
                    (Some(ContextRule::Binds), _) | (_, ContextRule::Binds) => ContextRule::Binds,
                    (Some(ContextRule::Fits), ContextRule::Fits) => ContextRule::Fits,
                    _ => ContextRule::Fixed,
                });
            }
            if let Some(r) = max_recorded_rung(&f.loaded.caps.steps) {
                tokens = tokens.min(r);
            }
        }
        Some(FireCeiling {
            lanes,
            tokens,
            page_size,
            context: context.unwrap_or_default(),
        })
    }

    pub fn bind_thread(&mut self) -> Result<()> {
        for sh in self.shards.values_mut() {
            sh.bind_thread()?;
        }
        Ok(())
    }

    pub fn load(&mut self, request: LoadRequest) -> Result<Loaded> {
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

    pub fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket> {
        self.submit_wave(0, frame)
    }

    #[inline]
    pub fn submit_wave(&mut self, wave_slot: u32, frame: &FrameSubmission) -> Result<FrameTicket> {
        if self.spec.is_solo() {
            let ticket = self.eta_shard_mut().submit(frame)?;
            self.maybe_log_periodic_tallies();
            return Ok(ticket);
        }
        let frame_id = FrameId(self.next_frame_id);
        self.next_frame_id = self.next_frame_id.wrapping_add(1).max(1);
        let page_size = self.eta_shard().page_size();
        let mut pending = self.eta_shard().take_pending_inbound();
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
                    let mut mask = vec![0u64; step.lanes.len().div_ceil(64).max(1)];
                    for att in &step.attachments {
                        for rel in 0..att.lanes as usize {
                            let li = att.lane as usize + rel;
                            if li < step.lanes.len() {
                                mask[li / 64] |= 1u64 << (li % 64);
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
                        std::mem::take(&mut pending)
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect();
        let cohort = CohortId(wave_slot % self.spec.wave_depth);
        let barrier = self.events.lock().unwrap().completion_sink.is_none();
        let wave = self.fire_wave(
            cohort,
            FramePacket {
                frame_id,
                wave_slot: self.spec.wave_slot_for(cohort),
                steps,
                barrier,
            },
        )?;
        Ok(FrameTicket {
            id: wave.tail_ack.frame_id,
            steps: wave.tail_ack.steps,
            refused: wave.tail_ack.refused,
        })
    }

    pub fn on_complete(&mut self, sink: CompletionSink) {
        if self.spec.is_solo() {
            self.eta_shard_mut().on_complete(sink);
        } else {
            self.on_completion(sink);
        }
    }

    pub fn register_program(&mut self, reg: &ProgramRegistration) -> Result<ProgramId> {
        self.eta_shard_mut().register_program(reg)
    }
    pub fn prewarm_programs(&mut self, regs: &[ProgramRegistration]) -> Result<()> {
        self.eta_shard_mut().prewarm_programs(regs)
    }
    pub fn prepare_program(&mut self, reg: &ProgramRegistration) -> Result<ProgramCompile> {
        self.eta_shard_mut().prepare_program(reg)
    }
    pub fn finish_program(&mut self, prepared: Prepared) -> Result<ProgramId> {
        self.eta_shard_mut().finish_program(prepared)
    }
    pub fn close_program(&mut self, program: ProgramId) -> Result<()> {
        self.eta_shard_mut().close_program(program)
    }
    pub fn fire_facts(&self, program: ProgramId) -> Result<FireFacts> {
        self.eta_shard().fire_facts(program)
    }
    pub fn bind_instance(&mut self, binding: &InstanceBinding) -> Result<BoundInstance> {
        self.eta_shard_mut().bind_instance(binding)
    }
    pub fn close_instance(&mut self, id: InstanceId) -> Result<u64> {
        self.events.lock().unwrap().next_tokens.remove(&id);
        self.eta_shard_mut().close_instance(id)
    }
    pub fn beam_list(&mut self, instance: InstanceId, beam: u32) -> Result<Vec<u32>> {
        self.eta_shard_mut().beam_list(instance, beam)
    }
    pub fn register_adapter(&mut self, reg: &engine::adapter::AdapterRegistration) -> Result<()> {
        self.apply_all(ShardMutation::RegisterAdapter(reg.clone()))
    }

    #[must_use]
    pub fn channel_holds(&self, reg: &ChannelRegistration) -> bool {
        self.eta_shard().channel_holds(reg)
    }
    pub fn open_channel(&mut self, reg: &ChannelRegistration) -> Result<RegisteredChannel> {
        self.eta_shard_mut().open_channel(reg)
    }
    pub fn open_channels(
        &mut self,
        regs: &[ChannelRegistration],
    ) -> Result<Vec<RegisteredChannel>> {
        self.eta_shard_mut().open_channels(regs)
    }
    pub fn open_channels_and_bind(
        &mut self,
        regs: &[ChannelRegistration],
        binding: &InstanceBinding,
    ) -> Result<(Vec<RegisteredChannel>, BoundInstance)> {
        self.eta_shard_mut().open_channels_and_bind(regs, binding)
    }
    pub fn close_channel(&mut self, id: ChannelId) -> Result<()> {
        self.eta_shard_mut().close_channel(id)
    }
    pub fn close_channels(&mut self, ids: &[ChannelId]) -> Result<()> {
        self.eta_shard_mut().close_channels(ids)
    }
    pub fn publish_channel(
        &mut self,
        instance: InstanceId,
        channel: u32,
        cell: &[u8],
    ) -> Result<bool> {
        self.eta_shard_mut()
            .publish_channel(instance, channel, cell)
    }
    pub fn take_channel(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>> {
        self.eta_shard_mut().take_channel(instance, channel)
    }

    pub fn clone_pages(&self, kind: PageKind, pairs: &[(u32, u32)]) -> Result<()> {
        if pairs.is_empty() {
            Ok(())
        } else {
            self.apply_all(ShardMutation::ClonePages {
                kind,
                pairs: pairs.to_vec(),
            })
        }
    }
    pub fn update_budget(&self, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> {
        self.apply_all(ShardMutation::UpdateBudget {
            device_bytes,
            yield_ratio,
        })
    }

    pub fn apply_vm_batch(&mut self, mutations: Vec<ShardMutation>) -> Result<()> {
        if mutations.is_empty() {
            return Ok(());
        }
        if self.spec.is_solo() {
            let _ = self.eta_shard().apply(mutations)?;
            return Ok(());
        }
        let posting = Arc::clone(&self.posting);
        let _posting = posting.lock().unwrap();
        let mut batch = Vec::new();
        let posted = self.pipelined();
        let flush = |shards: &BTreeMap<u32, Shard>, b: &mut Vec<ShardMutation>| -> Result<()> {
            if !b.is_empty() {
                let ops = std::mem::take(b);
                for sh in shards.values() {
                    // Posted, they run on each shard after the fires before
                    // them, which is the order they must hold in.
                    if posted {
                        sh.post_apply(ops.clone())?;
                    } else {
                        sh.apply(ops.clone())?;
                    }
                }
            }
            Ok(())
        };
        for m in mutations {
            match m {
                ShardMutation::PinPages { kind, pages } => {
                    flush(&self.shards, &mut batch)?;
                    ShardGroup::pin_pages(self, kind, &pages)?;
                }
                other => batch.push(other),
            }
        }
        flush(&self.shards, &mut batch)
    }

    #[must_use]
    pub fn shard_layouts(&self) -> Vec<state::ShardLayout> {
        let mut out: Vec<_> = self
            .shards
            .values()
            .filter_map(|s| s.facts().and_then(|f| f.shard_layout.clone()))
            .collect();
        out.sort_by_key(|l| l.shard_id);
        out
    }

    #[must_use]
    pub fn swap_pages(&self) -> u32 {
        if self.spec.is_solo() {
            return self.eta_shard().swap_pages();
        }
        self.facts
            .values()
            .map(|f| f.vm_swap_pages)
            .min()
            .unwrap_or(0)
    }

    #[must_use]
    pub fn swap_host_chunks(&self) -> u32 {
        if self.spec.is_solo() {
            return self.eta_shard().swap_host_chunks();
        }
        self.facts
            .values()
            .map(|f| f.vm_host_chunks)
            .min()
            .unwrap_or(0)
    }

    #[must_use]
    pub fn swap_disk_chunks(&self) -> u32 {
        if self.spec.is_solo() {
            return self.eta_shard().swap_disk_chunks();
        }
        self.facts
            .values()
            .map(|f| f.vm_disk_chunks)
            .min()
            .unwrap_or(0)
    }

    pub fn on_evicted(&mut self, sink: EvictionSink) {
        if self.spec.is_solo() {
            self.eta_shard_mut().on_evicted(sink);
        } else {
            self.on_evict(sink);
        }
    }

    pub fn on_capacity(&mut self, sink: CapacitySink) {
        if self.spec.is_solo() {
            self.eta_shard_mut().on_capacity(sink);
        } else {
            self.on_capacity_change(sink);
        }
    }

    /// Keeps each shard's share of a snapshot's `slots` in its own store
    /// in its space `space` ([`engine::wire::SnapshotSlots`]): what each answered,
    /// shard by shard in id order.
    pub fn save_slots(
        &mut self,
        space: &str,
        snapshot: &str,
        slots: &[(engine::wire::PageKind, Vec<u32>)],
    ) -> Result<Vec<([u8; 32], u64, u64)>> {
        let mut saved = Vec::with_capacity(self.shards.len());
        for (&shard, sh) in &self.shards {
            let m = ShardMutation::SaveSlots(engine::wire::SnapshotSlots {
                space: space.into(),
                snapshot: snapshot.into(),
                shard,
                slots: slots.to_vec(),
            });
            match sh.apply(vec![m])?.results.into_iter().next() {
                Some(ApplyResult::SlotsSaved {
                    digest,
                    bytes,
                    fresh,
                }) => saved.push((digest, bytes, fresh)),
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected SaveSlots result: {other:?}"
                    )));
                }
            }
        }
        Ok(saved)
    }

    /// Writes each shard's kept share of a snapshot into `slots`, shard
    /// `k` (in id order) checked against `digests[k]`, what its save
    /// answered. The same topology only: a share of another is refused.
    pub fn load_slots(
        &mut self,
        space: &str,
        snapshot: &str,
        slots: &[(engine::wire::PageKind, Vec<u32>)],
        digests: &[[u8; 32]],
    ) -> Result<()> {
        if digests.len() != self.shards.len() {
            return Err(Error::Invalid(format!(
                "a snapshot kept by {} shards, loaded on {}",
                digests.len(),
                self.shards.len()
            )));
        }
        for ((&shard, sh), digest) in self.shards.iter().zip(digests) {
            let m = ShardMutation::LoadSlots {
                slots: engine::wire::SnapshotSlots {
                    space: space.into(),
                    snapshot: snapshot.into(),
                    shard,
                    slots: slots.to_vec(),
                },
                digest: *digest,
            };
            sh.apply(vec![m])?;
        }
        Ok(())
    }

    /// Gives back every shard's share of a snapshot.
    pub fn drop_slots(&mut self, space: &str, snapshot: &str) -> Result<()> {
        for (&shard, sh) in &self.shards {
            sh.apply(vec![ShardMutation::DropSlots {
                space: space.into(),
                snapshot: snapshot.into(),
                shard,
            }])?;
        }
        Ok(())
    }

    pub fn export_kv_to_pool(
        &mut self,
        pool_addr: &str,
        logical_keys: &[[u8; 32]],
        pages: &[u32],
    ) -> Result<(u64, Vec<state::ShardLayout>)> {
        if self.spec.is_solo() {
            return self
                .eta_shard_mut()
                .export_kv_to_pool(pool_addr, logical_keys, pages);
        }
        let (mut total, mut layouts) = (0u64, Vec::with_capacity(self.shards.len()));
        let m = ShardMutation::ExportKvToPool {
            pool_addr: pool_addr.into(),
            logical_keys: logical_keys.to_vec(),
            pages: pages.to_vec(),
        };
        for sh in self.shards.values() {
            match sh.apply(vec![m.clone()])?.results.into_iter().next() {
                Some(ApplyResult::KvExported {
                    bytes_transferred,
                    layout,
                }) => {
                    total = total.saturating_add(bytes_transferred);
                    layouts.push(*layout);
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected ExportKvToPool result: {other:?}"
                    )));
                }
            }
        }
        layouts.sort_by_key(|l| l.shard_id);
        Ok((total, layouts))
    }

    pub fn import_kv_from_pool(
        &mut self,
        pool_addr: &str,
        src_layouts: &[state::ShardLayout],
        logical_keys: &[[u8; 32]],
        local_pages: &[u32],
    ) -> Result<u64> {
        if self.spec.is_solo() {
            return self.eta_shard_mut().import_kv_from_pool(
                pool_addr,
                src_layouts,
                logical_keys,
                local_pages,
            );
        }
        let mut total = 0u64;
        let m = ShardMutation::ImportKvFromPool {
            pool_addr: pool_addr.into(),
            src_layouts: src_layouts.to_vec(),
            logical_keys: logical_keys.to_vec(),
            local_pages: local_pages.to_vec(),
        };
        for sh in self.shards.values() {
            match sh.apply(vec![m.clone()])?.results.into_iter().next() {
                Some(ApplyResult::KvImported { bytes_transferred }) => {
                    total = total.saturating_add(bytes_transferred)
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected ImportKvFromPool result: {other:?}"
                    )));
                }
            }
        }
        Ok(total)
    }

    #[must_use]
    pub fn tap_groups(&self) -> Option<TapGroups> {
        if self.spec.is_solo() {
            return self.eta_shard().tap_groups();
        }
        let combined: Vec<_> = self
            .facts
            .values()
            .filter_map(|f| f.tap_groups.as_ref())
            .flatten()
            .cloned()
            .collect();
        (!combined.is_empty()).then_some(combined)
    }

    pub fn subscribe_taps(&mut self, sink: TapSink) {
        if self.spec.is_solo() {
            self.eta_shard_mut().subscribe_taps(sink);
        } else {
            self.on_tap(sink);
        }
    }
}

impl Drop for ShardGroup {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if !std::thread::panicking()
            && !self.shards.is_empty()
            && self.events.lock().is_ok_and(|ev| ev.faults.is_empty())
        {
            let _ = self.log_live_tallies();
        }
    }
}

fn remap_fact_word<T: PartialEq>(word: u64, from: &[T], to: &[T]) -> u64 {
    let mut out = 0u64;
    for (sb, fact) in from.iter().enumerate() {
        if sb < 64
            && (word & (1u64 << sb)) != 0
            && let Some(db) = to.iter().position(|f| f == fact)
            && db < 64
        {
            out |= 1u64 << db;
        }
    }
    out
}

/// Drops the rungs of `chunks` past `max_tok` tokens: their activation
/// chunks, their replay bounds (`act_replay`, one a rung in `act_chunks`'
/// order, so cut with them) and their eager marks.
fn keep_rungs_through(chunks: &mut engine::chunk::ChunkFacts, max_tok: u32) {
    if chunks.act_replay.len() == chunks.act_chunks.len() {
        let mut rungs = chunks.act_chunks.iter();
        chunks
            .act_replay
            .retain(|_| rungs.next().is_some_and(|&(tok, _)| tok <= max_tok));
    }
    chunks.act_chunks.retain(|&(tok, _)| tok <= max_tok);
    chunks.eager_rungs.retain(|&tok| tok <= max_tok);
}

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
    let old_eager: HashSet<&engine::StepShape> = caps
        .steps
        .eager
        .iter()
        .filter_map(|&i| caps.steps.shapes.shapes.get(i as usize))
        .collect();
    caps.steps.eager = new_shapes
        .shapes
        .iter()
        .enumerate()
        .filter(|(_, s)| old_eager.contains(*s))
        .filter_map(|(i, _)| u32::try_from(i).ok())
        .collect();
    caps.steps.shapes = new_shapes;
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
        .filter(|(idx, _)| u32::try_from(*idx).map_or(true, |id| !steps.eager.contains(&id)))
        .map(|(_, s)| s.rung)
        .max()
}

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
            "shard {shard_id} has no covering recorded rung: {gap}"
        ))
    })?;
    if stated.eager.contains(&shape.id) {
        return Err(Error::Invalid(format!(
            "shard {shard_id} matched eager rung {} for step {comp}",
            shape.id
        )));
    }
    Ok(Some(shape))
}

fn format_digest_hex(digest: Option<[u8; 32]>) -> String {
    match digest {
        Some(bytes) => {
            let mut out = String::with_capacity(64);
            for b in bytes {
                use std::fmt::Write as _;
                let _ = write!(out, "{b:02x}");
            }
            out
        }
        None => "<none>".to_string(),
    }
}

/// Emits a single `tracing::warn!` per backend kind when all ranks of that kind
/// report no kernel catalog digest (`None`), e.g. CPU or other non-cataloged
/// backends. Returns `true` if this call was the one that emitted the warning.
fn warn_once_no_kernel_catalog(kind: &str, rank_count: usize) -> bool {
    use std::collections::BTreeSet;
    use std::sync::{LazyLock, Mutex};
    static WARNED_KINDS: LazyLock<Mutex<BTreeSet<String>>> =
        LazyLock::new(|| Mutex::new(BTreeSet::new()));
    let mut warned = WARNED_KINDS
        .lock()
        .expect("kernel consensus warn set lock poisoned");
    if warned.insert(kind.to_owned()) {
        #[cfg(not(target_arch = "wasm32"))]
        tracing::warn!(
            backend = kind,
            ranks = rank_count,
            "kernel_consensus_digest unavailable on all `{kind}` ranks (no kernel catalog); \
             allowing ShardGroup::open without catalog consensus"
        );
        #[cfg(target_arch = "wasm32")]
        let _ = rank_count;
        true
    } else {
        false
    }
}

/// Verifies that every rank sharing the same backend kind reports an identical
/// 32-byte BLAKE3 `kernel_consensus_digest` before collectives launch:
/// - Mixed `Some` vs `None` across ranks of the same backend kind is refused
///   with an error naming every rank.
/// - Mismatched `Some(a)` vs `Some(b)` across ranks of the same backend kind is
///   refused with an error naming every rank's hex digest.
/// - All `None` across a backend kind (e.g. CPU / non-cataloged backends) is
///   allowed after a single warning per backend kind.
fn verify_kernel_consensus_digest(
    spec: &ShardGroupSpec,
    facts: &BTreeMap<u32, ShardFacts>,
) -> Result<()> {
    if facts.len() <= 1 {
        return Ok(());
    }
    type RankDigest<'a> = (&'a ShardMemberSpec, Option<[u8; 32]>);
    let mut by_kind: BTreeMap<&str, Vec<RankDigest<'_>>> = BTreeMap::new();
    for member in spec.stages.iter().flat_map(|s| &s.members) {
        let Some(f) = facts.get(&member.shard_id) else {
            continue;
        };
        by_kind
            .entry(f.kind.as_str())
            .or_default()
            .push((member, f.kernel_consensus_digest));
    }

    for (kind, entries) in by_kind {
        if entries.len() <= 1 {
            continue;
        }
        let has_some = entries.iter().any(|(_, d)| d.is_some());
        let has_none = entries.iter().any(|(_, d)| d.is_none());

        let format_ranks = || -> String {
            entries
                .iter()
                .map(|(m, d)| {
                    format!(
                        "shard {} (pp={} tp={} kind={})={}",
                        m.shard_id,
                        m.coord.pp_stage,
                        m.coord.tp_rank,
                        kind,
                        format_digest_hex(*d),
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };

        if has_some && has_none {
            return Err(Error::Invalid(format!(
                "kernel_consensus_digest mixed presence (`Some` vs `None`) across `{kind}` ranks \
                 in ShardGroup::open (every rank must report a catalog digest): {}",
                format_ranks()
            )));
        }
        if !has_some {
            warn_once_no_kernel_catalog(kind, entries.len());
            continue;
        }
        let first = entries[0].1;
        if entries.iter().any(|(_, d)| *d != first) {
            return Err(Error::Invalid(format!(
                "kernel_consensus_digest mismatch across `{kind}` ranks in ShardGroup::open \
                 (divergent kernels_dir overlay or kernel build): {}",
                format_ranks()
            )));
        }
    }
    Ok(())
}

/// The ranks of one tensor-parallel stage fire in lockstep, so the one whose
/// own weight caches the shard pool lends least sets the pace: each rank's
/// loan is cut to the least of its stage's (`ShardMutation::CapWeightLoan`),
/// and the room the others free stays theirs for kv. A stage where a rank
/// cannot say what it lends is left as it is.
fn agree_weight_loans(spec: &ShardGroupSpec, shards: &BTreeMap<u32, Shard>) -> Result<()> {
    for stage in &spec.stages {
        if stage.members.len() < 2 {
            continue;
        }
        let ask = |id: u32, cap: Option<u64>| -> Result<Option<u64>> {
            let Some(shard) = shards.get(&id) else {
                return Ok(None);
            };
            Ok(
                match shard
                    .apply(vec![ShardMutation::CapWeightLoan(cap)])?
                    .results
                    .first()
                {
                    Some(ApplyResult::U64(bytes)) => Some(*bytes),
                    _ => None,
                },
            )
        };
        let mut lent = Vec::with_capacity(stage.members.len());
        for member in &stage.members {
            match ask(member.shard_id, None)? {
                Some(bytes) => lent.push((member.shard_id, bytes)),
                None => break,
            }
        }
        if lent.len() < stage.members.len() {
            continue;
        }
        let least = lent.iter().map(|&(_, bytes)| bytes).min().unwrap_or(0);
        if lent.iter().all(|&(_, bytes)| bytes == least) {
            continue;
        }
        for &(id, bytes) in &lent {
            if bytes > least {
                let after = ask(id, Some(least))?;
                tracing::info!(
                    shard = id,
                    lent = bytes,
                    after = ?after,
                    least,
                    "shard group: a tensor-parallel rank's weight-cache loan is cut to its \
                     stage's least, the pace its ranks fire at"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::fire::{FireTicket, Step};

    /// A group's fire ceiling below a shard's widest rung cuts that rung's
    /// replay bound with its chunks: the facts still state one a rung.
    #[test]
    fn a_rung_past_the_groups_ceiling_leaves_with_its_replay_bound() {
        let replay = |own: u32| engine::RungReplay {
            own_max: Some(own),
            carried_max: Some(own),
            scratch: engine::fire::ScratchBytes {
                slot_bytes: Vec::new(),
                lane_bytes: 0,
                room_bytes: 0,
                pad: 1,
            },
        };
        let mut chunks = engine::chunk::ChunkFacts {
            act_chunks: vec![(16, 1), (128, 2), (512, 6), (2048, 12)],
            act_replay: vec![replay(16), replay(128), replay(512), replay(2048)],
            eager_rungs: vec![16, 2048],
            ..engine::chunk::ChunkFacts::default()
        };
        keep_rungs_through(&mut chunks, 512);
        assert_eq!(chunks.act_chunks, [(16, 1), (128, 2), (512, 6)]);
        assert_eq!(
            chunks.act_replay,
            [replay(16), replay(128), replay(512)],
            "each kept rung keeps its own bound"
        );
        assert_eq!(chunks.eager_rungs, [16]);
    }

    fn sample_pp_plan() -> ShardGroupPlan {
        ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 3,
                tp: 2,
            },
            wave_depth: 3,
            comm: comm::CommConfig::default(),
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
        }
    }

    #[test]
    fn validates_pp_tp_sole_eta_owner_and_wave_slots() {
        let spec = ShardGroupSpec::from_plan(&sample_pp_plan()).unwrap();
        assert!(!spec.is_solo() && spec.member_count() == 6);
        assert_eq!(
            (
                spec.eta_owner().shard_id,
                spec.eta_owner().coord.pp_stage,
                spec.eta_owner().coord.tp_rank
            ),
            (4, 2, 0)
        );
        assert_eq!(
            (
                spec.wave_slot_for(CohortId(0)),
                spec.wave_slot_for(CohortId(4))
            ),
            (WaveSlot(0), WaveSlot(1))
        );
    }

    #[test]
    fn aggregates_heterogeneous_capacity_by_bottleneck_min() {
        let mut cap =
            ShardGroupCapacity::new(ShardGroupSpec::from_plan(&sample_pp_plan()).unwrap());
        assert!(!cap.all_reported());
        for (shard_id, target_capacity_pages, max_fire_tokens, pressure) in [
            (0, 4000, 8192, 0.4),
            (1, 4000, 8192, 0.4),
            (2, 3000, 4096, 0.6),
            (3, 3000, 4096, 0.6),
            (4, 1500, 2048, 0.85),
            (5, 1600, 2048, 0.8),
        ] {
            cap.update(ShardCapacity {
                shard_id,
                target_capacity_pages,
                pinned_pages: 500,
                max_fire_tokens,
                pressure,
                host_room: None,
            })
            .unwrap();
        }
        assert!(cap.all_reported());
        assert_eq!(
            (
                cap.effective_capacity_pages(),
                cap.effective_max_fire_tokens(),
                cap.free_logical_pages()
            ),
            (1500, 2048, 1000)
        );
        assert!((cap.max_pressure() - 0.85).abs() < 1e-6);
        cap.without_kv.insert(4);
        let mut report = cap.per_shard[&4];
        report.target_capacity_pages = 0;
        cap.update(report).unwrap();
        assert_eq!(cap.effective_capacity_pages(), 1600);
        report.shard_id = 5;
        cap.update(report).unwrap();
        assert_eq!(cap.effective_capacity_pages(), 0);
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
        let orig = engine::StepFacts::of(
            &caps.chunks,
            64,
            512,
            320,
            engine::Attachments::served(false, false, false),
        );
        caps.steps = engine::StatedSteps::of(&engine::StepRules::runtime(), &orig);
        caps.limits.max_tokens = 1;
        clamp_stated_steps(&mut caps);
        let clamped = engine::StepFacts::of(
            &caps.chunks,
            64,
            1,
            320,
            engine::Attachments::served(false, false, false),
        );
        caps.steps
            .agrees(&engine::StepRules::runtime(), &clamped)
            .expect("clamped steps agree");
    }

    fn tally_trace_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .expect("tally trace lock poisoned")
    }

    #[test]
    fn fault_on_eta_shard_settles_inflight_steps_as_lost() {
        let _trace_guard = tally_trace_test_lock();
        struct AsyncSilentBackend {
            sink: Option<engine::wire::EventSink>,
        }
        impl engine::wire::Backend for AsyncSilentBackend {
            fn kind(&self) -> &str {
                "cpu"
            }
            fn open(&mut self, _plan: ShardLoadPlan) -> Result<ShardFacts> {
                let mut caps = crate::tests::test_caps();
                caps.frames_in_flight = 2;
                Ok(ShardFacts {
                    kind: "cpu".into(),
                    page_size: 16,
                    loaded: engine::load::Loaded {
                        caps,
                        facts: engine::load::LoadFacts::default(),
                    },
                    device_facts: None,
                    readout_facts: engine::program::ReadoutFacts::default(),
                    fire_ceiling: None,
                    tap_groups: None,
                    cover_fingerprint: None,
                    kernel_consensus_digest: None,
                    committed_covers: Vec::new(),
                    skips_measuring: true,
                    measured_at_load: Vec::new(),
                    asynchronous: true,
                    disk_kv_tier: false,
                    supports_programs: false,
                    supports_channels: false,
                    channel_hold_policy: engine::wire::ChannelHoldPolicy::None,
                    supports_peers: false,
                    supports_taps: false,
                    supports_vm_memory: false,
                    vm_swap_pages: 0,
                    vm_host_chunks: 0,
                    vm_disk_chunks: 0,
                    shard_layout: None,
                })
            }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                Ok(engine::wire::ApplyAck {
                    results: vec![ApplyResult::Unit; m.len()],
                })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                // Intentionally never emits StepSettled to simulate a peer killed mid-step.
                Ok(FrameAck {
                    frame_id: p.frame_id,
                    steps: vec![FireTicket::default(); p.steps.len()],
                    refused: Vec::new(),
                    live_tallies: Vec::new(),
                })
            }
            fn set_event_sink(&mut self, sink: engine::wire::EventSink) {
                self.sink = Some(sink);
            }
        }

        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 2,
                tp: 1,
            },
            wave_depth: 2,
            comm: comm::CommConfig::default(),
            stages: vec![
                StageAssignment {
                    pp_stage: 0,
                    tp_size: 1,
                    layer_start: 0,
                    layer_end: 1,
                    shard_ids: vec![0],
                    backend_kind: "cpu".into(),
                },
                StageAssignment {
                    pp_stage: 1,
                    tp_size: 1,
                    layer_start: 1,
                    layer_end: 2,
                    shard_ids: vec![1],
                    backend_kind: "cpu".into(),
                },
            ],
        };
        let sink_slot: Arc<Mutex<Option<engine::wire::EventSink>>> = Arc::new(Mutex::new(None));
        struct TriggerBackend(Arc<Mutex<Option<engine::wire::EventSink>>>);
        impl engine::wire::Backend for TriggerBackend {
            fn kind(&self) -> &str {
                "cpu"
            }
            fn open(&mut self, p: ShardLoadPlan) -> Result<ShardFacts> {
                AsyncSilentBackend { sink: None }.open(p)
            }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                Ok(engine::wire::ApplyAck {
                    results: vec![ApplyResult::Unit; m.len()],
                })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                Ok(FrameAck {
                    frame_id: p.frame_id,
                    steps: vec![FireTicket::default(); p.steps.len()],
                    refused: Vec::new(),
                    live_tallies: Vec::new(),
                })
            }
            fn set_event_sink(&mut self, sink: engine::wire::EventSink) {
                *self.0.lock().unwrap() = Some(sink);
            }
        }

        let mk_lp = |s| ShardLoadPlan {
            handshake: engine::wire::ShardHandshake::default(),
            coord: ShardCoord {
                pp_stage: s,
                pp_size: 2,
                ..ShardCoord::default()
            },
            request: LoadRequest {
                trace: poem_ir::Trace {
                    name: "t".into(),
                    platform: poem_ir::Platform::Cuda,
                    params: vec![],
                    caches: vec![],
                    banks: vec![],
                    ragged_axes: vec![],
                    cover_hints: vec![],
                    covers: vec![],
                    values: vec![],
                    nodes: vec![],
                    outputs: vec![],
                    drafter: None,
                    facts: poem_ir::Facts::default(),
                    inputs: vec![],
                },
                checkpoint: engine::load::Checkpoint::None,
                budgets: engine::load::Budgets::default(),
                residency: engine::load::Residency::default(),
                ordinal: 0,
                frames_in_flight: 2,
                steps: engine::StepRules::default(),
            },
            comm: comm::CommConfig::default(),
            global_analysis: None,
        };
        let mut group = ShardGroup::open(
            &plan,
            BTreeMap::from([(0, mk_lp(0)), (1, mk_lp(1))]),
            BTreeMap::from([
                (0, Shard::local(Box::new(AsyncSilentBackend { sink: None }))),
                (
                    1,
                    Shard::local(Box::new(TriggerBackend(Arc::clone(&sink_slot)))),
                ),
            ]),
        )
        .unwrap();

        let settled = Arc::new(Mutex::new(Vec::new()));
        let settled_cb = Arc::clone(&settled);
        group.on_completion(Arc::new(move |done, outcome| {
            settled_cb.lock().unwrap().push((done, outcome));
        }));

        let step = Step {
            lanes: vec![engine::fire::Lane::default(), engine::fire::Lane::default()],
            ..Step::default()
        };
        let pkt = FramePacket {
            frame_id: FrameId(7),
            wave_slot: WaveSlot(0),
            steps: vec![StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(&step, 16)),
                step,
                inbound_cells: vec![],
            }],
            barrier: false,
        };
        group.fire_wave(CohortId(0), pkt).unwrap();
        assert!(settled.lock().unwrap().is_empty());

        // Simulate Stage 1 (Eta owner) dying mid-step.
        let fatal_msgs = Arc::new(Mutex::new(Vec::new()));
        let fatal_cb = Arc::clone(&fatal_msgs);
        #[cfg(not(target_arch = "wasm32"))]
        let _fatal_guard = on_fatal_shard_fault(Arc::new(move |msg| {
            fatal_cb.lock().unwrap().push(msg);
        }));
        let trigger = sink_slot
            .lock()
            .unwrap()
            .clone()
            .expect("stage 1 event sink");
        trigger(ShardEvent::Fault("peer SIGKILL".into()));

        let got = settled.lock().unwrap();
        assert_eq!(
            got.len(),
            1,
            "in-flight step must settle immediately on shard fault"
        );
        assert_eq!(
            got[0].0,
            engine::StepDone {
                frame: FrameId(7),
                step: 0
            }
        );
        assert_eq!(got[0].1.faulted.len(), 2, "both lanes marked lost");
        assert!(got[0].1.faulted[0].reason.contains("peer SIGKILL"));
        #[cfg(not(target_arch = "wasm32"))]
        {
            // The hooks are the process's: another test's fault reaches this
            // one's hook too, so only this test's own are counted.
            let fmsgs: Vec<String> = fatal_msgs
                .lock()
                .unwrap()
                .iter()
                .filter(|m| m.contains("peer SIGKILL"))
                .cloned()
                .collect();
            assert_eq!(
                fmsgs.len(),
                1,
                "coordinator fatal-fault hook must fire on shard death"
            );
            assert!(
                fmsgs[0].contains("peer SIGKILL"),
                "unexpected fatal msg: {:?}",
                fmsgs
            );
        }
    }

    /// A solo group's shard (single-device `pie serve`) faulting reaches the
    /// coordinator's fatal hook as a member's does: a device that died under
    /// its engine ends the process instead of wedging it.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_solo_shards_fault_reaches_the_fatal_hook() {
        struct FaultingBackend(Arc<Mutex<Option<engine::wire::EventSink>>>);
        impl engine::wire::Backend for FaultingBackend {
            fn kind(&self) -> &str {
                "cpu"
            }
            fn open(&mut self, _: ShardLoadPlan) -> Result<ShardFacts> {
                Err(Error::Invalid("a solo group is not opened".into()))
            }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                Ok(engine::wire::ApplyAck {
                    results: vec![ApplyResult::Unit; m.len()],
                })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                Ok(FrameAck {
                    frame_id: p.frame_id,
                    steps: vec![FireTicket::default(); p.steps.len()],
                    refused: Vec::new(),
                    live_tallies: Vec::new(),
                })
            }
            fn set_event_sink(&mut self, sink: engine::wire::EventSink) {
                *self.0.lock().unwrap() = Some(sink);
            }
        }

        let sink_slot = Arc::new(Mutex::new(None));
        let group = ShardGroup::solo(Shard::local(Box::new(FaultingBackend(Arc::clone(
            &sink_slot,
        )))));
        let fatal_msgs = Arc::new(Mutex::new(Vec::new()));
        let fatal_cb = Arc::clone(&fatal_msgs);
        let _fatal_guard = on_fatal_shard_fault(Arc::new(move |msg| {
            fatal_cb.lock().unwrap().push(msg);
        }));
        let trigger = sink_slot.lock().unwrap().clone().expect("the shard's sink");
        trigger(ShardEvent::Fault("device 0 faulted: error 700".into()));

        let mine: Vec<String> = fatal_msgs
            .lock()
            .unwrap()
            .iter()
            .filter(|m| m.contains("device 0 faulted"))
            .cloned()
            .collect();
        assert_eq!(mine.len(), 1, "the fatal hook fires once: {mine:?}");
        let faults = group.drain_faults();
        assert_eq!(faults.len(), 1, "the group records the fault");
        assert!(faults[0].reason.contains("error 700"), "{:?}", faults[0]);
    }

    #[test]
    fn shard_group_eviction_buffer_is_bounded_under_sustained_evictions() {
        let mut buf = VecDeque::new();
        for i in 0..1000u32 {
            push_bounded(&mut buf, (0u32, PageKind::Kv, vec![i]));
        }
        assert_eq!(buf.len(), MAX_BUFFERED_EVENTS);
        assert_eq!(
            buf.front().unwrap().2,
            vec![1000 - MAX_BUFFERED_EVENTS as u32]
        );
        assert_eq!(buf.back().unwrap().2, vec![999]);
    }

    /// Regression test: solo (`P = 1`) `ShardGroup` must emit `"shard serving live tallies"`
    /// both on explicit request (`log_live_tallies`) and on normal drop, reading fresh live
    /// counters from local shards so `P = 1` serving gates can never pass vacuously.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn solo_shard_group_emits_serving_live_tallies_on_request_and_drop() {
        use engine::live::{Live, Tally};

        struct LiveBackend(Live);
        impl engine::wire::Backend for LiveBackend {
            fn kind(&self) -> &str {
                "cuda"
            }
            fn live(&self) -> Live {
                self.0.clone()
            }
            fn open(&mut self, _: ShardLoadPlan) -> Result<ShardFacts> {
                Err(Error::unsupported("cuda", "open"))
            }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                Ok(engine::wire::ApplyAck {
                    results: vec![ApplyResult::Unit; m.len()],
                })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                Ok(FrameAck {
                    frame_id: p.frame_id,
                    steps: vec![FireTicket::default(); p.steps.len()],
                    refused: Vec::new(),
                    live_tallies: Vec::new(),
                })
            }
            fn set_event_sink(&mut self, _: engine::wire::EventSink) {}
        }

        #[derive(Default)]
        struct FieldCapture(BTreeMap<String, String>);
        impl tracing::field::Visit for FieldCapture {
            fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                self.0.insert(field.name().to_string(), value.to_string());
            }
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0
                    .insert(field.name().to_string(), format!("{value:?}"));
            }
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                self.0.insert(field.name().to_string(), value.to_string());
            }
        }

        struct CaptureSubscriber(Arc<Mutex<Vec<BTreeMap<String, String>>>>);
        impl tracing::Subscriber for CaptureSubscriber {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                let mut cap = FieldCapture::default();
                event.record(&mut cap);
                if cap
                    .0
                    .get("message")
                    .is_some_and(|m| m.contains("shard serving live tallies"))
                {
                    self.0.lock().unwrap().push(cap.0);
                }
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        let _trace_guard = tally_trace_test_lock();
        let live = Live::armed();
        live.tally(Tally::FiresFolds, 7);
        live.tally(Tally::Eager, 2);
        live.tally(Tally::Unrecorded, 1);

        let captured = Arc::new(Mutex::new(Vec::new()));
        let sub = CaptureSubscriber(Arc::clone(&captured));
        tracing::subscriber::with_default(sub, || {
            tracing::callsite::rebuild_interest_cache();
            let group = ShardGroup::solo(Shard::local(Box::new(LiveBackend(live.clone()))));
            let snap = group.log_live_tallies().unwrap();
            assert_eq!(snap.len(), 1);
            assert_eq!(snap[&0].0, "cuda");
            // Increment live counters again before Drop to confirm Local reads fresh atomics.
            live.tally(Tally::FiresFolds, 5);
            drop(group);
        });

        let events = captured.lock().unwrap();
        assert_eq!(
            events.len(),
            2,
            "expected one tally event on request and one on drop: {events:?}"
        );
        assert_eq!(events[0].get("shard_id").map(String::as_str), Some("0"));
        assert_eq!(events[0].get("fires_folds").map(String::as_str), Some("7"));
        assert_eq!(events[0].get("eager").map(String::as_str), Some("2"));
        assert_eq!(events[0].get("unrecorded").map(String::as_str), Some("1"));
        assert_eq!(events[1].get("fires_folds").map(String::as_str), Some("12"));
        assert_eq!(events[1].get("eager").map(String::as_str), Some("2"));
        assert_eq!(events[1].get("unrecorded").map(String::as_str), Some("1"));
    }

    /// Regression test: `fires_folds` must be counted exactly once per executed
    /// step across every shard (`1:1`), whether the Eta-owner shard is local or
    /// remote/loopback, in solo, PP=2, and TP=2 topologies.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fires_folds_tallies_are_1_to_1_for_local_and_remote_eta_owners() {
        let _trace_guard = tally_trace_test_lock();
        use crate::ShardCore;
        use comm::CommConfig;
        use engine::driver::{DeviceDriver, DriverLoaded};
        use engine::fire::{FireTicket, FrameId, FrameSubmission, FrameTicket, Step};
        use engine::live::{Live, Tally};
        use engine::load::{LoadFacts, Loaded};
        use engine::program::ReadoutFacts;
        use engine::wire::{
            ChannelHoldPolicy, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
            StageAssignment,
        };

        struct CountingDriver {
            live: Live,
        }
        impl CountingDriver {
            fn new() -> Self {
                Self {
                    live: Live::armed(),
                }
            }
        }
        impl DeviceDriver for CountingDriver {
            fn kind(&self) -> &'static str {
                "cpu"
            }
            fn live(&self) -> Live {
                self.live.clone()
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Ok(DriverLoaded {
                    loaded: Loaded {
                        facts: LoadFacts::default(),
                        caps: crate::tests::test_caps(),
                    },
                    device_facts: None,
                    readout_facts: ReadoutFacts::default(),
                    fire_ceiling: None,
                    tap_groups: None,
                    cover_fingerprint: None,
                    kernel_consensus_digest: None,
                    committed_covers: &[],
                    skips_measuring: true,
                    measured_at_load: Vec::new(),
                    has_completion: false,
                    asynchronous: false,
                    disk_kv_tier: false,
                    supports_pool: false,
                    supports_tiers: false,
                    supports_programs: false,
                    supports_channels: false,
                    channel_hold_policy: ChannelHoldPolicy::None,
                    supports_peers: false,
                    supports_taps: false,
                    initial_chunk_table: None,
                })
            }
            fn submit(
                &mut self,
                frame_id: FrameId,
                frame: &FrameSubmission,
            ) -> Result<FrameTicket> {
                Ok(FrameTicket {
                    id: frame_id,
                    steps: vec![FireTicket::default(); frame.steps.len()],
                    refused: Vec::new(),
                })
            }
        }

        let dummy_req = || engine::load::LoadRequest {
            trace: poem_ir::Trace {
                name: "tiny".to_string(),
                platform: poem_ir::Platform::Cuda,
                params: Vec::new(),
                caches: Vec::new(),
                banks: Vec::new(),
                ragged_axes: Vec::new(),
                cover_hints: Vec::new(),
                covers: Vec::new(),
                values: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                drafter: None,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
            },
            checkpoint: engine::load::Checkpoint::Path(std::path::PathBuf::from("/dev/null")),
            budgets: engine::load::Budgets::default(),
            residency: engine::load::Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: engine::StepRules::default(),
        };
        let get_folds = |snap: &BTreeMap<u32, ShardLiveSnapshot>, sid: u32| -> u64 {
            snap[&sid]
                .1
                .iter()
                .find(|(k, _)| k == "fires_folds")
                .map_or(0, |(_, v)| *v)
        };
        const FIRES: u64 = 5;
        let fold_step = || Step {
            shape: Some(engine::FireShape {
                id: 0,
                treatment: engine::Treatment::Folds,
            }),
            ..Step::default()
        };

        // 1. Solo local (`fire_local` path).
        {
            let mut shard = Shard::local(Box::new(ShardCore::new(Box::new(CountingDriver::new()))));
            let _ = shard.load(dummy_req()).expect("load solo");
            let mut group = ShardGroup::solo(shard);
            for _ in 0..FIRES {
                let mut t = group
                    .submit(&FrameSubmission {
                        steps: vec![fold_step()],
                    })
                    .expect("solo submit");
                group.settle_frame(&mut t).expect("solo settle");
            }
            let snap = group.per_shard_live().expect("solo tallies");
            assert_eq!(get_folds(&snap, 0), FIRES, "solo local fires_folds");
            assert_eq!(
                group.live().tallied(Tally::FiresFolds),
                FIRES,
                "solo live()"
            );
        }

        // 2. PP=2 across Local, Loopback, and real TLS Remote transports
        // (both local Eta-owner and remote Eta-owner).
        #[derive(Clone, Copy)]
        enum Kind {
            Local,
            Loopback,
            Remote,
        }
        let token = "fires-folds-1to1-test-token".to_string();
        for (label, s0_kind, s1_kind) in [
            ("pp2_loopback_stage0_local_eta", Kind::Loopback, Kind::Local),
            ("pp2_local_stage0_loopback_eta", Kind::Local, Kind::Loopback),
            ("pp2_remote_stage0_local_eta", Kind::Remote, Kind::Local),
            ("pp2_local_stage0_remote_eta", Kind::Local, Kind::Remote),
        ] {
            let mut tasks = Vec::new();
            let mut plans = BTreeMap::new();
            let mut shards = BTreeMap::new();
            for (stage, kind) in [(0u32, s0_kind), (1u32, s1_kind)] {
                plans.insert(
                    stage,
                    ShardLoadPlan {
                        handshake: ShardHandshake::default(),
                        coord: ShardCoord {
                            dp_rank: 0,
                            ep_rank: 0,
                            ep_size: 1,
                            pp_stage: stage,
                            pp_size: 2,
                            tp_rank: 0,
                            tp_size: 1,
                        },
                        request: dummy_req(),
                        comm: CommConfig::default(),
                        global_analysis: None,
                    },
                );
                let shard = match kind {
                    Kind::Local => {
                        Shard::local(Box::new(ShardCore::new(Box::new(CountingDriver::new()))))
                    }
                    Kind::Loopback => {
                        Shard::loopback(Box::new(ShardCore::new(Box::new(CountingDriver::new()))))
                    }
                    Kind::Remote => {
                        let (srv_io, cli_io) = tokio::io::duplex(256 * 1024);
                        let tok = token.clone();
                        let rt = crate::remote::remote_io_runtime().expect("remote io rt");
                        let handle = rt.spawn(crate::remote::serve_connected_shard(
                            srv_io,
                            format!("stage-{stage}"),
                            Box::new(
                                ShardCore::new(Box::new(CountingDriver::new()))
                                    .with_auth_token(tok),
                            ),
                            crate::remote::DEFAULT_ABORT_GRACE,
                            false,
                        ));
                        tasks.push(handle);
                        let client = crate::remote::RemoteClient::from_stream(
                            cli_io,
                            crate::remote::ConnectedShardMeta {
                                peer_label: format!("stage-{stage}"),
                                backend_kind: "cpu".into(),
                                data_port: None,
                                comm_advertise: Vec::new(),
                                fire_ceiling: None,
                            },
                        )
                        .expect("wrap duplex remote shard");
                        Shard::from_remote_client(client)
                    }
                };
                shards.insert(stage, shard);
            }
            let plan = ShardGroupPlan {
                replica_id: 0,
                mesh: MeshDims {
                    dp: 1,
                    ep: 1,
                    pp: 2,
                    tp: 1,
                },
                stages: vec![
                    StageAssignment {
                        pp_stage: 0,
                        tp_size: 1,
                        layer_start: 0,
                        layer_end: 1,
                        shard_ids: vec![0],
                        backend_kind: "cpu".into(),
                    },
                    StageAssignment {
                        pp_stage: 1,
                        tp_size: 1,
                        layer_start: 1,
                        layer_end: 2,
                        shard_ids: vec![1],
                        backend_kind: "cpu".into(),
                    },
                ],
                wave_depth: 2,
                comm: CommConfig::default(),
            };
            let mut group = ShardGroup::open(&plan, plans, shards).expect("open PP=2");
            for _ in 0..FIRES {
                let mut t = group
                    .submit(&FrameSubmission {
                        steps: vec![fold_step()],
                    })
                    .expect("pp submit");
                group.settle_frame(&mut t).expect("pp settle");
            }
            let snap = group.per_shard_live().expect("pp tallies");
            assert_eq!(get_folds(&snap, 0), FIRES, "{label} stage 0 fires_folds");
            assert_eq!(get_folds(&snap, 1), FIRES, "{label} stage 1 fires_folds");
            assert_eq!(
                group.live().tallied(Tally::FiresFolds),
                FIRES,
                "{label} group.live()"
            );
            drop(group);
            for task in tasks {
                task.abort();
            }
        }

        // 3. TP=2 with local Eta-owner (rank 0 local, rank 1 loopback).
        {
            let mut plans = BTreeMap::new();
            let mut shards = BTreeMap::new();
            for rank in 0u32..2 {
                plans.insert(
                    rank,
                    ShardLoadPlan {
                        handshake: ShardHandshake::default(),
                        coord: ShardCoord {
                            dp_rank: 0,
                            ep_rank: 0,
                            ep_size: 1,
                            pp_stage: 0,
                            pp_size: 1,
                            tp_rank: rank,
                            tp_size: 2,
                        },
                        request: dummy_req(),
                        comm: CommConfig::default(),
                        global_analysis: None,
                    },
                );
                let core = Box::new(ShardCore::new(Box::new(CountingDriver::new())));
                let shard = if rank == 0 {
                    Shard::local(core)
                } else {
                    Shard::loopback(core)
                };
                shards.insert(rank, shard);
            }
            let plan = ShardGroupPlan {
                replica_id: 0,
                mesh: MeshDims {
                    dp: 1,
                    ep: 1,
                    pp: 1,
                    tp: 2,
                },
                stages: vec![StageAssignment {
                    pp_stage: 0,
                    tp_size: 2,
                    layer_start: 0,
                    layer_end: 2,
                    shard_ids: vec![0, 1],
                    backend_kind: "cpu".into(),
                }],
                wave_depth: 1,
                comm: CommConfig::default(),
            };
            let mut group = ShardGroup::open(&plan, plans, shards).expect("open TP=2");
            for _ in 0..FIRES {
                let mut t = group
                    .submit(&FrameSubmission {
                        steps: vec![fold_step()],
                    })
                    .expect("tp submit");
                group.settle_frame(&mut t).expect("tp settle");
            }
            let snap = group.per_shard_live().expect("tp tallies");
            assert_eq!(get_folds(&snap, 0), FIRES, "tp2 rank 0 fires_folds");
            assert_eq!(get_folds(&snap, 1), FIRES, "tp2 rank 1 fires_folds");
            assert_eq!(
                group.live().tallied(Tally::FiresFolds),
                FIRES,
                "tp2 group.live()"
            );
        }
    }

    #[test]
    fn the_ranks_of_a_tensor_parallel_stage_are_lent_the_least_of_their_loans() {
        struct Lending {
            lent: u64,
            asked: Arc<Mutex<Vec<Option<u64>>>>,
        }
        impl engine::wire::Backend for Lending {
            fn kind(&self) -> &str {
                "cpu"
            }
            fn open(&mut self, _: ShardLoadPlan) -> Result<ShardFacts> {
                Ok(ShardFacts {
                    kind: "cpu".into(),
                    page_size: 16,
                    loaded: engine::load::Loaded {
                        caps: crate::tests::test_caps(),
                        facts: engine::load::LoadFacts::default(),
                    },
                    device_facts: None,
                    readout_facts: engine::program::ReadoutFacts::default(),
                    fire_ceiling: None,
                    tap_groups: None,
                    cover_fingerprint: None,
                    kernel_consensus_digest: None,
                    committed_covers: Vec::new(),
                    skips_measuring: true,
                    measured_at_load: Vec::new(),
                    asynchronous: false,
                    disk_kv_tier: false,
                    supports_programs: false,
                    supports_channels: false,
                    channel_hold_policy: engine::wire::ChannelHoldPolicy::None,
                    supports_peers: false,
                    supports_taps: false,
                    supports_vm_memory: false,
                    vm_swap_pages: 0,
                    vm_host_chunks: 0,
                    vm_disk_chunks: 0,
                    shard_layout: None,
                })
            }
            fn apply(&mut self, m: Vec<ShardMutation>) -> Result<engine::wire::ApplyAck> {
                let results = m
                    .into_iter()
                    .map(|m| match m {
                        ShardMutation::CapWeightLoan(cap) => {
                            self.asked.lock().unwrap().push(cap);
                            if let Some(cap) = cap {
                                self.lent = self.lent.min(cap);
                            }
                            ApplyResult::U64(self.lent)
                        }
                        _ => ApplyResult::Unit,
                    })
                    .collect();
                Ok(engine::wire::ApplyAck { results })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                Ok(FrameAck {
                    frame_id: p.frame_id,
                    steps: vec![FireTicket::default(); p.steps.len()],
                    refused: Vec::new(),
                    live_tallies: Vec::new(),
                })
            }
            fn set_event_sink(&mut self, _: engine::wire::EventSink) {}
        }
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 1,
                tp: 2,
            },
            wave_depth: 1,
            comm: comm::CommConfig::default(),
            stages: vec![StageAssignment {
                pp_stage: 0,
                tp_size: 2,
                layer_start: 0,
                layer_end: 2,
                shard_ids: vec![0, 1],
                backend_kind: "cpu".into(),
            }],
        };
        let load_plan = |tp_rank| ShardLoadPlan {
            handshake: engine::wire::ShardHandshake::default(),
            coord: ShardCoord {
                tp_rank,
                tp_size: 2,
                pp_size: 1,
                ..ShardCoord::default()
            },
            request: LoadRequest {
                trace: poem_ir::Trace {
                    name: "t".into(),
                    platform: poem_ir::Platform::Cuda,
                    params: vec![],
                    caches: vec![],
                    banks: vec![],
                    ragged_axes: vec![],
                    cover_hints: vec![],
                    covers: vec![],
                    values: vec![],
                    nodes: vec![],
                    outputs: vec![],
                    drafter: None,
                    facts: poem_ir::Facts::default(),
                    inputs: vec![],
                },
                checkpoint: engine::load::Checkpoint::None,
                budgets: engine::load::Budgets::default(),
                residency: engine::load::Residency::default(),
                ordinal: 0,
                frames_in_flight: 1,
                steps: engine::StepRules::default(),
            },
            comm: comm::CommConfig::default(),
            global_analysis: None,
        };
        let (big, small) = (
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        ShardGroup::open(
            &plan,
            BTreeMap::from([(0, load_plan(0)), (1, load_plan(1))]),
            BTreeMap::from([
                (
                    0,
                    Shard::local(Box::new(Lending {
                        lent: 58 << 30,
                        asked: Arc::clone(&big),
                    })),
                ),
                (
                    1,
                    Shard::local(Box::new(Lending {
                        lent: 31 << 30,
                        asked: Arc::clone(&small),
                    })),
                ),
            ]),
        )
        .unwrap();
        assert_eq!(*big.lock().unwrap(), vec![None, Some(31 << 30)]);
        assert_eq!(
            *small.lock().unwrap(),
            vec![None],
            "the least is left as it is"
        );
    }

    #[test]
    fn kernel_consensus_digest_mismatch_refuses_open_listing_per_rank_digests() {
        use engine::driver::{DeviceDriver, DriverLoaded};
        use engine::fire::{FrameId, FrameSubmission, FrameTicket};
        use engine::load::{LoadFacts, Loaded};
        use engine::program::ReadoutFacts;
        use engine::wire::ChannelHoldPolicy;

        struct DigestDriver {
            digest: Option<[u8; 32]>,
        }
        impl DeviceDriver for DigestDriver {
            fn kind(&self) -> &'static str {
                "cuda"
            }
            fn kernel_consensus_digest(&self) -> Option<[u8; 32]> {
                self.digest
            }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<DriverLoaded> {
                Ok(DriverLoaded {
                    loaded: Loaded {
                        facts: LoadFacts::default(),
                        caps: crate::tests::test_caps(),
                    },
                    device_facts: None,
                    readout_facts: ReadoutFacts::default(),
                    fire_ceiling: None,
                    tap_groups: None,
                    cover_fingerprint: None,
                    kernel_consensus_digest: self.digest,
                    committed_covers: &[],
                    skips_measuring: true,
                    measured_at_load: Vec::new(),
                    has_completion: false,
                    asynchronous: false,
                    disk_kv_tier: false,
                    supports_pool: false,
                    supports_tiers: false,
                    supports_programs: false,
                    supports_channels: false,
                    channel_hold_policy: ChannelHoldPolicy::None,
                    supports_peers: false,
                    supports_taps: false,
                    initial_chunk_table: None,
                })
            }
            fn submit(
                &mut self,
                frame_id: FrameId,
                frame: &FrameSubmission,
            ) -> Result<FrameTicket> {
                Ok(FrameTicket {
                    id: frame_id,
                    steps: vec![engine::fire::FireTicket::default(); frame.steps.len()],
                    refused: Vec::new(),
                })
            }
        }

        let dummy_req = || engine::load::LoadRequest {
            trace: poem_ir::Trace {
                name: "consensus-test".to_string(),
                platform: poem_ir::Platform::Cuda,
                params: Vec::new(),
                caches: Vec::new(),
                banks: Vec::new(),
                ragged_axes: Vec::new(),
                cover_hints: Vec::new(),
                covers: Vec::new(),
                values: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                drafter: None,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
            },
            checkpoint: engine::load::Checkpoint::None,
            budgets: engine::load::Budgets::default(),
            residency: engine::load::Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: engine::StepRules::default(),
        };
        let make_plan = |tp_rank: u32| ShardLoadPlan {
            handshake: engine::wire::ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 0,
                pp_size: 1,
                tp_rank,
                tp_size: 2,
            },
            request: dummy_req(),
            comm: comm::CommConfig::default(),
            global_analysis: None,
        };
        let group_plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                pp: 1,
                tp: 2,
                ep: 1,
            },
            stages: vec![StageAssignment {
                pp_stage: 0,
                tp_size: 2,
                layer_start: 0,
                layer_end: 2,
                shard_ids: vec![0, 1],
                backend_kind: "cuda".into(),
            }],
            wave_depth: 1,
            comm: comm::CommConfig::default(),
        };

        // 1. Matching digests succeed.
        let mut shards = BTreeMap::new();
        shards.insert(
            0,
            Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                digest: Some([0xaa; 32]),
            }))),
        );
        shards.insert(
            1,
            Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                digest: Some([0xaa; 32]),
            }))),
        );
        let plans = BTreeMap::from([(0, make_plan(0)), (1, make_plan(1))]);
        assert!(ShardGroup::open(&group_plan, plans, shards).is_ok());

        // 2. Mismatched digests refuse with an error listing both ranks' hex digests.
        let mut shards = BTreeMap::new();
        shards.insert(
            0,
            Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                digest: Some([0x11; 32]),
            }))),
        );
        shards.insert(
            1,
            Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                digest: Some([0x22; 32]),
            }))),
        );
        let plans = BTreeMap::from([(0, make_plan(0)), (1, make_plan(1))]);
        let err = match ShardGroup::open(&group_plan, plans, shards) {
            Ok(_) => panic!("mismatched kernel_consensus_digest must refuse open"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(msg.contains("kernel_consensus_digest mismatch"), "{msg}");
        assert!(msg.contains("shard 0") && msg.contains("11111111"), "{msg}");
        assert!(msg.contains("shard 1") && msg.contains("22222222"), "{msg}");

        // 3. Mixed Some vs None refuses with an error naming both ranks (in either order).
        for (d0, d1) in [(Some([0x33; 32]), None), (None, Some([0x33; 32]))] {
            let mut shards = BTreeMap::new();
            shards.insert(
                0,
                Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                    digest: d0,
                }))),
            );
            shards.insert(
                1,
                Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                    digest: d1,
                }))),
            );
            let plans = BTreeMap::from([(0, make_plan(0)), (1, make_plan(1))]);
            let err = match ShardGroup::open(&group_plan, plans, shards) {
                Ok(_) => panic!("mixed Some vs None kernel_consensus_digest must refuse open"),
                Err(err) => err,
            };
            let msg = err.to_string();
            assert!(msg.contains("mixed presence"), "{msg}");
            assert!(msg.contains("shard 0"), "{msg}");
            assert!(msg.contains("shard 1"), "{msg}");
            assert!(msg.contains("33333333") && msg.contains("<none>"), "{msg}");
        }

        // 4. All-None (e.g. non-cataloged backend like CPU) is allowed and warns once per kind.
        let mut shards = BTreeMap::new();
        shards.insert(
            0,
            Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                digest: None,
            }))),
        );
        shards.insert(
            1,
            Shard::local(Box::new(crate::core::ShardCore::new(DigestDriver {
                digest: None,
            }))),
        );
        let plans = BTreeMap::from([(0, make_plan(0)), (1, make_plan(1))]);
        assert!(ShardGroup::open(&group_plan, plans, shards).is_ok());

        // Verify the warn-once helper triggers exactly once for an uncataloged kind.
        assert!(warn_once_no_kernel_catalog("cpu_test_warn_once", 2));
        assert!(!warn_once_no_kernel_catalog("cpu_test_warn_once", 2));
    }
}
