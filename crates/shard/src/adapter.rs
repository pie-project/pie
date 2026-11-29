//! Adapts any legacy [`engine::Engine`] implementation behind the shard-internal
//! [`engine::wire::Backend`] trait for Phase 0a vertical-spike validation.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use engine::channel::{ChannelId, HostMirror, MirrorMemory};
use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission, FrameTicket};
use engine::program::InstanceId;
use engine::wire::{
    ApplyAck, ApplyResult, Backend, EventSink, FrameAck, FramePacket, ShardEvent, ShardFacts,
    ShardLoadPlan, ShardMutation, StepControl,
};
use engine::{Engine, StepDone, StepOutcome};
use eta_ir::container::HostRole;

const HEAD_WORD: usize = 0;
const TAIL_WORD: usize = 1;

fn load_mirror_cell(memory: &dyn MirrorMemory, offset: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let bytes = memory.cells();
    let words = memory.cell_words();
    for (idx, dst) in out.iter_mut().enumerate() {
        let at = offset + idx;
        *dst = match bytes.get(at) {
            Some(b) => b.load(Ordering::Relaxed),
            None => words[at / 8].load(Ordering::Relaxed).to_ne_bytes()[at % 8],
        };
    }
    out
}

/// Tracks open host-reader `HostMirror` rings so `EngineBackendAdapter` can
/// atomically drain completed channel cells into `ShardEvent::StepSettled`
/// on wire/loopback transports without touching the backend lock.
#[derive(Default)]
struct MirrorRegistry {
    enabled: bool,
    channels: HashMap<ChannelId, (HostRole, Option<HostMirror>)>,
    instances: HashMap<InstanceId, Vec<ChannelId>>,
}

impl MirrorRegistry {
    fn drain_outbound(&self) -> (Vec<(InstanceId, u32, Vec<u8>)>, bool) {
        if !self.enabled {
            return (Vec::new(), false);
        }
        let mut cells = Vec::new();
        let mut all_mirrored = true;
        let mut mirrored_readers = 0usize;
        for (&instance, ch_ids) in &self.instances {
            for (dense, ch_id) in ch_ids.iter().enumerate() {
                let Some((role, mirror)) = self.channels.get(ch_id) else {
                    all_mirrored = false;
                    continue;
                };
                if *role != HostRole::Reader {
                    continue;
                }
                let Some(mirror) = mirror else {
                    all_mirrored = false;
                    continue;
                };
                let words = mirror.memory.words();
                if words.len() < 2 {
                    all_mirrored = false;
                    continue;
                }
                mirrored_readers += 1;
                let cap1 = u64::from(mirror.capacity).saturating_add(1);
                let cell_bytes = mirror.cell_bytes as usize;
                let mut head = words[HEAD_WORD].load(Ordering::Acquire);
                let tail = words[TAIL_WORD].load(Ordering::Acquire);
                while head < tail {
                    let offset = ((head % cap1) * cell_bytes as u64) as usize;
                    let cell = load_mirror_cell(&*mirror.memory, offset, cell_bytes);
                    head += 1;
                    words[HEAD_WORD].store(head, Ordering::Release);
                    cells.push((instance, dense as u32, cell));
                }
            }
        }
        // Only claim all outbound cells were drained when at least one host-reader
        // mirror was actually observed and every instance channel was mirrored.
        // Backends without HostMirror (e.g. Metal private channels) must fall back
        // to `TakeChannel` over the shard transport.
        (cells, all_mirrored && mirrored_readers > 0)
    }
}

/// Shared mapping between client-assigned `FrameId`s (for async FIFO pipelined
/// `Fire` and sync engines that invoke `Completion::on_complete`) and the
/// underlying engine's own `FrameId`s.
#[derive(Default)]
struct FrameIdMap {
    /// Queued `(client_frame_id, step_count, track_sync_emitted)` pushed strictly BEFORE `inner.submit`.
    pending_submit: VecDeque<(FrameId, u32, bool)>,
    /// Active `engine_frame_id -> (client_frame_id, step_count, track_sync_emitted)`.
    engine_to_client: BTreeMap<FrameId, (FrameId, u32, bool)>,
    /// Count of `StepSettled` events already emitted by `on_complete` for a
    /// synchronous frame so `fire()` does not emit duplicates.
    emitted_sync_steps: BTreeMap<FrameId, u32>,
}

impl FrameIdMap {
    fn resolve(&mut self, engine_frame: FrameId, step: u32) -> FrameId {
        if let Some(&(client_frame, steps, track)) = self.engine_to_client.get(&engine_frame) {
            if step.saturating_add(1) >= steps {
                self.engine_to_client.remove(&engine_frame);
            }
            if track {
                *self.emitted_sync_steps.entry(client_frame).or_insert(0) += 1;
            }
            return client_frame;
        }
        if let Some((client_frame, steps, track)) = self.pending_submit.pop_front() {
            if step.saturating_add(1) < steps {
                self.engine_to_client
                    .insert(engine_frame, (client_frame, steps, track));
            }
            if track {
                *self.emitted_sync_steps.entry(client_frame).or_insert(0) += 1;
            }
            return client_frame;
        }
        engine_frame
    }

    fn finish_sync_frame(&mut self, client_frame: FrameId) -> u32 {
        self.pending_submit.retain(|(cf, _, _)| *cf != client_frame);
        self.engine_to_client
            .retain(|_, (cf, _, _)| *cf != client_frame);
        self.emitted_sync_steps.remove(&client_frame).unwrap_or(0)
    }
}

/// Wraps an [`engine::Engine`] inside [`Backend`], capturing `StepControl` per
/// `WaveSlot`, validating wire handshakes, and forwarding `ShardEvent` pushes.
pub struct EngineBackendAdapter {
    inner: Box<dyn Engine>,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    frame_map: Arc<Mutex<FrameIdMap>>,
    mirrors: Arc<Mutex<MirrorRegistry>>,
    /// Bounded ring of recent async `FrameTicket`s keyed by client `FrameId`
    /// so explicit `SettleFrame` calls in sync test harnesses retrieve readouts
    /// while long-running async `pie serve` never leaks tickets.
    pending_tickets: VecDeque<(FrameId, FrameTicket)>,
    /// Last `StepControl` staged per `WaveSlot` (`0..W`).
    wave_controls: BTreeMap<u32, StepControl>,
    /// Autonomous Phase 0b physical pool controller (`VmPool`).
    vm_pool: crate::vm_pool::VmPool,
    /// Optional local shared secret passed to host-bridged `comm` channels.
    auth_token: Option<String>,
    /// Optional local checkpoint path override (used when a heterogeneous remote
    /// shard loads a backend-specific `.zt` artifact matching its own device).
    checkpoint_override: Option<std::path::PathBuf>,
    /// True when opened as part of a multi-shard `PP x TP` replica.
    multi_shard: bool,
    /// Per-shard stated step shapes returned by `inner.load` (used to map
    /// `step.shape = None` to this shard's smallest covering recorded rung).
    stated_steps: engine::StatedSteps,
    /// Canonical per-shard layout computed at `Open` for direct `Shard -> Pool -> Shard` P/D.
    shard_layout: Option<state::ShardLayout>,
    asynchronous: bool,
    has_completion: bool,
    page_size: u32,
}

const MAX_PENDING_TICKETS: usize = 64;

impl EngineBackendAdapter {
    pub fn new<E: Engine + 'static>(inner: E) -> Self {
        Self::from_box(Box::new(inner))
    }

    pub fn from_box(inner: Box<dyn Engine>) -> Self {
        Self {
            inner,
            sink: Arc::new(Mutex::new(None)),
            events: Arc::new(Mutex::new(Vec::new())),
            frame_map: Arc::new(Mutex::new(FrameIdMap::default())),
            mirrors: Arc::new(Mutex::new(MirrorRegistry::default())),
            pending_tickets: VecDeque::new(),
            wave_controls: BTreeMap::new(),
            vm_pool: crate::vm_pool::VmPool::new(),
            auth_token: None,
            checkpoint_override: None,
            multi_shard: false,
            stated_steps: engine::StatedSteps::default(),
            shard_layout: None,
            asynchronous: false,
            has_completion: false,
            page_size: 16,
        }
    }

    /// Supplies the local shared secret used to authenticate host-bridged `comm`
    /// channels (secret material never rides wire JSON).
    #[must_use]
    pub fn with_auth_token(mut self, token: String) -> Self {
        self.auth_token = Some(token);
        self
    }

    /// Overrides the checkpoint path in [`ShardLoadPlan::request`] with a local
    /// artifact path tailored to this shard's backend.
    #[must_use]
    pub fn with_checkpoint_override(mut self, path: std::path::PathBuf) -> Self {
        self.checkpoint_override = Some(path);
        self
    }

    pub fn into_inner(self) -> Box<dyn Engine> {
        self.inner
    }

    pub fn inner(&self) -> &dyn Engine {
        self.inner.as_ref()
    }

    pub fn inner_mut(&mut self) -> &mut dyn Engine {
        self.inner.as_mut()
    }

    /// Returns the most recent [`StepControl`] staged on `wave_slot`.
    #[must_use]
    pub fn last_control(&self, wave_slot: u32) -> Option<&StepControl> {
        self.wave_controls.get(&wave_slot)
    }

    fn emit(&self, event: ShardEvent) {
        if let Some(sink) = self.sink.lock().unwrap().as_ref().cloned() {
            sink(event);
        } else {
            self.events.lock().unwrap().push(event);
        }
    }

    fn install_sinks(&mut self) {
        let sink = Arc::clone(&self.sink);
        let events = Arc::clone(&self.events);
        let frame_map = Arc::clone(&self.frame_map);
        let mirrors = Arc::clone(&self.mirrors);
        if let Some(completion) = self.inner.completion() {
            let sink = Arc::clone(&sink);
            let events = Arc::clone(&events);
            completion.on_complete(Arc::new(move |mut done: StepDone, outcome: StepOutcome| {
                let client_frame = frame_map.lock().unwrap().resolve(done.frame, done.step);
                done.frame = client_frame;
                let (outbound_cells, outbound_drained) = mirrors.lock().unwrap().drain_outbound();
                let ev = ShardEvent::StepSettled {
                    done,
                    outcome,
                    outbound_cells,
                    outbound_drained,
                };
                if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
                    cb(ev);
                } else {
                    events.lock().unwrap().push(ev);
                }
            }));
        }
        if let Some(taps) = self.inner.taps() {
            let sink = Arc::clone(&sink);
            let events = Arc::clone(&events);
            taps.subscribe(Arc::new(move |tapped| {
                let ev = ShardEvent::Tapped(tapped);
                if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
                    cb(ev);
                } else {
                    events.lock().unwrap().push(ev);
                }
            }));
        }
        if let Some(tiers) = self.inner.tiers() {
            let sink = Arc::clone(&sink);
            let events = Arc::clone(&events);
            tiers.on_landed(Arc::new(move |token, landing| {
                let ev = ShardEvent::CopyLanded { token, landing };
                if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
                    cb(ev);
                } else {
                    events.lock().unwrap().push(ev);
                }
            }));
        }
    }

    fn take_pending_ticket(&mut self, frame_id: FrameId) -> Option<FrameTicket> {
        let pos = self
            .pending_tickets
            .iter()
            .position(|(id, _)| *id == frame_id)?;
        self.pending_tickets.remove(pos).map(|(_, t)| t)
    }

    fn apply_one(&mut self, mutation: ShardMutation) -> Result<ApplyResult> {
        self.inner.bind_thread()?;
        let kind = self.inner.kind();
        match mutation {
            ShardMutation::RegisterProgram(reg) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "register_program"))?;
                Ok(ApplyResult::ProgramId(programs.register(&reg)?))
            }
            ShardMutation::PrewarmPrograms(regs) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "prewarm_programs"))?;
                programs.prewarm(&regs)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::CloseProgram(id) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "close_program"))?;
                programs.close_program(id)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ProgramFacts(id) => {
                if self.vm_pool.is_initialized() {
                    return Ok(ApplyResult::ProgramFacts(engine::ProgramFacts::default()));
                }
                let programs = self
                    .inner
                    .programs_ref()
                    .ok_or_else(|| Error::unsupported(kind, "program_facts"))?;
                Ok(ApplyResult::ProgramFacts(programs.facts(id)?))
            }
            ShardMutation::AdapterKey(binding) => {
                let programs = self
                    .inner
                    .programs_ref()
                    .ok_or_else(|| Error::unsupported(kind, "adapter_key"))?;
                Ok(ApplyResult::OptU128(programs.adapter_key(&binding)?))
            }
            ShardMutation::FireFacts { program, extents } => {
                let programs = self
                    .inner
                    .programs_ref()
                    .ok_or_else(|| Error::unsupported(kind, "fire_facts"))?;
                Ok(ApplyResult::FireFacts(
                    programs.fire_facts(program, &extents)?,
                ))
            }
            ShardMutation::GuestState {
                program,
                extents,
                geometry,
            } => {
                if self.vm_pool.is_initialized() {
                    return Ok(ApplyResult::GuestState(engine::GuestState::default()));
                }
                let programs = self
                    .inner
                    .programs_ref()
                    .ok_or_else(|| Error::unsupported(kind, "guest_state"))?;
                Ok(ApplyResult::GuestState(
                    programs.guest_state(program, &extents, geometry)?,
                ))
            }
            ShardMutation::StandingAfter(binding) => {
                let programs = self
                    .inner
                    .programs_ref()
                    .ok_or_else(|| Error::unsupported(kind, "standing_after"))?;
                Ok(ApplyResult::U64(programs.standing_after(&binding)?))
            }
            ShardMutation::RebindSlots(rebind) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "rebind_slots"))?;
                programs.rebind(rebind)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::BindInstance(mut binding) => {
                let mut vm_events = Vec::new();
                let guard =
                    self.vm_pool
                        .prepare_instance(self.inner.as_mut(), &mut binding, &mut vm_events)?;
                for ev in vm_events {
                    self.emit(ev);
                }
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "bind_instance"))?;
                let bound = match programs.bind(&binding) {
                    Ok(bound) => bound,
                    Err(err) => {
                        self.vm_pool.release_instance_guard(guard);
                        return Err(err);
                    }
                };
                self.vm_pool.track_instance(bound.id, guard);
                if !binding.channels.is_empty() {
                    self.mirrors
                        .lock()
                        .unwrap()
                        .instances
                        .insert(bound.id, binding.channels);
                }
                Ok(ApplyResult::BoundInstance(bound))
            }
            ShardMutation::CloseInstance(id) => {
                self.mirrors.lock().unwrap().instances.remove(&id);
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "close_instance"))?;
                let freed = programs.close(id)?;
                self.vm_pool.release_instance(id);
                Ok(ApplyResult::U64(freed))
            }
            ShardMutation::BeamList { instance, beam } => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "beam_list"))?;
                Ok(ApplyResult::U32Vec(programs.beam_list(instance, beam)?))
            }
            ShardMutation::RegisterAdapter(reg) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "register_adapter"))?;
                programs.adapter(&reg)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ChannelHolds(reg) => {
                let holds = self
                    .inner
                    .channels_ref()
                    .is_some_and(|channels| channels.holds(&reg));
                Ok(ApplyResult::Bool(holds))
            }
            ShardMutation::RingFacts(reg) => {
                if self.vm_pool.is_initialized() {
                    return Ok(ApplyResult::RingFacts(None));
                }
                let channels = self
                    .inner
                    .channels_ref()
                    .ok_or_else(|| Error::unsupported(kind, "ring_facts"))?;
                Ok(ApplyResult::RingFacts(channels.ring_facts(&reg)?))
            }
            ShardMutation::OpenChannel(mut reg) => {
                let mut vm_events = Vec::new();
                let owned_slots =
                    self.vm_pool
                        .prepare_channel(self.inner.as_mut(), &mut reg, &mut vm_events)?;
                for ev in vm_events {
                    self.emit(ev);
                }
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "register_channel"))?;
                let registered = match channels.open(&reg) {
                    Ok(registered) => registered,
                    Err(err) => {
                        self.vm_pool.release_untracked_channel_slots(owned_slots);
                        return Err(err);
                    }
                };
                self.vm_pool.track_channel(registered.id, owned_slots);
                self.mirrors
                    .lock()
                    .unwrap()
                    .channels
                    .insert(registered.id, (reg.host_role, registered.mirror.clone()));
                Ok(ApplyResult::RegisteredChannel(registered))
            }
            ShardMutation::CloseChannel(id) => {
                self.mirrors.lock().unwrap().channels.remove(&id);
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "close_channel"))?;
                channels.close(id)?;
                self.vm_pool.release_channel(id);
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PublishChannel {
                instance,
                channel,
                cell,
            } => {
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "publish_channel"))?;
                Ok(ApplyResult::Bool(
                    channels.publish(instance, channel, &cell)?,
                ))
            }
            ShardMutation::TakeChannel { instance, channel } => {
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "take_channel"))?;
                Ok(ApplyResult::OptBytes(channels.take(instance, channel)?))
            }
            ShardMutation::CommitSegments(segments) => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "commit_segments"))?;
                pool.commit(segments)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ReleaseSegments(segments) => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "release_segments"))?;
                pool.release(segments)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::CommitSpan(segments) => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "commit_span"))?;
                pool.commit_span(segments)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ReleaseSpan(segments) => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "release_span"))?;
                pool.release_span(segments)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::SetRung { from, to } => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "set_rung"))?;
                pool.set_rung(from, to)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::Evacuate(evacuation) => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "evacuate"))?;
                pool.evacuate(&evacuation)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ChunkTable => {
                let pool = self
                    .inner
                    .pool()
                    .ok_or_else(|| Error::unsupported(kind, "chunk_table"))?;
                Ok(ApplyResult::ChunkTable(pool.chunk_table()?))
            }
            ShardMutation::SetWeightResidency(residency) => {
                let weights = self
                    .inner
                    .weights()
                    .ok_or_else(|| Error::unsupported(kind, "weight_residency"))?;
                Ok(ApplyResult::U64(weights.set_residency(&residency)?))
            }
            ShardMutation::WeightUses => {
                let weights = self
                    .inner
                    .weights()
                    .ok_or_else(|| Error::unsupported(kind, "weight_uses"))?;
                Ok(ApplyResult::WeightUses(weights.uses()?))
            }
            ShardMutation::ReloadWeights(reload) => {
                let weights = self
                    .inner
                    .weights()
                    .ok_or_else(|| Error::unsupported(kind, "reload_weights"))?;
                Ok(ApplyResult::Reloaded(weights.reload(&reload)?))
            }
            ShardMutation::CopySlots(copy) => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "copy_slots"))?;
                tiers.copy(&copy)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::CopySlotsLanding { copy, token } => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "copy_slots"))?;
                Ok(ApplyResult::Bool(tiers.copy_landing(&copy, token)?))
            }
            ShardMutation::SettleTiers => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "settle_tiers"))?;
                tiers.settle()?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ReadTierSlots(slots) => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "read_tier_slots"))?;
                Ok(ApplyResult::Bytes(tiers.read(&slots)?))
            }
            ShardMutation::WriteTierSlots { slots, bytes } => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "write_tier_slots"))?;
                tiers.write(&slots, &bytes)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::CopyKv(copy) => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "copy_kv"))?;
                tiers.copy_kv(&copy)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::CopyState(copy) => {
                let tiers = self
                    .inner
                    .tiers()
                    .ok_or_else(|| Error::unsupported(kind, "copy_state"))?;
                tiers.copy_state(&copy)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ReadPeerKv(slots) => {
                let peers = self
                    .inner
                    .peers()
                    .ok_or_else(|| Error::unsupported(kind, "read_host_kv"))?;
                Ok(ApplyResult::Bytes(peers.read(&slots)?))
            }
            ShardMutation::WritePeerKv { slots, bytes } => {
                let peers = self
                    .inner
                    .peers()
                    .ok_or_else(|| Error::unsupported(kind, "write_host_kv"))?;
                peers.write(&slots, &bytes)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ExportKvToPool {
                pool_addr,
                logical_keys,
                pages,
            } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let layout = self.shard_layout.clone().ok_or_else(|| {
                        Error::Invalid("ExportKvToPool before Open (missing shard_layout)".into())
                    })?;
                    let phys_pages: Vec<u32> = if self.vm_pool.is_active() {
                        pages
                            .iter()
                            .map(|&p| self.vm_pool.translate_kv_page(p))
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        pages
                    };
                    let peers = self
                        .inner
                        .peers()
                        .ok_or_else(|| Error::unsupported(kind, "export_kv_to_pool"))?;
                    let data = peers.read_device_kv_bytes(&phys_pages)?;
                    let transferred = transport::reshard::push_shard_to_pool_sync(
                        &pool_addr,
                        &layout,
                        &logical_keys,
                        data,
                    )
                    .map_err(Error::Device)?;
                    Ok(ApplyResult::KvExported {
                        bytes_transferred: transferred,
                        layout: Box::new(layout),
                    })
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (pool_addr, logical_keys, pages);
                    Err(Error::unsupported(kind, "export_kv_to_pool"))
                }
            }
            ShardMutation::ImportKvFromPool {
                pool_addr,
                src_layouts,
                logical_keys,
                local_pages,
            } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let layout = self.shard_layout.clone().ok_or_else(|| {
                        Error::Invalid("ImportKvFromPool before Open (missing shard_layout)".into())
                    })?;
                    let phys_pages: Vec<u32> = if self.vm_pool.is_active() {
                        local_pages
                            .iter()
                            .map(|&p| self.vm_pool.translate_kv_page(p))
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        local_pages
                    };
                    let (buf, transferred) = transport::reshard::fetch_resharded_from_pool_sync(
                        &pool_addr,
                        &src_layouts,
                        &layout,
                        &logical_keys,
                    )
                    .map_err(Error::Device)?;
                    let peers = self
                        .inner
                        .peers()
                        .ok_or_else(|| Error::unsupported(kind, "import_kv_from_pool"))?;
                    peers.write_device_kv_bytes(&phys_pages, &buf)?;
                    Ok(ApplyResult::KvImported {
                        bytes_transferred: transferred,
                    })
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (pool_addr, src_layouts, logical_keys, local_pages);
                    Err(Error::unsupported(kind, "import_kv_from_pool"))
                }
            }
            ShardMutation::ExpectFire(step) => {
                if let Some(completion) = self.inner.completion() {
                    completion.expect_fire(&step);
                }
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PublishLanded => {
                if let Some(completion) = self.inner.completion() {
                    completion.publish_landed()?;
                }
                Ok(ApplyResult::Unit)
            }
            ShardMutation::SettleFrame(frame_id) => {
                if let Some(mut ticket) = self.take_pending_ticket(frame_id) {
                    self.inner.settle_frame(&mut ticket)?;
                    Ok(ApplyResult::SettledFrame(ticket.steps))
                } else {
                    Ok(ApplyResult::SettledFrame(Vec::new()))
                }
            }
            ShardMutation::ResolveStepControl { step, control } => {
                let mut translated = step;
                if self.vm_pool.is_active() {
                    self.vm_pool.translate_step(&mut translated)?;
                }
                let resolved = self.inner.resolve_step_control(&translated, control)?;
                Ok(ApplyResult::StepControl(Box::new(resolved)))
            }
            ShardMutation::LiveTallies => {
                Ok(ApplyResult::LiveTallies(self.inner.live().snapshot()))
            }
            ShardMutation::AllocPages { kind, pages } => {
                let mut vm_events = Vec::new();
                let res = self
                    .vm_pool
                    .alloc_pages(self.inner.as_mut(), kind, &pages, &mut vm_events);
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::UnpinPages { kind, pages, mode } => {
                let mut vm_events = Vec::new();
                let res = self.vm_pool.unpin_pages(
                    self.inner.as_mut(),
                    kind,
                    &pages,
                    mode,
                    &mut vm_events,
                );
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PinPages { kind, pages } => {
                let mut vm_events = Vec::new();
                let res = self
                    .vm_pool
                    .pin_pages(self.inner.as_mut(), kind, &pages, &mut vm_events);
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::FreePages { kind, pages } => {
                self.vm_pool.free_pages(kind, &pages)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::AllocRecord(id) => {
                let mut vm_events = Vec::new();
                let res = self
                    .vm_pool
                    .alloc_record(self.inner.as_mut(), id, &mut vm_events);
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ForkRecord { src, dst } => {
                let mut vm_events = Vec::new();
                let res =
                    self.vm_pool
                        .fork_record(self.inner.as_mut(), src, dst, &mut vm_events);
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::UnpinRecords { records, mode } => {
                let mut vm_events = Vec::new();
                let res = self.vm_pool.unpin_records(
                    self.inner.as_mut(),
                    &records,
                    mode,
                    &mut vm_events,
                );
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PinRecords(records) => {
                let mut vm_events = Vec::new();
                let res =
                    self.vm_pool
                        .pin_records(self.inner.as_mut(), &records, &mut vm_events);
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::FreeRecords(records) => {
                self.vm_pool.free_records(&records)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::EnsureFireTokens(tokens) => {
                let mut vm_events = Vec::new();
                let achieved = self.vm_pool.ensure_fire_tokens(
                    self.inner.as_mut(),
                    tokens,
                    &mut vm_events,
                );
                for ev in vm_events {
                    self.emit(ev);
                }
                Ok(ApplyResult::U32(achieved?))
            }
            ShardMutation::UpdateBudget {
                device_bytes,
                yield_ratio,
            } => {
                let mut vm_events = Vec::new();
                let res = self.vm_pool.update_budget(
                    self.inner.as_mut(),
                    device_bytes,
                    yield_ratio,
                    &mut vm_events,
                );
                for ev in vm_events {
                    self.emit(ev);
                }
                res?;
                Ok(ApplyResult::Unit)
            }
        }
    }
}

impl Backend for EngineBackendAdapter {
    fn kind(&self) -> &str {
        self.inner.kind()
    }

    fn open(&mut self, mut plan: ShardLoadPlan) -> Result<ShardFacts> {
        plan.handshake.verify(&engine::wire::ShardHandshake::default())?;
        self.install_sinks();
        self.multi_shard = plan.coord.pp_size > 1 || plan.coord.tp_size > 1;
        if let Some(ckpt) = &self.checkpoint_override {
            plan.request.checkpoint = engine::load::Checkpoint::Path(ckpt.clone());
        }
        self.inner
            .configure_shard(plan.coord, &plan.comm, self.auth_token.as_deref())?;
        let page_size = plan.request.budgets.page_size.max(1);
        let shard_layout = Some(engine::wire::shard_layout_from_trace(
            &plan.request.trace,
            plan.coord,
            page_size,
        ));
        self.shard_layout = shard_layout.clone();
        let mut loaded = self.inner.load(plan.request)?;
        self.page_size = page_size;
        self.stated_steps = loaded.caps.steps.clone();
        let readout_facts = self.inner.readout_facts()?;
        let device_facts = self.inner.device_facts().cloned();
        let device_domain = device_facts
            .as_ref()
            .map_or(engine::transfer::MemoryDomain::HostPinned, |f| f.domain);
        let initial_table = self.inner.pool().and_then(|pool| pool.chunk_table().ok());
        if !loaded.caps.chunks.shapes.is_empty() {
            let act_rungs = loaded.caps.chunks.act_chunks.clone();
            let span_on_demand = loaded.caps.chunks.span_backed_on_demand;
            let seg_chunks = loaded.caps.chunks.segment_chunks.max(1);
            self.vm_pool
                .init(&loaded.caps.chunks, device_domain, initial_table);
            // `VmPool::init` starts at the widest stated activation rung. Engines whose
            // arena begins at rung 0 (e.g. Metal) must be raised to match before serving
            // so `runtime` (which sees zeroed logical `act_chunks`) never hits a narrow rung.
            if let (Some(&(first_tokens, _)), Some(&(widest_tokens, widest_chunks))) =
                (act_rungs.first(), act_rungs.last())
                && let Some(pool) = self.inner.pool()
            {
                if span_on_demand && widest_chunks > 0 {
                    let segs = widest_chunks.div_ceil(seg_chunks);
                    let _ = pool.commit_span(segs);
                }
                if widest_tokens > first_tokens {
                    pool.set_rung(first_tokens, widest_tokens)?;
                }
            }
            loaded.caps.chunks = self.vm_pool.logical_chunk_facts();
        }
        let vm_active = self.vm_pool.is_initialized();
        let fire_ceiling = self.inner.fire_ceiling();
        let tap_groups = self.inner.taps().and_then(|taps| taps.groups());
        let cover_fingerprint = self.inner.cover_fingerprint();
        let committed_covers = self
            .inner
            .committed_covers()
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let skips_measuring = self.inner.skips_measuring();
        let measured_at_load = self.inner.measured_at_load();
        let has_completion = self.inner.completion().is_some();
        let asynchronous = self
            .inner
            .completion()
            .is_some_and(|completion| completion.asynchronous());
        self.has_completion = has_completion;
        self.asynchronous = asynchronous;
        let disk_kv_tier = if vm_active {
            false
        } else {
            self.inner.disk_kv_tier()
        };

        let supports_programs = self.inner.programs_ref().is_some();
        let supports_channels = self.inner.channels_ref().is_some();
        let supports_pool = !vm_active && self.inner.pool().is_some();
        let supports_tiers = !vm_active && self.inner.tiers().is_some();
        let supports_weights = !vm_active && self.inner.weights().is_some();
        let supports_peers = self.inner.peers().is_some();
        let supports_taps = self.inner.taps().is_some();
        let supports_vm_memory = vm_active;

        Ok(ShardFacts {
            kind: self.inner.kind().to_string(),
            page_size,
            loaded,
            device_facts,
            readout_facts,
            fire_ceiling,
            tap_groups,
            cover_fingerprint,
            committed_covers,
            skips_measuring,
            measured_at_load,
            asynchronous,
            disk_kv_tier,
            supports_programs,
            supports_channels,
            supports_pool,
            supports_tiers,
            supports_weights,
            supports_peers,
            supports_taps,
            supports_vm_memory,
            shard_layout,
        })
    }

    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let mut results = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            results.push(self.apply_one(mutation)?);
        }
        Ok(ApplyAck { results })
    }

    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if packet.steps.is_empty() {
            return Err(Error::Invalid("FramePacket carries no steps".into()));
        }
        if self.multi_shard {
            self.inner.bind_thread()?;
        }
        let client_frame_id = packet.frame_id;
        let step_count = u32::try_from(packet.steps.len()).unwrap_or(u32::MAX);
        let mut steps = Vec::with_capacity(packet.steps.len());
        for mut step_pkt in packet.steps {
            let ctrl = step_pkt.control.base();
            if ctrl.lanes() != step_pkt.step.lanes.len() {
                return Err(Error::Invalid(format!(
                    "StepControl lane count ({}) does not match Step lanes ({})",
                    ctrl.lanes(),
                    step_pkt.step.lanes.len()
                )));
            }
            if self.multi_shard
                && step_pkt.step.attachments.is_empty()
                && !ctrl.tokens.is_empty()
                && ctrl.qo_indptr.len() == step_pkt.step.lanes.len() + 1
            {
                for (lane_idx, lane) in step_pkt.step.lanes.iter_mut().enumerate() {
                    let start = ctrl.qo_indptr[lane_idx] as usize;
                    let end = ctrl.qo_indptr[lane_idx + 1] as usize;
                    if end <= ctrl.tokens.len() && end >= start {
                        lane.tokens.clear();
                        lane.tokens.extend_from_slice(&ctrl.tokens[start..end]);
                    }
                }
            }
            if self.vm_pool.is_active() {
                self.vm_pool.translate_step(&mut step_pkt.step)?;
            }
            if step_pkt.step.shape.is_none() && !self.stated_steps.shapes.is_empty() {
                let comp = engine::StepComposition::of(&step_pkt.step.lanes);
                let local_shape = self
                    .stated_steps
                    .shapes
                    .fire_shape(&comp)
                    .map_err(|gap| {
                        Error::Invalid(format!(
                            "shard {} has no covering recorded rung for step: {gap}",
                            self.inner.kind()
                        ))
                    })?;
                if self.stated_steps.eager.contains(&local_shape.id) {
                    return Err(Error::Invalid(format!(
                        "shard {} matched eager rung {} for step {comp}; serving eager fires are disallowed",
                        self.inner.kind(),
                        local_shape.id
                    )));
                }
                step_pkt.step.shape = Some(local_shape);
            }
            let kind = self.inner.kind();
            for (instance, channel, cell) in step_pkt.inbound_cells {
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "publish_channel"))?;
                let _ = channels.publish(instance, channel, &cell)?;
            }
            self.wave_controls
                .insert(packet.wave_slot.0, step_pkt.control.into_base());
            steps.push(step_pkt.step);
        }

        if self.has_completion {
            self.frame_map.lock().unwrap().pending_submit.push_back((
                client_frame_id,
                step_count,
                !self.asynchronous,
            ));
        }

        let step_shapes: Vec<Option<engine::FireShape>> = if self.multi_shard {
            steps.iter().map(|s| s.shape).collect()
        } else {
            Vec::new()
        };
        let submission = FrameSubmission { steps };
        let ticket = match self.inner.submit(&submission) {
            Ok(ticket) => {
                if self.multi_shard {
                    let live = self.inner.live();
                    for shape in step_shapes {
                        live.fired(shape);
                    }
                }
                ticket
            }
            Err(err) => {
                if self.has_completion {
                    self.frame_map.lock().unwrap().pending_submit.pop_back();
                }
                return Err(err);
            }
        };

        let ack = FrameAck {
            frame_id: client_frame_id,
            steps: ticket.steps.clone(),
            refused: ticket.refused.clone(),
        };
        if self.asynchronous {
            if self.pending_tickets.len() >= MAX_PENDING_TICKETS {
                self.pending_tickets.pop_front();
            }
            self.pending_tickets.push_back((client_frame_id, ticket));
        } else {
            let mut ticket = ticket;
            self.inner.settle_frame(&mut ticket)?;
            let already_emitted = if self.has_completion {
                self.frame_map
                    .lock()
                    .unwrap()
                    .finish_sync_frame(client_frame_id)
            } else {
                0
            };
            for step_idx in (already_emitted as usize)..ack.steps.len() {
                let (outbound_cells, outbound_drained) =
                    self.mirrors.lock().unwrap().drain_outbound();
                self.emit(ShardEvent::StepSettled {
                    done: StepDone {
                        frame: client_frame_id,
                        step: u32::try_from(step_idx).unwrap_or(u32::MAX),
                    },
                    outcome: StepOutcome::committed(),
                    outbound_cells,
                    outbound_drained,
                });
            }
        }
        Ok(ack)
    }

    fn drain_events(&mut self) -> Vec<ShardEvent> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }

    fn set_event_sink(&mut self, sink: EventSink) {
        *self.sink.lock().unwrap() = Some(sink);
    }

    fn bind_thread(&mut self) -> Result<()> {
        self.inner.bind_thread()
    }

    fn live(&self) -> engine::live::Live {
        self.inner.live()
    }

    fn host_room(&self) -> Option<engine::HostRoom> {
        self.inner.host_room()
    }

    fn export_kv_handle(&self) -> Option<engine::KvHandle> {
        None
    }

    fn peer_layout(&self) -> Option<state::PageLayout> {
        None
    }

    fn committed_covers_static(&self) -> &'static [&'static str] {
        self.inner.committed_covers()
    }

    fn set_poison_queue(&mut self, queue: engine::chunk::PoisonQueue) {
        if let Some(pool) = self.inner.pool() {
            pool.poison_queue(queue);
        }
    }

    fn set_piggyback_channels(&mut self, enabled: bool) {
        self.mirrors.lock().unwrap().enabled = enabled;
    }
}
