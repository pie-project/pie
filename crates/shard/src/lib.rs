//! `crates/shard`: Value-stream `Shard` protocol endpoints (`Shard::local`,
//! `Shard::local_opened`, and `Shard::loopback`) bridging [`engine::wire::Backend`]
//! implementations and [`engine::Engine`] consumers.

pub mod adapter;
pub mod group;
#[cfg(not(target_arch = "wasm32"))]
pub mod loopback;
#[cfg(not(target_arch = "wasm32"))]
pub mod remote;
pub mod vm_pool;

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use engine::adapter::AdapterRegistration;
use engine::caps::DeviceFacts;
use engine::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use engine::chunk::{
    ChunkTable, Evacuation, PoisonQueue, ShapeId, SlotCopy, WeightResidency, WeightUses,
};
use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission, FrameTicket, Step};
use engine::load::{FireCeiling, LoadRequest, Loaded, Reload, Reloaded};
use engine::program::{
    BindExtents, BoundInstance, FireFacts, GuestState, InstanceBinding, InstanceId, ProgramFacts,
    ProgramId, ProgramRegistration, ReadoutFacts, Rebind, RingFacts,
};
use engine::transfer::{KvCopy, KvHandle, StateCopy};
use engine::wire::{
    ApplyAck, ApplyResult, Backend, ControlPlan, EventSink, FrameAck, FramePacket, ShardCoord,
    ShardEvent, ShardFacts, ShardHandshake, ShardLoadPlan, ShardMutation, StepControl, StepPacket,
    WaveSlot,
};
use engine::{
    CapacitySink, CapacityUpdate, Channels, Completion, CompletionSink, Engine, EvictionSink,
    LandingSink, Peers, Pool, Prepared, ProgramCompile, Programs, TapGroups, TapSink, Taps, Tiers,
    VmMemory, WeightCache,
};

pub use adapter::EngineBackendAdapter;
pub use group::{DRAIN_GRACE, DrainReport};

enum Transport {
    Local(Box<dyn Backend>),
    #[cfg(not(target_arch = "wasm32"))]
    Loopback(loopback::LoopbackClient),
    #[cfg(not(target_arch = "wasm32"))]
    Remote(remote::RemoteClient),
}

/// Callback dispatchers and piggybacked channel buffers wired to a [`Shard`]'s
/// server-push [`ShardEvent`] stream.
#[derive(Default)]
struct EventBridge {
    completion: Option<CompletionSink>,
    taps: Option<TapSink>,
    landed: Option<LandingSink>,
    evicted: Option<EvictionSink>,
    capacity: Option<CapacitySink>,
    custom: Option<EventSink>,
    /// Outbound host-reader channel cells piggybacked on `StepSettled` events.
    outbound_cells: HashMap<(InstanceId, u32), VecDeque<Vec<u8>>>,
    /// True once a settled step reported that all host-reader channels were
    /// drained via `HostMirror` into `outbound_cells`.
    outbound_drained: AtomicBool,
}

/// Cache key for immutable channel queries (`holds`, `ring_facts`).
#[derive(Clone, PartialEq, Eq)]
struct ChannelCacheKey {
    shape: Vec<u32>,
    dtype: eta_ir::container::ChanDType,
    host_role: eta_ir::container::HostRole,
    extern_dir: Option<eta_ir::container::ExternDir>,
    capacity: u32,
}

impl ChannelCacheKey {
    fn from_registration(reg: &ChannelRegistration) -> Self {
        Self {
            shape: reg.shape.clone(),
            dtype: reg.dtype,
            host_role: reg.host_role,
            extern_dir: reg.extern_dir,
            capacity: reg.capacity,
        }
    }

    fn matches(&self, reg: &ChannelRegistration) -> bool {
        self.capacity == reg.capacity
            && self.dtype == reg.dtype
            && self.host_role == reg.host_role
            && self.extern_dir == reg.extern_dir
            && self.shape == reg.shape
    }
}

/// Immutable per-program and per-channel metadata cached locally on [`Shard`]
/// so request binds avoid repeated synchronous round-trip queries on the TTFT hot path.
#[derive(Default)]
struct QueryCache {
    program_facts: HashMap<ProgramId, ProgramFacts>,
    fire_facts: HashMap<(ProgramId, BindExtents), FireFacts>,
    guest_state: HashMap<(ProgramId, BindExtents, eta_ir::registry::GeometryClass), GuestState>,
    channel_holds: Vec<(ChannelCacheKey, bool)>,
    ring_facts: Vec<(ChannelCacheKey, Option<RingFacts>)>,
}

/// An independently scheduled execution domain speaking the 4-channel
/// value-stream protocol (`Open`, `Apply`, `Fire`, `<- ShardEvent`).
pub struct Shard {
    transport: Mutex<Transport>,
    kind_static: &'static str,
    committed_covers: &'static [&'static str],
    facts: Option<ShardFacts>,
    next_frame_id: u64,
    bridge: Arc<Mutex<EventBridge>>,
    cache: Mutex<QueryCache>,
    piggyback_channels: bool,
    pending_inbound: Mutex<Vec<(InstanceId, u32, Vec<u8>)>>,
}

fn intern_kind(kind: &str) -> &'static str {
    match kind {
        "cuda" => "cuda",
        "rocm" => "rocm",
        "metal" => "metal",
        "vulkan" => "vulkan",
        "wgpu" => "wgpu",
        "xla" => "xla",
        "cerebras" => "cerebras",
        "cpu" => "cpu",
        _ => "shard",
    }
}

impl Shard {
    /// Creates an in-process zero-copy `Shard` over `backend`.
    pub fn local(mut backend: Box<dyn Backend>) -> Self {
        let kind_static = intern_kind(backend.kind());
        let committed_covers = backend.committed_covers_static();
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let bridge_cb = Arc::clone(&bridge);
        backend.set_event_sink(Arc::new(move |ev| dispatch_event(&bridge_cb, ev)));
        Self {
            transport: Mutex::new(Transport::Local(backend)),
            kind_static,
            committed_covers,
            facts: None,
            next_frame_id: 1,
            bridge,
            cache: Mutex::new(QueryCache::default()),
            piggyback_channels: false,
            pending_inbound: Mutex::new(Vec::new()),
        }
    }

    /// Creates a zero-thread inline `Shard` that is already opened (`wasm32`-clean).
    pub fn local_opened(mut backend: Box<dyn Backend>, facts: ShardFacts) -> Self {
        let kind_static = intern_kind(&facts.kind);
        let committed_covers = backend.committed_covers_static();
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let bridge_cb = Arc::clone(&bridge);
        backend.set_event_sink(Arc::new(move |ev| dispatch_event(&bridge_cb, ev)));
        Self {
            transport: Mutex::new(Transport::Local(backend)),
            kind_static,
            committed_covers,
            facts: Some(facts),
            next_frame_id: 1,
            bridge,
            cache: Mutex::new(QueryCache::default()),
            piggyback_channels: false,
            pending_inbound: Mutex::new(Vec::new()),
        }
    }

    /// Creates a loopback `Shard` running `backend` on a dedicated worker thread
    /// with recycled-buffer compact binary wire framing, async FIFO `Fire`
    /// pipelining, and piggybacked `inbound_cells`/`outbound_cells`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn loopback(backend: Box<dyn Backend>) -> Self {
        let kind_static = intern_kind(backend.kind());
        let mut client = loopback::LoopbackClient::spawn(backend);
        let committed_covers = client.committed_covers_static();
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let bridge_cb = Arc::clone(&bridge);
        client.set_event_sink(Arc::new(move |ev| dispatch_event(&bridge_cb, ev)));
        Self {
            transport: Mutex::new(Transport::Loopback(client)),
            kind_static,
            committed_covers,
            facts: None,
            next_frame_id: 1,
            bridge,
            cache: Mutex::new(QueryCache::default()),
            piggyback_channels: true,
            pending_inbound: Mutex::new(Vec::new()),
        }
    }

    /// Connects to a remote `pie shard --listen` server over authenticated TLS 1.3.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn connect(addr: &str, cfg: remote::RemoteConnectConfig) -> Result<Self> {
        let mut client = remote::RemoteClient::connect(addr, cfg)?;
        let kind_static = intern_kind(client.backend_kind());
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let bridge_cb = Arc::clone(&bridge);
        client.set_event_sink(Arc::new(move |ev| dispatch_event(&bridge_cb, ev)));
        Ok(Self {
            transport: Mutex::new(Transport::Remote(client)),
            kind_static,
            committed_covers: &[],
            facts: None,
            next_frame_id: 1,
            bridge,
            cache: Mutex::new(QueryCache::default()),
            piggyback_channels: true,
            pending_inbound: Mutex::new(Vec::new()),
        })
    }

    /// Opens the shard with `plan`, caching immutable post-load [`ShardFacts`].
    pub fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        let facts = match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.open(plan)?,
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.open(plan)?,
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.open(plan)?,
        };
        self.kind_static = intern_kind(&facts.kind);
        self.facts = Some(facts.clone());
        Ok(facts)
    }

    /// Applies a batch of declarative [`ShardMutation`]s in order, flushing any
    /// buffered piggybacked inbound channel cells ahead of the batch to preserve FIFO order.
    pub fn apply(&self, mut mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let pending = std::mem::take(&mut *self.pending_inbound.lock().unwrap());
        let flushed = pending.len();
        if flushed > 0 {
            let mut combined = Vec::with_capacity(flushed + mutations.len());
            for (instance, channel, cell) in pending {
                combined.push(ShardMutation::PublishChannel {
                    instance,
                    channel,
                    cell,
                });
            }
            combined.append(&mut mutations);
            mutations = combined;
        }
        let mut ack = match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.apply(mutations)?,
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.apply(mutations)?,
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.apply(mutations)?,
        };
        if flushed > 0 && ack.results.len() >= flushed {
            ack.results.drain(0..flushed);
        }
        Ok(ack)
    }

    /// Fires a [`FramePacket`] synchronously (returning `FrameAck` after backend submit).
    pub fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.fire(packet),
        }
    }

    /// Fires a [`FramePacket`] using pipelined async FIFO when on an asynchronous loopback or remote shard.
    pub fn fire_pipelined(&mut self, packet: FramePacket) -> Result<FrameAck> {
        #[cfg(not(target_arch = "wasm32"))]
        let is_async = self.facts.as_ref().is_some_and(|f| f.asynchronous);
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) if is_async => c.fire_async(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) if is_async => c.fire_async(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.fire(packet),
        }
    }

    /// Drains any buffered [`ShardEvent`]s not yet pushed to a sink.
    pub fn drain_events(&mut self) -> Vec<ShardEvent> {
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.drain_events(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.drain_events(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.drain_events(),
        }
    }

    /// Subscribes a custom listener to every [`ShardEvent`] emitted by this shard.
    pub fn set_event_sink(&mut self, sink: EventSink) {
        self.bridge.lock().unwrap().custom = Some(sink);
    }

    /// Returns the cached immutable [`ShardFacts`] once opened.
    #[must_use]
    pub fn facts(&self) -> Option<&ShardFacts> {
        self.facts.as_ref()
    }

    fn apply_single(&self, mutation: ShardMutation) -> Result<ApplyResult> {
        let mut ack = self.apply(vec![mutation])?;
        ack.results
            .pop()
            .ok_or_else(|| Error::Invalid("empty ApplyAck from shard".into()))
    }

    pub(crate) fn page_size(&self) -> u32 {
        self.facts
            .as_ref()
            .map(|f| f.page_size.max(1))
            .unwrap_or(16)
    }

    pub(crate) fn take_pending_inbound(&self) -> Vec<(InstanceId, u32, Vec<u8>)> {
        std::mem::take(&mut *self.pending_inbound.lock().unwrap())
    }
}

fn dispatch_event(bridge: &Arc<Mutex<EventBridge>>, event: ShardEvent) {
    let (completion, taps, landed, evicted, capacity, custom) = {
        let mut guard = bridge.lock().unwrap();
        if let ShardEvent::StepSettled {
            outbound_cells,
            outbound_drained,
            ..
        } = &event
        {
            guard
                .outbound_drained
                .store(*outbound_drained, Ordering::Release);
            for (instance, channel, cell) in outbound_cells {
                guard
                    .outbound_cells
                    .entry((*instance, *channel))
                    .or_default()
                    .push_back(cell.clone());
            }
        }
        (
            guard.completion.clone(),
            guard.taps.clone(),
            guard.landed.clone(),
            guard.evicted.clone(),
            guard.capacity.clone(),
            guard.custom.clone(),
        )
    };
    if let Some(cb) = custom {
        cb(event.clone());
    }
    match event {
        ShardEvent::StepSettled { done, outcome, .. } => {
            if let Some(cb) = completion {
                cb(done, outcome);
            }
        }
        ShardEvent::Tapped(tapped) => {
            if let Some(cb) = taps {
                cb(tapped);
            }
        }
        ShardEvent::CopyLanded { token, landing } => {
            if let Some(cb) = landed {
                cb(token, landing);
            }
        }
        ShardEvent::EvictedDroppable { kind, pages } => {
            if let Some(cb) = evicted {
                cb(kind, pages);
            }
        }
        ShardEvent::CapacityChanged {
            target_capacity_pages,
            pinned_pages,
            max_fire_tokens,
            pressure,
            host_room,
        } => {
            if let Some(cb) = capacity {
                cb(CapacityUpdate {
                    target_capacity_pages,
                    pinned_pages,
                    max_fire_tokens,
                    pressure,
                    host_room,
                });
            }
        }
        ShardEvent::Fault(_) => {}
    }
}

impl Engine for Shard {
    fn kind(&self) -> &'static str {
        self.kind_static
    }

    fn device_facts(&self) -> Option<&DeviceFacts> {
        self.facts.as_ref().and_then(|f| f.device_facts.as_ref())
    }

    fn disk_kv_tier(&self) -> bool {
        self.facts.as_ref().is_none_or(|f| f.disk_kv_tier)
    }

    fn fire_ceiling(&self) -> Option<FireCeiling> {
        self.facts.as_ref().and_then(|f| f.fire_ceiling)
    }

    fn cover_fingerprint(&self) -> Option<String> {
        self.facts
            .as_ref()
            .and_then(|f| f.cover_fingerprint.clone())
    }

    fn committed_covers(&self) -> &'static [&'static str] {
        self.committed_covers
    }

    fn skips_measuring(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.skips_measuring)
    }

    fn measured_at_load(&self) -> Vec<String> {
        self.facts
            .as_ref()
            .map(|f| f.measured_at_load.clone())
            .unwrap_or_default()
    }

    fn host_room(&self) -> Option<engine::HostRoom> {
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.host_room(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => None,
        }
    }

    fn live(&self) -> engine::live::Live {
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.live(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.live(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.live(),
        }
    }

    fn bind_thread(&mut self) -> Result<()> {
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.bind_thread(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => Ok(()),
        }
    }

    fn load(&mut self, request: LoadRequest) -> Result<Loaded> {
        let plan = ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request,
            comm: comm::CommConfig::default(),
            global_analysis: None,
        };
        let facts = self.open(plan)?;
        Ok(facts.loaded)
    }

    fn readout_facts(&self) -> Result<ReadoutFacts> {
        Ok(self
            .facts
            .as_ref()
            .map(|f| f.readout_facts)
            .unwrap_or_default())
    }

    fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket> {
        let frame_id = FrameId(self.next_frame_id);
        self.next_frame_id = self.next_frame_id.wrapping_add(1).max(1);
        let page_size = self.page_size();
        let mut pending_inbound = std::mem::take(&mut *self.pending_inbound.lock().unwrap());
        let steps = frame
            .steps
            .iter()
            .enumerate()
            .map(|(idx, step)| StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(step, page_size)),
                step: step.clone(),
                inbound_cells: if idx == 0 {
                    std::mem::take(&mut pending_inbound)
                } else {
                    Vec::new()
                },
            })
            .collect();
        let packet = FramePacket {
            frame_id,
            wave_slot: WaveSlot(0),
            steps,
        };
        let ack = self.fire_pipelined(packet)?;
        Ok(FrameTicket {
            id: ack.frame_id,
            steps: ack.steps,
            refused: ack.refused,
        })
    }

    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()> {
        if let ApplyResult::SettledFrame(steps) =
            self.apply_single(ShardMutation::SettleFrame(ticket.id))?
            && !steps.is_empty()
        {
            ticket.steps = steps;
        }
        Ok(())
    }

    fn completion(&mut self) -> Option<&mut dyn Completion> {
        Some(self)
    }

    fn programs(&mut self) -> Option<&mut dyn Programs> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_programs)
            .then_some(self as &mut dyn Programs)
    }

    fn channels(&mut self) -> Option<&mut dyn Channels> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_channels)
            .then_some(self as &mut dyn Channels)
    }

    fn programs_ref(&self) -> Option<&dyn Programs> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_programs)
            .then_some(self as &dyn Programs)
    }

    fn channels_ref(&self) -> Option<&dyn Channels> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_channels)
            .then_some(self as &dyn Channels)
    }

    fn pool(&mut self) -> Option<&mut dyn Pool> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_pool)
            .then_some(self as &mut dyn Pool)
    }

    fn weights(&mut self) -> Option<&mut dyn WeightCache> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_weights)
            .then_some(self as &mut dyn WeightCache)
    }

    fn tiers(&mut self) -> Option<&mut dyn Tiers> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_tiers)
            .then_some(self as &mut dyn Tiers)
    }

    fn peers(&mut self) -> Option<&mut dyn Peers> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_peers)
            .then_some(self as &mut dyn Peers)
    }

    fn taps(&mut self) -> Option<&mut dyn Taps> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_taps)
            .then_some(self as &mut dyn Taps)
    }

    fn vm_memory(&mut self) -> Option<&mut dyn VmMemory> {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_vm_memory)
            .then_some(self as &mut dyn VmMemory)
    }
}

impl Completion for Shard {
    fn on_complete(&mut self, sink: CompletionSink) {
        self.bridge.lock().unwrap().completion = Some(sink);
    }

    fn asynchronous(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.asynchronous)
    }

    fn publish_landed(&mut self) -> Result<()> {
        let _ = self.apply_single(ShardMutation::PublishLanded)?;
        Ok(())
    }

    fn expect_fire(&mut self, submission: &Step) {
        let _ = self.apply(vec![ShardMutation::ExpectFire(submission.clone())]);
    }
}

impl Programs for Shard {
    fn register(&mut self, registration: &ProgramRegistration) -> Result<ProgramId> {
        match self.apply_single(ShardMutation::RegisterProgram(registration.clone()))? {
            ApplyResult::ProgramId(id) => Ok(id),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for RegisterProgram: {other:?}"
            ))),
        }
    }

    fn prewarm(&mut self, registrations: &[ProgramRegistration]) -> Result<()> {
        let _ = self.apply_single(ShardMutation::PrewarmPrograms(registrations.to_vec()))?;
        Ok(())
    }

    fn prepare(&mut self, registration: &ProgramRegistration) -> Result<ProgramCompile> {
        let registration = registration.clone();
        Ok(Box::new(move || Prepared(Box::new(registration))))
    }

    fn finish(&mut self, prepared: Prepared) -> Result<ProgramId> {
        let reg = prepared
            .0
            .downcast::<ProgramRegistration>()
            .map_err(|_| Error::Program("Shard::finish received foreign Prepared payload".into()))?;
        self.register(&reg)
    }

    fn close_program(&mut self, program: ProgramId) -> Result<()> {
        {
            let mut cache = self.cache.lock().unwrap();
            cache.program_facts.remove(&program);
            cache.fire_facts.retain(|(p, _), _| *p != program);
            cache.guest_state.retain(|(p, _, _), _| *p != program);
        }
        let _ = self.apply_single(ShardMutation::CloseProgram(program))?;
        Ok(())
    }

    fn facts(&self, program: ProgramId) -> Result<ProgramFacts> {
        if let Some(cached) = self.cache.lock().unwrap().program_facts.get(&program) {
            return Ok(cached.clone());
        }
        match self.apply_single(ShardMutation::ProgramFacts(program))? {
            ApplyResult::ProgramFacts(facts) => {
                self.cache
                    .lock()
                    .unwrap()
                    .program_facts
                    .insert(program, facts.clone());
                Ok(facts)
            }
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ProgramFacts: {other:?}"
            ))),
        }
    }

    fn adapter_key(&self, binding: &InstanceBinding) -> Result<Option<u128>> {
        if self.facts.as_ref().is_some_and(|f| !f.loaded.caps.has_lora) {
            return Ok(None);
        }
        match self.apply_single(ShardMutation::AdapterKey(binding.clone()))? {
            ApplyResult::OptU128(key) => Ok(key),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for AdapterKey: {other:?}"
            ))),
        }
    }

    fn fire_facts(&self, program: ProgramId, extents: &BindExtents) -> Result<FireFacts> {
        let key = (program, *extents);
        if let Some(&cached) = self.cache.lock().unwrap().fire_facts.get(&key) {
            return Ok(cached);
        }
        match self.apply_single(ShardMutation::FireFacts {
            program,
            extents: *extents,
        })? {
            ApplyResult::FireFacts(facts) => {
                self.cache.lock().unwrap().fire_facts.insert(key, facts);
                Ok(facts)
            }
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for FireFacts: {other:?}"
            ))),
        }
    }

    fn guest_state(
        &self,
        program: ProgramId,
        extents: &BindExtents,
        geometry: eta_ir::registry::GeometryClass,
    ) -> Result<GuestState> {
        let key = (program, *extents, geometry);
        if let Some(&cached) = self.cache.lock().unwrap().guest_state.get(&key) {
            return Ok(cached);
        }
        match self.apply_single(ShardMutation::GuestState {
            program,
            extents: *extents,
            geometry,
        })? {
            ApplyResult::GuestState(state) => {
                self.cache.lock().unwrap().guest_state.insert(key, state);
                Ok(state)
            }
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for GuestState: {other:?}"
            ))),
        }
    }

    fn standing_after(&self, binding: &InstanceBinding) -> Result<u64> {
        match self.apply_single(ShardMutation::StandingAfter(binding.clone()))? {
            ApplyResult::U64(bytes) => Ok(bytes),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for StandingAfter: {other:?}"
            ))),
        }
    }

    fn rebind(&mut self, rebind: Rebind) -> Result<()> {
        let _ = self.apply_single(ShardMutation::RebindSlots(rebind))?;
        Ok(())
    }

    fn bind(&mut self, binding: &InstanceBinding) -> Result<BoundInstance> {
        match self.apply_single(ShardMutation::BindInstance(binding.clone()))? {
            ApplyResult::BoundInstance(bound) => Ok(bound),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for BindInstance: {other:?}"
            ))),
        }
    }

    fn close(&mut self, id: InstanceId) -> Result<u64> {
        self.pending_inbound
            .lock()
            .unwrap()
            .retain(|(inst, _, _)| *inst != id);
        self.bridge
            .lock()
            .unwrap()
            .outbound_cells
            .retain(|(inst, _), _| *inst != id);
        match self.apply_single(ShardMutation::CloseInstance(id))? {
            ApplyResult::U64(freed) => Ok(freed),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for CloseInstance: {other:?}"
            ))),
        }
    }

    fn beam_list(&mut self, instance: InstanceId, beam: u32) -> Result<Vec<u32>> {
        match self.apply_single(ShardMutation::BeamList { instance, beam })? {
            ApplyResult::U32Vec(list) => Ok(list),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for BeamList: {other:?}"
            ))),
        }
    }

    fn adapter(&mut self, registration: &AdapterRegistration) -> Result<()> {
        let _ = self.apply_single(ShardMutation::RegisterAdapter(registration.clone()))?;
        Ok(())
    }
}

impl Channels for Shard {
    fn holds(&self, registration: &ChannelRegistration) -> bool {
        if let Some((_, cached)) = self
            .cache
            .lock()
            .unwrap()
            .channel_holds
            .iter()
            .find(|(k, _)| k.matches(registration))
        {
            return *cached;
        }
        let holds = matches!(
            self.apply_single(ShardMutation::ChannelHolds(registration.clone())),
            Ok(ApplyResult::Bool(true))
        );
        self.cache
            .lock()
            .unwrap()
            .channel_holds
            .push((ChannelCacheKey::from_registration(registration), holds));
        holds
    }

    fn ring_facts(&self, registration: &ChannelRegistration) -> Result<Option<RingFacts>> {
        if let Some((_, cached)) = self
            .cache
            .lock()
            .unwrap()
            .ring_facts
            .iter()
            .find(|(k, _)| k.matches(registration))
        {
            return Ok(*cached);
        }
        match self.apply_single(ShardMutation::RingFacts(registration.clone()))? {
            ApplyResult::RingFacts(facts) => {
                self.cache
                    .lock()
                    .unwrap()
                    .ring_facts
                    .push((ChannelCacheKey::from_registration(registration), facts));
                Ok(facts)
            }
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for RingFacts: {other:?}"
            ))),
        }
    }

    fn open(&mut self, registration: &ChannelRegistration) -> Result<RegisteredChannel> {
        match self.apply_single(ShardMutation::OpenChannel(registration.clone()))? {
            ApplyResult::RegisteredChannel(ch) => Ok(ch),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for OpenChannel: {other:?}"
            ))),
        }
    }

    fn close(&mut self, id: ChannelId) -> Result<()> {
        let _ = self.apply_single(ShardMutation::CloseChannel(id))?;
        Ok(())
    }

    fn publish(&mut self, instance: InstanceId, channel: u32, cell: &[u8]) -> Result<bool> {
        if self.piggyback_channels && self.facts.as_ref().is_some_and(|f| f.asynchronous) {
            self.pending_inbound
                .lock()
                .unwrap()
                .push((instance, channel, cell.to_vec()));
            return Ok(true);
        }
        match self.apply_single(ShardMutation::PublishChannel {
            instance,
            channel,
            cell: cell.to_vec(),
        })? {
            ApplyResult::Bool(ok) => Ok(ok),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for PublishChannel: {other:?}"
            ))),
        }
    }

    fn take(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>> {
        {
            let mut bridge = self.bridge.lock().unwrap();
            if let Some(queue) = bridge.outbound_cells.get_mut(&(instance, channel))
                && let Some(bytes) = queue.pop_front()
            {
                return Ok(Some(bytes));
            }
            if self.piggyback_channels && bridge.outbound_drained.load(Ordering::Acquire) {
                return Ok(None);
            }
        }
        match self.apply_single(ShardMutation::TakeChannel { instance, channel })? {
            ApplyResult::OptBytes(bytes) => Ok(bytes),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for TakeChannel: {other:?}"
            ))),
        }
    }
}

impl Pool for Shard {
    fn commit(&mut self, segments: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::CommitSegments(segments))?;
        Ok(())
    }

    fn release(&mut self, segments: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::ReleaseSegments(segments))?;
        Ok(())
    }

    fn commit_span(&mut self, segments: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::CommitSpan(segments))?;
        Ok(())
    }

    fn release_span(&mut self, segments: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::ReleaseSpan(segments))?;
        Ok(())
    }

    fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::SetRung { from, to })?;
        Ok(())
    }

    fn evacuate(&mut self, evacuation: &Evacuation) -> Result<()> {
        let _ = self.apply_single(ShardMutation::Evacuate(evacuation.clone()))?;
        Ok(())
    }

    fn chunk_table(&self) -> Result<ChunkTable> {
        match self.apply_single(ShardMutation::ChunkTable)? {
            ApplyResult::ChunkTable(table) => Ok(table),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ChunkTable: {other:?}"
            ))),
        }
    }

    fn poison_queue(&mut self, queue: PoisonQueue) {
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.set_poison_queue(queue),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => {}
        }
    }
}

impl WeightCache for Shard {
    fn set_residency(&mut self, residency: &WeightResidency) -> Result<u64> {
        match self.apply_single(ShardMutation::SetWeightResidency(residency.clone()))? {
            ApplyResult::U64(bytes) => Ok(bytes),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for SetWeightResidency: {other:?}"
            ))),
        }
    }

    fn uses(&mut self) -> Result<WeightUses> {
        match self.apply_single(ShardMutation::WeightUses)? {
            ApplyResult::WeightUses(uses) => Ok(uses),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for WeightUses: {other:?}"
            ))),
        }
    }

    fn reload(&mut self, reload: &Reload) -> Result<Reloaded> {
        match self.apply_single(ShardMutation::ReloadWeights(reload.clone()))? {
            ApplyResult::Reloaded(reloaded) => Ok(reloaded),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ReloadWeights: {other:?}"
            ))),
        }
    }
}

impl Tiers for Shard {
    fn copy(&mut self, copy: &SlotCopy) -> Result<()> {
        let _ = self.apply_single(ShardMutation::CopySlots(copy.clone()))?;
        Ok(())
    }

    fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> Result<bool> {
        match self.apply_single(ShardMutation::CopySlotsLanding {
            copy: copy.clone(),
            token,
        })? {
            ApplyResult::Bool(done) => Ok(done),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for CopySlotsLanding: {other:?}"
            ))),
        }
    }

    fn on_landed(&mut self, sink: LandingSink) {
        self.bridge.lock().unwrap().landed = Some(sink);
    }

    fn settle(&mut self) -> Result<()> {
        let _ = self.apply_single(ShardMutation::SettleTiers)?;
        Ok(())
    }

    fn read(&mut self, slots: &[(ShapeId, Vec<u32>)]) -> Result<Vec<u8>> {
        match self.apply_single(ShardMutation::ReadTierSlots(slots.to_vec()))? {
            ApplyResult::Bytes(bytes) => Ok(bytes),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ReadTierSlots: {other:?}"
            ))),
        }
    }

    fn write(&mut self, slots: &[(ShapeId, Vec<u32>)], bytes: &[u8]) -> Result<()> {
        let _ = self.apply_single(ShardMutation::WriteTierSlots {
            slots: slots.to_vec(),
            bytes: bytes.to_vec(),
        })?;
        Ok(())
    }

    fn copy_kv(&mut self, copy: &KvCopy) -> Result<()> {
        let _ = self.apply_single(ShardMutation::CopyKv(copy.clone()))?;
        Ok(())
    }

    fn copy_state(&mut self, copy: &StateCopy) -> Result<()> {
        let _ = self.apply_single(ShardMutation::CopyState(copy.clone()))?;
        Ok(())
    }
}

impl Peers for Shard {
    fn export(&self) -> Option<KvHandle> {
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.export_kv_handle(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => None,
        }
    }

    fn layout(&self) -> Option<state::PageLayout> {
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.peer_layout(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => None,
        }
    }

    fn read(&mut self, slots: &[u32]) -> Result<Vec<u8>> {
        match self.apply_single(ShardMutation::ReadPeerKv(slots.to_vec()))? {
            ApplyResult::Bytes(bytes) => Ok(bytes),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ReadPeerKv: {other:?}"
            ))),
        }
    }

    fn write(&mut self, slots: &[u32], bytes: &[u8]) -> Result<()> {
        let _ = self.apply_single(ShardMutation::WritePeerKv {
            slots: slots.to_vec(),
            bytes: bytes.to_vec(),
        })?;
        Ok(())
    }

    fn export_kv_to_pool(
        &mut self,
        pool_addr: &str,
        logical_keys: &[[u8; 32]],
        pages: &[u32],
    ) -> Result<(u64, Vec<state::ShardLayout>)> {
        match self.apply_single(ShardMutation::ExportKvToPool {
            pool_addr: pool_addr.to_string(),
            logical_keys: logical_keys.to_vec(),
            pages: pages.to_vec(),
        })? {
            ApplyResult::KvExported {
                bytes_transferred,
                layout,
            } => Ok((bytes_transferred, vec![*layout])),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ExportKvToPool: {other:?}"
            ))),
        }
    }

    fn import_kv_from_pool(
        &mut self,
        pool_addr: &str,
        src_layouts: &[state::ShardLayout],
        logical_keys: &[[u8; 32]],
        local_pages: &[u32],
    ) -> Result<u64> {
        match self.apply_single(ShardMutation::ImportKvFromPool {
            pool_addr: pool_addr.to_string(),
            src_layouts: src_layouts.to_vec(),
            logical_keys: logical_keys.to_vec(),
            local_pages: local_pages.to_vec(),
        })? {
            ApplyResult::KvImported { bytes_transferred } => Ok(bytes_transferred),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for ImportKvFromPool: {other:?}"
            ))),
        }
    }
}

impl Taps for Shard {
    fn groups(&self) -> Option<TapGroups> {
        self.facts.as_ref().and_then(|f| f.tap_groups.clone())
    }

    fn subscribe(&mut self, sink: TapSink) {
        self.bridge.lock().unwrap().taps = Some(sink);
    }
}

impl VmMemory for Shard {
    fn alloc_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::AllocPages {
            kind,
            pages: pages.to_vec(),
        })?;
        Ok(())
    }

    fn unpin_pages(
        &mut self,
        kind: engine::wire::PageKind,
        pages: &[u32],
        mode: engine::wire::UnpinMode,
    ) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::UnpinPages {
            kind,
            pages: pages.to_vec(),
            mode,
        })?;
        Ok(())
    }

    fn pin_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::PinPages {
            kind,
            pages: pages.to_vec(),
        })?;
        Ok(())
    }

    fn free_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::FreePages {
            kind,
            pages: pages.to_vec(),
        })?;
        Ok(())
    }

    fn alloc_record(&mut self, id: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::AllocRecord(id))?;
        Ok(())
    }

    fn fork_record(&mut self, src: u32, dst: u32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::ForkRecord { src, dst })?;
        Ok(())
    }

    fn unpin_records(&mut self, records: &[u32], mode: engine::wire::UnpinMode) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::UnpinRecords {
            records: records.to_vec(),
            mode,
        })?;
        Ok(())
    }

    fn pin_records(&mut self, records: &[u32]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::PinRecords(records.to_vec()))?;
        Ok(())
    }

    fn free_records(&mut self, records: &[u32]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let _ = self.apply_single(ShardMutation::FreeRecords(records.to_vec()))?;
        Ok(())
    }

    fn ensure_fire_tokens(&mut self, min_tokens: u32) -> Result<u32> {
        match self.apply_single(ShardMutation::EnsureFireTokens(min_tokens))? {
            ApplyResult::U32(achieved) => Ok(achieved),
            other => Err(Error::Invalid(format!(
                "unexpected ApplyResult for EnsureFireTokens: {other:?}"
            ))),
        }
    }

    fn update_budget(&mut self, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> {
        let _ = self.apply_single(ShardMutation::UpdateBudget {
            device_bytes,
            yield_ratio,
        })?;
        Ok(())
    }

    fn apply_vm_batch(&mut self, mutations: Vec<ShardMutation>) -> Result<()> {
        if mutations.is_empty() {
            return Ok(());
        }
        let _ = self.apply(mutations)?;
        Ok(())
    }

    fn shard_layouts(&self) -> Vec<state::ShardLayout> {
        self.facts
            .as_ref()
            .and_then(|f| f.shard_layout.clone())
            .into_iter()
            .collect()
    }

    fn on_evicted(&mut self, sink: EvictionSink) {
        self.bridge.lock().unwrap().evicted = Some(sink);
    }

    fn on_capacity(&mut self, sink: CapacitySink) {
        self.bridge.lock().unwrap().capacity = Some(sink);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::caps::{
        Capabilities, DeviceFacts, FireLimits, GuestCost, HostOps, LibraryForms, MixedLanes,
        PoolFacts,
    };
    use engine::chunk::ChunkFacts;
    use engine::fire::{FireId, FireTicket, KvDelta, Lane, LaneReadout, Readout};
    use engine::load::{Budgets, Checkpoint, LoadFacts, Residency};
    use engine::transfer::MemoryDomain;
    use engine::wire::{CommId, PageKind, UnpinMode};
    use engine::{StatedSteps, StepDone, StepOutcome, StepRules};
    use eta_ir::registry::{GeometryClass, PortMask};

    fn test_caps() -> Capabilities {
        Capabilities {
            device: DeviceFacts {
                backend: "cpu".into(),
                domain: MemoryDomain::HostPinned,
                sms: 1,
                unified_memory: true,
                fp8_native: false,
                native_mxfp4_moe: false,
                storage_alignment: 64,
                storage_max_tile_bytes: 0,
                codegen_backend: None,
                library_forms: LibraryForms::default(),
            },
            pools: PoolFacts::default(),
            chunks: ChunkFacts::default(),
            limits: FireLimits {
                max_lanes: 16,
                max_tokens: 2048,
                max_page_refs: 256,
                max_context: 2048,
                prefill_rows: 0,
                prefill_lanes: 0,
                max_readouts: 0,
                replayed_rows: 0,
                dispatch_depth: 1,
            },
            ports: PortMask::NONE,
            geometry: GeometryClass::Host,
            kv_handle: None,
            media_encode: false,
            rs_verbs: false,
            windowed_state: false,
            rs_snapshots: 0,
            bidirectional_attention: false,
            adapter_attachments: false,
            has_lora: false,
            has_attn_page_mask: false,
            draft_block: 0,
            draft_mask_token: 0,
            draft_proposals_from: 0,
            facts: poem_ir::Facts::default(),
            inputs: Vec::new(),
            classes: poem_ir::LaneClasses::default(),
            guest_cost: GuestCost::default(),
            frames_in_flight: 1,
            mixed_lanes: MixedLanes::default(),
            host_ops: HostOps::default(),
            steps: StatedSteps::default(),
        }
    }

    fn test_load_request() -> LoadRequest {
        LoadRequest {
            trace: poem_ir::Trace {
                name: "test".into(),
                platform: poem_ir::Platform::Cuda,
                params: Vec::new(),
                caches: Vec::new(),
                values: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                drafter: None,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
            },
            checkpoint: Checkpoint::None,
            budgets: Budgets::default(),
            residency: Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: StepRules::default(),
        }
    }

    struct MockBackend {
        sink: Option<EventSink>,
        pinned: Vec<u32>,
        max_tokens: u32,
        last_control: Option<StepControl>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                sink: None,
                pinned: Vec::new(),
                max_tokens: 2048,
                last_control: None,
            }
        }
    }

    impl Backend for MockBackend {
        fn kind(&self) -> &str {
            "cpu"
        }

        fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
            if plan.handshake.protocol_version != engine::wire::WIRE_PROTOCOL_VERSION {
                return Err(Error::Load("bad protocol".into()));
            }
            Ok(ShardFacts {
                kind: "cpu".into(),
                page_size: plan.request.budgets.page_size.max(1),
                loaded: Loaded {
                    caps: test_caps(),
                    facts: LoadFacts::default(),
                },
                device_facts: None,
                readout_facts: ReadoutFacts::default(),
                fire_ceiling: None,
                tap_groups: None,
                cover_fingerprint: None,
                committed_covers: Vec::new(),
                skips_measuring: true,
                measured_at_load: Vec::new(),
                asynchronous: false,
                disk_kv_tier: false,
                supports_programs: false,
                supports_channels: false,
                supports_pool: false,
                supports_tiers: false,
                supports_weights: false,
                supports_peers: false,
                supports_taps: false,
                supports_vm_memory: false,
                shard_layout: None,
            })
        }

        fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            let mut results = Vec::with_capacity(mutations.len());
            for m in mutations {
                match m {
                    ShardMutation::AllocPages { pages, .. }
                    | ShardMutation::PinPages { pages, .. } => {
                        self.pinned.extend(pages);
                        results.push(ApplyResult::Unit);
                    }
                    ShardMutation::UnpinPages { kind, pages, mode } => {
                        self.pinned.retain(|p| !pages.contains(p));
                        if mode == UnpinMode::Droppable
                            && let Some(sink) = &self.sink
                        {
                            sink(ShardEvent::EvictedDroppable { kind, pages });
                        }
                        results.push(ApplyResult::Unit);
                    }
                    ShardMutation::EnsureFireTokens(min_tokens) => {
                        self.max_tokens = self.max_tokens.max(min_tokens);
                        results.push(ApplyResult::U32(self.max_tokens));
                    }
                    _ => results.push(ApplyResult::Unit),
                }
            }
            Ok(ApplyAck { results })
        }

        fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
            let mut tickets = Vec::with_capacity(packet.steps.len());
            for (idx, step_pkt) in packet.steps.iter().enumerate() {
                if step_pkt.step.lanes.iter().any(|l| l.tokens.contains(&9999)) {
                    return Err(Error::lane(0, "bad token 9999"));
                }
                self.last_control = Some(step_pkt.control.base().clone());
                let readouts = step_pkt
                    .step
                    .lanes
                    .iter()
                    .map(|l| LaneReadout {
                        output: "logits".into(),
                        rows: 1,
                        width: 4,
                        values: vec![l.tokens.first().copied().unwrap_or(0) as f32; 4],
                        clips: Vec::new(),
                    })
                    .collect();
                tickets.push(FireTicket {
                    id: FireId(idx as u64 + 1),
                    readouts,
                });
                if let Some(sink) = &self.sink {
                    sink(ShardEvent::StepSettled {
                        done: StepDone {
                            frame: packet.frame_id,
                            step: idx as u32,
                        },
                        outcome: StepOutcome::committed(),
                        outbound_cells: Vec::new(),
                        outbound_drained: false,
                    });
                }
            }
            Ok(FrameAck {
                frame_id: packet.frame_id,
                steps: tickets,
                refused: Vec::new(),
            })
        }

        fn set_event_sink(&mut self, sink: EventSink) {
            self.sink = Some(sink);
        }
    }

    fn sample_step(token: u32) -> Step {
        Step {
            lanes: vec![Lane {
                slot: 0,
                tokens: vec![token],
                positions: vec![0],
                kv: KvDelta::default(),
                readout: Readout::Last,
                ..Lane::default()
            }],
            ..Step::default()
        }
    }

    fn exercise_shard(mut shard: Shard) {
        let seen = Arc::new(Mutex::new(Vec::<ShardEvent>::new()));
        let seen_cb = Arc::clone(&seen);
        shard.set_event_sink(Arc::new(move |ev| seen_cb.lock().unwrap().push(ev)));

        let bad = ShardLoadPlan {
            handshake: ShardHandshake {
                protocol_version: 99,
                ..ShardHandshake::default()
            },
            coord: ShardCoord::default(),
            request: test_load_request(),
            comm: comm::CommConfig::default(),
            global_analysis: None,
        };
        assert!(shard.open(bad).is_err());

        let facts = shard
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: test_load_request(),
                comm: comm::CommConfig::default(),
                global_analysis: None,
            })
            .expect("open shard");
        assert_eq!(facts.kind, "cpu");

        let ack = shard
            .apply(vec![
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages: vec![1, 2],
                },
                ShardMutation::UnpinPages {
                    kind: PageKind::Kv,
                    pages: vec![2],
                    mode: UnpinMode::Droppable,
                },
                ShardMutation::EnsureFireTokens(4096),
            ])
            .expect("apply mutations");
        assert!(matches!(ack.results.last(), Some(ApplyResult::U32(4096))));

        let step = sample_step(42);
        let ctrl = StepControl::from_step(&step, 16);
        let fired = shard
            .fire(FramePacket {
                frame_id: FrameId(7),
                wave_slot: WaveSlot(1),
                steps: vec![StepPacket {
                    step,
                    control: ControlPlan::Overlay {
                        host_base: ctrl,
                        device_lane_mask: vec![0b1],
                        comm_id: CommId(3),
                    },
                    inbound_cells: Vec::new(),
                }],
            })
            .expect("fire overlay");
        assert_eq!(fired.frame_id, FrameId(7));
        assert_eq!(fired.steps[0].readouts[0].values, vec![42.0; 4]);

        let bad_step = sample_step(9999);
        let bad_ctrl = StepControl::from_step(&bad_step, 16);
        let err = shard
            .fire(FramePacket {
                frame_id: FrameId(8),
                wave_slot: WaveSlot(0),
                steps: vec![StepPacket {
                    step: bad_step,
                    control: ControlPlan::Inline(bad_ctrl),
                    inbound_cells: Vec::new(),
                }],
            })
            .expect_err("lane refusal");
        assert!(matches!(err, Error::Lanes(ref l) if l.len() == 1 && l[0].lane == 0));

        let _ = shard.drain_events();
        let events = seen.lock().unwrap();
        assert!(events.iter().any(
            |e| matches!(e, ShardEvent::EvictedDroppable { kind: PageKind::Kv, pages } if pages == &[2])
        ));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ShardEvent::StepSettled { done, .. } if done.frame == FrameId(7)))
        );
    }

    #[test]
    fn shard_local_protocol_round_trip() {
        exercise_shard(Shard::local(Box::new(MockBackend::new())));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shard_loopback_wire_serialization_round_trip() {
        exercise_shard(Shard::loopback(Box::new(MockBackend::new())));
    }
}
