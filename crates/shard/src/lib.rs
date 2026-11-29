//! `crates/shard`: Value-stream `Shard` protocol endpoints (`Shard::local`,
//! `Shard::loopback`, and `Shard::connect`) bridging [`engine::wire::Backend`]
//! implementations and [`engine::Engine`] consumers.

pub mod adapter;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod dispatch;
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
use engine::chunk::{ShapeId, SlotCopy};
use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission, FrameTicket, Step};
use engine::load::{FireCeiling, LoadRequest, Loaded};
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
    LandingSink, Peers, Prepared, ProgramCompile, Programs, TapGroups, TapSink, Taps, Tiers,
    VmMemory,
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

macro_rules! dispatch_transport {
    ($tr:expr, $x:ident => $body:expr) => {
        match $tr {
            Transport::Local($x) => $body,
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback($x) => $body,
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote($x) => $body,
        }
    };
}

macro_rules! apply_expect {
    ($self:expr, $mut:expr, $pat:pat => $out:expr) => {
        match $self.apply_single($mut)? {
            $pat => Ok($out),
            other => Err(Error::Invalid(format!("unexpected ApplyResult: {other:?}"))),
        }
    };
}

macro_rules! apply_unit {
    ($self:expr, $mut:expr) => {{
        let _ = $self.apply_single($mut)?;
        Ok(())
    }};
}

#[derive(Default)]
struct EventBridge {
    completion: Option<CompletionSink>,
    taps: Option<TapSink>,
    landed: Option<LandingSink>,
    evicted: Option<EvictionSink>,
    capacity: Option<CapacitySink>,
    custom: Option<EventSink>,
    outbound_cells: HashMap<(InstanceId, u32), VecDeque<Vec<u8>>>,
    outbound_drained: AtomicBool,
}

#[derive(Clone, PartialEq, Eq)]
struct ChannelCacheKey {
    shape: Vec<u32>,
    dtype: eta_ir::container::ChanDType,
    host_role: eta_ir::container::HostRole,
    extern_dir: Option<eta_ir::container::ExternDir>,
    capacity: u32,
}

impl ChannelCacheKey {
    fn from_registration(r: &ChannelRegistration) -> Self {
        Self { shape: r.shape.clone(), dtype: r.dtype, host_role: r.host_role, extern_dir: r.extern_dir, capacity: r.capacity }
    }
    fn matches(&self, r: &ChannelRegistration) -> bool {
        self.capacity == r.capacity && self.dtype == r.dtype && self.host_role == r.host_role
            && self.extern_dir == r.extern_dir && self.shape == r.shape
    }
}

#[derive(Default)]
struct QueryCache {
    program_facts: HashMap<ProgramId, ProgramFacts>,
    fire_facts: HashMap<(ProgramId, BindExtents), FireFacts>,
    guest_state: HashMap<(ProgramId, BindExtents, eta_ir::registry::GeometryClass), GuestState>,
    channel_holds: Vec<(ChannelCacheKey, bool)>,
    ring_facts: Vec<(ChannelCacheKey, Option<RingFacts>)>,
}

/// Independently scheduled execution domain speaking (`Open`, `Apply`, `Fire`, `<- ShardEvent`).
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
    const KINDS: &[&str] = &["cuda", "rocm", "metal", "vulkan", "wgpu", "xla", "cerebras", "cpu"];
    KINDS.iter().copied().find(|&k| k == kind).unwrap_or("shard")
}

impl Shard {
    fn new_with_transport(
        transport: Transport,
        kind_static: &'static str,
        committed_covers: &'static [&'static str],
        bridge: Arc<Mutex<EventBridge>>,
        piggyback_channels: bool,
    ) -> Self {
        Self {
            transport: Mutex::new(transport),
            kind_static,
            committed_covers,
            facts: None,
            next_frame_id: 1,
            bridge,
            cache: Mutex::new(QueryCache::default()),
            piggyback_channels,
            pending_inbound: Mutex::new(Vec::new()),
        }
    }

    pub fn local(mut backend: Box<dyn Backend>) -> Self {
        let (kind_static, covers) = (intern_kind(backend.kind()), backend.committed_covers_static());
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let cb = Arc::clone(&bridge);
        backend.set_event_sink(Arc::new(move |ev| dispatch_event(&cb, ev)));
        Self::new_with_transport(Transport::Local(backend), kind_static, covers, bridge, false)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn loopback(backend: Box<dyn Backend>) -> Self {
        let kind_static = intern_kind(backend.kind());
        let mut client = loopback::LoopbackClient::spawn(backend);
        let covers = client.committed_covers_static();
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let cb = Arc::clone(&bridge);
        client.set_event_sink(Arc::new(move |ev| dispatch_event(&cb, ev)));
        Self::new_with_transport(Transport::Loopback(client), kind_static, covers, bridge, true)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn connect(addr: &str, cfg: remote::RemoteConnectConfig) -> Result<Self> {
        let mut client = remote::RemoteClient::connect(addr, cfg)?;
        let kind_static = intern_kind(client.backend_kind());
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let cb = Arc::clone(&bridge);
        client.set_event_sink(Arc::new(move |ev| dispatch_event(&cb, ev)));
        Ok(Self::new_with_transport(Transport::Remote(client), kind_static, &[], bridge, true))
    }

    pub fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        let facts = dispatch_transport!(&mut *self.transport.lock().unwrap(), t => t.open(plan))?;
        self.kind_static = intern_kind(&facts.kind);
        self.facts = Some(facts.clone());
        Ok(facts)
    }

    pub fn apply(&self, mut mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let mut transport = self.transport.lock().unwrap();
        let pending = std::mem::take(&mut *self.pending_inbound.lock().unwrap());
        let flushed = pending.len();
        let backup = (flushed > 0).then(|| {
            let mut combined = Vec::with_capacity(flushed + mutations.len());
            for (instance, channel, cell) in &pending {
                combined.push(ShardMutation::PublishChannel { instance: *instance, channel: *channel, cell: cell.clone() });
            }
            combined.append(&mut mutations);
            mutations = combined;
            pending
        });
        let res = dispatch_transport!(&mut *transport, t => t.apply(mutations));
        let mut ack = match res {
            Ok(ack) => ack,
            Err(err) => {
                if let Some(mut saved) = backup {
                    let mut g = self.pending_inbound.lock().unwrap();
                    saved.append(&mut *g);
                    *g = saved;
                }
                return Err(err);
            }
        };
        if flushed > 0 && ack.results.len() >= flushed { ack.results.drain(0..flushed); }
        Ok(ack)
    }

    pub fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        dispatch_transport!(&mut *self.transport.lock().unwrap(), t => t.fire(packet))
    }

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

    pub fn drain_events(&mut self) -> Vec<ShardEvent> {
        dispatch_transport!(&mut *self.transport.lock().unwrap(), t => t.drain_events())
    }

    pub fn set_event_sink(&mut self, sink: EventSink) {
        self.bridge.lock().unwrap().custom = Some(sink);
    }

    #[must_use]
    pub fn facts(&self) -> Option<&ShardFacts> { self.facts.as_ref() }

    fn apply_single(&self, mutation: ShardMutation) -> Result<ApplyResult> {
        self.apply(vec![mutation])?.results.pop().ok_or_else(|| Error::Invalid("empty ApplyAck from shard".into()))
    }

    pub(crate) fn page_size(&self) -> u32 { self.facts.as_ref().map_or(16, |f| f.page_size.max(1)) }
    pub(crate) fn take_pending_inbound(&self) -> Vec<(InstanceId, u32, Vec<u8>)> { std::mem::take(&mut *self.pending_inbound.lock().unwrap()) }
}

fn dispatch_event(bridge: &Arc<Mutex<EventBridge>>, event: ShardEvent) {
    let (completion, taps, landed, evicted, capacity, custom) = {
        let mut g = bridge.lock().unwrap();
        if let ShardEvent::StepSettled { outbound_cells, outbound_drained, .. } = &event {
            g.outbound_drained.store(*outbound_drained, Ordering::Release);
            for (instance, channel, cell) in outbound_cells {
                g.outbound_cells.entry((*instance, *channel)).or_default().push_back(cell.clone());
            }
        }
        (g.completion.clone(), g.taps.clone(), g.landed.clone(), g.evicted.clone(), g.capacity.clone(), g.custom.clone())
    };
    if let Some(cb) = custom { cb(event.clone()); }
    match event {
        ShardEvent::StepSettled { done, outcome, .. } => if let Some(cb) = completion { cb(done, outcome); },
        ShardEvent::Tapped(t) => if let Some(cb) = taps { cb(t); },
        ShardEvent::CopyLanded { token, landing } => if let Some(cb) = landed { cb(token, landing); },
        ShardEvent::EvictedDroppable { kind, pages } => if let Some(cb) = evicted { cb(kind, pages); },
        ShardEvent::CapacityChanged { target_capacity_pages, pinned_pages, max_fire_tokens, pressure, host_room } => {
            if let Some(cb) = capacity { cb(CapacityUpdate { target_capacity_pages, pinned_pages, max_fire_tokens, pressure, host_room }); }
        }
        ShardEvent::Fault(_) => {}
    }
}

impl Engine for Shard {
    fn kind(&self) -> &'static str { self.kind_static }
    fn device_facts(&self) -> Option<&DeviceFacts> { self.facts.as_ref().and_then(|f| f.device_facts.as_ref()) }
    fn disk_kv_tier(&self) -> bool { self.facts.as_ref().is_none_or(|f| f.disk_kv_tier) }
    fn fire_ceiling(&self) -> Option<FireCeiling> { self.facts.as_ref().and_then(|f| f.fire_ceiling) }
    fn cover_fingerprint(&self) -> Option<String> { self.facts.as_ref().and_then(|f| f.cover_fingerprint.clone()) }
    fn committed_covers(&self) -> &'static [&'static str] { self.committed_covers }
    fn skips_measuring(&self) -> bool { self.facts.as_ref().is_some_and(|f| f.skips_measuring) }
    fn measured_at_load(&self) -> Vec<String> { self.facts.as_ref().map_or_default(|f| f.measured_at_load.clone()) }

    fn host_room(&self) -> Option<engine::HostRoom> {
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.host_room(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => None,
        }
    }

    fn live(&self) -> engine::live::Live {
        dispatch_transport!(&*self.transport.lock().unwrap(), t => t.live())
    }

    fn bind_thread(&mut self) -> Result<()> {
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.bind_thread(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => Ok(()),
        }
    }

    fn load(&mut self, request: LoadRequest) -> Result<Loaded> {
        let facts = self.open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request,
            comm: comm::CommConfig::default(),
            global_analysis: None,
        })?;
        Ok(facts.loaded)
    }

    fn readout_facts(&self) -> Result<ReadoutFacts> {
        Ok(self.facts.as_ref().map_or_default(|f| f.readout_facts))
    }

    fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket> {
        let frame_id = FrameId(self.next_frame_id);
        self.next_frame_id = self.next_frame_id.wrapping_add(1).max(1);
        let page_size = self.page_size();
        let mut pending = self.take_pending_inbound();
        let steps = frame.steps.iter().enumerate().map(|(i, step)| StepPacket {
            control: ControlPlan::Inline(StepControl::from_step(step, page_size)),
            step: step.clone(),
            inbound_cells: if i == 0 { std::mem::take(&mut pending) } else { Vec::new() },
        }).collect();
        let ack = self.fire_pipelined(FramePacket { frame_id, wave_slot: WaveSlot(0), steps })?;
        Ok(FrameTicket { id: ack.frame_id, steps: ack.steps, refused: ack.refused })
    }

    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()> {
        if let ApplyResult::SettledFrame(steps) = self.apply_single(ShardMutation::SettleFrame(ticket.id))?
            && !steps.is_empty()
        {
            ticket.steps = steps;
        }
        Ok(())
    }

    fn completion(&mut self) -> Option<&mut dyn Completion> { Some(self) }
    fn programs(&mut self) -> Option<&mut dyn Programs> { self.facts.as_ref().is_some_and(|f| f.supports_programs).then_some(self as &mut dyn Programs) }
    fn channels(&mut self) -> Option<&mut dyn Channels> { self.facts.as_ref().is_some_and(|f| f.supports_channels).then_some(self as &mut dyn Channels) }
    fn programs_ref(&self) -> Option<&dyn Programs> { self.facts.as_ref().is_some_and(|f| f.supports_programs).then_some(self as &dyn Programs) }
    fn channels_ref(&self) -> Option<&dyn Channels> { self.facts.as_ref().is_some_and(|f| f.supports_channels).then_some(self as &dyn Channels) }
    fn peers(&mut self) -> Option<&mut dyn Peers> { self.facts.as_ref().is_some_and(|f| f.supports_peers).then_some(self as &mut dyn Peers) }
    fn taps(&mut self) -> Option<&mut dyn Taps> { self.facts.as_ref().is_some_and(|f| f.supports_taps).then_some(self as &mut dyn Taps) }
    fn tiers(&mut self) -> Option<&mut dyn Tiers> { self.facts.as_ref().is_some_and(|f| f.supports_tiers).then_some(self as &mut dyn Tiers) }
    fn vm_memory(&mut self) -> Option<&mut dyn VmMemory> { self.facts.as_ref().is_some_and(|f| f.supports_vm_memory).then_some(self as &mut dyn VmMemory) }
}

impl Completion for Shard {
    fn on_complete(&mut self, sink: CompletionSink) { self.bridge.lock().unwrap().completion = Some(sink); }
    fn asynchronous(&self) -> bool { self.facts.as_ref().is_some_and(|f| f.asynchronous) }
    fn publish_landed(&mut self) -> Result<()> { apply_unit!(self, ShardMutation::PublishLanded) }
    fn expect_fire(&mut self, submission: &Step) { let _ = self.apply(vec![ShardMutation::ExpectFire(submission.clone())]); }
}

impl Programs for Shard {
    fn register(&mut self, reg: &ProgramRegistration) -> Result<ProgramId> {
        apply_expect!(self, ShardMutation::RegisterProgram(reg.clone()), ApplyResult::ProgramId(id) => id)
    }
    fn prewarm(&mut self, regs: &[ProgramRegistration]) -> Result<()> {
        apply_unit!(self, ShardMutation::PrewarmPrograms(regs.to_vec()))
    }
    fn prepare(&mut self, reg: &ProgramRegistration) -> Result<ProgramCompile> {
        let reg = reg.clone();
        Ok(Box::new(move || Prepared(Box::new(reg))))
    }
    fn finish(&mut self, prepared: Prepared) -> Result<ProgramId> {
        let reg = prepared.0.downcast::<ProgramRegistration>()
            .map_err(|_| Error::Program("Shard::finish received foreign Prepared payload".into()))?;
        self.register(&reg)
    }
    fn close_program(&mut self, program: ProgramId) -> Result<()> {
        {
            let mut c = self.cache.lock().unwrap();
            c.program_facts.remove(&program);
            c.fire_facts.retain(|(p, _), _| *p != program);
            c.guest_state.retain(|(p, _, _), _| *p != program);
        }
        apply_unit!(self, ShardMutation::CloseProgram(program))
    }
    fn facts(&self, program: ProgramId) -> Result<ProgramFacts> {
        if let Some(v) = self.cache.lock().unwrap().program_facts.get(&program) { return Ok(v.clone()); }
        let v = apply_expect!(self, ShardMutation::ProgramFacts(program), ApplyResult::ProgramFacts(f) => f)?;
        self.cache.lock().unwrap().program_facts.insert(program, v.clone());
        Ok(v)
    }
    fn adapter_key(&self, binding: &InstanceBinding) -> Result<Option<u128>> {
        if self.facts.as_ref().is_some_and(|f| !f.loaded.caps.has_lora) { return Ok(None); }
        apply_expect!(self, ShardMutation::AdapterKey(binding.clone()), ApplyResult::OptU128(k) => k)
    }
    fn fire_facts(&self, program: ProgramId, extents: &BindExtents) -> Result<FireFacts> {
        let key = (program, *extents);
        if let Some(&v) = self.cache.lock().unwrap().fire_facts.get(&key) { return Ok(v); }
        let v = apply_expect!(self, ShardMutation::FireFacts { program, extents: *extents }, ApplyResult::FireFacts(f) => f)?;
        self.cache.lock().unwrap().fire_facts.insert(key, v);
        Ok(v)
    }
    fn guest_state(&self, program: ProgramId, extents: &BindExtents, geometry: eta_ir::registry::GeometryClass) -> Result<GuestState> {
        let key = (program, *extents, geometry);
        if let Some(&v) = self.cache.lock().unwrap().guest_state.get(&key) { return Ok(v); }
        let v = apply_expect!(self, ShardMutation::GuestState { program, extents: *extents, geometry }, ApplyResult::GuestState(s) => s)?;
        self.cache.lock().unwrap().guest_state.insert(key, v);
        Ok(v)
    }
    fn standing_after(&self, binding: &InstanceBinding) -> Result<u64> {
        apply_expect!(self, ShardMutation::StandingAfter(binding.clone()), ApplyResult::U64(b) => b)
    }
    fn rebind(&mut self, rebind: Rebind) -> Result<()> { apply_unit!(self, ShardMutation::RebindSlots(rebind)) }
    fn bind(&mut self, binding: &InstanceBinding) -> Result<BoundInstance> {
        apply_expect!(self, ShardMutation::BindInstance(binding.clone()), ApplyResult::BoundInstance(b) => b)
    }
    fn close(&mut self, id: InstanceId) -> Result<u64> {
        self.pending_inbound.lock().unwrap().retain(|(inst, _, _)| *inst != id);
        self.bridge.lock().unwrap().outbound_cells.retain(|(inst, _), _| *inst != id);
        apply_expect!(self, ShardMutation::CloseInstance(id), ApplyResult::U64(f) => f)
    }
    fn beam_list(&mut self, instance: InstanceId, beam: u32) -> Result<Vec<u32>> {
        apply_expect!(self, ShardMutation::BeamList { instance, beam }, ApplyResult::U32Vec(v) => v)
    }
    fn adapter(&mut self, reg: &AdapterRegistration) -> Result<()> { apply_unit!(self, ShardMutation::RegisterAdapter(reg.clone())) }
}

impl Channels for Shard {
    fn holds(&self, reg: &ChannelRegistration) -> bool {
        if let Some(&(_, v)) = self.cache.lock().unwrap().channel_holds.iter().find(|(k, _)| k.matches(reg)) {
            return v;
        }
        let v = matches!(self.apply_single(ShardMutation::ChannelHolds(reg.clone())), Ok(ApplyResult::Bool(true)));
        self.cache.lock().unwrap().channel_holds.push((ChannelCacheKey::from_registration(reg), v));
        v
    }
    fn ring_facts(&self, reg: &ChannelRegistration) -> Result<Option<RingFacts>> {
        if let Some(&(_, v)) = self.cache.lock().unwrap().ring_facts.iter().find(|(k, _)| k.matches(reg)) {
            return Ok(v);
        }
        let v = apply_expect!(self, ShardMutation::RingFacts(reg.clone()), ApplyResult::RingFacts(f) => f)?;
        self.cache.lock().unwrap().ring_facts.push((ChannelCacheKey::from_registration(reg), v));
        Ok(v)
    }
    fn open(&mut self, reg: &ChannelRegistration) -> Result<RegisteredChannel> {
        apply_expect!(self, ShardMutation::OpenChannel(reg.clone()), ApplyResult::RegisteredChannel(c) => c)
    }
    fn close(&mut self, id: ChannelId) -> Result<()> { apply_unit!(self, ShardMutation::CloseChannel(id)) }
    fn publish(&mut self, instance: InstanceId, channel: u32, cell: &[u8]) -> Result<bool> {
        if self.piggyback_channels && self.facts.as_ref().is_some_and(|f| f.asynchronous) {
            self.pending_inbound.lock().unwrap().push((instance, channel, cell.to_vec()));
            return Ok(true);
        }
        apply_expect!(self, ShardMutation::PublishChannel { instance, channel, cell: cell.to_vec() }, ApplyResult::Bool(ok) => ok)
    }
    fn take(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>> {
        {
            let mut b = self.bridge.lock().unwrap();
            if let Some(q) = b.outbound_cells.get_mut(&(instance, channel))
                && let Some(bytes) = q.pop_front()
            {
                return Ok(Some(bytes));
            }
            if self.piggyback_channels && b.outbound_drained.load(Ordering::Acquire) {
                return Ok(None);
            }
        }
        apply_expect!(self, ShardMutation::TakeChannel { instance, channel }, ApplyResult::OptBytes(b) => b)
    }
}

impl Peers for Shard {
    fn export(&self) -> Option<KvHandle> { None }
    fn layout(&self) -> Option<state::PageLayout> { None }
    fn read(&mut self, slots: &[u32]) -> Result<Vec<u8>> {
        apply_expect!(self, ShardMutation::ReadPeerKv(slots.to_vec()), ApplyResult::Bytes(b) => b)
    }
    fn write(&mut self, slots: &[u32], bytes: &[u8]) -> Result<()> {
        apply_unit!(self, ShardMutation::WritePeerKv { slots: slots.to_vec(), bytes: bytes.to_vec() })
    }
    fn export_kv_to_pool(&mut self, pool_addr: &str, logical_keys: &[[u8; 32]], pages: &[u32]) -> Result<(u64, Vec<state::ShardLayout>)> {
        apply_expect!(
            self,
            ShardMutation::ExportKvToPool { pool_addr: pool_addr.into(), logical_keys: logical_keys.to_vec(), pages: pages.to_vec() },
            ApplyResult::KvExported { bytes_transferred, layout } => (bytes_transferred, vec![*layout])
        )
    }
    fn import_kv_from_pool(&mut self, pool_addr: &str, src_layouts: &[state::ShardLayout], logical_keys: &[[u8; 32]], local_pages: &[u32]) -> Result<u64> {
        apply_expect!(
            self,
            ShardMutation::ImportKvFromPool { pool_addr: pool_addr.into(), src_layouts: src_layouts.to_vec(), logical_keys: logical_keys.to_vec(), local_pages: local_pages.to_vec() },
            ApplyResult::KvImported { bytes_transferred } => bytes_transferred
        )
    }
}

impl Taps for Shard {
    fn groups(&self) -> Option<TapGroups> { self.facts.as_ref().and_then(|f| f.tap_groups.clone()) }
    fn subscribe(&mut self, sink: TapSink) { self.bridge.lock().unwrap().taps = Some(sink); }
}

impl Tiers for Shard {
    fn copy(&mut self, copy: &SlotCopy) -> Result<()> {
        let _ = apply_expect!(self, ShardMutation::CopySlots { copy: copy.clone(), token: None }, ApplyResult::Bool(ok) => ok)?;
        Ok(())
    }
    fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> Result<bool> {
        apply_expect!(self, ShardMutation::CopySlots { copy: copy.clone(), token: Some(token) }, ApplyResult::Bool(ok) => ok)
    }
    fn on_landed(&mut self, sink: LandingSink) { self.bridge.lock().unwrap().landed = Some(sink); }
    fn settle(&mut self) -> Result<()> { apply_unit!(self, ShardMutation::SettleCopies) }
    fn read(&mut self, _slots: &[(ShapeId, Vec<u32>)]) -> Result<Vec<u8>> {
        Err(Error::unsupported(self.kind(), "read_tier_slots"))
    }
    fn write(&mut self, _slots: &[(ShapeId, Vec<u32>)], _bytes: &[u8]) -> Result<()> {
        Err(Error::unsupported(self.kind(), "write_tier_slots"))
    }
    fn copy_kv(&mut self, copy: &KvCopy) -> Result<()> { apply_unit!(self, ShardMutation::CopyKv(copy.clone())) }
    fn copy_state(&mut self, copy: &StateCopy) -> Result<()> { apply_unit!(self, ShardMutation::CopyState(copy.clone())) }
}

impl VmMemory for Shard {
    fn alloc_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::AllocPages { kind, pages: pages.to_vec() })
    }
    fn clone_pages(&mut self, kind: engine::wire::PageKind, pairs: &[(u32, u32)]) -> Result<()> {
        if pairs.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::ClonePages { kind, pairs: pairs.to_vec() })
    }
    fn unpin_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32], mode: engine::wire::UnpinMode) -> Result<()> {
        if pages.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::UnpinPages { kind, pages: pages.to_vec(), mode })
    }
    fn pin_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::PinPages { kind, pages: pages.to_vec() })
    }
    fn free_pages(&mut self, kind: engine::wire::PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::FreePages { kind, pages: pages.to_vec() })
    }
    fn alloc_record(&mut self, id: u32) -> Result<()> { apply_unit!(self, ShardMutation::AllocRecord(id)) }
    fn fork_record(&mut self, src: u32, dst: u32) -> Result<()> { apply_unit!(self, ShardMutation::ForkRecord { src, dst }) }
    fn unpin_records(&mut self, records: &[u32], mode: engine::wire::UnpinMode) -> Result<()> {
        if records.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::UnpinRecords { records: records.to_vec(), mode })
    }
    fn pin_records(&mut self, records: &[u32]) -> Result<()> {
        if records.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::PinRecords(records.to_vec()))
    }
    fn free_records(&mut self, records: &[u32]) -> Result<()> {
        if records.is_empty() { return Ok(()); }
        apply_unit!(self, ShardMutation::FreeRecords(records.to_vec()))
    }
    fn ensure_fire_tokens(&mut self, min_tokens: u32) -> Result<u32> {
        apply_expect!(self, ShardMutation::EnsureFireTokens(min_tokens), ApplyResult::U32(n) => n)
    }
    fn update_budget(&mut self, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> {
        apply_unit!(self, ShardMutation::UpdateBudget { device_bytes, yield_ratio })
    }
    fn apply_vm_batch(&mut self, mutations: Vec<ShardMutation>) -> Result<()> {
        if !mutations.is_empty() { let _ = self.apply(mutations)?; }
        Ok(())
    }
    fn shard_layouts(&self) -> Vec<state::ShardLayout> {
        self.facts.as_ref().and_then(|f| f.shard_layout.clone()).into_iter().collect()
    }
    fn on_evicted(&mut self, sink: EvictionSink) { self.bridge.lock().unwrap().evicted = Some(sink); }
    fn on_capacity(&mut self, sink: CapacitySink) { self.bridge.lock().unwrap().capacity = Some(sink); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::caps::{Capabilities, DeviceFacts, FireLimits, GuestCost, HostOps, LibraryForms, MixedLanes, PoolFacts};
    use engine::chunk::ChunkFacts;
    use engine::fire::{FireId, FireTicket, KvDelta, Lane, LaneReadout, Readout};
    use engine::load::{Budgets, Checkpoint, LoadFacts, Residency};
    use engine::transfer::MemoryDomain;
    use engine::wire::{CommId, PageKind, UnpinMode};
    use engine::{StatedSteps, StepDone, StepOutcome, StepRules};
    use eta_ir::registry::{GeometryClass, PortMask};

    pub(crate) fn test_caps() -> Capabilities {
        Capabilities {
            device: DeviceFacts {
                backend: "cpu".into(), domain: MemoryDomain::HostPinned, sms: 1, unified_memory: true,
                fp8_native: false, native_mxfp4_moe: false, storage_alignment: 64, storage_max_tile_bytes: 0,
                codegen_backend: None, library_forms: LibraryForms::default(),
            },
            pools: PoolFacts::default(), chunks: ChunkFacts::default(),
            limits: FireLimits { max_lanes: 16, max_tokens: 2048, max_page_refs: 256, max_context: 2048, prefill_rows: 0, prefill_lanes: 0, max_readouts: 0, replayed_rows: 0, dispatch_depth: 1 },
            ports: PortMask::NONE, geometry: GeometryClass::Host, kv_handle: None, media_encode: false,
            rs_verbs: false, windowed_state: false, rs_snapshots: 0, bidirectional_attention: false,
            adapter_attachments: false, has_lora: false, has_attn_page_mask: false, draft_block: 0,
            draft_mask_token: 0, draft_proposals_from: 0, facts: poem_ir::Facts::default(), inputs: Vec::new(),
            classes: poem_ir::LaneClasses::default(), guest_cost: GuestCost::default(), frames_in_flight: 1,
            mixed_lanes: MixedLanes::default(), host_ops: HostOps::default(), steps: StatedSteps::default(),
            pages_per_lane: false, hold_for_arrivals: false,
        }
    }

    fn test_load_request() -> LoadRequest {
        LoadRequest {
            trace: poem_ir::Trace {
                name: "test".into(), platform: poem_ir::Platform::Cuda, params: Vec::new(), caches: Vec::new(),
                values: Vec::new(), nodes: Vec::new(), outputs: Vec::new(), drafter: None,
                facts: poem_ir::Facts::default(), inputs: Vec::new(),
            },
            checkpoint: Checkpoint::None, budgets: Budgets::default(), residency: Residency::default(),
            ordinal: 0, frames_in_flight: 1, steps: StepRules::default(),
        }
    }

    struct MockBackend { sink: Option<EventSink>, pinned: Vec<u32>, max_tokens: u32, last_control: Option<StepControl> }
    impl MockBackend { fn new() -> Self { Self { sink: None, pinned: Vec::new(), max_tokens: 2048, last_control: None } } }

    impl Backend for MockBackend {
        fn kind(&self) -> &str { "cpu" }
        fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
            if plan.handshake.protocol_version != engine::wire::WIRE_PROTOCOL_VERSION { return Err(Error::Load("bad protocol".into())); }
            Ok(ShardFacts {
                kind: "cpu".into(), page_size: plan.request.budgets.page_size.max(1),
                loaded: Loaded { caps: test_caps(), facts: LoadFacts::default() },
                device_facts: None, readout_facts: ReadoutFacts::default(), fire_ceiling: None,
                tap_groups: None, cover_fingerprint: None, committed_covers: Vec::new(),
                skips_measuring: true, measured_at_load: Vec::new(), asynchronous: false, disk_kv_tier: false,
                supports_programs: false, supports_channels: false, supports_peers: false,
                supports_taps: false, supports_tiers: false, supports_vm_memory: false, shard_layout: None,
            })
        }
        fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            let results = mutations.into_iter().map(|m| match m {
                ShardMutation::AllocPages { pages, .. } | ShardMutation::PinPages { pages, .. } => { self.pinned.extend(pages); ApplyResult::Unit }
                ShardMutation::UnpinPages { kind, pages, mode } => {
                    self.pinned.retain(|p| !pages.contains(p));
                    if mode == UnpinMode::Droppable && let Some(s) = &self.sink { s(ShardEvent::EvictedDroppable { kind, pages }); }
                    ApplyResult::Unit
                }
                ShardMutation::EnsureFireTokens(n) => { self.max_tokens = self.max_tokens.max(n); ApplyResult::U32(self.max_tokens) }
                _ => ApplyResult::Unit,
            }).collect();
            Ok(ApplyAck { results })
        }
        fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
            let mut tickets = Vec::with_capacity(packet.steps.len());
            for (idx, sp) in packet.steps.iter().enumerate() {
                if sp.step.lanes.iter().any(|l| l.tokens.contains(&9999)) { return Err(Error::lane(0, "bad token 9999")); }
                self.last_control = Some(sp.control.base().clone());
                let readouts = sp.step.lanes.iter().map(|l| LaneReadout {
                    output: "logits".into(), rows: 1, width: 4,
                    values: vec![l.tokens.first().copied().unwrap_or(0) as f32; 4], clips: Vec::new(),
                }).collect();
                tickets.push(FireTicket { id: FireId(idx as u64 + 1), readouts });
                if let Some(s) = &self.sink {
                    s(ShardEvent::StepSettled { done: StepDone { frame: packet.frame_id, step: idx as u32 }, outcome: StepOutcome::committed(), outbound_cells: Vec::new(), outbound_drained: false });
                }
            }
            Ok(FrameAck { frame_id: packet.frame_id, steps: tickets, refused: Vec::new() })
        }
        fn set_event_sink(&mut self, sink: EventSink) { self.sink = Some(sink); }
    }

    fn sample_step(token: u32) -> Step {
        Step { lanes: vec![Lane { slot: 0, tokens: vec![token], positions: vec![0], kv: KvDelta::default(), readout: Readout::Last, ..Lane::default() }], ..Step::default() }
    }

    fn exercise_shard(mut shard: Shard) {
        let seen = Arc::new(Mutex::new(Vec::<ShardEvent>::new()));
        let seen_cb = Arc::clone(&seen);
        shard.set_event_sink(Arc::new(move |ev| seen_cb.lock().unwrap().push(ev)));

        assert!(shard.open(ShardLoadPlan {
            handshake: ShardHandshake { protocol_version: 99, ..ShardHandshake::default() },
            coord: ShardCoord::default(), request: test_load_request(), comm: comm::CommConfig::default(), global_analysis: None,
        }).is_err());

        let facts = shard.open(ShardLoadPlan {
            handshake: ShardHandshake::default(), coord: ShardCoord::default(),
            request: test_load_request(), comm: comm::CommConfig::default(), global_analysis: None,
        }).expect("open shard");
        assert_eq!(facts.kind, "cpu");

        let ack = shard.apply(vec![
            ShardMutation::AllocPages { kind: PageKind::Kv, pages: vec![1, 2] },
            ShardMutation::UnpinPages { kind: PageKind::Kv, pages: vec![2], mode: UnpinMode::Droppable },
            ShardMutation::EnsureFireTokens(4096),
        ]).expect("apply mutations");
        assert!(matches!(ack.results.last(), Some(ApplyResult::U32(4096))));

        let step = sample_step(42);
        let ctrl = StepControl::from_step(&step, 16);
        let fired = shard.fire(FramePacket {
            frame_id: FrameId(7), wave_slot: WaveSlot(1),
            steps: vec![StepPacket { step, control: ControlPlan::Overlay { host_base: ctrl, device_lane_mask: vec![1], comm_id: CommId(3) }, inbound_cells: Vec::new() }],
        }).expect("fire overlay");
        assert_eq!((fired.frame_id, &fired.steps[0].readouts[0].values), (FrameId(7), &vec![42.0; 4]));

        let bad = sample_step(9999);
        let err = shard.fire(FramePacket {
            frame_id: FrameId(8), wave_slot: WaveSlot(0),
            steps: vec![StepPacket { control: ControlPlan::Inline(StepControl::from_step(&bad, 16)), step: bad, inbound_cells: Vec::new() }],
        }).expect_err("lane refusal");
        assert!(matches!(err, Error::Lanes(ref l) if l.len() == 1 && l[0].lane == 0));

        let _ = shard.drain_events();
        let events = seen.lock().unwrap();
        assert!(events.iter().any(|e| matches!(e, ShardEvent::EvictedDroppable { kind: PageKind::Kv, pages } if pages == &[2])));
        assert!(events.iter().any(|e| matches!(e, ShardEvent::StepSettled { done, .. } if done.frame == FrameId(7))));
    }

    #[test]
    fn shard_local_protocol_round_trip() { exercise_shard(Shard::local(Box::new(MockBackend::new()))); }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shard_loopback_wire_serialization_round_trip() { exercise_shard(Shard::loopback(Box::new(MockBackend::new()))); }

    #[test]
    fn shard_apply_preserves_pending_inbound_on_error() {
        struct FailOnce { fail_next: bool }
        impl Backend for FailOnce {
            fn kind(&self) -> &str { "cpu" }
            fn open(&mut self, _: ShardLoadPlan) -> Result<ShardFacts> { Err(Error::unsupported("cpu", "open")) }
            fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
                if self.fail_next { self.fail_next = false; return Err(Error::Device("transient".into())); }
                Ok(ApplyAck { results: vec![ApplyResult::Unit; mutations.len()] })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> { Ok(FrameAck { frame_id: p.frame_id, ..Default::default() }) }
        }
        let shard = Shard::local(Box::new(FailOnce { fail_next: true }));
        shard.pending_inbound.lock().unwrap().push((InstanceId(7), 2, vec![1, 2, 3, 4]));
        assert!(shard.apply(vec![ShardMutation::LiveTallies]).is_err());
        assert_eq!(shard.pending_inbound.lock().unwrap().len(), 1);
        assert_eq!(shard.apply(vec![ShardMutation::LiveTallies]).unwrap().results.len(), 1);
        assert!(shard.pending_inbound.lock().unwrap().is_empty());
    }
}
