//! `crates/shard`: Value-stream `Shard` protocol endpoints (`Shard::local`,
//! `Shard::loopback`, and `Shard::connect`) and [`ShardCore`] wrapping any
//! [`engine::driver::DeviceDriver`] behind [`engine::wire::Backend`].

pub mod core;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod dispatch;
pub mod group;
#[cfg(not(target_arch = "wasm32"))]
pub mod loopback;
#[cfg(not(target_arch = "wasm32"))]
pub mod remote;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod snapshot_store;
pub mod vm_pool;

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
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
    ApplyAck, ApplyResult, Backend, ControlPlan, EventSink, FrameAck, FramePacket, PageKind,
    ShardCoord, ShardEvent, ShardFacts, ShardHandshake, ShardLoadPlan, ShardMutation, StepControl,
    StepPacket, UnpinMode, WaveSlot,
};
use engine::{
    CapacitySink, CapacityUpdate, CompletionSink, EvictionSink, Prepared, ProgramCompile,
    TapGroups, TapSink,
};

#[cfg(not(target_arch = "wasm32"))]
pub use snapshot_store::{drop_local_snapshot, lock_store};

/// The local shards' store beside their runtime's named snapshots.
pub fn local_snapshot_dir(root: &std::path::Path) -> std::path::PathBuf {
    root.join("shards")
}

pub use core::ShardCore;
pub use group::{DRAIN_GRACE, DrainReport};

/// Ends a shard's peer waits from another thread (`Shard::peer_abort`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type PeerAbort = Box<dyn Fn(&str) + Send + Sync>;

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
    evicted: Option<EvictionSink>,
    capacity: Option<CapacitySink>,
    /// Where the shard's own fatal fault goes when no `custom` sink (a
    /// multi-shard group's) takes every event: a solo group's.
    fault: Option<engine::DeviceFaultSink>,
    custom: Option<EventSink>,
    outbound_cells: HashMap<(InstanceId, u32), VecDeque<Vec<u8>>>,
    outbound_drained: AtomicBool,
    /// Cells the engine's own take returned before the step that put them
    /// told them: each one's telling, when it comes, is dropped.
    taken_ahead: HashMap<(InstanceId, u32), u32>,
    /// The instances each posted step attaches, until it settles, and how
    /// many such steps each instance has in flight: a take of one waits for
    /// them where the engine tells its cells with its steps.
    posted: HashMap<(engine::FrameId, u32), VecDeque<Vec<InstanceId>>>,
    in_flight: HashMap<InstanceId, u32>,
    /// Whether the engine tells the cells its steps put with them.
    tells_cells: bool,
    settled: Arc<std::sync::Condvar>,
}

/// Independently scheduled execution domain speaking (`Open`, `Apply`, `Fire`, `<- ShardEvent`).
pub struct Shard {
    transport: Arc<Mutex<Transport>>,
    kind_static: &'static str,
    committed_covers: &'static [&'static str],
    facts: Option<ShardFacts>,
    next_frame_id: u64,
    bridge: Arc<Mutex<EventBridge>>,
    fire_facts: Mutex<HashMap<ProgramId, FireFacts>>,
    latest_live_tallies: Mutex<Vec<(String, u64)>>,
    is_local: bool,
    is_remote: bool,
    piggyback_channels: bool,
    pending_inbound: Mutex<Vec<(InstanceId, u32, Vec<u8>)>>,
}

fn intern_kind(kind: &str) -> &'static str {
    const KINDS: &[&str] = &[
        "cuda", "rocm", "metal", "vulkan", "wgpu", "xla", "cerebras", "cpu",
    ];
    KINDS
        .iter()
        .copied()
        .find(|&k| k == kind)
        .unwrap_or("shard")
}

/// Posts to a shard from a thread other than its owner's: what the group
/// holds back until an earlier step of the frame settles.
#[derive(Clone)]
pub struct Poster {
    transport: Arc<Mutex<Transport>>,
    is_remote: bool,
}

impl Poster {
    /// [`Shard::post_fire`] of a packet [`Shard::note_posted`] already noted.
    pub fn post_noted(&self, packet: FramePacket) -> Result<FrameAck> {
        let shapes: Vec<_> = if self.is_remote {
            packet.steps.iter().map(|s| s.step.shape).collect()
        } else {
            Vec::new()
        };
        let mut transport = self.transport.lock().unwrap();
        let ack = match &mut *transport {
            Transport::Local(b) => b.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.fire_async(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.fire_async(packet),
        }?;
        if self.is_remote {
            let live = dispatch_transport!(&*transport, t => t.live());
            for shape in shapes.into_iter().take(ack.steps.len()) {
                live.fired(shape);
            }
        }
        Ok(ack)
    }

    /// Applies `mutations` on the shard, waiting for its answer.
    pub fn apply(&self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        dispatch_transport!(&mut *self.transport.lock().unwrap(), t => t.apply(mutations))
    }
}

impl Shard {
    fn new_with_transport(
        transport: Transport,
        kind_static: &'static str,
        committed_covers: &'static [&'static str],
        bridge: Arc<Mutex<EventBridge>>,
        piggyback_channels: bool,
    ) -> Self {
        let is_local = matches!(transport, Transport::Local(_));
        #[cfg(not(target_arch = "wasm32"))]
        let is_remote = matches!(transport, Transport::Remote(_));
        #[cfg(target_arch = "wasm32")]
        let is_remote = false;
        Self {
            transport: Arc::new(Mutex::new(transport)),
            kind_static,
            committed_covers,
            facts: None,
            next_frame_id: 1,
            bridge,
            fire_facts: Mutex::new(HashMap::new()),
            latest_live_tallies: Mutex::new(Vec::new()),
            is_local,
            is_remote,
            piggyback_channels,
            pending_inbound: Mutex::new(Vec::new()),
        }
    }

    pub fn local(mut backend: Box<dyn Backend>) -> Self {
        let (kind_static, covers) = (
            intern_kind(backend.kind()),
            backend.committed_covers_static(),
        );
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let cb = Arc::clone(&bridge);
        backend.set_event_sink(Arc::new(move |ev| dispatch_event(&cb, ev)));
        Self::new_with_transport(
            Transport::Local(backend),
            kind_static,
            covers,
            bridge,
            false,
        )
    }

    pub fn local_opened(backend: Box<dyn Backend>, facts: ShardFacts) -> Self {
        let kind_static = intern_kind(&facts.kind);
        Self::local_opened_with_kind(backend, kind_static, facts)
    }

    pub fn local_opened_with_kind(
        backend: Box<dyn Backend>,
        kind_static: &'static str,
        facts: ShardFacts,
    ) -> Self {
        let mut shard = Self::local(backend);
        shard.kind_static = kind_static;
        shard.facts = Some(facts);
        shard
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn loopback(backend: Box<dyn Backend>) -> Self {
        let kind_static = intern_kind(backend.kind());
        let mut client = loopback::LoopbackClient::spawn(backend);
        let covers = client.committed_covers_static();
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let cb = Arc::clone(&bridge);
        client.set_event_sink(Arc::new(move |ev| dispatch_event(&cb, ev)));
        Self::new_with_transport(
            Transport::Loopback(client),
            kind_static,
            covers,
            bridge,
            true,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn connect(addr: &str, cfg: remote::RemoteConnectConfig) -> Result<Self> {
        let mut client = remote::RemoteClient::connect(addr, cfg)?;
        let kind_static = intern_kind(client.backend_kind());
        let bridge = Arc::new(Mutex::new(EventBridge::default()));
        let cb = Arc::clone(&bridge);
        client.set_event_sink(Arc::new(move |ev| dispatch_event(&cb, ev)));
        Ok(Self::new_with_transport(
            Transport::Remote(client),
            kind_static,
            &[],
            bridge,
            true,
        ))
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
                combined.push(ShardMutation::PublishChannel {
                    instance: *instance,
                    channel: *channel,
                    cell: cell.clone(),
                });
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
        if flushed > 0 && ack.results.len() >= flushed {
            ack.results.drain(0..flushed);
        }
        Ok(ack)
    }

    pub fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let shapes: Vec<_> = if self.is_remote {
            packet.steps.iter().map(|s| s.step.shape).collect()
        } else {
            Vec::new()
        };
        let ack = dispatch_transport!(&mut *self.transport.lock().unwrap(), t => t.fire(packet))?;
        if self.is_remote {
            let live = self.live();
            for shape in shapes.into_iter().take(ack.steps.len()) {
                live.fired(shape);
            }
            if !ack.live_tallies.is_empty() {
                *self.latest_live_tallies.lock().unwrap() = ack.live_tallies.clone();
            }
        }
        Ok(ack)
    }

    /// Whether this shard runs posted work on a worker of its own, so
    /// [`Shard::post_fire`] and [`Shard::post_apply`] return without
    /// waiting on it.
    #[must_use]
    pub fn posts(&self) -> bool {
        !self.is_local
    }

    /// Queues `packet` behind this shard's earlier work and returns without
    /// waiting on it: its steps settle as [`ShardEvent::StepSettled`]s,
    /// whatever the backend's completion, since it runs on the shard's own
    /// worker. A shard with no worker ([`Shard::posts`] false) fires it here.
    pub fn post_fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        self.note_posted(&packet);
        self.poster().post_noted(packet)
    }

    /// Notes `packet`'s steps as in flight ahead of posting it, so a take of
    /// an instance one attaches waits for its telling from now on: a step
    /// the group holds back until the one before it in its frame settles is
    /// noted when it is held.
    pub fn note_posted(&self, packet: &FramePacket) {
        let mut b = self.bridge.lock().unwrap();
        for (index, sp) in packet.steps.iter().enumerate() {
            let instances: Vec<InstanceId> = sp
                .step
                .attachments
                .iter()
                .filter(|a| !a.adapter_only)
                .map(|a| a.instance)
                .collect();
            if instances.is_empty() {
                continue;
            }
            for &instance in &instances {
                *b.in_flight.entry(instance).or_default() += 1;
            }
            b.posted
                .entry((packet.frame_id, u32::try_from(index).unwrap_or(u32::MAX)))
                .or_default()
                .push_back(instances);
        }
    }

    /// A handle that posts to this shard from another thread.
    #[must_use]
    pub fn poster(&self) -> Poster {
        Poster {
            transport: Arc::clone(&self.transport),
            is_remote: self.is_remote,
        }
    }

    /// Queues `mutations` behind this shard's earlier work without waiting
    /// on them: a failure is a [`ShardEvent::Fault`]. Channel cells waiting
    /// to land, or a shard with no worker, apply them here.
    pub fn post_apply(&self, mutations: Vec<ShardMutation>) -> Result<()> {
        if !self.pending_inbound.lock().unwrap().is_empty() {
            return self.apply(mutations).map(|_| ());
        }
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.apply(mutations).map(|_| ()),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.apply_posted(&mutations),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.apply_posted(&mutations),
        }
    }

    pub fn fire_pipelined(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let shapes: Vec<_> = if self.is_remote {
            packet.steps.iter().map(|s| s.step.shape).collect()
        } else {
            Vec::new()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let is_async = !packet.barrier && self.facts.as_ref().is_some_and(|f| f.asynchronous);
        let ack = match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) if is_async => c.fire_async(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(c) => c.fire(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) if is_async => c.fire_async(packet),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(c) => c.fire(packet),
        }?;
        if self.is_remote {
            let live = self.live();
            for shape in shapes.into_iter().take(ack.steps.len()) {
                live.fired(shape);
            }
            if !ack.live_tallies.is_empty() {
                *self.latest_live_tallies.lock().unwrap() = ack.live_tallies.clone();
            }
        }
        Ok(ack)
    }

    #[must_use]
    pub fn live_tallies_snapshot(&self) -> Vec<(String, u64)> {
        // Local and loopback shards share the backend's live atomic counters
        // directly; read them fresh instead of returning a cached FireAck
        // snapshot. Only remote shards rely on the latest FireAck snapshot.
        if !self.is_remote {
            return self.live().snapshot();
        }
        let cached = self.latest_live_tallies.lock().unwrap();
        if !cached.is_empty() {
            return cached.clone();
        }
        drop(cached);
        self.live().snapshot()
    }

    pub fn drain_events(&mut self) -> Vec<ShardEvent> {
        dispatch_transport!(&mut *self.transport.lock().unwrap(), t => t.drain_events())
    }

    pub fn set_event_sink(&mut self, sink: EventSink) {
        self.bridge.lock().unwrap().custom = Some(sink);
    }

    #[must_use]
    pub fn facts(&self) -> Option<&ShardFacts> {
        self.facts.as_ref()
    }

    fn apply_single(&self, mutation: ShardMutation) -> Result<ApplyResult> {
        self.apply(vec![mutation])?
            .results
            .pop()
            .ok_or_else(|| Error::Invalid("empty ApplyAck from shard".into()))
    }

    pub(crate) fn page_size(&self) -> u32 {
        self.facts.as_ref().map_or(16, |f| f.page_size.max(1))
    }
    pub(crate) fn take_pending_inbound(&self) -> Vec<(InstanceId, u32, Vec<u8>)> {
        std::mem::take(&mut *self.pending_inbound.lock().unwrap())
    }
}

fn dispatch_event(bridge: &Arc<Mutex<EventBridge>>, event: ShardEvent) {
    let (completion, taps, evicted, capacity, fault, custom) = {
        let mut g = bridge.lock().unwrap();
        if let ShardEvent::StepSettled {
            outbound_cells,
            outbound_drained,
            ..
        } = &event
        {
            g.outbound_drained
                .store(*outbound_drained, Ordering::Release);
            if !outbound_cells.is_empty() {
                g.tells_cells = true;
            }
            for (instance, channel, cell) in outbound_cells {
                let key = (*instance, *channel);
                if let Some(ahead) = g.taken_ahead.get_mut(&key)
                    && *ahead > 0
                {
                    *ahead -= 1;
                    continue;
                }
                g.outbound_cells
                    .entry(key)
                    .or_default()
                    .push_back(cell.clone());
            }
        }
        if let ShardEvent::StepSettled { done, .. } = &event
            && let Some(instances) = g
                .posted
                .get_mut(&(done.frame, done.step))
                .and_then(VecDeque::pop_front)
        {
            if g.posted
                .get(&(done.frame, done.step))
                .is_some_and(VecDeque::is_empty)
            {
                g.posted.remove(&(done.frame, done.step));
            }
            for instance in instances {
                if let Some(n) = g.in_flight.get_mut(&instance) {
                    *n = n.saturating_sub(1);
                    if *n == 0 {
                        g.in_flight.remove(&instance);
                    }
                }
            }
        }
        if matches!(event, ShardEvent::Fault(_)) {
            g.posted.clear();
            g.in_flight.clear();
        }
        g.settled.notify_all();
        (
            g.completion.clone(),
            g.taps.clone(),
            g.evicted.clone(),
            g.capacity.clone(),
            g.fault.clone(),
            g.custom.clone(),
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
        ShardEvent::Tapped(t) => {
            if let Some(cb) = taps {
                cb(t);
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
        ShardEvent::Fault(reason) => {
            if let Some(cb) = fault {
                cb(reason);
            }
        }
    }
}

impl Shard {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        self.kind_static
    }

    /// Optional base TCP data port advertised by a remote shard for direct P2P
    /// / stage-local communicators.
    #[must_use]
    pub fn data_port(&self) -> Option<u16> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Transport::Remote(client) = &*self.transport.lock().unwrap() {
            return client.data_port();
        }
        None
    }

    /// Ends the peer waits of this shard's open (`comm::abort_peer_waits`),
    /// callable from another thread while the open is in flight: a remote
    /// shard is told over its connection, a shard in this process directly.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn peer_abort(&self) -> PeerAbort {
        if let Transport::Remote(client) = &*self.transport.lock().unwrap() {
            return Box::new(client.peer_abort());
        }
        Box::new(comm::abort_peer_waits)
    }

    /// Optional interface IPs advertised by a remote shard (`--comm-advertise`).
    #[must_use]
    pub fn comm_advertise(&self) -> Vec<String> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Transport::Remote(client) = &*self.transport.lock().unwrap() {
            return client.comm_advertise().to_vec();
        }
        Vec::new()
    }
    #[must_use]
    pub fn device_facts(&self) -> Option<&DeviceFacts> {
        self.facts.as_ref().and_then(|f| f.device_facts.as_ref())
    }
    #[must_use]
    pub fn disk_kv_tier(&self) -> bool {
        self.facts.as_ref().is_none_or(|f| f.disk_kv_tier)
    }
    #[must_use]
    /// The engine's fire ceiling: as its load stated it, else as the engine
    /// states it before any load (a remote shard's at its handshake).
    pub fn fire_ceiling(&self) -> Option<FireCeiling> {
        if let Some(facts) = &self.facts {
            return facts.fire_ceiling;
        }
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.fire_ceiling(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Remote(client) => client.fire_ceiling(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) => None,
        }
    }
    #[must_use]
    pub fn cover_fingerprint(&self) -> Option<String> {
        self.facts
            .as_ref()
            .and_then(|f| f.cover_fingerprint.clone())
    }
    #[must_use]
    pub fn committed_covers(&self) -> &'static [&'static str] {
        self.committed_covers
    }
    #[must_use]
    pub fn skips_measuring(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.skips_measuring)
    }
    #[must_use]
    pub fn measured_at_load(&self) -> Vec<String> {
        self.facts
            .as_ref()
            .map_or_default(|f| f.measured_at_load.clone())
    }
    #[must_use]
    pub fn asynchronous(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.asynchronous)
    }
    #[must_use]
    pub fn supports_programs(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.supports_programs)
    }
    #[must_use]
    pub fn supports_channels(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.supports_channels)
    }
    #[must_use]
    pub fn supports_peers(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.supports_peers)
    }
    #[must_use]
    pub fn supports_taps(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.supports_taps)
    }
    #[must_use]
    pub fn supports_vm_memory(&self) -> bool {
        self.facts.as_ref().is_some_and(|f| f.supports_vm_memory)
    }

    #[must_use]
    pub fn host_room(&self) -> Option<engine::HostRoom> {
        match &*self.transport.lock().unwrap() {
            Transport::Local(b) => b.host_room(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => None,
        }
    }

    #[must_use]
    pub fn live(&self) -> engine::live::Live {
        dispatch_transport!(&*self.transport.lock().unwrap(), t => t.live())
    }

    pub fn bind_thread(&mut self) -> Result<()> {
        match &mut *self.transport.lock().unwrap() {
            Transport::Local(b) => b.bind_thread(),
            #[cfg(not(target_arch = "wasm32"))]
            Transport::Loopback(_) | Transport::Remote(_) => Ok(()),
        }
    }

    pub fn load(&mut self, request: LoadRequest) -> Result<Loaded> {
        let facts = self.open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request,
            comm: comm::CommConfig::default(),
            global_analysis: None,
        })?;
        Ok(facts.loaded)
    }

    pub fn readout_facts(&self) -> Result<ReadoutFacts> {
        Ok(self.facts.as_ref().map_or_default(|f| f.readout_facts))
    }

    pub fn submit(&mut self, frame: &FrameSubmission) -> Result<FrameTicket> {
        let frame_id = FrameId(self.next_frame_id);
        self.next_frame_id = self.next_frame_id.wrapping_add(1).max(1);
        let page_size = self.page_size();
        let mut pending = self.take_pending_inbound();
        let barrier = self.bridge.lock().unwrap().completion.is_none();
        if self.is_local && pending.is_empty() {
            match &mut *self.transport.lock().unwrap() {
                Transport::Local(b) => return b.fire_local(frame_id, frame, page_size, barrier),
                #[cfg(not(target_arch = "wasm32"))]
                _ => {}
            }
        }
        let steps = frame
            .steps
            .iter()
            .enumerate()
            .map(|(i, step)| StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(step, page_size)),
                step: step.clone(),
                inbound_cells: if i == 0 {
                    std::mem::take(&mut pending)
                } else {
                    Vec::new()
                },
            })
            .collect();
        let ack = self.fire_pipelined(FramePacket {
            frame_id,
            wave_slot: WaveSlot(0),
            steps,
            barrier,
        })?;
        Ok(FrameTicket {
            id: ack.frame_id,
            steps: ack.steps,
            refused: ack.refused,
        })
    }

    pub fn settle_frame(&mut self, _ticket: &mut FrameTicket) -> Result<()> {
        let _ = self.drain_events();
        Ok(())
    }

    pub fn on_complete(&mut self, sink: CompletionSink) {
        self.bridge.lock().unwrap().completion = Some(sink);
    }

    /// Where this shard's fatal fault ([`ShardEvent::Fault`]) goes.
    pub fn on_fault(&mut self, sink: engine::DeviceFaultSink) {
        self.bridge.lock().unwrap().fault = Some(sink);
    }

    pub fn register_program(&mut self, reg: &ProgramRegistration) -> Result<ProgramId> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "register_program"));
        }
        let (id, ff) = apply_expect!(
            self,
            ShardMutation::RegisterProgram { reg: reg.clone(), prewarm_only: false },
            ApplyResult::ProgramRegistered { id, fire_facts } => (id, fire_facts)
        )?;
        self.fire_facts.lock().unwrap().insert(id, ff);
        Ok(id)
    }

    pub fn prewarm_programs(&mut self, regs: &[ProgramRegistration]) -> Result<()> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "prewarm_programs"));
        }
        if regs.is_empty() {
            return Ok(());
        }
        let ops = regs
            .iter()
            .cloned()
            .map(|reg| ShardMutation::RegisterProgram {
                reg,
                prewarm_only: true,
            })
            .collect();
        let _ = self.apply(ops)?;
        Ok(())
    }

    pub fn prepare_program(&mut self, reg: &ProgramRegistration) -> Result<ProgramCompile> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "prepare_program"));
        }
        let reg = reg.clone();
        Ok(Box::new(move || Prepared(Box::new(reg))))
    }

    pub fn finish_program(&mut self, prepared: Prepared) -> Result<ProgramId> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "finish_program"));
        }
        let reg = prepared.0.downcast::<ProgramRegistration>().map_err(|_| {
            Error::Program("Shard::finish_program received foreign Prepared payload".into())
        })?;
        self.register_program(&reg)
    }

    pub fn close_program(&mut self, program: ProgramId) -> Result<()> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "close_program"));
        }
        self.fire_facts.lock().unwrap().remove(&program);
        apply_unit!(self, ShardMutation::CloseProgram(program))
    }

    pub fn fire_facts(&self, program: ProgramId) -> Result<FireFacts> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "fire_facts"));
        }
        Ok(self
            .fire_facts
            .lock()
            .unwrap()
            .get(&program)
            .copied()
            .unwrap_or_default())
    }

    pub fn bind_instance(&mut self, binding: &InstanceBinding) -> Result<BoundInstance> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "bind_instance"));
        }
        apply_expect!(self, ShardMutation::BindInstance(binding.clone()), ApplyResult::BoundInstance(b) => b)
    }

    pub fn close_instance(&mut self, id: InstanceId) -> Result<u64> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "close_instance"));
        }
        self.pending_inbound
            .lock()
            .unwrap()
            .retain(|(inst, _, _)| *inst != id);
        self.bridge
            .lock()
            .unwrap()
            .outbound_cells
            .retain(|(inst, _), _| *inst != id);
        apply_expect!(self, ShardMutation::CloseInstance(id), ApplyResult::U64(f) => f)
    }

    pub fn beam_list(&mut self, instance: InstanceId, beam: u32) -> Result<Vec<u32>> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "beam_list"));
        }
        apply_expect!(self, ShardMutation::BeamList { instance, beam }, ApplyResult::U32Vec(v) => v)
    }

    pub fn register_adapter(&mut self, reg: &engine::adapter::AdapterRegistration) -> Result<()> {
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "register_adapter"));
        }
        apply_unit!(self, ShardMutation::RegisterAdapter(reg.clone()))
    }

    #[must_use]
    pub fn channel_holds(&self, reg: &ChannelRegistration) -> bool {
        self.facts
            .as_ref()
            .is_some_and(|f| f.supports_channels && f.channel_hold_policy.holds(reg))
    }

    pub fn open_channel(&mut self, reg: &ChannelRegistration) -> Result<RegisteredChannel> {
        if !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "register_channel"));
        }
        apply_expect!(self, ShardMutation::OpenChannel(reg.clone()), ApplyResult::RegisteredChannel(c) => c)
    }

    pub fn open_channels(
        &mut self,
        regs: &[ChannelRegistration],
    ) -> Result<Vec<RegisteredChannel>> {
        if regs.is_empty() {
            return Ok(Vec::new());
        }
        if !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "register_channel"));
        }
        let mutations = regs
            .iter()
            .cloned()
            .map(ShardMutation::OpenChannel)
            .collect();
        let ack = self.apply(mutations)?;
        let mut out = Vec::with_capacity(regs.len());
        for res in ack.results {
            match res {
                ApplyResult::RegisteredChannel(c) => out.push(c),
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected ApplyResult for OpenChannel batch: {other:?}"
                    )));
                }
            }
        }
        Ok(out)
    }

    pub fn open_channels_and_bind(
        &mut self,
        regs: &[ChannelRegistration],
        binding: &InstanceBinding,
    ) -> Result<(Vec<RegisteredChannel>, BoundInstance)> {
        if !regs.is_empty() && !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "register_channel"));
        }
        if !self.supports_programs() {
            return Err(Error::unsupported(self.kind_static, "bind_instance"));
        }
        let mut mutations = Vec::with_capacity(regs.len() + 1);
        for reg in regs {
            mutations.push(ShardMutation::OpenChannel(reg.clone()));
        }
        mutations.push(ShardMutation::BindInstance(binding.clone()));
        let ack = self.apply(mutations)?;
        let mut channels = Vec::with_capacity(regs.len());
        let mut bound = None;
        for res in ack.results {
            match res {
                ApplyResult::RegisteredChannel(c) => channels.push(c),
                ApplyResult::BoundInstance(b) => bound = Some(b),
                other => {
                    return Err(Error::Invalid(format!(
                        "unexpected ApplyResult for OpenChannel+BindInstance batch: {other:?}"
                    )));
                }
            }
        }
        let bound = bound.ok_or_else(|| {
            Error::Invalid("missing BoundInstance in OpenChannel+BindInstance batch".into())
        })?;
        Ok((channels, bound))
    }

    pub fn close_channel(&mut self, id: ChannelId) -> Result<()> {
        if !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "close_channel"));
        }
        apply_unit!(self, ShardMutation::CloseChannel(id))
    }

    pub fn close_channels(&mut self, ids: &[ChannelId]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        if !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "close_channel"));
        }
        let mutations = ids
            .iter()
            .copied()
            .map(ShardMutation::CloseChannel)
            .collect();
        let _ = self.apply(mutations)?;
        Ok(())
    }

    pub fn publish_channel(
        &mut self,
        instance: InstanceId,
        channel: u32,
        cell: &[u8],
    ) -> Result<bool> {
        if !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "publish_channel"));
        }
        if self.piggyback_channels && self.facts.as_ref().is_some_and(|f| f.asynchronous) {
            self.pending_inbound
                .lock()
                .unwrap()
                .push((instance, channel, cell.to_vec()));
            return Ok(true);
        }
        apply_expect!(self, ShardMutation::PublishChannel { instance, channel, cell: cell.to_vec() }, ApplyResult::Bool(ok) => ok)
    }

    pub fn take_channel(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>> {
        if !self.supports_channels() {
            return Err(Error::unsupported(self.kind_static, "take_channel"));
        }
        let key = (instance, channel);
        {
            let mut b = self.bridge.lock().unwrap();
            if let Some(q) = b.outbound_cells.get_mut(&key)
                && let Some(bytes) = q.pop_front()
            {
                drop(b);
                // The engine still holds the cell: its own take moves its
                // head, queued behind the work posted before it (the step
                // that put the cell among it), so the host need not wait on
                // that work for what the step already told.
                self.post_apply(vec![ShardMutation::TakeChannel { instance, channel }])?;
                return Ok(Some(bytes));
            }
            if self.piggyback_channels && b.outbound_drained.load(Ordering::Acquire) {
                return Ok(None);
            }
            // A step of the instance in flight tells the cells it puts when
            // it settles, where the engine tells them: until then the
            // channel holds nothing the host may take yet, and asking the
            // engine would wait on its thread, maybe busy with another
            // cohort's step, holding the host's thread with it.
            if b.tells_cells && b.in_flight.get(&instance).is_some_and(|&n| n > 0) {
                return Ok(None);
            }
        }
        let taken: Option<Vec<u8>> = apply_expect!(self, ShardMutation::TakeChannel { instance, channel }, ApplyResult::OptBytes(b) => b)?;
        if taken.is_some() {
            // The engine's take may run ahead of the step telling the cell
            // it took: that telling is dropped when it comes.
            let mut b = self.bridge.lock().unwrap();
            match b.outbound_cells.get_mut(&key).filter(|q| !q.is_empty()) {
                Some(q) => {
                    q.pop_front();
                }
                None => *b.taken_ahead.entry(key).or_default() += 1,
            }
        }
        Ok(taken)
    }

    pub fn export_kv_to_pool(
        &mut self,
        pool_addr: &str,
        logical_keys: &[[u8; 32]],
        pages: &[u32],
    ) -> Result<(u64, Vec<state::ShardLayout>)> {
        if !self.supports_peers() {
            return Err(Error::unsupported(self.kind_static, "export_kv_to_pool"));
        }
        apply_expect!(
            self,
            ShardMutation::ExportKvToPool { pool_addr: pool_addr.into(), logical_keys: logical_keys.to_vec(), pages: pages.to_vec() },
            ApplyResult::KvExported { bytes_transferred, layout } => (bytes_transferred, vec![*layout])
        )
    }

    pub fn import_kv_from_pool(
        &mut self,
        pool_addr: &str,
        src_layouts: &[state::ShardLayout],
        logical_keys: &[[u8; 32]],
        local_pages: &[u32],
    ) -> Result<u64> {
        if !self.supports_peers() {
            return Err(Error::unsupported(self.kind_static, "import_kv_from_pool"));
        }
        apply_expect!(
            self,
            ShardMutation::ImportKvFromPool { pool_addr: pool_addr.into(), src_layouts: src_layouts.to_vec(), logical_keys: logical_keys.to_vec(), local_pages: local_pages.to_vec() },
            ApplyResult::KvImported { bytes_transferred } => bytes_transferred
        )
    }

    #[must_use]
    pub fn tap_groups(&self) -> Option<TapGroups> {
        self.facts.as_ref().and_then(|f| f.tap_groups.clone())
    }
    pub fn subscribe_taps(&mut self, sink: TapSink) {
        self.bridge.lock().unwrap().taps = Some(sink);
    }

    pub fn alloc_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        apply_unit!(
            self,
            ShardMutation::AllocPages {
                kind,
                pages: pages.to_vec()
            }
        )
    }
    pub fn clone_pages(&mut self, kind: PageKind, pairs: &[(u32, u32)]) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        apply_unit!(
            self,
            ShardMutation::ClonePages {
                kind,
                pairs: pairs.to_vec()
            }
        )
    }
    pub fn unpin_pages(&mut self, kind: PageKind, pages: &[u32], mode: UnpinMode) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        apply_unit!(
            self,
            ShardMutation::UnpinPages {
                kind,
                pages: pages.to_vec(),
                mode
            }
        )
    }
    pub fn pin_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        apply_unit!(
            self,
            ShardMutation::PinPages {
                kind,
                pages: pages.to_vec()
            }
        )
    }
    pub fn free_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        apply_unit!(
            self,
            ShardMutation::FreePages {
                kind,
                pages: pages.to_vec()
            }
        )
    }
    pub fn ensure_fire_tokens(&mut self, min_tokens: u32) -> Result<u32> {
        apply_expect!(self, ShardMutation::EnsureFireTokens(min_tokens), ApplyResult::U32(n) => n)
    }
    pub fn update_budget(&mut self, device_bytes: Option<u64>, yield_ratio: f32) -> Result<()> {
        apply_unit!(
            self,
            ShardMutation::UpdateBudget {
                device_bytes,
                yield_ratio
            }
        )
    }
    pub fn apply_vm_batch(&mut self, mutations: Vec<ShardMutation>) -> Result<()> {
        if !mutations.is_empty() {
            let _ = self.apply(mutations)?;
        }
        Ok(())
    }
    #[must_use]
    pub fn shard_layouts(&self) -> Vec<state::ShardLayout> {
        self.facts
            .as_ref()
            .and_then(|f| f.shard_layout.clone())
            .into_iter()
            .collect()
    }
    #[must_use]
    pub fn swap_pages(&self) -> u32 {
        self.facts.as_ref().map_or(0, |f| f.vm_swap_pages)
    }
    #[must_use]
    pub fn swap_host_chunks(&self) -> u32 {
        self.facts.as_ref().map_or(0, |f| f.vm_host_chunks)
    }
    #[must_use]
    pub fn swap_disk_chunks(&self) -> u32 {
        self.facts.as_ref().map_or(0, |f| f.vm_disk_chunks)
    }
    pub fn on_evicted(&mut self, sink: EvictionSink) {
        self.bridge.lock().unwrap().evicted = Some(sink);
    }
    pub fn on_capacity(&mut self, sink: CapacitySink) {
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
    use engine::fire::{FireId, FireTicket, KvDelta, Lane, LaneReadout, Readout, Step};
    use engine::load::{Budgets, Checkpoint, LoadFacts, Residency};
    use engine::transfer::MemoryDomain;
    use engine::wire::{CommId, PageKind, UnpinMode};
    use engine::{StatedSteps, StepDone, StepOutcome, StepRules};
    use eta_ir::registry::{GeometryClass, PortMask};

    pub(crate) fn test_caps() -> Capabilities {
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
                max_images: 0,
                max_patch_rows: 0,
                max_clips: 0,
                max_voxel_rows: 0,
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
            pages_per_lane: false,
            hold_for_arrivals: false,
        }
    }

    fn test_load_request() -> LoadRequest {
        LoadRequest {
            trace: poem_ir::Trace {
                name: "test".into(),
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
        fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            let results = mutations
                .into_iter()
                .map(|m| match m {
                    ShardMutation::AllocPages { pages, .. }
                    | ShardMutation::PinPages { pages, .. } => {
                        self.pinned.extend(pages);
                        ApplyResult::Unit
                    }
                    ShardMutation::UnpinPages { kind, pages, mode } => {
                        self.pinned.retain(|p| !pages.contains(p));
                        if mode == UnpinMode::Droppable
                            && let Some(s) = &self.sink
                        {
                            s(ShardEvent::EvictedDroppable { kind, pages });
                        }
                        ApplyResult::Unit
                    }
                    ShardMutation::EnsureFireTokens(n) => {
                        self.max_tokens = self.max_tokens.max(n);
                        ApplyResult::U32(self.max_tokens)
                    }
                    _ => ApplyResult::Unit,
                })
                .collect();
            Ok(ApplyAck { results })
        }
        fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
            let mut tickets = Vec::with_capacity(packet.steps.len());
            for (idx, sp) in packet.steps.iter().enumerate() {
                if sp.step.lanes.iter().any(|l| l.tokens.contains(&9999)) {
                    return Err(Error::lane(0, "bad token 9999"));
                }
                self.last_control = Some(sp.control.base().clone());
                let readouts = sp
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
                if let Some(s) = &self.sink {
                    s(ShardEvent::StepSettled {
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
                live_tallies: Vec::new(),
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

        assert!(
            shard
                .open(ShardLoadPlan {
                    handshake: ShardHandshake {
                        protocol_version: 99,
                        ..ShardHandshake::default()
                    },
                    coord: ShardCoord::default(),
                    request: test_load_request(),
                    comm: comm::CommConfig::default(),
                    global_analysis: None,
                })
                .is_err()
        );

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
                        device_lane_mask: vec![1],
                        comm_id: CommId(3),
                    },
                    inbound_cells: Vec::new(),
                }],
                barrier: false,
            })
            .expect("fire overlay");
        assert_eq!(
            (fired.frame_id, &fired.steps[0].readouts[0].values),
            (FrameId(7), &vec![42.0; 4])
        );

        let bad = sample_step(9999);
        let err = shard
            .fire(FramePacket {
                frame_id: FrameId(8),
                wave_slot: WaveSlot(0),
                steps: vec![StepPacket {
                    control: ControlPlan::Inline(StepControl::from_step(&bad, 16)),
                    step: bad,
                    inbound_cells: Vec::new(),
                }],
                barrier: false,
            })
            .expect_err("lane refusal");
        assert!(matches!(err, Error::Lanes(ref l) if l.len() == 1 && l[0].lane == 0));

        let _ = shard.drain_events();
        let events = seen.lock().unwrap();
        assert!(events.iter().any(|e| matches!(e, ShardEvent::EvictedDroppable { kind: PageKind::Kv, pages } if pages == &[2])));
        assert!(events.iter().any(
            |e| matches!(e, ShardEvent::StepSettled { done, .. } if done.frame == FrameId(7))
        ));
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

    #[test]
    fn shard_apply_preserves_pending_inbound_on_error() {
        struct FailOnce {
            fail_next: bool,
        }
        impl Backend for FailOnce {
            fn kind(&self) -> &str {
                "cpu"
            }
            fn open(&mut self, _: ShardLoadPlan) -> Result<ShardFacts> {
                Err(Error::unsupported("cpu", "open"))
            }
            fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
                if self.fail_next {
                    self.fail_next = false;
                    return Err(Error::Device("transient".into()));
                }
                Ok(ApplyAck {
                    results: vec![ApplyResult::Unit; mutations.len()],
                })
            }
            fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
                Ok(FrameAck {
                    frame_id: p.frame_id,
                    ..Default::default()
                })
            }
        }
        let shard = Shard::local(Box::new(FailOnce { fail_next: true }));
        shard
            .pending_inbound
            .lock()
            .unwrap()
            .push((InstanceId(7), 2, vec![1, 2, 3, 4]));
        assert!(
            shard
                .apply(vec![ShardMutation::EnsureFireTokens(1)])
                .is_err()
        );
        assert_eq!(shard.pending_inbound.lock().unwrap().len(), 1);
        assert_eq!(
            shard
                .apply(vec![ShardMutation::EnsureFireTokens(1)])
                .unwrap()
                .results
                .len(),
            1
        );
        assert!(shard.pending_inbound.lock().unwrap().is_empty());
    }
}
