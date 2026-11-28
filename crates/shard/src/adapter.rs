//! Adapts any legacy [`engine::Engine`] implementation behind the shard-internal
//! [`engine::wire::Backend`] trait for Phase 0a vertical-spike validation.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission, FrameTicket};
use engine::wire::{
    ApplyAck, ApplyResult, Backend, EventSink, FrameAck, FramePacket, ShardEvent, ShardFacts,
    ShardLoadPlan, ShardMutation, StepControl, WIRE_PROTOCOL_VERSION,
};
use engine::{Engine, StepDone, StepOutcome};

/// Wraps an [`engine::Engine`] inside [`Backend`], capturing `StepControl` per
/// `WaveSlot`, validating wire handshakes, and forwarding `ShardEvent` pushes.
pub struct EngineBackendAdapter {
    inner: Box<dyn Engine>,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    pending_tickets: BTreeMap<FrameId, FrameTicket>,
    /// Last `StepControl` staged per `WaveSlot` (`0..W`), verifying that every
    /// `Fire(FramePacket)` carries a valid control buffer for its steps.
    wave_controls: BTreeMap<u32, StepControl>,
    /// Tracks whether the wrapped engine settles steps asynchronously.
    asynchronous: bool,
    /// Last logical page size from `Open`.
    page_size: u32,
}

impl EngineBackendAdapter {
    pub fn new<E: Engine + 'static>(inner: E) -> Self {
        Self::from_box(Box::new(inner))
    }

    pub fn from_box(inner: Box<dyn Engine>) -> Self {
        Self {
            inner,
            sink: Arc::new(Mutex::new(None)),
            events: Arc::new(Mutex::new(Vec::new())),
            pending_tickets: BTreeMap::new(),
            wave_controls: BTreeMap::new(),
            asynchronous: false,
            page_size: 16,
        }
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
        if let Some(completion) = self.inner.completion() {
            let sink = Arc::clone(&sink);
            let events = Arc::clone(&events);
            completion.on_complete(Arc::new(move |done: StepDone, outcome: StepOutcome| {
                let ev = ShardEvent::StepSettled {
                    done,
                    outcome,
                    outbound_cells: Vec::new(),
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

    fn apply_one(&mut self, mutation: ShardMutation) -> Result<ApplyResult> {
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
            ShardMutation::BindInstance(binding) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "bind_instance"))?;
                Ok(ApplyResult::BoundInstance(programs.bind(&binding)?))
            }
            ShardMutation::CloseInstance(id) => {
                let programs = self
                    .inner
                    .programs()
                    .ok_or_else(|| Error::unsupported(kind, "close_instance"))?;
                Ok(ApplyResult::U64(programs.close(id)?))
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
                let channels = self
                    .inner
                    .channels_ref()
                    .ok_or_else(|| Error::unsupported(kind, "ring_facts"))?;
                Ok(ApplyResult::RingFacts(channels.ring_facts(&reg)?))
            }
            ShardMutation::OpenChannel(reg) => {
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "register_channel"))?;
                Ok(ApplyResult::RegisteredChannel(channels.open(&reg)?))
            }
            ShardMutation::CloseChannel(id) => {
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "close_channel"))?;
                channels.close(id)?;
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
                if let Some(mut ticket) = self.pending_tickets.remove(&frame_id) {
                    self.inner.settle_frame(&mut ticket)?;
                    Ok(ApplyResult::SettledFrame(ticket.steps))
                } else {
                    Ok(ApplyResult::SettledFrame(Vec::new()))
                }
            }
            // Phase 0b logical VM Pin/Unpin verbs: acknowledged cleanly when in Phase 0a adapter mode.
            ShardMutation::AllocPages { .. }
            | ShardMutation::UnpinPages { .. }
            | ShardMutation::PinPages { .. }
            | ShardMutation::FreePages { .. }
            | ShardMutation::AllocRecord(_)
            | ShardMutation::ForkRecord { .. }
            | ShardMutation::UnpinRecords { .. }
            | ShardMutation::PinRecords(_)
            | ShardMutation::FreeRecords(_)
            | ShardMutation::UpdateBudget { .. } => Ok(ApplyResult::Unit),
            ShardMutation::EnsureFireTokens(tokens) => Ok(ApplyResult::U32(tokens)),
        }
    }
}

impl Backend for EngineBackendAdapter {
    fn kind(&self) -> &str {
        self.inner.kind()
    }

    fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        if plan.handshake.protocol_version != WIRE_PROTOCOL_VERSION {
            return Err(Error::Load(format!(
                "wire protocol version mismatch: shard expects {WIRE_PROTOCOL_VERSION}, got {}",
                plan.handshake.protocol_version
            )));
        }
        self.install_sinks();
        let page_size = plan.request.budgets.page_size.max(1);
        let loaded = self.inner.load(plan.request)?;
        self.page_size = page_size;
        let readout_facts = self.inner.readout_facts()?;
        let device_facts = self.inner.device_facts().cloned();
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
        let asynchronous = self
            .inner
            .completion()
            .is_some_and(|completion| completion.asynchronous());
        self.asynchronous = asynchronous;
        let disk_kv_tier = self.inner.disk_kv_tier();

        let supports_programs = self.inner.programs_ref().is_some();
        let supports_channels = self.inner.channels_ref().is_some();
        let supports_pool = self.inner.pool().is_some();
        let supports_tiers = self.inner.tiers().is_some();
        let supports_weights = self.inner.weights().is_some();
        let supports_peers = self.inner.peers().is_some();
        let supports_taps = self.inner.taps().is_some();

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
        // Deliver any inbound channel cells ahead of the step, validate StepControl
        // alignment, and record per-WaveSlot StepControl.
        let mut steps = Vec::with_capacity(packet.steps.len());
        for step_pkt in packet.steps {
            let ctrl = step_pkt.control.base();
            if ctrl.lanes() != step_pkt.step.lanes.len() {
                return Err(Error::Invalid(format!(
                    "StepControl lane count ({}) does not match Step lanes ({})",
                    ctrl.lanes(),
                    step_pkt.step.lanes.len()
                )));
            }
            let kind = self.inner.kind();
            for (instance, channel, cell) in step_pkt.inbound_cells {
                let channels = self
                    .inner
                    .channels()
                    .ok_or_else(|| Error::unsupported(kind, "publish_channel"))?;
                let _ = channels.publish(instance, channel, &cell)?;
            }
            self.wave_controls.insert(packet.wave_slot.0, ctrl.clone());
            steps.push(step_pkt.step);
        }

        let submission = FrameSubmission { steps };
        let ticket = self.inner.submit(&submission)?;
        let ack = FrameAck {
            frame_id: ticket.id,
            steps: ticket.steps.clone(),
            refused: ticket.refused.clone(),
        };
        if self.asynchronous {
            self.pending_tickets.insert(ticket.id, ticket);
        } else {
            let mut ticket = ticket;
            self.inner.settle_frame(&mut ticket)?;
            for step_idx in 0..ack.steps.len() {
                self.emit(ShardEvent::StepSettled {
                    done: StepDone {
                        frame: ack.frame_id,
                        step: u32::try_from(step_idx).unwrap_or(u32::MAX),
                    },
                    outcome: StepOutcome::committed(),
                    outbound_cells: Vec::new(),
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
        self.inner.device_facts();
        None
    }

    fn peer_layout(&self) -> Option<state::PageLayout> {
        None
    }
}
