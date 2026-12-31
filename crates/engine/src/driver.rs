//! Direct hardware-driver trait consumed by `shard::ShardCore<D>`.
//!
//! Replaces the 11-trait `Engine` + `EngineBackendAdapter` + `FrameIdMap`
//! sandwich in production paths: every hardware backend (`Cuda`, `Metal`,
//! `Gpu<D>` [Vulkan/wgpu], `Xla`, `CerebrasEngine`) implements `DeviceDriver`
//! directly, accepting the shard's `FrameId` on `submit` so completions carry
//! the exact client `FrameId` without a remapping table.

use crate::adapter::AdapterRegistration;
use crate::caps::DeviceFacts;
use crate::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use crate::chunk::{ChunkTable, Evacuation, ShapeId, SlotCopy, WeightResidency};
use crate::engine::{CompletionSink, HostRoom, TapGroups, TapSink};
use crate::error::{Error, Result};
use crate::fire::{FrameId, FrameSubmission, FrameTicket, Step};
use crate::live::Live;
use crate::load::{FireCeiling, LoadRequest, Loaded};
use crate::program::{
    BindExtents, BoundInstance, FireFacts, GuestState, InstanceBinding, InstanceId, ProgramFacts,
    ProgramId, ProgramRegistration, ReadoutFacts, RingFacts,
};
use crate::transfer::MemoryDomain;
use crate::wire::{ChannelHoldPolicy, ShardCoord, StepControl};

pub use comm::CommConfig;

/// Static metadata returned once by [`DeviceDriver::load`].
pub struct DriverLoaded {
    pub loaded: Loaded,
    pub device_facts: Option<DeviceFacts>,
    pub readout_facts: ReadoutFacts,
    pub fire_ceiling: Option<FireCeiling>,
    pub tap_groups: Option<TapGroups>,
    pub cover_fingerprint: Option<String>,
    pub kernel_consensus_digest: Option<[u8; 32]>,
    pub committed_covers: &'static [&'static str],
    pub skips_measuring: bool,
    pub measured_at_load: Vec<String>,
    pub has_completion: bool,
    pub asynchronous: bool,
    pub disk_kv_tier: bool,
    pub supports_pool: bool,
    pub supports_tiers: bool,
    pub supports_programs: bool,
    pub supports_channels: bool,
    pub channel_hold_policy: ChannelHoldPolicy,
    pub supports_peers: bool,
    pub supports_taps: bool,
    pub initial_chunk_table: Option<ChunkTable>,
}

/// Hardware execution & physical-memory seam owned by a single shard.
///
/// Physical pool / tier / weight-residency verbs are strictly shard-local
/// (driven by `VmPool` inside `ShardCore<D>`) and never cross the shard wire.
pub trait DeviceDriver: Send {
    // --- 1. Identity & Lifecycle ---

    fn kind(&self) -> &'static str;

    fn bind_thread(&mut self) -> Result<()> {
        Ok(())
    }

    fn configure_shard(
        &mut self,
        _coord: ShardCoord,
        _comm: &comm::CommConfig,
        _auth_token: Option<&str>,
    ) -> Result<()> {
        Ok(())
    }

    /// Fails every cross-rank communicator this shard holds, on both ends, so
    /// peers mid-collective with a rank that faulted out of a step error out
    /// instead of waiting on a healthy link. Idempotent; no-op without comm.
    fn abort_comm(&mut self, _reason: &str) {}

    fn load(&mut self, request: LoadRequest) -> Result<DriverLoaded>;

    fn live(&self) -> Live {
        Live::armed()
    }

    fn host_room(&self) -> Option<HostRoom> {
        None
    }

    fn own_memory_in_use(&self) -> Option<u64> {
        None
    }

    fn fire_ceiling(&self) -> Option<FireCeiling> {
        None
    }

    /// [`crate::Engine::hold_warm`].
    fn hold_warm(&mut self, _held: bool) {}

    fn committed_covers(&self) -> &'static [&'static str] {
        &[]
    }

    fn kernel_consensus_digest(&self) -> Option<[u8; 32]> {
        None
    }

    // --- 2. Execution (shard passes FrameId directly; no FrameIdMap!) ---

    fn on_complete(&mut self, _sink: CompletionSink) {}

    /// Where a fault of the device itself goes ([`crate::DeviceFaultSink`]).
    fn on_device_fault(&mut self, _sink: crate::DeviceFaultSink) {}

    /// [`crate::Completion::ask_device`].
    fn ask_device(&mut self, _told: crate::DeviceAnswer) -> Result<()> {
        Err(crate::Error::unsupported(self.kind(), "ask_device"))
    }

    fn expect_fire(&mut self, _step: &Step) {}

    /// Submits a frame stamped with the shard's `frame_id`. Any completion
    /// emitted through [`Self::on_complete`] MUST stamp `StepDone::frame` with
    /// this exact `frame_id`.
    fn submit(&mut self, frame_id: FrameId, frame: &FrameSubmission) -> Result<FrameTicket>;

    fn settle_frame(&mut self, _ticket: &mut FrameTicket) -> Result<()> {
        Ok(())
    }

    fn publish_landed(&mut self) -> Result<()> {
        Ok(())
    }

    fn resolve_step_control(&mut self, _step: &Step, control: StepControl) -> Result<StepControl> {
        Ok(control)
    }

    // --- 3. Shard-local Physical Pool, Tiers, Weights, Peers & Taps ---

    fn chunk_table(&mut self) -> Result<ChunkTable> {
        Err(Error::unsupported(self.kind(), "chunk_table"))
    }

    fn commit_segments(&mut self, _segments: u32) -> Result<()> {
        Err(Error::unsupported(self.kind(), "commit_segments"))
    }

    fn release_segments(&mut self, _segments: u32) -> Result<()> {
        Err(Error::unsupported(self.kind(), "release_segments"))
    }

    fn commit_span(&mut self, _segments: u32) -> Result<()> {
        Ok(())
    }

    fn set_rung(&mut self, _from: u32, _to: u32) -> Result<()> {
        Ok(())
    }

    fn evacuate(&mut self, _evacuation: &Evacuation) -> Result<()> {
        Err(Error::unsupported(self.kind(), "evacuate"))
    }

    fn copy_slots(&mut self, _copy: &SlotCopy) -> Result<()> {
        Err(Error::unsupported(self.kind(), "copy_slots"))
    }

    /// [`crate::engine::Tiers::move_record`].
    fn move_record(
        &mut self,
        _domain: MemoryDomain,
        _from: &[(ShapeId, Vec<u32>)],
        _to: &[(ShapeId, Vec<u32>)],
    ) -> Result<()> {
        Err(Error::unsupported(self.kind(), "move_record"))
    }
    /// [`crate::engine::Tiers::copy_landing`]. This default waits for the
    /// copy.
    fn copy_landing(&mut self, copy: &SlotCopy, _token: u64) -> Result<bool> {
        self.copy_slots(copy)?;
        self.settle_copies()?;
        Ok(true)
    }

    /// [`crate::engine::Tiers::on_landed`].
    fn on_landed(&mut self, sink: crate::engine::LandingSink) {
        let _ = sink;
    }

    fn copy_kv(&mut self, _copy: &crate::transfer::KvCopy) -> Result<()> {
        Err(Error::unsupported(self.kind(), "copy_kv"))
    }

    fn settle_copies(&mut self) -> Result<()> {
        Ok(())
    }

    fn set_weight_residency(&mut self, _residency: &WeightResidency) -> Result<u64> {
        Err(Error::unsupported(self.kind(), "weights"))
    }

    fn read_device_kv_bytes(&mut self, _phys_pages: &[u32]) -> Result<Vec<u8>> {
        Err(Error::unsupported(self.kind(), "read_device_kv_bytes"))
    }

    /// The bytes of each device slot `(shape, slot ref)`, whole, one entry
    /// a slot, once every fire before has landed.
    fn read_slots(&mut self, _slots: &[(ShapeId, u32)]) -> Result<Vec<Vec<u8>>> {
        Err(Error::unsupported(self.kind(), "read_slots"))
    }

    /// Writes `bytes[i]` over device slot `slots[i]` whole, before any later
    /// fire reads it. A fixed record written so starts from the fold the
    /// runtime states for it, none the engine counted ahead.
    fn write_slots(&mut self, _slots: &[(ShapeId, u32)], _bytes: &[Vec<u8>]) -> Result<()> {
        Err(Error::unsupported(self.kind(), "write_slots"))
    }

    fn write_device_kv_bytes(&mut self, _phys_pages: &[u32], _bytes: &[u8]) -> Result<()> {
        Err(Error::unsupported(self.kind(), "write_device_kv_bytes"))
    }

    fn on_tapped(&mut self, _sink: TapSink) {}

    // --- 4. Guest Programs & Channels ---

    fn prewarm_programs(&mut self, _regs: &[ProgramRegistration]) -> Result<()> {
        Err(Error::unsupported(self.kind(), "prewarm_programs"))
    }

    fn register_program(&mut self, _reg: &ProgramRegistration) -> Result<(ProgramId, FireFacts)> {
        Err(Error::unsupported(self.kind(), "register_program"))
    }

    fn close_program(&mut self, _id: ProgramId) -> Result<()> {
        Err(Error::unsupported(self.kind(), "close_program"))
    }

    fn program_facts(&self, _id: ProgramId) -> Result<ProgramFacts> {
        Ok(ProgramFacts::default())
    }

    fn guest_state(
        &self,
        _id: ProgramId,
        _extents: &BindExtents,
        _geometry: eta_ir::registry::GeometryClass,
    ) -> Result<GuestState> {
        Ok(GuestState::default())
    }

    fn bind_instance(&mut self, _binding: &InstanceBinding) -> Result<BoundInstance> {
        Err(Error::unsupported(self.kind(), "bind_instance"))
    }

    fn close_instance(&mut self, _id: InstanceId) -> Result<u64> {
        Err(Error::unsupported(self.kind(), "close_instance"))
    }

    fn beam_list(&mut self, _instance: InstanceId, _beam: u32) -> Result<Vec<u32>> {
        Err(Error::unsupported(self.kind(), "beam_list"))
    }

    fn register_adapter(&mut self, _reg: &AdapterRegistration) -> Result<()> {
        Err(Error::unsupported(self.kind(), "register_adapter"))
    }

    fn ring_facts(&self, _reg: &ChannelRegistration) -> Result<Option<RingFacts>> {
        Ok(None)
    }

    fn open_channel(&mut self, _reg: &ChannelRegistration) -> Result<RegisteredChannel> {
        Err(Error::unsupported(self.kind(), "open_channel"))
    }

    fn close_channel(&mut self, _id: ChannelId) -> Result<()> {
        Err(Error::unsupported(self.kind(), "close_channel"))
    }

    fn publish_channel(
        &mut self,
        _instance: InstanceId,
        _channel: u32,
        _cell: &[u8],
    ) -> Result<bool> {
        Err(Error::unsupported(self.kind(), "publish_channel"))
    }

    fn take_channel(&mut self, _instance: InstanceId, _channel: u32) -> Result<Option<Vec<u8>>> {
        Err(Error::unsupported(self.kind(), "take_channel"))
    }
}

impl<D: DeviceDriver + ?Sized> DeviceDriver for Box<D> {
    fn kind(&self) -> &'static str {
        (**self).kind()
    }
    fn bind_thread(&mut self) -> Result<()> {
        (**self).bind_thread()
    }
    fn configure_shard(
        &mut self,
        coord: ShardCoord,
        comm: &comm::CommConfig,
        auth_token: Option<&str>,
    ) -> Result<()> {
        (**self).configure_shard(coord, comm, auth_token)
    }
    fn abort_comm(&mut self, reason: &str) {
        (**self).abort_comm(reason);
    }
    fn load(&mut self, request: LoadRequest) -> Result<DriverLoaded> {
        (**self).load(request)
    }
    fn live(&self) -> Live {
        (**self).live()
    }
    fn host_room(&self) -> Option<HostRoom> {
        (**self).host_room()
    }
    fn own_memory_in_use(&self) -> Option<u64> {
        (**self).own_memory_in_use()
    }
    fn fire_ceiling(&self) -> Option<FireCeiling> {
        (**self).fire_ceiling()
    }
    fn hold_warm(&mut self, held: bool) {
        (**self).hold_warm(held)
    }
    fn committed_covers(&self) -> &'static [&'static str] {
        (**self).committed_covers()
    }
    fn kernel_consensus_digest(&self) -> Option<[u8; 32]> {
        (**self).kernel_consensus_digest()
    }
    fn on_complete(&mut self, sink: CompletionSink) {
        (**self).on_complete(sink)
    }
    fn on_device_fault(&mut self, sink: crate::DeviceFaultSink) {
        (**self).on_device_fault(sink)
    }
    fn ask_device(&mut self, told: crate::DeviceAnswer) -> Result<()> {
        (**self).ask_device(told)
    }
    fn expect_fire(&mut self, step: &Step) {
        (**self).expect_fire(step)
    }
    fn submit(&mut self, frame_id: FrameId, frame: &FrameSubmission) -> Result<FrameTicket> {
        (**self).submit(frame_id, frame)
    }
    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> Result<()> {
        (**self).settle_frame(ticket)
    }
    fn publish_landed(&mut self) -> Result<()> {
        (**self).publish_landed()
    }
    fn resolve_step_control(&mut self, step: &Step, control: StepControl) -> Result<StepControl> {
        (**self).resolve_step_control(step, control)
    }
    fn chunk_table(&mut self) -> Result<ChunkTable> {
        (**self).chunk_table()
    }
    fn commit_segments(&mut self, segments: u32) -> Result<()> {
        (**self).commit_segments(segments)
    }
    fn release_segments(&mut self, segments: u32) -> Result<()> {
        (**self).release_segments(segments)
    }
    fn commit_span(&mut self, segments: u32) -> Result<()> {
        (**self).commit_span(segments)
    }
    fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
        (**self).set_rung(from, to)
    }
    fn evacuate(&mut self, evacuation: &Evacuation) -> Result<()> {
        (**self).evacuate(evacuation)
    }
    fn copy_slots(&mut self, copy: &SlotCopy) -> Result<()> {
        (**self).copy_slots(copy)
    }
    fn move_record(
        &mut self,
        domain: MemoryDomain,
        from: &[(ShapeId, Vec<u32>)],
        to: &[(ShapeId, Vec<u32>)],
    ) -> Result<()> {
        (**self).move_record(domain, from, to)
    }
    fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> Result<bool> {
        (**self).copy_landing(copy, token)
    }
    fn on_landed(&mut self, sink: crate::engine::LandingSink) {
        (**self).on_landed(sink);
    }
    fn copy_kv(&mut self, copy: &crate::transfer::KvCopy) -> Result<()> {
        (**self).copy_kv(copy)
    }
    fn settle_copies(&mut self) -> Result<()> {
        (**self).settle_copies()
    }
    fn set_weight_residency(&mut self, residency: &WeightResidency) -> Result<u64> {
        (**self).set_weight_residency(residency)
    }
    fn read_device_kv_bytes(&mut self, phys_pages: &[u32]) -> Result<Vec<u8>> {
        (**self).read_device_kv_bytes(phys_pages)
    }
    fn read_slots(&mut self, slots: &[(ShapeId, u32)]) -> Result<Vec<Vec<u8>>> {
        (**self).read_slots(slots)
    }
    fn write_slots(&mut self, slots: &[(ShapeId, u32)], bytes: &[Vec<u8>]) -> Result<()> {
        (**self).write_slots(slots, bytes)
    }
    fn write_device_kv_bytes(&mut self, phys_pages: &[u32], bytes: &[u8]) -> Result<()> {
        (**self).write_device_kv_bytes(phys_pages, bytes)
    }
    fn on_tapped(&mut self, sink: TapSink) {
        (**self).on_tapped(sink)
    }
    fn prewarm_programs(&mut self, regs: &[ProgramRegistration]) -> Result<()> {
        (**self).prewarm_programs(regs)
    }
    fn register_program(&mut self, reg: &ProgramRegistration) -> Result<(ProgramId, FireFacts)> {
        (**self).register_program(reg)
    }
    fn close_program(&mut self, id: ProgramId) -> Result<()> {
        (**self).close_program(id)
    }
    fn program_facts(&self, id: ProgramId) -> Result<ProgramFacts> {
        (**self).program_facts(id)
    }
    fn guest_state(
        &self,
        id: ProgramId,
        extents: &BindExtents,
        geometry: eta_ir::registry::GeometryClass,
    ) -> Result<GuestState> {
        (**self).guest_state(id, extents, geometry)
    }
    fn bind_instance(&mut self, binding: &InstanceBinding) -> Result<BoundInstance> {
        (**self).bind_instance(binding)
    }
    fn close_instance(&mut self, id: InstanceId) -> Result<u64> {
        (**self).close_instance(id)
    }
    fn beam_list(&mut self, instance: InstanceId, beam: u32) -> Result<Vec<u32>> {
        (**self).beam_list(instance, beam)
    }
    fn register_adapter(&mut self, reg: &AdapterRegistration) -> Result<()> {
        (**self).register_adapter(reg)
    }
    fn ring_facts(&self, reg: &ChannelRegistration) -> Result<Option<RingFacts>> {
        (**self).ring_facts(reg)
    }
    fn open_channel(&mut self, reg: &ChannelRegistration) -> Result<RegisteredChannel> {
        (**self).open_channel(reg)
    }
    fn close_channel(&mut self, id: ChannelId) -> Result<()> {
        (**self).close_channel(id)
    }
    fn publish_channel(&mut self, instance: InstanceId, channel: u32, cell: &[u8]) -> Result<bool> {
        (**self).publish_channel(instance, channel, cell)
    }
    fn take_channel(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>> {
        (**self).take_channel(instance, channel)
    }
}

/// Computes the static [`ChannelHoldPolicy`] of an engine from its channel capability.
pub fn channel_hold_policy_of(eng: &dyn crate::Engine) -> ChannelHoldPolicy {
    match eng.channels_ref() {
        None => ChannelHoldPolicy::None,
        Some(ch) => {
            let probe = ChannelRegistration {
                id: ChannelId(0),
                shape: vec![1],
                dtype: eta_ir::container::ChanDType::Act,
                host_role: eta_ir::container::HostRole::Reader,
                seeded: false,
                extern_dir: None,
                capacity: 1,
                extern_name: Vec::new(),
                slots: Vec::new(),
                chunks: None,
            };
            if ch.holds(&probe) {
                ChannelHoldPolicy::All
            } else {
                ChannelHoldPolicy::DeviceOnly
            }
        }
    }
}

/// Builds a [`DriverLoaded`] bundle after `Engine::load` completes.
pub fn driver_loaded_from_engine(
    eng: &mut dyn crate::Engine,
    loaded: Loaded,
) -> Result<DriverLoaded> {
    let readout_facts = eng.readout_facts()?;
    let device_facts = eng.device_facts().cloned();
    let has_completion = eng.completion().is_some();
    let asynchronous = eng.completion().is_some_and(|c| c.asynchronous());
    let channel_hold_policy = channel_hold_policy_of(eng);
    let initial_chunk_table = eng.pool().and_then(|p| p.chunk_table().ok());
    let supports_pool = eng.pool().is_some();
    let supports_tiers = eng.tiers().is_some();
    let supports_programs = eng.programs_ref().is_some();
    let supports_channels = eng.channels_ref().is_some();
    let supports_peers = eng.peers().is_some();
    let supports_taps = eng.taps().is_some();
    let tap_groups = eng.taps().and_then(|t| t.groups());
    Ok(DriverLoaded {
        loaded,
        device_facts,
        readout_facts,
        fire_ceiling: eng.fire_ceiling(),
        tap_groups,
        cover_fingerprint: eng.cover_fingerprint(),
        kernel_consensus_digest: eng.kernel_consensus_digest(),
        committed_covers: eng.committed_covers(),
        skips_measuring: eng.skips_measuring(),
        measured_at_load: eng.measured_at_load(),
        has_completion,
        asynchronous,
        disk_kv_tier: eng.disk_kv_tier(),
        supports_pool,
        supports_tiers,
        supports_programs,
        supports_channels,
        channel_hold_policy,
        supports_peers,
        supports_taps,
        initial_chunk_table,
    })
}

/// Implements [`DeviceDriver`] for a hardware backend type that exposes a
/// `submit_with_frame_id(&mut self, Option<FrameId>, &FrameSubmission)` method,
/// passing the shard's `FrameId` directly through without any `FrameIdMap`.
#[macro_export]
macro_rules! impl_device_driver_for_engine {
    ([$($gen:tt)*] $ty:ty $(where $($wh:tt)*)?) => {
        impl<$($gen)*> $crate::driver::DeviceDriver for $ty $(where $($wh)*)? {
            fn kind(&self) -> &'static str {
                $crate::Engine::kind(self)
            }
            fn bind_thread(&mut self) -> $crate::Result<()> {
                $crate::Engine::bind_thread(self)
            }
            fn configure_shard(
                &mut self,
                coord: $crate::wire::ShardCoord,
                comm: &$crate::driver::CommConfig,
                auth_token: Option<&str>,
            ) -> $crate::Result<()> {
                $crate::Engine::configure_shard(self, coord, comm, auth_token)
            }
            fn abort_comm(&mut self, reason: &str) {
                $crate::Engine::abort_comm(self, reason);
            }
            fn load(&mut self, request: $crate::load::LoadRequest) -> $crate::Result<$crate::driver::DriverLoaded> {
                let loaded = $crate::Engine::load(self, request)?;
                $crate::driver::driver_loaded_from_engine(self, loaded)
            }
            fn live(&self) -> $crate::live::Live {
                $crate::Engine::live(self)
            }
            fn host_room(&self) -> Option<$crate::HostRoom> {
                $crate::Engine::host_room(self)
            }
            fn own_memory_in_use(&self) -> Option<u64> {
                $crate::Engine::own_memory_in_use(self)
            }
            fn fire_ceiling(&self) -> Option<$crate::load::FireCeiling> {
                $crate::Engine::fire_ceiling(self)
            }
            fn hold_warm(&mut self, held: bool) {
                $crate::Engine::hold_warm(self, held)
            }
            fn committed_covers(&self) -> &'static [&'static str] {
                $crate::Engine::committed_covers(self)
            }
            fn kernel_consensus_digest(&self) -> Option<[u8; 32]> {
                $crate::Engine::kernel_consensus_digest(self)
            }
            fn on_complete(&mut self, sink: $crate::CompletionSink) {
                if let Some(c) = $crate::Engine::completion(self) {
                    c.on_complete(sink);
                }
            }
            fn on_device_fault(&mut self, sink: $crate::DeviceFaultSink) {
                if let Some(c) = $crate::Engine::completion(self) {
                    c.on_device_fault(sink);
                }
            }
            fn ask_device(&mut self, told: $crate::DeviceAnswer) -> $crate::Result<()> {
                let kind = $crate::Engine::kind(self);
                match $crate::Engine::completion(self) {
                    Some(c) => c.ask_device(told),
                    None => Err($crate::Error::unsupported(kind, "ask_device")),
                }
            }
            fn expect_fire(&mut self, step: &$crate::fire::Step) {
                if let Some(c) = $crate::Engine::completion(self) {
                    c.expect_fire(step);
                }
            }
            #[inline]
            fn submit(
                &mut self,
                frame_id: $crate::fire::FrameId,
                frame: &$crate::fire::FrameSubmission,
            ) -> $crate::Result<$crate::fire::FrameTicket> {
                self.submit_with_frame_id(Some(frame_id), frame)
            }
            fn settle_frame(&mut self, ticket: &mut $crate::fire::FrameTicket) -> $crate::Result<()> {
                $crate::Engine::settle_frame(self, ticket)
            }
            fn publish_landed(&mut self) -> $crate::Result<()> {
                if let Some(c) = $crate::Engine::completion(self) {
                    c.publish_landed()
                } else {
                    Ok(())
                }
            }
            fn resolve_step_control(
                &mut self,
                step: &$crate::fire::Step,
                control: $crate::wire::StepControl,
            ) -> $crate::Result<$crate::wire::StepControl> {
                $crate::Engine::resolve_step_control(self, step, control)
            }
            fn chunk_table(&mut self) -> $crate::Result<$crate::chunk::ChunkTable> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::pool(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "chunk_table"))?
                    .chunk_table()
            }
            fn commit_segments(&mut self, segments: u32) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::pool(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "commit_segments"))?
                    .commit(segments)
            }
            fn release_segments(&mut self, segments: u32) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::pool(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "release_segments"))?
                    .release(segments)
            }
            fn commit_span(&mut self, segments: u32) -> $crate::Result<()> {
                if let Some(p) = $crate::Engine::pool(self) {
                    p.commit_span(segments)
                } else {
                    Ok(())
                }
            }
            fn set_rung(&mut self, from: u32, to: u32) -> $crate::Result<()> {
                if let Some(p) = $crate::Engine::pool(self) {
                    p.set_rung(from, to)
                } else {
                    Ok(())
                }
            }
            fn evacuate(&mut self, evacuation: &$crate::chunk::Evacuation) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::pool(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "evacuate"))?
                    .evacuate(evacuation)
            }
            fn copy_slots(&mut self, copy: &$crate::chunk::SlotCopy) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::tiers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "copy_slots"))?
                    .copy(copy)
            }
            fn move_record(
                &mut self,
                domain: $crate::transfer::MemoryDomain,
                from: &[($crate::chunk::ShapeId, Vec<u32>)],
                to: &[($crate::chunk::ShapeId, Vec<u32>)],
            ) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::tiers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "move_record"))?
                    .move_record(domain, from, to)
            }
            fn copy_landing(&mut self, copy: &$crate::chunk::SlotCopy, token: u64) -> $crate::Result<bool> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::tiers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "copy_slots"))?
                    .copy_landing(copy, token)
            }
            fn on_landed(&mut self, sink: $crate::LandingSink) {
                if let Some(t) = $crate::Engine::tiers(self) {
                    t.on_landed(sink);
                }
            }
            fn copy_kv(&mut self, copy: &$crate::transfer::KvCopy) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::tiers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "copy_kv"))?
                    .copy_kv(copy)
            }
            fn settle_copies(&mut self) -> $crate::Result<()> {
                if let Some(t) = $crate::Engine::tiers(self) {
                    t.settle()
                } else {
                    Ok(())
                }
            }
            fn set_weight_residency(&mut self, residency: &$crate::chunk::WeightResidency) -> $crate::Result<u64> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::weights(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "weights"))?
                    .set_residency(residency)
            }
            fn read_slots(
                &mut self,
                slots: &[($crate::chunk::ShapeId, u32)],
            ) -> $crate::Result<Vec<Vec<u8>>> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::tiers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "read_slots"))?
                    .read_slots(slots)
            }
            fn write_slots(
                &mut self,
                slots: &[($crate::chunk::ShapeId, u32)],
                bytes: &[Vec<u8>],
            ) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::tiers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "write_slots"))?
                    .write_slots(slots, bytes)
            }
            fn read_device_kv_bytes(&mut self, phys_pages: &[u32]) -> $crate::Result<Vec<u8>> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::peers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "read_device_kv_bytes"))?
                    .read_device_kv_bytes(phys_pages)
            }
            fn write_device_kv_bytes(&mut self, phys_pages: &[u32], bytes: &[u8]) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::peers(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "write_device_kv_bytes"))?
                    .write_device_kv_bytes(phys_pages, bytes)
            }
            fn on_tapped(&mut self, sink: $crate::TapSink) {
                if let Some(t) = $crate::Engine::taps(self) {
                    t.subscribe(sink);
                }
            }
            fn prewarm_programs(&mut self, regs: &[$crate::ProgramRegistration]) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "prewarm_programs"))?
                    .prewarm(regs)
            }
            fn register_program(
                &mut self,
                reg: &$crate::ProgramRegistration,
            ) -> $crate::Result<($crate::ProgramId, $crate::FireFacts)> {
                let k = $crate::Engine::kind(self);
                let id = $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "register_program"))?
                    .register(reg)?;
                let fire_facts = $crate::Engine::programs_ref(self)
                    .and_then(|p| p.fire_facts(id, &$crate::BindExtents::default()).ok())
                    .unwrap_or_default();
                Ok((id, fire_facts))
            }
            fn close_program(&mut self, id: $crate::ProgramId) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "close_program"))?
                    .close_program(id)
            }
            fn program_facts(&self, id: $crate::ProgramId) -> $crate::Result<$crate::ProgramFacts> {
                match $crate::Engine::programs_ref(self) {
                    Some(p) => p.facts(id),
                    None => Ok($crate::ProgramFacts::default()),
                }
            }
            fn guest_state(
                &self,
                id: $crate::ProgramId,
                extents: &$crate::BindExtents,
                geometry: eta_ir::registry::GeometryClass,
            ) -> $crate::Result<$crate::GuestState> {
                match $crate::Engine::programs_ref(self) {
                    Some(p) => p.guest_state(id, extents, geometry),
                    None => Ok($crate::GuestState::default()),
                }
            }
            fn bind_instance(&mut self, binding: &$crate::InstanceBinding) -> $crate::Result<$crate::BoundInstance> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "bind_instance"))?
                    .bind(binding)
            }
            fn close_instance(&mut self, id: $crate::InstanceId) -> $crate::Result<u64> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "close_instance"))?
                    .close(id)
            }
            fn beam_list(&mut self, instance: $crate::InstanceId, beam: u32) -> $crate::Result<Vec<u32>> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "beam_list"))?
                    .beam_list(instance, beam)
            }
            fn register_adapter(&mut self, reg: &$crate::AdapterRegistration) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::programs(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "register_adapter"))?
                    .adapter(reg)
            }
            fn ring_facts(&self, reg: &$crate::ChannelRegistration) -> $crate::Result<Option<$crate::RingFacts>> {
                match $crate::Engine::channels_ref(self) {
                    Some(ch) => ch.ring_facts(reg),
                    None => Ok(None),
                }
            }
            fn open_channel(&mut self, reg: &$crate::ChannelRegistration) -> $crate::Result<$crate::RegisteredChannel> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::channels(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "open_channel"))?
                    .open(reg)
            }
            fn close_channel(&mut self, id: $crate::ChannelId) -> $crate::Result<()> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::channels(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "close_channel"))?
                    .close(id)
            }
            fn publish_channel(
                &mut self,
                instance: $crate::InstanceId,
                channel: u32,
                cell: &[u8],
            ) -> $crate::Result<bool> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::channels(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "publish_channel"))?
                    .publish(instance, channel, cell)
            }
            fn take_channel(
                &mut self,
                instance: $crate::InstanceId,
                channel: u32,
            ) -> $crate::Result<Option<Vec<u8>>> {
                let k = $crate::Engine::kind(self);
                $crate::Engine::channels(self)
                    .ok_or_else(|| $crate::Error::unsupported(k, "take_channel"))?
                    .take(instance, channel)
            }
        }
    };
}
