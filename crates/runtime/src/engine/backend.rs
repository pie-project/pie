use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow};
use engine::transfer::MemoryDomain;
use eta_ir::registry::PortMask;

pub type EngineBox = Box<shard::group::ShardGroup>;

#[derive(Debug, Clone, Copy)]
pub struct SchedulerLimits {
    pub max_forward_requests: usize,
    pub max_forward_tokens: usize,
    pub max_page_refs: usize,
    pub max_context: usize,
    /// The rows one prefill fire takes best (0: up to `max_forward_tokens`).
    pub prefill_rows: usize,
    /// The most lanes a step of prompts only (no lane decoding) carries
    /// (0: as many as `max_forward_requests`), what the engine holds a body
    /// for ([`::engine::FireLimits::prefill_lanes`]).
    pub prefill_lanes: usize,
    /// The most rows one fire reads out: the engine's ceiling under the
    /// rows its fixed readout store holds ([`Self::read_out_by`]). 0: up to
    /// `max_forward_tokens`.
    pub max_readouts: usize,
    /// The rows the engine's fixed readout store holds
    /// ([`::engine::ReadoutFacts::store_rows`]; 0: no store). A request whose
    /// sequence lanes alone read out more is refused at admission, by name
    /// (`scheduler::batch::AdmissionLimits`); a float lane's rows are not
    /// held to the store (`FireRequest::sequence_readouts`).
    pub readout_store: usize,
    /// The most buffered recurrent rows the lanes of one step replay,
    /// summed ([`::engine::FireLimits::replayed_rows`]; 0: no bound past
    /// each fire's rung).
    pub max_replayed_rows: usize,
    /// The most images one step's lanes carry across their media spans
    /// ([`::engine::FireLimits::max_images`]; 0: no bound).
    pub max_images: usize,
    /// The most patch rows one step's lanes carry across their media spans
    /// ([`::engine::FireLimits::max_patch_rows`]; 0: no bound).
    pub max_patch_rows: usize,
    /// The most voxel clips one step's lanes carry
    /// ([`::engine::FireLimits::max_clips`]; 0: no bound).
    pub max_clips: usize,
    /// The most voxel rows one step's lanes carry
    /// ([`::engine::FireLimits::max_voxel_rows`]; 0: no bound).
    pub max_voxel_rows: usize,
    /// The step compositions the load stated (CONTRACT-BC 24): the step
    /// builder forms none outside them, a member whose joining would leave
    /// the set going in a later step and a lone member outside it refused at
    /// admission by name. Every served load states one (bootstrap computes
    /// it from the load's facts and holds the engine's to it); `None` only
    /// where a test builds limits by hand.
    pub shapes: Option<&'static ::engine::StepShapes>,
}

impl SchedulerLimits {
    /// The limits with the rows one fire reads out bounded as the engine
    /// states its readouts ([`::engine::ReadoutFacts::fire_rows`]): a fixed
    /// store's rows under the engine's ceiling, which fires are cut to
    /// ([`crate::scheduler::batch`], the frame's waves). An engine that
    /// states no store leaves them as they are.
    #[must_use]
    pub fn read_out_by(mut self, readouts: &::engine::ReadoutFacts) -> Self {
        let ceiling = u32::try_from(self.max_readouts).unwrap_or(u32::MAX);
        self.max_readouts = readouts.fire_rows(ceiling) as usize;
        self.readout_store = readouts.store_rows.map_or(0, |rows| rows.max(1) as usize);
        self
    }

    /// The facts of a load stating `chunks` under these limits, as the step
    /// set is computed from them ([`::engine::StepFacts::of`]): the limits
    /// after [`Self::read_out_by`], so the readout bound is the one fires
    /// are cut to, its lanes carrying `attachments` ([`::engine::Attachments::served`]).
    #[must_use]
    pub fn step_facts(
        &self,
        chunks: &::engine::ChunkFacts,
        attachments: ::engine::Attachments,
    ) -> ::engine::StepFacts {
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        ::engine::StepFacts::of(
            chunks,
            count(self.max_forward_requests),
            count(self.max_forward_tokens),
            count(self.max_readouts),
            attachments,
        )
    }
}

#[derive(Debug, Clone)]
pub struct EngineSpec {
    pub limits: SchedulerLimits,
    pub device_geometry_port_mask: PortMask,
    pub device_domain: MemoryDomain,
    /// The host ops the engine serves, as its load stated them
    /// ([`::engine::Capabilities::host_ops`]).
    pub host_ops: ::engine::HostOps,
    /// The engine's kind ([`::engine::Engine::kind`]), as bind names it.
    pub kind: &'static str,
    /// The backend the host emits a guest program's kernels for
    /// ([`::engine::caps::DeviceFacts::codegen_backend`]), where the engine
    /// takes host-emitted kernels: a registration's codegen runs off the
    /// engine's thread with it.
    pub codegen_backend: Option<String>,
    /// Pipeline-parallel stage count (`P >= 1`) advertised by the loaded engine.
    pub pp_stages: u32,
}

impl EngineSpec {
    pub fn scheduler_limits(&self) -> SchedulerLimits {
        self.limits
    }
}

struct EngineRegistration {
    spec: EngineSpec,
    backend: Option<EngineBox>,
    /// What the engine counts while it serves, held from load on.
    live: ::engine::live::Live,
    /// The rungs it stated eager at load
    /// ([`::engine::chunk::ChunkFacts::eager_rungs`]): read by the model
    /// status, and by nothing that cuts a pass.
    eager_rungs: Vec<u32>,
    /// Per-shard KV/hybrid layouts published at `Open` for peer handshake & resharding.
    shard_layouts: Vec<state::ShardLayout>,
}

fn registry() -> &'static Mutex<Vec<Option<EngineRegistration>>> {
    static REGISTRY: OnceLock<Mutex<Vec<Option<EngineRegistration>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn register_engine_backend(
    mut spec: EngineSpec,
    backend: EngineBox,
    eager_rungs: Vec<u32>,
) -> usize {
    let mut engines = registry().lock().unwrap();
    let id = engines.len();
    spec.device_domain = backend
        .device_facts()
        .map_or(MemoryDomain::HostPinned, |facts| facts.domain);
    spec.kind = backend.kind();
    spec.codegen_backend = crate::engine::verbs::codegen_backend(&backend).map(str::to_owned);
    spec.pp_stages = backend.pp_stages().max(1);
    let shard_layouts = backend.shard_layouts();
    let live = backend.live();
    engines.push(Some(EngineRegistration {
        spec,
        backend: Some(backend),
        live,
        eager_rungs,
        shard_layouts,
    }));
    id
}

/// Returns the live per-shard [`state::ShardLayout`] descriptors of all booted engines.
#[must_use]
pub fn shard_layouts() -> Vec<state::ShardLayout> {
    registry()
        .lock()
        .unwrap()
        .iter()
        .flatten()
        .flat_map(|r| r.shard_layouts.iter().cloned())
        .collect()
}

/// The rungs each registered engine stated eager at load, in engine order:
/// a fire there runs uncaptured, as stated.
#[must_use]
pub fn eager_rungs() -> Vec<Vec<u32>> {
    registry()
        .lock()
        .unwrap()
        .iter()
        .flatten()
        .map(|r| r.eager_rungs.clone())
        .collect()
}

/// What each registered engine counts while it serves, in engine order:
/// every engine serves the one model the worker loads.
#[must_use]
pub fn lives() -> Vec<::engine::live::Live> {
    registry()
        .lock()
        .unwrap()
        .iter()
        .flatten()
        .map(|r| r.live.clone())
        .collect()
}

/// A local Metal deployment holds one spill file for all its slot shapes.
pub(crate) fn spill_allocated_bytes() -> Option<u64> {
    let live = match registry().lock().unwrap().as_slice() {
        [Some(engine)] if engine.spec.kind == "metal" => Some(engine.live.clone()),
        _ => None,
    }?;
    live.spill_allocated_bytes()
}

/// What one fire carries at most on every registered engine: the fewest
/// tokens, then the fewest lanes, any of them states. None before an engine
/// is registered.
#[must_use]
pub fn fire_limits() -> Option<(usize, usize)> {
    let engines = registry().lock().unwrap();
    smallest_fire(engines.iter().flatten().map(|r| r.spec.limits))
}

fn smallest_fire(limits: impl Iterator<Item = SchedulerLimits>) -> Option<(usize, usize)> {
    limits
        .map(|limits| (limits.max_forward_tokens, limits.max_forward_requests))
        .reduce(|(tokens, lanes), (t, l)| (tokens.min(t), lanes.min(l)))
}

pub fn get_spec(engine_id: usize) -> Result<EngineSpec> {
    registry()
        .lock()
        .unwrap()
        .get(engine_id)
        .and_then(|d| d.as_ref().map(|r| r.spec.clone()))
        .ok_or_else(|| anyhow!("unknown engine {engine_id}"))
}

/// Refuses a program of `package` on engine `engine_id` by name where it
/// needs a host op the engine's load did not state it serves
/// ([`::engine::HostOps::needed_by`]): asked at the bind, before anything is
/// registered or any step submitted, so a beam search on an engine without
/// `beam_list` fails at its start, not at its finish.
pub fn refuse_unserved_host_ops(
    engine_id: usize,
    package: &eta_compiler::codegen::launch::LaunchPackage,
) -> Result<()> {
    let needed = ::engine::HostOps::needed_by(package);
    if needed.is_empty() {
        return Ok(());
    }
    let spec = get_spec(engine_id)?;
    match spec.host_ops.unserved(&needed) {
        Some(op) => Err(anyhow!(
            "the {} engine does not serve `{}`, which this program needs (a beam group reads its \
             chosen beam's page list at its finish): refused at its bind, before any step",
            spec.kind,
            op.name()
        )),
        None => Ok(()),
    }
}

pub fn take_engine_backend(engine_id: usize) -> Result<EngineBox> {
    let mut engines = registry().lock().unwrap();
    let Some(Some(engine)) = engines.get_mut(engine_id) else {
        return Err(anyhow!("unknown engine {engine_id}"));
    };
    engine
        .backend
        .take()
        .ok_or_else(|| anyhow!("engine {engine_id} has no backend installed"))
}

/// Forgets the boot's engines, so the next boot's first is 0 again.
pub(crate) fn reset() {
    registry().lock().unwrap().clear();
    crate::engine::completion::reset();
}

pub fn unregister_engine(engine_id: usize) -> Result<()> {
    let mut engines = registry().lock().unwrap();
    let Some(slot) = engines.get_mut(engine_id) else {
        return Err(anyhow!("unknown engine {engine_id}"));
    };
    slot.take();
    Ok(())
}

#[cfg(test)]
pub(crate) fn wrap_test_engine(engine: impl ::engine::Engine + 'static) -> EngineBox {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    struct TestEngineDriver<E> {
        inner: E,
        cur_client: Arc<AtomicU64>,
        map: Arc<Mutex<HashMap<::engine::fire::FrameId, ::engine::fire::FrameId>>>,
    }
    impl<E: ::engine::Engine> ::engine::driver::DeviceDriver for TestEngineDriver<E> {
        fn kind(&self) -> &'static str {
            self.inner.kind()
        }
        fn bind_thread(&mut self) -> ::engine::Result<()> {
            self.inner.bind_thread()
        }
        fn load(
            &mut self,
            req: ::engine::load::LoadRequest,
        ) -> ::engine::Result<::engine::driver::DriverLoaded> {
            let loaded = self.inner.load(req)?;
            ::engine::driver::driver_loaded_from_engine(&mut self.inner, loaded)
        }
        fn live(&self) -> ::engine::live::Live {
            self.inner.live()
        }
        fn host_room(&self) -> Option<::engine::HostRoom> {
            self.inner.host_room()
        }
        fn committed_covers(&self) -> &'static [&'static str] {
            self.inner.committed_covers()
        }
        fn on_complete(&mut self, sink: ::engine::CompletionSink) {
            if let Some(c) = self.inner.completion() {
                let (cur, map) = (Arc::clone(&self.cur_client), Arc::clone(&self.map));
                c.on_complete(Arc::new(move |mut done, outcome| {
                    let mapped = map
                        .lock()
                        .unwrap()
                        .get(&done.frame)
                        .copied()
                        .unwrap_or_else(|| {
                            let c = cur.load(Ordering::Acquire);
                            if c != u64::MAX {
                                ::engine::fire::FrameId(c)
                            } else {
                                done.frame
                            }
                        });
                    done.frame = mapped;
                    sink(done, outcome);
                }));
            }
        }
        fn expect_fire(&mut self, step: &::engine::fire::Step) {
            if let Some(c) = self.inner.completion() {
                c.expect_fire(step);
            }
        }
        fn submit(
            &mut self,
            id: ::engine::fire::FrameId,
            f: &::engine::fire::FrameSubmission,
        ) -> ::engine::Result<::engine::fire::FrameTicket> {
            self.cur_client.store(id.0, Ordering::Release);
            let res = self.inner.submit(f);
            self.cur_client.store(u64::MAX, Ordering::Release);
            if let Ok(ref t) = res
                && !t.steps.is_empty()
            {
                self.map.lock().unwrap().insert(t.id, id);
            }
            res
        }
        fn settle_frame(&mut self, t: &mut ::engine::fire::FrameTicket) -> ::engine::Result<()> {
            self.inner.settle_frame(t)
        }
        fn publish_landed(&mut self) -> ::engine::Result<()> {
            if let Some(c) = self.inner.completion() {
                c.publish_landed()
            } else {
                Ok(())
            }
        }
        fn prewarm_programs(
            &mut self,
            regs: &[::engine::ProgramRegistration],
        ) -> ::engine::Result<()> {
            let k = self.inner.kind();
            self.inner
                .programs()
                .ok_or_else(|| ::engine::Error::unsupported(k, "prewarm_programs"))?
                .prewarm(regs)
        }
        fn register_program(
            &mut self,
            reg: &::engine::ProgramRegistration,
        ) -> ::engine::Result<(::engine::ProgramId, ::engine::FireFacts)> {
            let k = self.inner.kind();
            let id = self
                .inner
                .programs()
                .ok_or_else(|| ::engine::Error::unsupported(k, "register_program"))?
                .register(reg)?;
            let ff = self
                .inner
                .programs_ref()
                .and_then(|p| p.fire_facts(id, &::engine::BindExtents::default()).ok())
                .unwrap_or_default();
            Ok((id, ff))
        }
        fn close_program(&mut self, id: ::engine::ProgramId) -> ::engine::Result<()> {
            let k = self.inner.kind();
            self.inner
                .programs()
                .ok_or_else(|| ::engine::Error::unsupported(k, "close_program"))?
                .close_program(id)
        }
        fn bind_instance(
            &mut self,
            b: &::engine::InstanceBinding,
        ) -> ::engine::Result<::engine::BoundInstance> {
            let k = self.inner.kind();
            self.inner
                .programs()
                .ok_or_else(|| ::engine::Error::unsupported(k, "bind_instance"))?
                .bind(b)
        }
        fn close_instance(&mut self, id: ::engine::InstanceId) -> ::engine::Result<u64> {
            let k = self.inner.kind();
            self.inner
                .programs()
                .ok_or_else(|| ::engine::Error::unsupported(k, "close_instance"))?
                .close(id)
        }
        fn beam_list(
            &mut self,
            inst: ::engine::InstanceId,
            beam: u32,
        ) -> ::engine::Result<Vec<u32>> {
            let k = self.inner.kind();
            self.inner
                .programs()
                .ok_or_else(|| ::engine::Error::unsupported(k, "beam_list"))?
                .beam_list(inst, beam)
        }
        fn open_channel(
            &mut self,
            reg: &::engine::ChannelRegistration,
        ) -> ::engine::Result<::engine::RegisteredChannel> {
            let k = self.inner.kind();
            self.inner
                .channels()
                .ok_or_else(|| ::engine::Error::unsupported(k, "open_channel"))?
                .open(reg)
        }
        fn close_channel(&mut self, id: ::engine::ChannelId) -> ::engine::Result<()> {
            let k = self.inner.kind();
            self.inner
                .channels()
                .ok_or_else(|| ::engine::Error::unsupported(k, "close_channel"))?
                .close(id)
        }
        fn publish_channel(
            &mut self,
            inst: ::engine::InstanceId,
            ch: u32,
            cell: &[u8],
        ) -> ::engine::Result<bool> {
            let k = self.inner.kind();
            self.inner
                .channels()
                .ok_or_else(|| ::engine::Error::unsupported(k, "publish_channel"))?
                .publish(inst, ch, cell)
        }
        fn take_channel(
            &mut self,
            inst: ::engine::InstanceId,
            ch: u32,
        ) -> ::engine::Result<Option<Vec<u8>>> {
            let k = self.inner.kind();
            self.inner
                .channels()
                .ok_or_else(|| ::engine::Error::unsupported(k, "take_channel"))?
                .take(inst, ch)
        }
    }

    let mut engine = engine;
    let kind_static = engine.kind();
    let loaded = ::engine::load::Loaded {
        caps: ::engine::caps::Capabilities {
            device: ::engine::caps::DeviceFacts {
                backend: kind_static.to_string(),
                domain: ::engine::transfer::MemoryDomain::HostPinned,
                sms: 1,
                unified_memory: true,
                fp8_native: false,
                native_mxfp4_moe: false,
                storage_alignment: 64,
                storage_max_tile_bytes: 0,
                codegen_backend: None,
                library_forms: ::engine::caps::LibraryForms::default(),
            },
            pools: ::engine::caps::PoolFacts::default(),
            chunks: ::engine::chunk::ChunkFacts::default(),
            limits: ::engine::caps::FireLimits {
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
            ports: eta_ir::registry::PortMask::NONE,
            geometry: eta_ir::registry::GeometryClass::Host,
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
            facts: Default::default(),
            inputs: Vec::new(),
            classes: Default::default(),
            guest_cost: ::engine::caps::GuestCost::default(),
            frames_in_flight: 1,
            mixed_lanes: ::engine::caps::MixedLanes::default(),
            host_ops: ::engine::caps::HostOps::default(),
            steps: ::engine::StatedSteps::default(),
            pages_per_lane: false,
            hold_for_arrivals: false,
        },
        facts: ::engine::load::LoadFacts::default(),
    };
    let info = ::engine::driver::DriverLoaded {
        loaded,
        device_facts: engine.device_facts().cloned(),
        readout_facts: engine.readout_facts().unwrap_or_default(),
        fire_ceiling: engine.fire_ceiling(),
        tap_groups: engine.taps().and_then(|t| t.groups()),
        cover_fingerprint: engine.cover_fingerprint(),
        kernel_consensus_digest: engine.kernel_consensus_digest(),
        committed_covers: engine.committed_covers(),
        skips_measuring: engine.skips_measuring(),
        measured_at_load: engine.measured_at_load(),
        has_completion: engine.completion().is_some(),
        asynchronous: engine.completion().is_some_and(|c| c.asynchronous()),
        disk_kv_tier: engine.disk_kv_tier(),
        supports_pool: engine.pool().is_some(),
        supports_tiers: engine.tiers().is_some(),
        supports_programs: engine.programs_ref().is_some(),
        supports_channels: engine.channels_ref().is_some(),
        channel_hold_policy: ::engine::driver::channel_hold_policy_of(&engine),
        supports_peers: engine.peers().is_some(),
        supports_taps: engine.taps().is_some(),
        initial_chunk_table: None,
    };
    let mut core = shard::ShardCore::new(TestEngineDriver {
        inner: engine,
        cur_client: Arc::new(AtomicU64::new(u64::MAX)),
        map: Arc::new(Mutex::new(HashMap::new())),
    });
    let facts = core.prime_without_load(info);
    Box::new(shard::group::ShardGroup::solo(
        shard::Shard::local_opened_with_kind(Box::new(core), kind_static, facts),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fire_is_what_every_engine_carries() {
        let limits = |tokens, lanes| SchedulerLimits {
            max_forward_requests: lanes,
            max_forward_tokens: tokens,
            max_page_refs: 0,
            max_context: 0,
            prefill_rows: 0,
            prefill_lanes: 0,
            max_readouts: 0,
            readout_store: 0,
            max_replayed_rows: 0,
            max_images: 0,
            max_patch_rows: 0,
            max_clips: 0,
            max_voxel_rows: 0,
            shapes: None,
        };
        assert_eq!(smallest_fire(std::iter::empty()), None, "no engine yet");
        assert_eq!(
            smallest_fire([limits(5120, 256)].into_iter()),
            Some((5120, 256))
        );
        assert_eq!(
            smallest_fire([limits(5120, 64), limits(2048, 256)].into_iter()),
            Some((2048, 64)),
            "each the smallest any engine states"
        );
    }
}
