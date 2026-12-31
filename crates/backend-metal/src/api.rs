#![allow(unsafe_code)]
mod weight_memory;

use std::collections::BTreeMap;

use engine::Engine;
use engine::adapter::AdapterRegistration;
use engine::caps::{Capabilities, DeviceFacts, FireLimits};
use engine::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use engine::error::{Error, Result as EngineResult};
use engine::fire::{
    FireId, FireTicket, FrameId, FrameSubmission, FrameTicket, LaneReadout, Readout, Step,
};
use engine::load::{Budgets as LoadBudgets, Checkpoint, LoadFacts, LoadRequest, Loaded};
use engine::program::{
    BindExtents, BoundInstance, InstanceBinding, InstanceId, ProgramId, ProgramRegistration,
};
use engine::transfer::{DeviceReach, KvCopy, MemoryDomain};
use eta_ir::registry::{GeometryClass, Port, PortMask};
use poem_compiler::{Budget, DeviceProfile, PATCH_LATTICE_FLOOR, PatchLadder};
use poem_ir::Trace;

use crate::error::Fault;
use crate::experts;
use crate::program::Session as ProgramSession;
use crate::serve::{Attached, Boot, Landed, Lane, Seated, Shell, StepView};
use crate::settle::Done;
use crate::weights::AdapterPlane;

pub type ContractFor = checkpoint::contract::ContractFor<Trace>;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeviceBoot {
    /// `<cache_dir>/profiles`, where a user's device profiles live.
    pub profiles: Option<std::path::PathBuf>,
    /// `[metal] cache`: pie's engine cache directory, where the Neural
    /// Engine's compiled programs are kept between runs. `None` (a test or
    /// a tool stating no home): a directory of the system's temporary one.
    pub cache: Option<std::path::PathBuf>,
    /// `[metal] measure`: whether a load times what no stored or committed
    /// profile states under a matching key.
    pub measure: engine::rates::Measuring,
    /// `[metal] weight_status`: where a one-process load writes its private
    /// weight memory; `None` writes nothing.
    pub weight_status: Option<std::path::PathBuf>,
    /// Tests only (`test-limits`): the top rung a load serves, `None` the
    /// ruling's (`Top::Ruled`, as every served load). A test that hand-builds
    /// frames wider than a miniature's ruled top (which the runtime's step
    /// builder never forms) loads every rung (`Top::EveryRung`), as the shell
    /// tests do.
    #[cfg(feature = "test-limits")]
    pub top: Option<crate::Top>,
}

impl DeviceBoot {
    /// The top rung a load serves: the ruling's, but where a test states one.
    fn top(&self) -> crate::Top {
        #[cfg(feature = "test-limits")]
        if let Some(top) = self.top {
            return top;
        }
        crate::Top::Ruled
    }
}

struct PendingStep {
    readout: Vec<Readout>,
    landed: Landed,
    rows: Option<Vec<crate::serve::LaneRows>>,
}

pub struct Metal {
    boot: DeviceBoot,
    contract_for: ContractFor,
    shell: Option<Shell>,
    /// The rows of the loaded trace's widest token table: a lane stating
    /// an id past it is refused by name ([`engine::ports::token_rows`]).
    vocab: Option<u32>,
    caps: Option<Capabilities>,
    next_fire: u64,
    next_frame: u64,
    sink: Option<engine::CompletionSink>,
    fault_sink: Option<engine::DeviceFaultSink>,
    pending: Option<(FrameId, Vec<PendingStep>)>,
    /// The adapter id each instance's lanes route by.
    adapters: BTreeMap<InstanceId, u32>,
    /// What the load armed and what its fires tallied (`engine::live`).
    live: engine::live::Live,
    weight_memory: Option<weight_memory::WeightMemory>,
    /// Where a tier copy still landing is told landed
    /// (`Engine::copy_slots_landing`).
    landed: Option<engine::LandingSink>,
    /// Test builds: the slots the runtime gave back, poisoned before the
    /// next verb (`Engine::poison_queue`).
    #[cfg(feature = "test-slot-fill")]
    poison: Option<engine::chunk::PoisonQueue>,
    /// A reload that failed part way: the weights are torn until one lands.
    torn: bool,
    /// Optional host-bridged `comm` channel configured via `Engine::configure_shard`
    /// for cross-process / heterogeneous PP.
    host_comm: Option<std::sync::Arc<comm::HostBridge>>,
    /// Global rank of the `ControlPlan::Overlay` root (last PP stage's tp_rank 0).
    overlay_root: u32,
    /// The tensor-parallel group this rank opens once loaded (the bootstrap's).
    #[cfg(target_vendor = "apple")]
    tp_spec: Option<crate::tp::GroupSpec>,
    /// The bootstrap's fault watcher: its fd is the group's death
    /// descriptor, live as long as the engine; its closer closes it on a
    /// clean teardown, so a clean exit poisons no peer.
    #[cfg(target_vendor = "apple")]
    tp_boot: Option<comm::metal_tp::MetalTpBootstrap>,
    /// This rank of its tensor-parallel group and the group's ranks: the
    /// share of each cut weight the load lands.
    tp: (u32, u32),
    /// This shard reads rows out to the lanes' guests: the last pipeline
    /// stage's (or the only one's) first tensor-parallel rank. A stage ahead
    /// hands its hidden state on, and the other ranks of a TP group compute
    /// their share; neither reads out, and no guest attaches there.
    reads_out: bool,
}

impl Metal {
    /// Fires that reached a pipeline the load did not build, counted as
    /// `Tally::BuiltInFire`: once the load is sealed nothing builds on a
    /// fire's path here (the pipeline cache refuses the key, and the fire
    /// with it), so what a backend that builds there would count is these.
    /// It reads 0 where every pipeline a fire can reach was built before
    /// ready.
    fn tally_unbuilt(&self) {
        if let Some(shell) = self.shell.as_ref() {
            let missed = shell.take_unbuilt_pipelines();
            if missed > 0 {
                self.live.tally(engine::live::Tally::BuiltInFire, missed);
            }
            // A host-bridged collective (cross-host TP over `comm`) is a host
            // round trip in the fire: each counts as a host sync, and a fire
            // that ran one is eager, not a device-ordered recorded walk.
            let (syncs, fires) = shell.take_host_bridged();
            if syncs > 0 {
                self.live.tally(engine::live::Tally::HostSync, syncs);
                self.live.tally(engine::live::Tally::Eager, fires);
            }
            let read = shell.take_weights_read();
            if read > 0 {
                self.live
                    .tally(engine::live::Tally::WeightsFilledBytes, read);
            }
        }
    }

    #[must_use]
    pub fn new(boot: DeviceBoot, contract_for: ContractFor) -> Metal {
        Metal {
            boot,
            contract_for,
            shell: None,
            vocab: None,
            caps: None,
            next_fire: 1,
            next_frame: 1,
            sink: None,
            fault_sink: None,
            pending: None,
            adapters: BTreeMap::new(),
            live: engine::live::Live::armed(),
            weight_memory: None,
            landed: None,
            #[cfg(feature = "test-slot-fill")]
            poison: None,
            torn: false,
            host_comm: None,
            overlay_root: 0,
            #[cfg(target_vendor = "apple")]
            tp_spec: None,
            #[cfg(target_vendor = "apple")]
            tp_boot: None,
            tp: (0, 1),
            reads_out: true,
        }
    }

    pub fn shell_mut(&mut self) -> Option<&mut Shell> {
        self.shell.as_mut()
    }

    fn publish_weight_memory(&mut self) {
        if let (Some(report), Some(shell)) = (&mut self.weight_memory, &self.shell) {
            report.publish(shell.private_weight_bytes());
        }
    }

    #[must_use]
    pub fn capabilities(&self) -> Option<&Capabilities> {
        self.caps.as_ref()
    }

    pub fn open(&mut self, slot: u32) -> EngineResult<()> {
        self.loaded_mut()?.open(slot).map_err(fault)
    }

    fn instance(&mut self, id: InstanceId) -> EngineResult<&mut ProgramSession> {
        self.loaded_mut()?
            .program_instance(id)
            .map_err(fault)?
            .ok_or(Error::Closed {
                what: "instance",
                id: id.0,
            })
    }

    fn loaded(&self) -> EngineResult<&Shell> {
        self.shell
            .as_ref()
            .ok_or_else(|| Error::Load("the metal engine has no model loaded".into()))
    }

    fn loaded_mut(&mut self) -> EngineResult<&mut Shell> {
        let shell = self
            .shell
            .as_mut()
            .ok_or_else(|| Error::Load("the metal engine has no model loaded".into()))?;
        // Test builds: what the runtime gave back since the last verb is
        // poisoned before this one touches the pool.
        #[cfg(feature = "test-slot-fill")]
        if let Some(queue) = &self.poison {
            let due = std::mem::take(&mut *queue.lock().expect("the poison queue's lock"));
            if !due.is_empty() {
                let poisoned = shell.poison_given_back(&due);
                tracing::trace!(target: "backend_metal::poison", due = due.len(), poisoned, "given-back slots poisoned");
            }
        }
        Ok(shell)
    }
}

fn kv_copy_direction(src: MemoryDomain, dst: MemoryDomain) -> &'static str {
    match (src, dst) {
        (MemoryDomain::HostPinned, MemoryDomain::HostPinned) => {
            "`copy_kv` host-pinned to host-pinned, which is the caller's own memmove"
        }
        (MemoryDomain::HostPinned, _) => {
            "`copy_kv` out of host-pinned memory, which needs a swap pool this load does not \
             reserve"
        }
        (_, MemoryDomain::HostPinned) => {
            "`copy_kv` into host-pinned memory, which needs a swap pool this load does not \
             reserve"
        }
        (
            MemoryDomain::Device {
                reach: DeviceReach::Private,
                ..
            },
            _,
        )
        | (
            _,
            MemoryDomain::Device {
                reach: DeviceReach::Private,
                ..
            },
        ) => {
            "`copy_kv` with a Metal PRIVATE end, and every reservation this load made is \
             Shared — there are no private pages here to read or write"
        }
        _ => "`copy_kv` between the domains named, neither of which is this load's own device",
    }
}

fn fault(fault: Fault) -> Error {
    // A fault one lane earns refuses that lane alone; the step's other
    // lanes are the runtime's to submit again (`engine::Error::Lanes`).
    if let Some(lane) = fault.lane() {
        return if fault.requests_own() {
            Error::request_lane(lane, fault)
        } else {
            Error::lane(lane, fault)
        };
    }
    match fault {
        Fault::Deviceless | Fault::Device { .. } => Error::Device(fault.to_string()),
        Fault::TierFull(_) => Error::TierFull(fault.to_string()),
        Fault::Refused { bytes } => Error::Exhausted {
            resource: "device memory",
            wanted: bytes,
            available: 0,
        },
        Fault::PatchPayload { .. } => Error::Invalid(fault.to_string()),
        Fault::Bake(_)
        | Fault::Load(_)
        | Fault::Backing { .. }
        | Fault::Mapped { .. }
        | Fault::Param { .. }
        | Fault::Recipe(_)
        | Fault::Shader { .. }
        | Fault::Unprepared { .. }
        | Fault::Unserved(_)
        | Fault::Unbound { .. } => Error::Load(fault.to_string()),
        Fault::Ceiling { what, need, have } => Error::Impossible(format!(
            "this fire wants {need} {what} and the load reserved {have}"
        )),
        Fault::Fragmented { .. } => Error::Device(fault.to_string()),
        Fault::Unaffine { .. } | Fault::Unstructured { .. } => Error::Load(fault.to_string()),
        Fault::Straddled { .. } => Error::Load(fault.to_string()),
        Fault::Mask { .. }
        | Fault::MaskRows { .. }
        | Fault::Maskless { .. }
        | Fault::MaskUnread { .. }
        | Fault::Positions { .. } => Error::Invalid(fault.to_string()),
        Fault::Adapterless { .. }
        | Fault::AdapterWord { .. }
        | Fault::GeometryLanes { .. }
        | Fault::Untabled { .. }
        | Fault::ReadoutRoom { .. }
        | Fault::OutputRows { .. } => Error::Invalid(fault.to_string()),
        Fault::AdapterSlots { .. } => Error::Exhausted {
            resource: "adapter slots",
            wanted: 1,
            available: 0,
        },
        Fault::Adapter { .. } => Error::Load(fault.to_string()),
        Fault::Blob { .. } => Error::Load(fault.to_string()),
        Fault::Claimed(refusal) => Error::Claimed(refusal),
        Fault::Compile(_) | Fault::Program { .. } | Fault::Interpret(_) => {
            Error::Program(fault.to_string())
        }
        Fault::Fire(_) => Error::Invalid(fault.to_string()),
        Fault::UnderCarve { logical, .. } => Error::Placement {
            chunks: vec![logical],
            reason: fault.to_string(),
        },
        Fault::FitShort(short) => Error::DoesNotFit {
            needed: short.least,
            room: short.room,
            detail: short.to_string(),
        },
        Fault::DoesNotFit { needed, room, why } => Error::DoesNotFit {
            needed,
            room,
            detail: why,
        },
        Fault::Residency(_) | Fault::RingShort { .. } | Fault::SpanPast { .. } => {
            Error::Impossible(fault.to_string())
        }
    }
}

fn extents(stated: &BindExtents) -> eta_exec::Extents {
    eta_exec::Extents {
        row_count: stated.row_count,
        token_count: stated.token_count,
        sampled_rows: stated.sampled_rows,
        query_len: stated.query_len,
        key_len: stated.key_len,
    }
}

/// The narrowest forward width a load narrows its fires to
/// so its arena scratch fits beside resident weights.
const MIN_FITTED_FORWARD_TOKENS: u32 = 512;

const DEFAULT_STATE_SLOTS: u32 = 256;

/// Bounds what the load tells (`FireLimits`) to the fires it walks: its top
/// rung, as the ruling bounded it (`crate::top::bounded`). A rung of so
/// many tokens walks no wider fire, and the runtime lifts its largest rung
/// to the limit told: told wider, it packs fires the walk refuses.
fn told_within(budgets: &mut LoadBudgets, served: &Budget) {
    if served.max_tokens < budgets.max_tokens {
        budgets.max_tokens = served.max_tokens;
        budgets.max_lanes = budgets.max_lanes.min(served.max_lanes);
        budgets.buckets.clone_from(&served.buckets);
    }
}

/// The tokens a kv page of this engine holds.
pub const PAGE_SIZE: u32 = 32;

/// The widest fire this engine asks of its load
/// ([`Engine::fire_ceiling`]).
pub const FIRE_CEILING: engine::load::FireCeiling = engine::load::FireCeiling {
    lanes: 512,
    tokens: 10240,
    page_size: Some(PAGE_SIZE),
    context: engine::load::ContextRule::Fits,
};

/// The tokens offered a load whose clips' program states no most a lane: what
/// a video of 81 frames of 832x480 takes (32,760), and a quarter more. The
/// fit narrows it to the device's room.
const UNBOUNDED_CLIP_TOKENS: u32 = 40_960;

/// The next fire tried where one of `tokens` does not fit: half of it, and
/// [`FIRE_CEILING`]'s own before any under it.
pub(crate) fn halved(tokens: u32) -> u32 {
    engine::load::halved(tokens, FIRE_CEILING.tokens)
}

/// The budgets a load at [`FIRE_CEILING`] and no adapter seats starts from.
pub(crate) fn ceiling_budgets() -> LoadBudgets {
    LoadBudgets {
        max_lanes: FIRE_CEILING.lanes,
        max_tokens: FIRE_CEILING.tokens,
        page_size: PAGE_SIZE,
        slots: 0,
        ..LoadBudgets::default()
    }
}

/// The sequence layout, resident weight bytes (what a load derives beside the
/// weights it stores too) and streamable weight bytes; a weight `contract`
/// computes rather than reads is resident. `adapter_plane` as
/// [`crate::chunks::recipe_near`] takes it.
pub(crate) fn load_demand(
    trace: &Trace,
    budgets: &LoadBudgets,
    caches: bool,
    contract: Option<&checkpoint::contract::ModelContract>,
    adapter_plane: u64,
) -> crate::error::Result<(crate::store::Rows, u64, u64)> {
    let planes = crate::weights::plane_bytes(trace)?;
    let derived = crate::weights::derived_bytes(trace);
    let recipe = crate::chunks::recipe_near(
        trace,
        &poem_compiler::Budgets::of(bake_budgets(budgets, trace)),
        None,
        adapter_plane,
    )?;
    let facts = crate::store::kv::probe(trace)?;
    let rs = crate::rs::Layout::read(trace)?;
    let rows = crate::store::Rows::plan(trace, &recipe, &facts, rs.as_ref())?;
    if !caches {
        let whole = planes
            .iter()
            .map(|plane| plane.next_multiple_of(crate::weights::ALIGN))
            .sum::<u64>()
            + derived;
        return Ok((rows, whole, 0));
    }
    let (held, streamable) =
        crate::store::streamed::resident_demand(trace, &recipe, &planes, |at| {
            contract.is_some_and(|contract| !contract.reads_as_stored(&trace.params[at].name))
        });
    Ok((rows, held + derived, streamable))
}

/// `trace` with its kernels fused as a load on this device fuses them.
fn fused_as_loaded(
    trace: &Trace,
    profiles: Option<&std::path::Path>,
) -> crate::error::Result<Trace> {
    let device = crate::device::Context::bind()?;
    let facts = crate::chip::measured(&device, crate::chip::perf_cores());
    let (chip, _) = crate::chip::resolve_keyed(device.name(), &facts, profiles);
    Ok(crate::serve::fused(
        trace.clone(),
        &crate::serve::kernels(&chip),
    ))
}

/// What one sequence of `context` tokens takes of the pool.
pub(crate) fn sequence_demand(
    rows: &crate::store::Rows,
    page_size: u32,
    context: u32,
) -> crate::error::Result<u64> {
    let paging = crate::store::kv::Paging::of(rows.page_size(page_size), context, 1, 1)?;
    Ok(rows.chunk_bytes * u64::from(rows.sequence_chunks(paging)))
}

/// The load's budgets: its logit readouts sized to what `trace` reads, not a
/// general figure, so a vocab-wide head carves only the rows a fire can read.
fn bake_budgets(budgets: &LoadBudgets, trace: &Trace) -> Budget {
    Budget {
        max_lanes: budgets.max_lanes,
        max_tokens: budgets.max_tokens,
        buckets: budgets.buckets.clone(),
        readouts_per_lane: poem_compiler::arena::readouts_per_lane(trace),
        lane_readouts: poem_compiler::arena::lane_readouts(trace),
    }
}

#[must_use]
pub fn patch_ladder(trace: &Trace, budgets: &LoadBudgets) -> Option<PatchLadder> {
    const DERIVED_PATCH_CEILING: u32 = 4096;

    let declares_patches = trace.values.iter().any(|decl| {
        matches!(&decl.ty, poem_ir::Ty::Tensor { shape, .. }
            if shape.first().and_then(|dim| dim.axis()) == Some(poem_ir::RowAxis::Patches))
    });
    if !declares_patches {
        return None;
    }

    let max_patches = budgets
        .max_patches
        .unwrap_or_else(|| {
            if trace.facts.split_picture_rows {
                return DERIVED_PATCH_CEILING.max(trace.stated_patches().unwrap_or(0));
            }
            let block = trace.facts.image_block.unwrap_or(1);
            budgets
                .max_tokens
                .saturating_mul(block.saturating_pow(2))
                .min(DERIVED_PATCH_CEILING)
                .max(trace.stated_patches().unwrap_or(0))
        })
        .max(PATCH_LATTICE_FLOOR);
    let mut buckets = Vec::new();
    let mut rung = PATCH_LATTICE_FLOOR;
    while rung < max_patches {
        buckets.push(rung);
        rung = rung.saturating_mul(2);
    }
    buckets.push(max_patches);
    Some(PatchLadder {
        max_images: budgets
            .max_images
            .unwrap_or(max_patches / PATCH_LATTICE_FLOOR)
            .max(1),
        max_patches,
        buckets,
    })
}

fn patch_bytes(
    patches: &[u8],
    element: poem_ir::Dtype,
) -> std::result::Result<Vec<u8>, &'static str> {
    match element {
        poem_ir::Dtype::U8 => Ok(patches.to_vec()),
        _ => Err("a media submission against a plan whose pixel rows are not u8 bytes"),
    }
}

/// The adapter an instance bound with `seeds` lands, by its content: two
/// independent 64-bit digests (FNV-1a high, SipHash low) of the sink's site
/// word and, in the sink's plane order, each plane's bank role, its seed's
/// length and its seed, word for word as CUDA's `adapter_key_of`, so one
/// adapter keys the same on both. None: the program lands none.
pub fn adapter_key_of(
    shell: &Shell,
    program: engine::program::ProgramId,
    seeds: &[engine::channel::ChannelSeed],
) -> EngineResult<Option<u128>> {
    let Some(sink) = shell.program_adapter_sink(program).map_err(fault)? else {
        return Ok(None);
    };
    Ok(Some(adapter_digest(
        sink.sites,
        sink.planes.iter().map(|(role, channel)| {
            let wire = seeds
                .iter()
                .find(|seed| seed.channel == *channel)
                .map_or(&[][..], |seed| seed.bytes.as_slice());
            (role.bank(), wire)
        }),
    )))
}

/// The digest [`adapter_key_of`] states, over a sink's site word and its
/// planes `(bank role, seed)` in order.
#[must_use]
pub fn adapter_digest<'a>(sites: u32, planes: impl Iterator<Item = (&'a str, &'a [u8])>) -> u128 {
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    let mut sip = std::collections::hash_map::DefaultHasher::new();
    let mut eat = |bytes: &[u8]| {
        use std::hash::Hasher;
        for byte in bytes {
            fnv = (fnv ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        sip.write(bytes);
    };
    eat(&sites.to_le_bytes());
    for (bank, wire) in planes {
        eat(bank.as_bytes());
        eat(&(wire.len() as u64).to_le_bytes());
        eat(wire);
    }
    let sip = std::hash::Hasher::finish(&sip);
    (u128::from(fnv) << 64) | u128::from(sip)
}

/// Lands the adapter an instance of `program` carries, its planes the
/// bind's seeds, in the `Adapter` slots the runtime took (`slots`): where
/// another instance landed the same adapter there it joins it. Its adapter
/// id, what its lanes route by; None where it carries none.
fn adapter_of(
    shell: &mut Shell,
    program: engine::program::ProgramId,
    instance: InstanceId,
    seeds: &[(u32, Vec<u8>)],
    slots: &[u32],
) -> EngineResult<Option<u32>> {
    let Some(sink) = shell.program_adapter_sink(program).map_err(fault)? else {
        return Ok(None);
    };
    let seats = shell.bank_seats();
    let site = sink.site().map_err(fault)?;
    let mut built: Vec<(String, Vec<u8>)> = Vec::new();
    for (role, channel) in &sink.planes {
        let wire = seeds
            .iter()
            .find(|(seeded, _)| seeded == channel)
            .map(|(_, bytes)| bytes.as_slice())
            .ok_or_else(|| {
                Error::Load(format!(
                    "this program's `lora` sink reads its `{}` plane out of channel \
                     {channel} and this bind seeded nothing into it; an adapter's \
                     weights are the seed, because the fire path never reads the cell, \
                     so an unseeded plane is a correction of zero \
                     that nobody asked for",
                    role.bank()
                ))
            })?;
        let planes = crate::adapter::planes_of(*role, sink.rank, site, wire, &seats);
        built.extend(planes.map_err(fault)?);
    }
    poem_exec::adapter::complete(seats.iter().map(|seat| seat.name.as_str()), |bank| {
        built.iter().any(|(filled, _)| filled == bank)
    })
    .map_err(Error::Load)?;
    let planes: Vec<AdapterPlane<'_>> = built
        .iter()
        .map(|(bank, bytes)| AdapterPlane {
            bank: bank.as_str(),
            bytes,
        })
        .collect();
    let planes: Vec<(String, Vec<u8>)> = planes
        .iter()
        .map(|plane| (plane.bank.to_string(), plane.bytes.to_vec()))
        .collect();
    shell
        .land_adapter(instance, slots, planes)
        .map(Some)
        .map_err(fault)
}

impl Metal {
    fn submit_with_frame_id(
        &mut self,
        frame_id: Option<FrameId>,
        frame: &FrameSubmission,
    ) -> EngineResult<FrameTicket> {
        if self.torn {
            return Err(Error::Load(
                "a weight reload failed partway, so this engine's weights are part old and \
                 part new; reload them again before anything runs"
                    .into(),
            ));
        }
        frame.validate_for(
            self.caps
                .as_ref()
                .map_or(engine::fire::Serves::NONE, engine::fire::Serves::of),
        )?;
        // The runtime's stamp of each step's stated shape, cross-checked
        // against this load's stated set in debug builds.
        if let Some(caps) = self.caps.as_ref() {
            frame.debug_check_shapes(&caps.steps);
        }
        if let Some(shell) = self.shell.as_ref() {
            let facts = &shell.trace().facts;
            for step in &frame.steps {
                step.validate_captures(|word| facts.holds(word, poem_ir::Builtin::Scores))?;
            }
        }
        // Test builds: what was given back is poisoned before any step.
        #[cfg(feature = "test-slot-fill")]
        if self.shell.is_some() {
            self.loaded_mut()?;
        }
        let id = frame_id.unwrap_or_else(|| {
            let id = FrameId(self.next_frame);
            self.next_frame = self.next_frame.wrapping_add(1);
            id
        });
        // A frame's rows are held while it is the open one: the steps of one
        // its caller never settled are let go now.
        if let Some((_, unsettled)) = self.pending.take()
            && let Some(shell) = self.shell.as_mut()
        {
            for step in unsettled.iter().filter(|step| step.rows.is_none()) {
                shell.forget(&step.landed);
            }
        }

        let mut steps = Vec::with_capacity(frame.steps.len());
        let mut pending = Vec::with_capacity(frame.steps.len());
        let mut refused = None;
        for (index, step) in frame.steps.iter().enumerate() {
            // An asynchronous frame stops where its next step would wait on
            // the device, for an arm or for a frame its fence waits out (a
            // pass of its own instances, or of one sharing their rings, still
            // to land): waiting here would hold the caller, and with it the
            // landing of the step it waits on, until this submit returned,
            // the next frame encoded. The caller lands what lands meanwhile
            // and submits the rest (`engine::FrameTicket`). A shard serving
            // alone stops so before its first step too, a ticket of none: a
            // prompt pass's first token reaches its guest before the decode
            // staged behind it is encoded. Past its first step, any shard
            // stops where no arm is free. Every step in flight was fired
            // with the completion sink, which tells its landing: the caller
            // waits for that landing as this submit would have.
            if engine::Completion::asynchronous(self)
                && self.shell.as_ref().is_some_and(|shell| {
                    if shell.serves_alone() && self.sink.is_some() {
                        let instances: Vec<InstanceId> =
                            step.attachments.iter().map(|a| a.instance).collect();
                        !shell.step_stages_without_waiting(&instances)
                    } else {
                        index > 0 && !shell.stages_without_waiting()
                    }
                })
            {
                break;
            }
            if let Some(next) = frame.steps.get(index + 1) {
                engine::Completion::expect_fire(self, next);
            }
            let at = engine::StepDone {
                frame: id,
                step: index as u32,
            };
            match self.fire_step(step, at) {
                Ok((ticket, step_pending)) => {
                    steps.push(ticket);
                    pending.push(step_pending);
                }
                // A step's lanes refused past the first step: the frame is
                // the steps before it (`engine::Error::Lanes`).
                Err(error) if error.stops_frame_at(index) => {
                    refused = Some(error);
                    break;
                }
                Err(error) => {
                    self.pending = None;
                    // The steps this frame fired before the one that failed:
                    // no one asks their rows.
                    if let Some(shell) = self.shell.as_mut() {
                        for step in &pending {
                            shell.forget(&step.landed);
                        }
                    }
                    self.tally_unbuilt();
                    return Err(error);
                }
            }
        }
        self.tally_unbuilt();
        let mut ticket = FrameTicket::of(id, steps, refused);
        self.pending = Some((id, pending));
        if !engine::Completion::asynchronous(self) {
            self.settle_frame(&mut ticket)?;
        }
        Ok(ticket)
    }
}

engine::impl_device_driver_for_engine!([] Metal);

impl Drop for Metal {
    fn drop(&mut self) {
        // A clean teardown closes the TP fault watcher itself, so the peers
        // read a goodbye, not a death.
        #[cfg(target_vendor = "apple")]
        if let Some(closer) = self.tp_boot.as_ref().and_then(|boot| boot.closer.as_ref()) {
            closer.close();
        }
    }
}

impl Metal {
    /// Names the tensor-parallel group this rank opens once it loads (the
    /// bootstrap's spec; its slots sized at load where left zero).
    #[cfg(target_vendor = "apple")]
    pub fn set_tp_group(&mut self, spec: crate::tp::GroupSpec) {
        self.tp_spec = Some(spec);
    }
}

impl Engine for Metal {
    /// The device shares the host's memory: the governor holds the pool
    /// within what the GPU can still be given (`Context::host_room`), read
    /// on its tick, so the host side growing beside the pool shrinks it.
    fn host_room(&self) -> Option<engine::HostRoom> {
        Some(std::sync::Arc::new(crate::device::Context::host_room))
    }

    #[cfg(target_os = "macos")]
    fn own_memory_in_use(&self) -> Option<u64> {
        self.shell.as_ref()?.own_memory_in_use()
    }

    fn cover_fingerprint(&self) -> Option<String> {
        self.shell
            .as_ref()
            .map(crate::serve::Shell::cover_fingerprint)
    }

    fn kernel_consensus_digest(&self) -> Option<[u8; 32]> {
        self.shell.as_ref()?;
        Some(poem_compiler::kernels::loaded_consensus_digest("metal"))
    }

    fn committed_covers(&self) -> &'static [&'static str] {
        crate::chip::COVERS
    }

    fn skips_measuring(&self) -> bool {
        self.boot.measure == engine::rates::Measuring::Skip
    }

    /// What the load timed (`Shell::measured_at_load`): the device's rates
    /// and the model's kernel.dense curves, each where it measured them.
    /// Nothing before a load, which has timed nothing yet.
    fn measured_at_load(&self) -> Vec<String> {
        self.shell
            .as_ref()
            .map(|shell| shell.measured_at_load().to_vec())
            .unwrap_or_default()
    }

    fn kind(&self) -> &'static str {
        "metal"
    }

    /// The widest fire the Metal shell asks of its load, which narrows it to
    /// what the device's resident weights leave room for; its kv page is
    /// its own (no planner derives one).
    fn fire_ceiling(&self) -> Option<engine::load::FireCeiling> {
        Some(FIRE_CEILING)
    }

    fn hold_warm(&mut self, held: bool) {
        if let Ok(shell) = self.loaded_mut() {
            shell.hold_warm(held);
        }
    }

    fn device_facts(&self) -> Option<&DeviceFacts> {
        self.caps.as_ref().map(|caps| &caps.device)
    }

    fn bind_thread(&mut self) -> EngineResult<()> {
        match self.shell.as_ref() {
            Some(shell) => shell.bind_thread().map_err(fault),
            None => Ok(()),
        }
    }

    fn abort_comm(&mut self, reason: &str) {
        if let Some(hc) = self.host_comm.as_ref() {
            hc.abort(reason);
        }
    }

    fn configure_shard(
        &mut self,
        coord: engine::wire::ShardCoord,
        comm_cfg: &comm::CommConfig,
        auth_token: Option<&str>,
    ) -> EngineResult<()> {
        let overlay_root = comm_cfg
            .overlay_root
            .unwrap_or_else(|| coord.pp_size.saturating_sub(1) * coord.tp_size.max(1));
        self.overlay_root = overlay_root;
        self.reads_out = coord.pp_stage + 1 >= coord.pp_size.max(1) && coord.tp_rank == 0;
        self.tp = (coord.tp_rank, coord.tp_size.max(1));
        if let Some(shell) = self.shell.as_mut() {
            shell.set_overlay_root(overlay_root);
        }
        let bridge =
            comm::HostBridge::open(comm_cfg, auth_token.map(str::to_string)).map_err(|e| {
                engine::Error::Device(format!("opening the peer-to-peer channels: {e}"))
            })?;
        if !bridge.is_empty() {
            let hc = std::sync::Arc::new(bridge);
            if let Some(shell) = self.shell.as_mut() {
                shell.set_host_comm(Some(std::sync::Arc::clone(&hc)));
            }
            self.host_comm = Some(hc);
        }
        // A same-node Metal TP group: agree its name and pids over the
        // channel's coordinator now; the group opens once the load sizes it.
        #[cfg(target_vendor = "apple")]
        if coord.tp_size > 1
            && let Some(ch) = comm_cfg.channels.iter().find(|ch| {
                ch.kind == comm::CommGroupKind::Tp
                    && ch.transport == comm::CommTransportKind::MetalShm
            })
        {
            let boot = comm::metal_tp::bootstrap(ch, auth_token).map_err(|why| {
                engine::Error::Device(format!("metal TP bootstrap on channel {:?}: {why}", ch.id))
            })?;
            self.tp_spec = Some(crate::tp::GroupSpec {
                shm_name: boot.shm_name.clone(),
                rank: boot.rank,
                world: boot.world,
                peer_pids: boot.peer_pids.clone(),
                death_fds: boot.death_fds(),
                slot_bytes: 0,
            });
            self.tp_boot = Some(boot);
        }
        Ok(())
    }

    fn resolve_step_control(
        &mut self,
        step: &Step,
        control: engine::wire::StepControl,
    ) -> EngineResult<engine::wire::StepControl> {
        if step.attachments.is_empty() {
            return Ok(control);
        }
        let attached: Vec<Attached> = step
            .attachments
            .iter()
            .map(|attachment| Attached {
                lane: attachment.lane,
                lanes: attachment.lanes,
                instance: attachment.instance,
                adapter_only: attachment.adapter_only,
            })
            .collect();
        let passes: Vec<u64> = (step.attachments.iter())
            .map(|attachment| poem_exec::prologue::attached(step, attachment))
            .collect();
        self.loaded_mut()?
            .resolve_step_control(&attached, &passes, control)
            .map_err(fault)
    }

    fn load(&mut self, request: LoadRequest) -> EngineResult<Loaded> {
        // (each pool is closed by the thread that opened it, last first:
        // `engine::memory::Drained`)
        #[cfg(target_vendor = "apple")]
        engine::memory::on_drained(engine::memory::Drain {
            // SAFETY: it takes nothing, and opens a pool of the calling thread.
            open: || unsafe { objc2::ffi::objc_autoreleasePoolPush() },
            // SAFETY: `pool` is what `open` gave this thread, closed once and
            // after every pool opened past it, as `Drained` drops.
            close: |pool| unsafe { objc2::ffi::objc_autoreleasePoolPop(pool) },
        });
        if self.shell.is_some() {
            return Err(Error::Load(
                "this metal engine already has a model loaded; one shell per engine".into(),
            ));
        }
        let timing_status = (self.tp.1 == 1 && self.host_comm.is_none() && self.reads_out)
            .then_some(self.boot.weight_status.as_ref())
            .flatten()
            .map(|path| path.with_added_extension("timing"));
        if let Some(path) = &timing_status
            && let Err(error) = std::fs::remove_file(path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(?path, %error, "could not clear timing status");
        }
        engine::load::refuse_packed_kv("metal", &request.trace)?;
        let LoadRequest {
            trace,
            checkpoint,
            mut budgets,
            residency,
            ordinal,
            frames_in_flight,
            steps,
            contract,
        } = request;
        let trace = poem_exec::leaving_out(trace, |line| tracing::warn!("{line}"));

        if ordinal > 0 {
            return Err(Error::unsupported("metal", "device ordinal selection"));
        }
        no_host_tier(residency.host_kv_budget)?;

        let Checkpoint::Path(path) = checkpoint else {
            return Err(Error::Load(
                "the metal shell lands a checkpoint or nothing runs; \
                 `Checkpoint::None` has no weightless path here"
                    .into(),
            ));
        };
        let weight_memory = (self.tp.1 == 1 && self.host_comm.is_none() && self.reads_out)
            .then(|| weight_memory::WeightMemory::for_load(&self.boot, &path))
            .flatten();
        let contract = match contract {
            Some(sent) => sent,
            None => (self.contract_for)(&trace, &path).map_err(Error::Load)?,
        };

        let (rank, world) = self.tp;
        let adapters = residency.adapters.shares(&trace, rank, world)?;
        let plan = || {
            experts::Plan::default()
                .with_partition(rank, world)
                .with_adapters(&adapters)
                .with_brought_adapters(residency.adapters.brought)
        };
        let adapter_plane = match residency.adapters.brought {
            true => crate::chunks::widest_adapter_plane(&trace),
            false => 0,
        };

        let (memory, caches, one_buffer) = {
            let device = crate::device::Context::bind().map_err(fault)?;
            (
                device.load_memory(),
                // The weight cache runs where the queue keeps a residency set.
                device
                    .hold_resident(std::iter::empty(), true)
                    .map_err(fault)?,
                crate::store::pool::part_cap(&device),
            )
        };
        // Dense weights always live in device memory, and so does every
        // weight the weight cache does not stream; of the streamable ones
        // (routed experts, token-id tables) only the floor the cache keeps
        // must: the rest leaves the device under streaming, and a held set
        // seats it in the pool.
        let (rows, weights, streamable) =
            load_demand(&trace, &budgets, caches, Some(&contract), adapter_plane).map_err(fault)?;
        // (theirs for the load's life, as a weight is)
        let weights = weights + crate::weights::served_bytes(&adapters);
        let slots = poem_compiler::state_slots(budgets.slots, &trace, DEFAULT_STATE_SLOTS);
        // A context the model declares, none stated, is shortened to the
        // longest whose one sequence the budget holds beside the weights
        // (at their floor) and the widest fire: the context comes before
        // any weight past its floor, which the pool lends to the weight
        // cache while no sequence needs it.
        let fits = budgets.context_from == engine::load::ContextFrom::Declared
            && residency.device_kv_budget.is_none();
        let (declared, page_size) = (budgets.max_context, rows.page_size(budgets.page_size));
        let demand = |context: u32| sequence_demand(&rows, page_size, context);
        // The pool the weights must leave room for: the stated budget,
        // or one sequence when the pool fills what is left.
        let kv_pool = std::cell::Cell::new(match residency.device_kv_budget {
            Some(budget) => budget,
            None => demand(budgets.max_context).map_err(fault)?,
        });
        let accounting = |weights: u64, scratch: u64| {
            crate::store::accounting::Accounting::of(
                memory.working_set,
                memory.used,
                residency.device.budget,
                weights,
                scratch,
                kv_pool.get(),
            )
            .with_streamable(streamable)
        };
        // The longest context in whole pages, at most the declared one,
        // whose one sequence takes no more than `room`; a page where not
        // even one's does (the admission refuses it).
        let fit_context = |room: u64| -> std::result::Result<u32, Error> {
            let page = page_size.max(1);
            if demand(declared).map_err(fault)? <= room {
                return Ok(declared);
            }
            let (mut lo, mut hi) = (1u32, declared.div_ceil(page));
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if demand(mid * page).map_err(fault)? <= room {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            Ok(lo * page)
        };

        // Compiled before the residency check, so the check prices the arena
        // scratch the load will wire beside the weights and the kv pool. When
        // the weights fit resident and only the scratch the forward width
        // reserves pushes the load past the device (a 12B on a 16 GB Mac),
        // the width halves until it fits: a narrower prefill fire is slower,
        // a refused load serves nothing.
        // A pass its program states is never cut (a guided pair at the
        // largest picture, a still at its largest) is one fire, and so is a
        // picture of the one size its program reads: the top offered holds
        // them, and narrows below as any other. A narrower fire asked is kept.
        if budgets.max_tokens >= FIRE_CEILING.tokens {
            let pass = (trace.whole_pictures()).max(u64::from(trace.facts.fire_rows.unwrap_or(0)));
            let pass = u32::try_from(pass).unwrap_or(u32::MAX);
            // A clip whose program states no most a lane is read whole too:
            // its fire is as wide as the room leaves, to this top.
            let unbounded =
                (trace.inputs.iter()).any(|input| input.rows == Some(poem_ir::RowCount::Unbounded));
            let clip = if unbounded { UNBOUNDED_CLIP_TOKENS } else { 0 };
            budgets.max_tokens = budgets.max_tokens.max(pass).max(clip);
        }
        // The widest fire's activation (its carve, its rs scratch, its
        // staged rows) beside one working set past the allowance: the fit
        // refuses, and the widest fire halves until it fits, once at load
        // (nothing narrows while serving). What was cut and why is told once.
        let asked = budgets.max_tokens;
        let fit_patches = budgets.max_patches.is_none() && !trace.facts.split_picture_rows;
        let mut cut: Option<engine::chunk::FitShort> = None;
        // What a fitted voxel load's span lays past what its fit counts (the
        // kernel scratch plane, the token inputs), taken off the fit's room
        // once a load laid it past one buffer.
        let mut uncounted = 0u64;
        // The most fitted voxel rows may take, once the state lacked room
        // beside those of the fit before.
        let mut most_voxels = u64::MAX;
        // A fitted load admits the fire beside at least one page. The final
        // pool fits the context beside the ruled span. A stated pool is held whole.
        let least_sequence = demand(page_size.max(1)).map_err(fault)?;
        let fire_admission = |scratch: u64| {
            let mut charge = accounting(weights, scratch);
            if fits {
                charge.minimum = least_sequence;
            }
            charge.admit()
        };
        // The weights and one sequence alone are past the device: no narrower
        // fire helps, so none is tried.
        let narrows = fire_admission(0).is_ok();
        // The trace as the load lays its fires, its kernels fused: what the
        // fit prices.
        let fired = fused_as_loaded(&trace, self.boot.profiles.as_deref()).map_err(fault)?;
        let snapshots = crate::rs::snapshots(&trace) > 0;
        let own_rows = |tokens: &Budget| {
            let (rung, lanes) = (tokens.max_tokens, tokens.max_lanes);
            u64::from(crate::serve::own_row_chunks(&rows, rung, lanes, snapshots))
                * rows.chunk_bytes
        };
        // The voxel rows a load of these budgets is fitted beside `sequence`
        // bytes of state, the bytes they take, and the room they were fitted
        // in: at most `most` of it, `uncounted` of a buffer's laid besides.
        let voxels_beside = |budgets: &LoadBudgets, sequence: u64, most: u64, uncounted: u64| {
            // What a fire may lay beside the weights and one sequence:
            // the frame caches a load fits (no stated slots) take the
            // other half, and the span lies in one buffer.
            let beside = accounting(weights, 0).pool.saturating_sub(sequence);
            // (a token-id table held whole takes the pool's room too)
            let shared = beside - streamable.min(beside / 2);
            let room = if slots == 0 { shared / 2 } else { shared };
            let room = room.min(most);
            crate::voxels::fit(
                &fired,
                poem_compiler::Budgets {
                    tokens: bake_budgets(budgets, &trace),
                    patches: patch_ladder(&trace, budgets),
                    voxels: poem_compiler::VoxelLadder::of(
                        &trace,
                        budgets.max_voxels,
                        budgets.max_clips,
                        budgets.max_lanes,
                    ),
                },
                &DeviceProfile::default(),
                room.min(one_buffer.saturating_sub(uncounted)),
                beside / 4,
                u64::from(frames_in_flight.max(1)),
                MIN_FITTED_FORWARD_TOKENS,
                own_rows,
            )
            .map(|(fitted, voxels)| (fitted, voxels, room))
            .map_err(fault)
        };
        // What such a fit serves of each clip.
        let clips_of = |fitted: &poem_compiler::Budgets| {
            poem_compiler::compile_axes(&fired, fitted, &DeviceProfile::default())
                .map(|plan| crate::voxels::seats(&fired, &plan))
                .map_err(|why| fault(why.into()))
        };
        let given = budgets.max_voxels.is_none()
            && !trace.facts.draws
            && (trace.inputs.iter()).any(|input| poem_exec::feeds::clip_most(input).is_some());
        // The most of each clip a program is given goes before a context its
        // model alone declares: that is cut to the longest of a few tried that
        // leaves them whole, or to the least one is cut to.
        if fits && given {
            let context = fit_context(accounting(weights, 0).pool)?.min(budgets.max_context);
            let short = |context: u32| -> std::result::Result<bool, Error> {
                let sequence = demand(context).map_err(fault)?;
                let (fitted, ..) = voxels_beside(&budgets, sequence, u64::MAX, 0)?;
                let seats = clips_of(&fitted)?;
                Ok(!poem_exec::feeds::short_clips(&trace.facts, &trace.inputs, &seats).is_empty())
            };
            let served = poem_exec::feeds::context_beside(context, page_size, short)?;
            if served < context {
                tracing::warn!(
                    context,
                    served,
                    "the context the model declares is cut for the clips its program is given"
                );
            }
            budgets.max_context = served;
            kv_pool.set(demand(served).map_err(fault)?);
        }
        let mut shell = loop {
            let (mut prepared, patch_rows, voxels) = loop {
                let (mut fitted, voxels, room) =
                    voxels_beside(&budgets, kv_pool.get(), most_voxels, uncounted)?;
                if given
                    && let Some(why) = poem_exec::feeds::refuses_clips(
                        &trace.facts,
                        &trace.inputs,
                        &clips_of(&fitted)?,
                    )
                {
                    let beside = match fits {
                        true => String::new(),
                        false => format!(
                            "; one sequence at the stated {}-token context goes before it",
                            budgets.max_context
                        ),
                    };
                    return Err(fault(Fault::Residency(format!("{why}{beside}"))));
                }
                budgets.max_tokens = fitted.tokens.max_tokens;
                budgets.max_lanes = fitted.tokens.max_lanes;
                budgets.buckets.clone_from(&fitted.tokens.buckets);
                let slots = match slots {
                    0 => poem_compiler::fit_frame_slots(
                        &trace,
                        fitted.voxels.as_mut(),
                        room,
                        engine::fit::least_state_slots(1),
                        frames_in_flight,
                    ),
                    slots => slots,
                };
                let patch_rows = fitted.max_patches();
                let boot = Boot {
                    trace: trace.clone(),
                    contract: &contract,
                    checkpoint: &path,
                    budget: bake_budgets(&budgets, &trace),
                    patches: fitted.patches,
                    voxels: fitted.voxels,
                    profile: None::<DeviceProfile>,
                    page_size: budgets.page_size,
                    context: budgets.max_context,
                    context_fits: fits,
                    slots,
                    kv_budget: residency.device_kv_budget,
                    allowance: residency.device,
                    runahead: engine::runahead::Runahead::of(frames_in_flight),
                    residency: plan(),
                    profiles: self.boot.profiles.clone(),
                    top: self.boot.top(),
                    measure: self.boot.measure,
                };
                let prepared = Shell::prepare(boot).map_err(fault)?;
                let narrower = halved(budgets.max_tokens).max(MIN_FITTED_FORWARD_TOKENS);
                if narrower >= budgets.max_tokens
                    || fire_admission(prepared.arena_bytes()).is_ok()
                    || !narrows
                {
                    break (prepared, patch_rows, voxels);
                }
                tracing::warn!(
                    "the arena scratch for {} forward tokens ({} bytes) does not fit beside the \
                 resident weights on this device: fires narrowed to {narrower} tokens",
                    budgets.max_tokens,
                    prepared.arena_bytes(),
                );
                budgets.max_tokens = narrower;
                budgets.buckets.retain(|&rows| rows <= narrower);
            };
            let scratch = prepared.arena_bytes();
            // Stage at most what fits beside the weights. The pool will account
            // for the fire after the ruling has chosen its top rung.
            if fits {
                let context = fit_context(accounting(weights, 0).pool)?;
                if context < budgets.max_context {
                    budgets.max_context = context;
                    kv_pool.set(demand(context).map_err(fault)?);
                    continue;
                }
            }

            prepared.set_residency(plan().with_weights_held(residency.weights_held));
            prepared.set_ane_cache(self.boot.cache.clone());
            let narrower = halved(budgets.max_tokens).max(MIN_FITTED_FORWARD_TOKENS);
            match fire_admission(scratch).and_then(|()| prepared.load_for_runtime()) {
                // The pool's lay shortened a fitted context by the chunks
                // its tiles round to, and the load could not lay itself
                // again at it: prepared again at the context it lays, so
                // every table and fire is sized for that.
                Ok(shell) if fits && shell.paging().context() < shell.sized_for() => {
                    budgets.max_context = shell.paging().context();
                    kv_pool.set(demand(budgets.max_context).map_err(fault)?);
                }
                // Laid again within the load at the context it lays.
                Ok(shell) => {
                    if fits {
                        budgets.max_context = shell.paging().context();
                    }
                    break shell;
                }
                // The rows, not the tokens, fill the room: fitted again to
                // what leaves the state its own, before any fire narrows.
                Err(
                    Fault::FitShort(engine::chunk::FitShort {
                        room,
                        least: needed,
                    })
                    | Fault::DoesNotFit { needed, room, .. },
                ) if narrows && voxels > 0 && voxels <= most_voxels => {
                    // Two segments more: the span and the pool each end on
                    // a whole one.
                    let lacked =
                        needed.saturating_sub(room) + 2 * crate::store::pool::SEGMENT_BYTES;
                    most_voxels = voxels.saturating_sub(lacked);
                    tracing::warn!(lacked, "the voxel rows cut to leave the state its room");
                }
                Err(
                    Fault::FitShort(engine::chunk::FitShort {
                        room,
                        least: needed,
                    })
                    | Fault::DoesNotFit { needed, room, .. },
                ) if narrows && narrower < budgets.max_tokens => {
                    cut = Some(engine::chunk::FitShort {
                        room,
                        least: needed,
                    });
                    budgets.max_tokens = narrower;
                    budgets.buckets.retain(|&rows| rows <= narrower);
                }
                Err(Fault::SpanPast { over, .. })
                    if budgets.max_voxels.is_none() && uncounted < one_buffer =>
                {
                    uncounted += over.max(uncounted);
                    tracing::warn!(uncounted, "the voxel rows cut to a span one buffer holds");
                }
                Err(Fault::FitShort(_) | Fault::DoesNotFit { .. })
                    if narrows && fit_patches && patch_rows > PATCH_LATTICE_FLOOR =>
                {
                    // The default picture budget must leave room for chat state.
                    let reduced = (patch_rows / 2)
                        .min(budgets.max_tokens)
                        .max(PATCH_LATTICE_FLOOR);
                    tracing::warn!(
                        patch_rows,
                        reduced,
                        "reducing picture patches to fit device memory"
                    );
                    budgets.max_patches = Some(reduced);
                }
                Err(other) => {
                    let mut error = fault(other);
                    if let Error::DoesNotFit {
                        needed,
                        room,
                        detail,
                    } = &mut error
                    {
                        let free = crate::store::accounting::capacity(
                            memory.working_set,
                            memory.used,
                            None,
                        );
                        match residency.device.budget {
                            // The budget its least takes: fitted voxel rows
                            // are at their floor here, and the pool ends on
                            // whole segments.
                            Some(budget) if budget <= free => {
                                let least = budget
                                    + needed.saturating_sub(*room)
                                    + crate::store::pool::SEGMENT_BYTES;
                                *detail = format!(
                                    "`[engine.memory] budget_device` holds this load to {budget} \
                                     bytes: {detail} A budget of {least} bytes holds it, and \
                                     {free} are free."
                                );
                            }
                            _ if memory.system_wide && memory.used > 0 => {
                                *detail = format!(
                                    "At startup, {} bytes of graphics memory were in use, leaving \
                                     {free} bytes for this load. If other apps are using the GPU, \
                                     try again when they are idle. {detail}",
                                    memory.used
                                );
                            }
                            _ => {}
                        }
                        // Chunks widened for a program's adapters take what
                        // smaller ones would leave: the rank that needs none.
                        if adapter_plane > 0 {
                            let (plain, ..) =
                                load_demand(&trace, &budgets, caches, Some(&contract), 0)
                                    .map_err(fault)?;
                            let context = if fits { page_size } else { budgets.max_context };
                            let sequence = |rows| sequence_demand(rows, page_size, context);
                            let spared = (sequence(&rows).map_err(fault)?)
                                .saturating_sub(sequence(&plain).map_err(fault)?);
                            let rank = crate::chunks::rank_within(&trace, plain.chunk_bytes);
                            if let Some(rank) = rank
                                && rank > 0
                                && needed.saturating_sub(*room) <= spared
                            {
                                *detail = format!(
                                    "{detail} The places kept for programs' adapters widen \
                                     every chunk to {} bytes: at a rank of at most {rank} they \
                                     take none wider than {}, and this load fits.",
                                    rows.chunk_bytes, plain.chunk_bytes
                                );
                            }
                        }
                    }
                    return Err(error);
                }
            }
        };
        if let Some(short) = cut {
            tracing::warn!(
                "the widest fire narrowed from {asked} to {} forward tokens at load: at the \
                 wider fire, {short}",
                budgets.max_tokens
            );
        }

        if fits {
            tracing::info!(
                declared,
                served = budgets.max_context,
                "metal: serves the context the model declares, shortened where one sequence \
                 of it does not fit the device budget beside the weights"
            );
        }
        told_within(&mut budgets, shell.budget());
        shell.set_overlay_root(self.overlay_root);
        if let Some(hc) = self.host_comm.as_ref() {
            shell.set_host_comm(Some(std::sync::Arc::clone(hc)));
        }
        shell.set_tp_rank(self.tp.0);
        #[cfg(target_vendor = "apple")]
        if let Some(spec) = self.tp_spec.clone() {
            shell.attach_tp(spec).map_err(fault)?;
        }
        shell
            .seat_disk_kv(
                residency.disk_kv_budget,
                residency.disk_kv_dir.as_deref(),
                residency.kv_seats.unwrap_or(budgets.max_lanes),
                budgets.max_context,
            )
            .map_err(fault)?;

        if crate::diag::on().tier_trace {
            let audit = shell.audit();
            eprintln!(
                "ledger: {}; device {} MiB, {} KiB beside the entries; process footprint {} MiB",
                shell.ledger(),
                audit.device >> 20,
                audit.gap() / 1024,
                crate::device::ctx::host_resident(0) >> 20
            );
        }
        let trace_name = shell.trace().name.clone();
        let (weight_bytes, arena_bytes, pool_bytes, input_bytes) = shell.footprint();
        let (pool_committed_bytes, pool_high_water_bytes) = shell.pool_residency();
        let weights_warm = shell.weights_warm();

        let paging = shell.paging();
        let pools = shell.pool_facts();
        let chunks = shell.chunk_facts().map_err(fault)?;
        shell.log_chunk_recipe(&chunks);

        let caps = Capabilities {
            device: DeviceFacts {
                backend: "metal".to_string(),
                domain: MemoryDomain::Device {
                    ordinal: 0,
                    reach: DeviceReach::HostShared,
                },
                sms: 0,
                unified_memory: true,
                fp8_native: false,
                native_mxfp4_moe: false,
                storage_alignment: 256,
                storage_max_tile_bytes: shell.max_buffer(),
                codegen_backend: Some("metal".to_string()),
                library_forms: eta_compiler::codegen::metal::LIBRARY_FORMS,
            },
            pools,
            chunks,
            limits: FireLimits {
                max_lanes: budgets.max_lanes,
                max_tokens: budgets.max_tokens,
                max_page_refs: paging.pages_per_slot.saturating_mul(budgets.max_lanes),
                max_context: paging.admits(budgets.max_context),
                prefill_rows: shell
                    .neural_engine()
                    .map_or(0, crate::ane::Ane::prefill_rows),
                beside_rows: 0,
                prefill_lanes: 0,
                max_readouts: u32::try_from(poem_compiler::arena::readouts_ceiling(&bake_budgets(
                    &budgets, &trace,
                )))
                .unwrap_or(u32::MAX),
                max_plane_readouts: u32::try_from(poem_compiler::arena::plane_readouts(
                    &trace,
                    &bake_budgets(&budgets, &trace),
                ))
                .unwrap_or(u32::MAX),
                // Each lane's rung bounds what it replays.
                replayed_rows: 0,
                dispatch_depth: 0,
                max_images: shell.patch_limits().0,
                max_patch_rows: shell.patch_limits().1,
                max_clips: shell.voxel_limits().0,
                mask_bits: 0,
            },
            has_lora: true,
            pages_per_lane: false,
            // A short prompt's fire costs its weights' read whatever its
            // rows (every expert's, on a MoE): requests arriving together
            // prefill in one fire, the later ones not waiting out the
            // first one's (one frame of prompts goes at a time).
            hold_for_arrivals: true,
            has_attn_page_mask: false,
            ports: PortMask::DEVICE_GEOMETRY
                .with(Port::AttnMask)
                .with(Port::Fold)
                .with(Port::Parents),
            geometry: GeometryClass::DeviceGeometry,
            kv_handle: None,
            media_encode: false,
            rs_verbs: shell.serves_rs_verbs(),
            // Windowed layers as ring + buffer: a load
            // with any states the rings and the window buffer in its facts.
            windowed_state: shell.pool_ring().is_some(),
            rs_snapshots: crate::rs::snapshots(shell.trace()),
            // A piece carries each picture's whole tower input and routes
            // the rows it holds.
            picture_row_cuts: true,
            // (no shader reads a q8 pool on to a row's ceiling)
            picture_ceilings: !shell.tuning().kv_q8(),
            bidirectional_attention: true,
            adapter_attachments: false,
            facts: shell.trace().facts.clone(),
            inputs: shell.inputs(),
            classes: shell.classes(),
            // Metal states no bound on one submission yet
            // (`crate::rates::at_load`).
            guest_cost: engine::GuestCost {
                sizes_stages: true,
                ..engine::GuestCost::default()
            },
            // A beam group's page list (`beam_list`), read at a search's finish.
            host_ops: engine::HostOps { beam_list: true },
            // Each ring is laid at its own size (`capacity + 1` cells).
            ring_cells: None,
            mixed_lanes: engine::MixedLanes::Any,
            frames_in_flight: engine::stated_frames(shell.frames_in_flight())?,
            steps: engine::StatedSteps::default(),
        };

        // The step compositions the runtime's builder forms over this load's
        // facts, computed before the walk, which fires each.
        let mut caps = caps;
        caps.steps = engine::StatedSteps::of(
            &steps,
            &engine::StepFacts::stated(&caps, &engine::ReadoutFacts::default()),
        );
        // Metal records no bodies (its walk builds pipelines): every shape
        // is walked, none eager.
        caps.steps.eager.clear();
        tracing::info!(
            "backend-metal: step set: {}; the walk fires every one of the {}, none eager",
            caps.steps.shapes.census(),
            caps.steps.shapes.len(),
        );

        // Every pipeline the load's rungs dispatch is built now, before
        // ready; a key met after is refused by name and tallied.
        let began = std::time::Instant::now();
        // A later boot of the same load (the same key) builds the keys an
        // earlier boot listed, from its binary archive, without walking; a
        // missing, stale or unreadable cache only costs the walk.
        let cache = self
            .boot
            .profiles
            .as_ref()
            .and_then(|profiles| profiles.parent())
            .map(|home| {
                let key = shell.pipeline_cache_key(&caps.steps.shapes);
                let name = key.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
                });
                let dir = home.join("cache").join("metal");
                (
                    key,
                    dir.join(format!("{name:016x}.keys")),
                    dir.join(format!("{name:016x}.metalarchive")),
                )
            });
        #[cfg(target_vendor = "apple")]
        if let Some((_, _, archive)) = cache.as_ref() {
            shell.use_pipeline_archive(archive);
        }
        let listed = cache
            .as_ref()
            .and_then(|(key, keys, _)| read_pipeline_keys(keys, key));
        let built = listed.and_then(|keys| {
            shell
                .build_pipelines(&keys)
                .inspect_err(|error| {
                    tracing::warn!(
                        "metal: a listed pipeline did not build, so the load walks: {error}"
                    );
                })
                .ok()
        });
        let (fires, built) = match built {
            Some(built) => (0, built),
            None => {
                let walked = shell
                    .warm_pipelines_over(&caps.steps.shapes)
                    .map_err(fault)?;
                if let Some((key, keys, _archive)) = cache.as_ref() {
                    write_pipeline_keys(keys, key, &shell.pipeline_keys());
                    #[cfg(target_vendor = "apple")]
                    let _ = shell.save_pipeline_archive(_archive);
                    drop_older_pipelines(keys, key);
                }
                walked
            }
        };
        shell.seal_pipelines().map_err(fault)?;
        let wired = shell.warm_residency().map_err(fault)?;
        tracing::info!(
            ms = wired.as_millis() as u64,
            "metal: the residency set is wired before ready"
        );
        tracing::info!(
            fires,
            built,
            listed = fires == 0,
            ms = began.elapsed().as_millis() as u64,
            "metal: every pipeline the load dispatches is built before ready"
        );
        // Not in the ledger: what Metal's driver holds for the process beside
        // what the device says it allocated (it settles seconds after the
        // walk). Stated, not measured into `outside_bytes`, not carved.
        tracing::info!(
            "metal: Metal's driver holds memory outside budget_device that the device's allocated size does not show; it is not carved from the budget"
        );
        if let Some(path) = &timing_status {
            let mut untimed = shell.tuning().profile().tuned().skipped.clone();
            untimed.sort_unstable();
            untimed.dedup();
            let device = crate::stored::measured_on(shell.device_name(), shell.cores());
            let record = serde_json::json!({"device": device, "untimed": untimed});
            if let Err(error) =
                weight_memory::write_atomic(path, "timing-partial", record.to_string())
            {
                tracing::warn!(?path, %error, "could not write timing status");
            }
        }
        // Counted from ready on: what the load's own fires read is not.
        shell.take_weights_read();
        self.vocab = engine::ports::token_rows(shell.trace());
        if let Some(sink) = &self.fault_sink {
            shell.on_device_loss(sink.clone());
        }
        self.shell = Some(shell);
        self.weight_memory = weight_memory.filter(|report| report.matches(&path));
        self.publish_weight_memory();
        self.caps = Some(caps.clone());
        Ok(Loaded {
            facts: LoadFacts {
                trace_name,
                weight_bytes,
                weights_resident: true,
                weights_from_cache: weights_warm,
                arena_bytes,
                pool_bytes,
                input_bytes,
                pool_committed_bytes,
                pool_high_water_bytes,
            },
            caps,
        })
    }

    fn submit(&mut self, frame: &FrameSubmission) -> EngineResult<FrameTicket> {
        self.submit_with_frame_id(None, frame)
    }

    fn live(&self) -> engine::live::Live {
        self.live.clone()
    }

    fn settle_frame(&mut self, ticket: &mut FrameTicket) -> EngineResult<()> {
        let Some((id, _)) = self.pending.as_ref() else {
            return Err(Error::Invalid(format!(
                "frame {}'s numbers are gone: nothing is pending, so either it was \
                 never submitted to this engine or a later frame has already taken \
                 its readout seats",
                ticket.id
            )));
        };
        if *id != ticket.id {
            return Err(Error::Invalid(format!(
                "frame {}'s numbers are gone: frame {id} has been submitted since, and \
                 a step's rows live in the readout seat its arm owns. Ask for a \
                 frame's readouts before submitting the next one",
                ticket.id
            )));
        }
        let (_, mut pending) = self.pending.take().expect("checked just above");
        let mut refused = None;
        match self.shell.as_mut() {
            None => {
                refused = Some(Error::Load("the metal engine has no model loaded".into()));
            }
            Some(shell) => {
                for step in &mut pending {
                    if step.rows.is_some() {
                        continue;
                    }
                    match shell.rows_of(&step.landed) {
                        Ok(rows) => step.rows = Some(rows),
                        Err(why) => {
                            refused = Some(fault(why));
                            break;
                        }
                    }
                }
            }
        }
        self.pending = Some((ticket.id, pending));
        if let Some(error) = refused {
            return Err(error);
        }
        let (_, pending) = self.pending.as_ref().expect("just put back");
        for (receipt, step) in ticket.steps.iter_mut().zip(pending) {
            receipt.readouts = readouts_of(step);
        }
        Ok(())
    }

    fn completion(&mut self) -> Option<&mut dyn engine::Completion> {
        Some(self)
    }

    fn programs(&mut self) -> Option<&mut dyn engine::Programs> {
        Some(self)
    }

    fn programs_ref(&self) -> Option<&dyn engine::Programs> {
        Some(self)
    }

    fn channels(&mut self) -> Option<&mut dyn engine::Channels> {
        Some(self)
    }

    fn channels_ref(&self) -> Option<&dyn engine::Channels> {
        Some(self)
    }

    fn pool(&mut self) -> Option<&mut dyn engine::Pool> {
        Some(self)
    }

    fn weights(&mut self) -> Option<&mut dyn engine::WeightCache> {
        Some(self)
    }

    fn tiers(&mut self) -> Option<&mut dyn engine::Tiers> {
        Some(self)
    }
}

impl engine::Completion for Metal {
    fn asynchronous(&self) -> bool {
        self.host_comm.is_none()
            && self
                .shell
                .as_ref()
                .is_some_and(|shell| shell.frames_in_flight() > 1)
    }

    fn on_complete(&mut self, sink: engine::CompletionSink) {
        self.sink = Some(sink);
    }

    fn on_device_fault(&mut self, sink: engine::DeviceFaultSink) {
        if let Some(shell) = self.shell.as_ref() {
            shell.on_device_loss(sink.clone());
        }
        self.fault_sink = Some(sink);
    }

    fn ask_device(&mut self, told: engine::DeviceAnswer) -> EngineResult<()> {
        self.loaded_mut()?.ask_device(told).map_err(fault)
    }

    /// Commits the epilogues of every landed step (their sink was told from
    /// the completion handler) before the runtime takes their channels.
    fn publish_landed(&mut self) -> EngineResult<()> {
        if let Some(shell) = self.shell.as_mut() {
            shell.reap().map_err(fault)?;
        }
        Ok(())
    }

    fn expect_fire(&mut self, submission: &Step) {
        let _ = submission;
        if let Some(shell) = self.shell.as_mut() {
            let _ = shell.reap();
        }
    }
}

impl engine::Programs for Metal {
    fn adapter(&mut self, registration: &AdapterRegistration) -> EngineResult<()> {
        Err(Error::Invalid(format!(
            "adapter {} is operator-declared, and no backend hosts operator-declared \
             adapters: an adapter arrives through a program's `lora` sink at bind, its \
             planes the bind's seeds, and lands in `Adapter` slots shared by every \
             instance that carries the same planes",
            registration.id
        )))
    }

    fn register(&mut self, registration: &ProgramRegistration) -> EngineResult<ProgramId> {
        let shell = self.loaded_mut()?;
        let before = (shell.program_compilations(), shell.program_compile_nanos());
        let id = shell.register_program(registration).map_err(fault)?;
        // A registration after ready that compiled guest code is one the
        // load's prewarm did not prepare: built at its registration, before
        // its first fire (no fire waits on it). Its compile's wall time
        // reads an OS shader-cache hit apart from a cold compile.
        let built = shell.program_compilations() - before.0;
        if built > 0 {
            let ms = (shell.program_compile_nanos() - before.1) / 1_000_000;
            self.live.tally(engine::live::Tally::BuiltAtRegister, built);
            self.live.tally(engine::live::Tally::BuiltAtRegisterMs, ms);
            tracing::warn!(
                program = registration.program_hash,
                regions = built,
                ms,
                "metal: a registration after ready compiled guest code the prewarm did not"
            );
        }
        Ok(id)
    }

    fn prewarm(&mut self, registrations: &[ProgramRegistration]) -> EngineResult<()> {
        self.loaded_mut()?
            .prewarm_programs(registrations)
            .map_err(fault)
    }

    /// The plan here; the libraries and pipelines in the compile, off this
    /// thread (cold, a sampler's take 0.1-0.4 s on an M1 Max).
    fn prepare(
        &mut self,
        registration: &ProgramRegistration,
    ) -> EngineResult<engine::ProgramCompile> {
        let registering = self
            .loaded_mut()?
            .prepare_program(registration)
            .map_err(fault)?;
        Ok(Box::new(move || {
            engine::Prepared(Box::new(registering.compile()))
        }))
    }

    fn finish(&mut self, prepared: engine::Prepared) -> EngineResult<ProgramId> {
        let registered = prepared
            .0
            .downcast::<crate::program::Registered>()
            .map_err(|_| {
                engine::Error::Program("a prepared program this engine did not prepare".into())
            })?;
        let shell = self.loaded_mut()?;
        let before = (shell.program_compilations(), shell.program_compile_nanos());
        let id = shell.finish_program(*registered).map_err(fault)?;
        // The compile's regions count at the finish: a registration after
        // ready that compiled guest code is one the prewarm did not prepare,
        // built at its registration (no fire waits on it). Its compile's
        // wall time, off this thread, reads a cache hit apart from a cold
        // compile.
        let built = shell.program_compilations() - before.0;
        if built > 0 {
            let ms = (shell.program_compile_nanos() - before.1) / 1_000_000;
            self.live.tally(engine::live::Tally::BuiltAtRegister, built);
            self.live.tally(engine::live::Tally::BuiltAtRegisterMs, ms);
            tracing::warn!(
                program = id.0,
                regions = built,
                ms,
                "metal: a registration after ready compiled guest code the prewarm did not"
            );
        }
        Ok(id)
    }

    fn close_program(&mut self, program: ProgramId) -> EngineResult<()> {
        self.loaded_mut()?.close_program(program).map_err(fault)
    }

    fn adapter_key(&self, binding: &engine::InstanceBinding) -> EngineResult<Option<u128>> {
        adapter_key_of(self.loaded()?, binding.program, &binding.seeds)
    }

    fn facts(&self, program: ProgramId) -> EngineResult<engine::ProgramFacts> {
        self.loaded()?.program_facts(program).map_err(fault)
    }

    /// A guest program's state: its instances' value scratch and its
    /// pair's batch sets, in `Instance` slots. Nothing of it lies in the
    /// span, so Metal states no fire term (`Engine::fire_facts`' default)
    /// and no standing bytes (`Engine::standing_after`'s).
    fn guest_state(
        &self,
        program: ProgramId,
        at: &engine::BindExtents,
        // The class bound: the engine half states per-class arms.
        _class: engine::ports::GeometryClass,
    ) -> EngineResult<engine::GuestState> {
        self.loaded()?
            .guest_state(program, &extents(at))
            .map_err(|why| match why {
                Fault::Ceiling { need, have, .. } => Error::step_past(need, have),
                why => fault(why),
            })
    }

    fn rebind(&mut self, rebind: engine::Rebind) -> EngineResult<()> {
        self.loaded_mut()?.rebind_slots(&rebind).map_err(fault)
    }

    fn bind(&mut self, binding: &InstanceBinding) -> EngineResult<BoundInstance> {
        let caps = self
            .caps
            .as_ref()
            .ok_or_else(|| Error::Program("bind_instance before load".to_string()))?;
        if !caps.admits(binding.geometry) {
            return Err(Error::Program(format!(
                "this load resolves {:?} on the device, so it binds at most {:?} and \
                 not {:?}",
                caps.ports, caps.geometry, binding.geometry
            )));
        }
        let seeds: Vec<(u32, Vec<u8>)> = binding
            .seeds
            .iter()
            .map(|seed| (seed.channel, seed.bytes.clone()))
            .collect();
        let shell = self.loaded_mut()?;
        let id = shell
            .bind_program(
                binding.program,
                &seeds,
                extents(&binding.extents),
                binding.geometry,
                binding.device_resolved,
                &binding.channels,
                &binding.instance_slots,
                binding.instance_chunks,
                &binding.ring_slots,
                &binding.scratch,
                &binding.pair,
                binding.pair_generation,
            )
            .map_err(fault)?;
        let landed = adapter_of(shell, binding.program, id, &seeds, &binding.adapter_slots);
        let bound = match landed {
            Ok(bound) => bound,
            Err(why) => {
                let _ = shell.close_program_instance(id);
                return Err(why);
            }
        };
        if let Some(bound) = bound {
            self.adapters.insert(id, bound);
        }
        Ok(BoundInstance {
            id,
            program: binding.program,
            geometry: binding.geometry,
            standing_guest_bytes: 0,
        })
    }

    fn close(&mut self, id: InstanceId) -> EngineResult<u64> {
        self.adapters.remove(&id);
        let shell = self.loaded_mut()?;
        shell.detach_adapter(id);
        shell.close_program_instance(id).map_err(fault)?;
        Ok(0)
    }

    fn beam_list(&mut self, instance: InstanceId, beam: u32) -> EngineResult<Vec<u32>> {
        self.loaded_mut()?.beam_list(instance, beam).map_err(fault)
    }
}

impl engine::Channels for Metal {
    /// A device channel's ring is a shared ring in its `Channel` slots; a
    /// channel the host reads or writes is the runtime's, each instance
    /// holding its own ring of it.
    fn holds(&self, registration: &ChannelRegistration) -> bool {
        registration.host_role == eta_ir::container::HostRole::None
    }

    fn ring_facts(
        &self,
        registration: &ChannelRegistration,
    ) -> EngineResult<Option<engine::RingFacts>> {
        if registration.host_role != eta_ir::container::HostRole::None {
            return Ok(None);
        }
        Ok(self.loaded()?.ring_facts(channel_shape(registration)))
    }

    fn open(&mut self, registration: &ChannelRegistration) -> EngineResult<RegisteredChannel> {
        if registration.host_role != eta_ir::container::HostRole::None {
            return Err(Error::unsupported(self.kind(), "register_channel"));
        }
        let shape = channel_shape(registration);
        self.loaded_mut()?
            .register_shared_channel(
                registration.id,
                shape,
                &engine::RingSlots {
                    channel: 0,
                    slots: registration.slots.clone(),
                    chunks: registration.chunks,
                },
            )
            .map_err(fault)?;
        Ok(RegisteredChannel {
            id: registration.id,
            reader_wait_id: 0,
            writer_wait_id: 0,
            mirror: None,
        })
    }

    fn close(&mut self, id: ChannelId) -> EngineResult<()> {
        if self.loaded_mut()?.close_shared_channel(id) {
            return Ok(());
        }
        Err(Error::unsupported(self.kind(), "close_channel"))
    }

    fn publish(&mut self, instance: InstanceId, channel: u32, cell: &[u8]) -> EngineResult<bool> {
        self.instance(instance)?
            .publish(channel, cell)
            .map_err(fault)
    }

    fn take(&mut self, instance: InstanceId, channel: u32) -> EngineResult<Option<Vec<u8>>> {
        self.loaded_mut()?
            .program_instance_taking(instance, channel)
            .map_err(fault)?
            .ok_or(Error::Closed {
                what: "instance",
                id: instance.0,
            })?
            .take(channel)
            .map_err(fault)
    }
}

impl engine::Pool for Metal {
    fn commit(&mut self, segments: u32) -> EngineResult<()> {
        self.loaded_mut()?.commit_segments(segments).map_err(fault)
    }

    fn release(&mut self, segments: u32) -> EngineResult<()> {
        self.loaded_mut()?.release_segments(segments).map_err(fault)
    }

    fn set_rung(&mut self, from: u32, to: u32) -> EngineResult<()> {
        self.loaded_mut()?.set_rung(from, to).map_err(fault)
    }

    fn commit_span(&mut self, segments: u32) -> EngineResult<()> {
        self.loaded_mut()?.commit_span(segments).map_err(fault)
    }

    fn release_span(&mut self, segments: u32) -> EngineResult<()> {
        self.loaded_mut()?.release_span(segments).map_err(fault)
    }

    fn evacuate(&mut self, evacuation: &engine::chunk::Evacuation) -> EngineResult<()> {
        self.loaded_mut()?.evacuate(evacuation).map_err(fault)
    }

    fn chunk_table(&self) -> EngineResult<engine::chunk::ChunkTable> {
        Ok(self.loaded()?.chunk_table().clone())
    }

    #[cfg(feature = "test-slot-fill")]
    fn poison_queue(&mut self, queue: engine::chunk::PoisonQueue) {
        self.poison = Some(queue);
    }
}

impl engine::WeightCache for Metal {
    fn set_residency(&mut self, residency: &engine::chunk::WeightResidency) -> EngineResult<u64> {
        // This engine holds back none of the chunks it states
        // (`ChunkFacts::held_bytes` is 0 at load): the answer repeats it.
        if let Err(error) = self.loaded_mut()?.weight_residency(residency) {
            self.weight_memory = None;
            return Err(fault(error));
        }
        self.publish_weight_memory();
        Ok(0)
    }

    fn uses(&mut self) -> EngineResult<engine::chunk::WeightUses> {
        self.loaded_mut()?.weight_uses().map_err(fault)
    }

    fn reload(&mut self, reload: &engine::load::Reload) -> EngineResult<engine::load::Reloaded> {
        let path = reload.checkpoint.as_path();
        let shell = self
            .shell
            .as_mut()
            .ok_or_else(|| Error::Load("the metal engine has no model loaded".into()))?;
        let contract = (self.contract_for)(shell.trace(), path).map_err(Error::Load)?;
        self.weight_memory = None;
        let (planes, bytes) = shell
            .reload_weights(&contract, path, &mut self.torn)
            .map_err(fault)?;
        Ok(engine::load::Reloaded { planes, bytes })
    }
}

impl engine::Tiers for Metal {
    fn read_slots(
        &mut self,
        slots: &[(engine::chunk::ShapeId, u32)],
    ) -> EngineResult<Vec<Vec<u8>>> {
        self.loaded_mut()?.read_slots(slots).map_err(fault)
    }

    fn write_slots(
        &mut self,
        slots: &[(engine::chunk::ShapeId, u32)],
        bytes: &[Vec<u8>],
    ) -> EngineResult<()> {
        self.loaded_mut()?.write_slots(slots, bytes).map_err(fault)
    }

    /// Waits on the last copy's command buffer: every copy submitted so far
    /// has read its sources and written its destinations.
    fn settle(&mut self) -> EngineResult<()> {
        match self.shell.as_mut() {
            Some(shell) => shell.settle_copies().map_err(fault),
            None => Ok(()),
        }
    }

    /// A copy on the device rides a command buffer that may still be
    /// reading its sources when the call returns: told landed from that
    /// buffer's completion. A move to or from the slot
    /// files is a host copy done inside the call: its sources are read.
    fn copy_landing(&mut self, copy: &engine::chunk::SlotCopy, token: u64) -> EngineResult<bool> {
        let landed = self.landed.clone();
        self.loaded_mut()?
            .copy_slots_landing(copy, landed.map(|sink| (sink, token)))
            .map_err(fault)
    }

    fn on_landed(&mut self, sink: engine::LandingSink) {
        self.landed = Some(sink);
    }

    fn copy(&mut self, copy: &engine::chunk::SlotCopy) -> EngineResult<()> {
        self.loaded_mut()?.copy_slots(copy).map_err(fault)
    }

    fn move_record(
        &mut self,
        domain: engine::MemoryDomain,
        from: &[(engine::chunk::ShapeId, Vec<u32>)],
        to: &[(engine::chunk::ShapeId, Vec<u32>)],
    ) -> EngineResult<()> {
        let shell = self.loaded_mut()?;
        shell.move_record(domain, from, to).map_err(fault)
    }

    fn read(&mut self, slots: &[(engine::chunk::ShapeId, Vec<u32>)]) -> EngineResult<Vec<u8>> {
        let _ = slots;
        Err(no_host_slots())
    }

    fn write(
        &mut self,
        slots: &[(engine::chunk::ShapeId, Vec<u32>)],
        bytes: &[u8],
    ) -> EngineResult<()> {
        let _ = (slots, bytes);
        Err(no_host_slots())
    }

    fn copy_kv(&mut self, copy: &KvCopy) -> EngineResult<()> {
        copy.validate()?;
        let device = self.caps.as_ref().map(|caps| caps.device.domain);
        if device.is_none_or(|device| copy.src != device || copy.dst != device) {
            return Err(Error::Unsupported {
                verb: kv_copy_direction(copy.src, copy.dst),
                engine: "metal",
            });
        }
        let page_size = self.loaded_mut()?.paging().page_size;
        let moves = copy.runs(page_size)?;
        self.loaded_mut()?.copy_kv(&moves).map_err(fault)
    }
}

impl Metal {
    fn fire_step(
        &mut self,
        submission: &Step,
        at: engine::StepDone,
    ) -> EngineResult<(FireTicket, PendingStep)> {
        // A lane stating a token id past the vocabulary is refused by name
        // before the step runs: the device would read another row.
        if let Some(vocab) = self.vocab
            && let Err(error) = submission.refuse_out_of_range_tokens(vocab)
        {
            if let (Error::Lanes(refused), Some(shell)) = (&error, self.shell.as_mut()) {
                let lanes: Vec<u32> = refused.iter().map(|fault| fault.lane).collect();
                shell.refused_lanes(&lanes);
            }
            return Err(error);
        }
        let attached: Vec<Attached> = submission
            .attachments
            .iter()
            .map(|attachment| Attached {
                lane: attachment.lane,
                lanes: attachment.lanes,
                instance: attachment.instance,
                adapter_only: attachment.adapter_only,
            })
            .collect();

        let mut staged: Vec<Vec<u8>> = Vec::new();
        if !submission.media.is_empty() {
            let Some(element) = self.loaded_mut()?.patch_element() else {
                return Err(fault(crate::error::Fault::from(poem_exec::Error::Fire(
                    poem_exec::fire::Fault::Towerless {
                        lane: submission.media[0].lane,
                    },
                ))));
            };
            staged.reserve(submission.media.len());
            for row in &submission.media {
                staged.push(patch_bytes(&row.patches, element).map_err(|why| {
                    Error::Unsupported {
                        verb: why,
                        engine: "metal",
                    }
                })?);
            }
        }
        if !submission.voxels.is_empty() && !self.loaded_mut()?.seats_voxels() {
            return Err(Error::Invalid(
                "this step submits VAE clips and the loaded plan states no voxel row; a \
                 model with no autoencoder has nothing to decode them with"
                    .into(),
            ));
        }
        // Each row's payload at the element of the input it names; a
        // channel-fed row carries none.
        let loaded = self.loaded_mut()?;
        let mut voxel_payloads: Vec<Vec<u8>> = Vec::with_capacity(submission.voxels.len());
        for row in &submission.voxels {
            if row.payload.is_empty() {
                voxel_payloads.push(Vec::new());
                continue;
            }
            let (_, bytes) = poem_exec::feeds::voxel_payload(
                loaded.voxel_inputs(),
                row.input,
                &row.payload,
                row.voxels(),
            )
            .map_err(|why| Error::Invalid(format!("lane {}: {why}", row.lane)))?;
            voxel_payloads.push(bytes);
        }
        let clips: Vec<crate::serve::Clips<'_>> = submission
            .voxels
            .iter()
            .zip(&voxel_payloads)
            .map(|(row, payload)| crate::serve::Clips {
                lane: row.lane,
                boxes: &row.clips,
                payload,
                input: row.input,
            })
            .collect();

        let media: Vec<crate::serve::Media<'_>> = submission
            .media
            .iter()
            .zip(&staged)
            .map(|(row, patches)| crate::serve::Media {
                lane: row.lane,
                rows: &row.rows,
                patches,
                routes: &row.routes,
                positions: &row.positions,
                grids: &row.grids,
                token_positions: &row.token_positions,
                ends: &row.ends,
                marks: &row.marks,
                runs: &row.runs,
                places: &row.places,
            })
            .collect();

        let id = FireId(self.next_fire);
        self.next_fire = self.next_fire.wrapping_add(1);

        let sink = self.sink.clone();
        let mut lane_adapters: Vec<Option<u32>> = vec![None; submission.lanes.len()];
        if !self.adapters.is_empty() {
            for attachment in &submission.attachments {
                let Some(bound) = self.adapters.get(&attachment.instance) else {
                    continue;
                };
                if let Some(slot) = lane_adapters.get_mut(attachment.lane as usize) {
                    *slot = Some(*bound);
                }
            }
        }
        let reads_out = self.reads_out;
        let shell = self.loaded_mut()?;
        let mut words: Vec<u64> = submission.lanes.iter().map(|lane| lane.word).collect();
        for (at, slot) in lane_adapters.iter().enumerate() {
            if slot.is_none() {
                continue;
            }
            words[at] = shell.adapted_word(words[at]).ok_or_else(|| {
                Error::Invalid(format!(
                    "lane {at} is attached to an instance that bound an adapter, and \
                     this load's model text has no corrected class for its fact word \
                     {:#x}: the text declares no `linear.lora_correct` arm, or the arm's \
                     window is not decided by one fact. A lane that asked for a \
                     correction and got the base model is the one wrong answer this \
                     axis refuses to give",
                    words[at]
                ))
            })?;
        }
        // A lane names its kv pages, its window pages and its state record
        // in its slot tables: this engine states one shared
        // pool, so the runtime states them. A device-geometry lane's list
        // table is its working set's whole mapped table, which its ports'
        // page indexes translate through.
        let pages_kv = shell.pool_layout().list.is_some();
        let mut pages_of: Vec<Option<Vec<u32>>> = Vec::with_capacity(submission.lanes.len());
        let mut record_of: Vec<Option<Vec<u32>>> = Vec::with_capacity(submission.lanes.len());
        let mut run_of: Vec<Option<Vec<u32>>> = Vec::with_capacity(submission.lanes.len());
        let mut window_of: Vec<Vec<Vec<u32>>> = Vec::with_capacity(submission.lanes.len());
        let mut ring_of: Vec<Option<Vec<[u32; 2]>>> = Vec::with_capacity(submission.lanes.len());
        let mut forks: Vec<(u32, u32)> = Vec::new();
        for lane in &submission.lanes {
            pages_of.push(
                lane.tables
                    .iter()
                    .find(|(shape, _)| *shape == crate::store::layout::LIST)
                    .map(|(_, refs)| refs.clone()),
            );
            // One table a window list, in the load's order.
            let lists = shell.pool_layout().window_lists().count();
            let windows: Vec<Vec<u32>> = crate::store::layout::WINDOWS[..lists]
                .iter()
                .map(|id| {
                    lane.tables
                        .iter()
                        .find(|(shape, _)| shape == id)
                        .map(|(_, refs)| refs.clone())
                        .unwrap_or_default()
                })
                .collect();
            window_of.push(windows);
            ring_of.push(match &lane.record {
                engine::fire::LaneRecord::Pieces(pieces) => pieces
                    .iter()
                    .find(|(shape, _)| *shape == crate::store::layout::RING)
                    .map(|(_, pieces)| pieces.clone()),
                _ => None,
            });
            // A load that holds state is told every lane's record: its
            // pieces, or none (the null record).
            let fixed: Option<Vec<[u32; 2]>> = match &lane.record {
                engine::fire::LaneRecord::Pieces(pieces) => pieces
                    .iter()
                    .find(|(shape, _)| *shape == crate::store::layout::FIXED)
                    .map(|(_, pieces)| pieces.clone()),
                engine::fire::LaneRecord::Null => shell
                    .null_record()
                    .map(|null| null.iter().map(|&r| [r, r]).collect()),
                engine::fire::LaneRecord::Unstated if shell.null_record().is_some() => {
                    return Err(Error::Invalid(format!(
                        "lane in slot {} states no record, and this load holds recurrent \
                         state: the runtime states every lane's record, or that it has none",
                        lane.slot
                    )));
                }
                engine::fire::LaneRecord::Unstated => None,
            };
            let fixed = fixed.as_ref();
            run_of.push(fixed.and_then(|pieces| {
                pieces
                    .iter()
                    .any(|&[run, cow]| run != cow)
                    .then(|| pieces.iter().map(|&[run, _]| run).collect())
            }));
            record_of.push(fixed.map(|pieces| {
                // `cow != run`: the record is copied before the fire, once
                // for every lane of a group naming the same pair.
                for &[run, cow] in pieces {
                    if run != cow && !forks.contains(&(run, cow)) {
                        forks.push((run, cow));
                    }
                }
                pieces.iter().map(|&[_, cow]| cow).collect()
            }));
        }
        let mut ring_forks: Vec<(u32, u32)> = Vec::new();
        for pieces in ring_of.iter().flatten() {
            for &[run, cow] in pieces {
                if run != cow && !ring_forks.contains(&(run, cow)) {
                    ring_forks.push((run, cow));
                }
            }
        }
        shell.forget_fire_copies();
        if !forks.is_empty() || !ring_forks.is_empty() {
            shell.copy_records(&forks, &ring_forks).map_err(fault)?;
        }
        // Tail copies (an rs-list or kv slot a fork shares) land before any
        // lane of the fire reads or writes.
        let slot_copies: Vec<_> = submission
            .lanes
            .iter()
            .flat_map(|lane| lane.slot_copies.iter().cloned())
            .collect();
        shell.copy_slot_pairs(&slot_copies).map_err(fault)?;
        let seated: Vec<Seated<'_>> = submission
            .lanes
            .iter()
            .enumerate()
            .map(|(at, lane)| {
                Ok(Seated {
                    replay_stated: lane.replay_stated,
                    lane: Lane {
                        slot: lane.slot,
                        word: words[at],
                        tokens: &lane.tokens,
                    },
                    group: lane.group,
                    inputs: &lane.inputs,
                    pages: pages_of[at].as_deref().unwrap_or(&[]),
                    // Stated with the lane's page list, or, on a load that holds no
                    // pages, by its ledger alone.
                    held: (pages_of[at].is_some() || !pages_kv || lane.pageless)
                        .then_some(lane.kv.held),
                    folded: lane.kv.folded,
                    readable: lane.kv.readable,
                    set: lane.kv.set,
                    mask: lane.mask.as_ref(),
                    kv_less: lane.kv_less,
                    recordless: lane.record == engine::fire::LaneRecord::Null,
                    pageless: lane.pageless,
                    adapter: lane_adapters[at].or(lane.adapter),
                    positions: &lane.positions,
                    readout: match &lane.readout {
                        Readout::Rows(rows) => Some(rows.as_slice()),
                        Readout::Last | Readout::None => None,
                    },
                    // A beam group's lane resolves through its working set's
                    // whole reserve (the pool its list's entries name);
                    // any other lane through its own
                    // table.
                    translation: if lane.reserve.is_empty() {
                        match lane.list {
                            engine::fire::ListKind::Translation => {
                                pages_of[at].as_deref().unwrap_or(&[])
                            }
                            engine::fire::ListKind::Pages => &[],
                        }
                    } else {
                        &lane.reserve
                    },
                    rs: &lane.rs,
                    rs_reset: lane.rs_reset,
                    rs_snapshots: &lane.rs_snapshots,
                    refs: true,
                    record: record_of[at].as_deref(),
                    record_run: run_of[at].as_deref(),
                    windows: &window_of[at],
                    ring: ring_of[at].as_deref(),
                    window: submission.lanes[at].window,
                    reports: lane.reports,
                })
            })
            .collect::<EngineResult<Vec<_>>>()?;

        // A lane's listed rows go to the guest attached to it, or else to the
        // host. Guests attach on the shard that reads out alone.
        let served = |index: usize| {
            attached.iter().any(|a| {
                let first = a.lane as usize;
                let count = a.lanes.max(1) as usize; // an attachment covers at least its first lane
                index >= first && index < first + count && !a.adapter_only
            })
        };
        let lanes = || submission.lanes.iter().enumerate();
        let listed = reads_out
            && lanes().any(|(at, lane)| matches!(lane.readout, Readout::Rows(_)) && !served(at));
        let wants_host_rows = listed
            || lanes().any(|(_, lane)| matches!(lane.readout, Readout::Last))
                && attached.iter().all(|a| a.adapter_only);

        let landed = {
            use engine::frame::Shell as FrameShell;
            let done = sink.map(|sink| Done { at, sink });
            shell.set_rows_wanted(wants_host_rows);
            let prepared = FrameShell::prepare(
                shell,
                StepView {
                    lanes: &seated,
                    attachments: &attached,
                    media: &media,
                    clips: &clips,
                    done,
                },
                None,
            );
            let enqueued = prepared.and_then(|prepared| FrameShell::enqueue(shell, prepared));
            shell.set_rows_wanted(false);
            let enqueued = enqueued.map_err(fault)?;
            FrameShell::settle(shell, enqueued).map_err(fault)?
        };

        Ok((
            FireTicket {
                id,
                readouts: Vec::new(),
            },
            PendingStep {
                readout: submission
                    .lanes
                    .iter()
                    .map(|lane| lane.readout.clone())
                    .collect(),
                landed,
                rows: None,
            },
        ))
    }
}

fn readouts_of(step: &PendingStep) -> Vec<LaneReadout> {
    let rows: &[crate::serve::LaneRows] = step.rows.as_deref().unwrap_or(&[]);
    step.readout
        .iter()
        .enumerate()
        .map(|(lane, policy)| match policy {
            Readout::None => LaneReadout::default(),
            Readout::Last => {
                let (output, row_count, width, values) =
                    rows.get(lane).cloned().unwrap_or_default();
                LaneReadout {
                    rows: row_count.max(1),
                    width,
                    output,
                    values,
                    ..LaneReadout::default()
                }
            }
            Readout::Rows(indices) => {
                let (output, row_count, width, values) =
                    rows.get(lane).cloned().unwrap_or_default();
                LaneReadout {
                    rows: if row_count > 0 {
                        row_count
                    } else {
                        u32::try_from(indices.len()).unwrap_or(u32::MAX)
                    },
                    width,
                    output,
                    values,
                    ..LaneReadout::default()
                }
            }
        })
        .collect()
}

// SAFETY: a loaded `Shell` holds retained Metal objects `objc2` doesn't mark
// `Send`, plus `RefCell`s and no `Rc` or thread-local state. Moving the engine
// moves sole ownership of all of them, and Metal's device, queue, pipeline and
// resource objects are documented usable from any thread.
unsafe impl Send for Metal {}

/// The ring a registered channel declares.
fn channel_shape(registration: &ChannelRegistration) -> crate::program::ChannelShape {
    crate::program::ChannelShape {
        capacity: registration.capacity.max(1),
        numel: registration
            .shape
            .iter()
            .map(|&dim| dim as usize)
            .product::<usize>()
            .max(1),
        dtype: registration.dtype.program_dtype(),
    }
}

/// A listed pipeline's file, entrypoint, stamp, page strides and function
/// constants: what a later boot of the same load builds it by.
pub(crate) type PipelineKeyText = (
    String,
    String,
    String,
    Option<[u64; 2]>,
    Vec<(u32, crate::kernels_metal::encode::FunctionConst)>,
);

/// A pipeline's function constants as a list line's field: `-` for none,
/// else `index=` a kind letter and the value, comma-separated.
fn constants_text(constants: &[(u32, crate::kernels_metal::encode::FunctionConst)]) -> String {
    use crate::kernels_metal::encode::FunctionConst;
    if constants.is_empty() {
        return "-".to_string();
    }
    constants
        .iter()
        .map(|&(index, value)| match value {
            FunctionConst::Bool(b) => format!("{index}=b{}", u8::from(b)),
            FunctionConst::U32(v) => format!("{index}=u{v}"),
            FunctionConst::I32(v) => format!("{index}=i{v}"),
            FunctionConst::F32Bits(v) => format!("{index}=f{v}"),
            FunctionConst::U64(v) => format!("{index}=l{v}"),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// [`constants_text`] read back: `None` where a constant does not parse.
fn constants_of(text: &str) -> Option<Vec<(u32, crate::kernels_metal::encode::FunctionConst)>> {
    use crate::kernels_metal::encode::FunctionConst;
    if text == "-" {
        return Some(Vec::new());
    }
    text.split(',')
        .map(|one| {
            let (index, value) = one.split_once('=')?;
            let index = index.parse().ok()?;
            let (kind, value) = value.split_at_checked(1)?;
            let value = match kind {
                "b" => FunctionConst::Bool(match value {
                    "0" => false,
                    "1" => true,
                    _ => return None,
                }),
                "u" => FunctionConst::U32(value.parse().ok()?),
                "i" => FunctionConst::I32(value.parse().ok()?),
                "f" => FunctionConst::F32Bits(value.parse().ok()?),
                "l" => FunctionConst::U64(value.parse().ok()?),
                _ => return None,
            };
            Some((index, value))
        })
        .collect()
}

/// The keys a boot of the load `key` listed at `path`: `None` where there
/// is no list, it was written for another key, or a line does not parse.
fn read_pipeline_keys(path: &std::path::Path, key: &str) -> Option<Vec<PipelineKeyText>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    if lines.next()? != key {
        return None;
    }
    lines
        .map(|line| {
            let mut parts = line.split('\t');
            let file = parts.next()?.to_string();
            let entry = parts.next()?.to_string();
            let stamp = parts.next()?.to_string();
            let strides = match parts.next()? {
                "-" => None,
                pair => {
                    let (k, v) = pair.split_once(',')?;
                    Some([k.parse().ok()?, v.parse().ok()?])
                }
            };
            // A pipeline specialized by function constants is listed with
            // them: built without, a fire naming them would find it
            // unbuilt once the pipelines are sealed.
            let constants = constants_of(parts.next()?)?;
            Some((file, entry, stamp, strides, constants))
        })
        .collect()
}

/// Writes the load `key`'s pipeline keys to `path`, whole or not at all (a
/// list cut short would leave pipelines unbuilt); a failed write only costs
/// the next boot a walk.
fn write_pipeline_keys(path: &std::path::Path, key: &str, keys: &[PipelineKeyText]) {
    let mut text = format!("{key}\n");
    for (file, entry, stamp, strides, constants) in keys {
        let strides = strides.map_or_else(|| "-".to_string(), |[k, v]| format!("{k},{v}"));
        let constants = constants_text(constants);
        text.push_str(&format!(
            "{file}\t{entry}\t{stamp}\t{strides}\t{constants}\n"
        ));
    }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let partial = path.with_extension(format!("keys.{}", std::process::id()));
    if std::fs::write(&partial, text)
        .and_then(|()| std::fs::rename(&partial, path))
        .is_err()
    {
        let _ = std::fs::remove_file(&partial);
    }
}

/// The model's graph, by a pipeline cache key (`metal-pipelines-N|device|OS
/// build|binary|graph|shape`).
fn pipeline_key_graph(key: &str) -> Option<&str> {
    key.strip_prefix("metal-pipelines-")?.split('|').nth(4)
}

/// Removes the lists and archives beside `keep` that an earlier load of
/// `key`'s graph wrote, and nothing else in that directory.
fn drop_older_pipelines(keep: &std::path::Path, key: &str) {
    let Some((dir, graph)) = keep.parent().zip(pipeline_key_graph(key)) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut dropped = 0u32;
    for path in entries.flatten().map(|entry| entry.path()) {
        if path == keep || path.extension().is_none_or(|ext| ext != "keys") {
            continue;
        }
        let older = std::fs::read_to_string(&path)
            .is_ok_and(|text| text.lines().next().and_then(pipeline_key_graph) == Some(graph));
        if older && std::fs::remove_file(&path).is_ok() {
            let _ = std::fs::remove_file(path.with_extension("metalarchive"));
            dropped += 1;
        }
    }
    if dropped > 0 {
        tracing::info!(
            dropped,
            "metal: this model's older pipeline lists and archives are removed"
        );
    }
}

#[cfg(test)]
mod pipeline_cache {
    use super::*;

    /// A save keeps its own pair and drops its graph's older ones, whatever
    /// key version wrote them; another graph's, and any other file, stay.
    #[test]
    fn a_save_drops_only_its_graphs_older_pairs() {
        let dir = std::env::temp_dir().join(format!("pie-pipeline-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let key = |version: u32, graph: &str, shape: &str| {
            format!("metal-pipelines-{version}|Apple M5|Version 27|1:2|{graph}|{shape}")
        };
        let put = |name: &str, key: &str| {
            write_pipeline_keys(&dir.join(format!("{name}.keys")), key, &[]);
            std::fs::write(dir.join(format!("{name}.metalarchive")), b"a").unwrap();
        };
        put("old", &key(1, "aa", "s1"));
        put("new", &key(2, "aa", "s2"));
        put("other", &key(2, "bb", "s1"));
        std::fs::write(dir.join("note.keys"), b"aa").unwrap();
        drop_older_pipelines(&dir.join("new.keys"), &key(2, "aa", "s2"));
        let mut left: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            left,
            [
                "new.keys",
                "new.metalarchive",
                "note.keys",
                "other.keys",
                "other.metalarchive"
            ]
        );
    }

    /// A listed pipeline comes back with its function constants: built
    /// without them, a fire naming them finds it unbuilt once sealed.
    #[test]
    fn a_listed_pipeline_keeps_its_function_constants() {
        use crate::kernels_metal::encode::FunctionConst;
        let path =
            std::env::temp_dir().join(format!("pie-pipeline-keys-{}.keys", std::process::id()));
        let key = "metal-pipelines-3|Apple M5|Version 27|1:2|aa|s1";
        let keys: Vec<PipelineKeyText> = vec![
            (
                "a.metal".into(),
                "plain".into(),
                String::new(),
                None,
                Vec::new(),
            ),
            (
                "b.metal".into(),
                "specialized".into(),
                "s".into(),
                Some([16, 32]),
                vec![
                    (12, FunctionConst::Bool(true)),
                    (13, FunctionConst::U32(7)),
                    (14, FunctionConst::I32(-3)),
                    (15, FunctionConst::F32Bits(1.5f32.to_bits())),
                    (16, FunctionConst::U64(1 << 40)),
                ],
            ),
        ];
        write_pipeline_keys(&path, key, &keys);
        let read = read_pipeline_keys(&path, key);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read, Some(keys));
    }
}

#[cfg(test)]
mod told {
    use super::*;

    /// A load whose ruling picks a top rung under the asked fire tells that
    /// rung's tokens as its widest fire, and its lanes and buckets as the
    /// rung walks them; one ruled at what it asked tells what it asked.
    #[test]
    fn the_told_limit_is_the_ruled_top_rung() {
        let asked = LoadBudgets {
            max_lanes: 2048,
            max_tokens: 4096,
            buckets: vec![1, 64, 512, 2048, 4096],
            ..LoadBudgets::default()
        };
        let baked = Budget {
            max_lanes: asked.max_lanes,
            max_tokens: asked.max_tokens,
            buckets: asked.buckets.clone(),
            readouts_per_lane: 1,
            lane_readouts: 0,
        };
        for top in [1024, 512, 64] {
            let served = crate::top::bounded(&baked, top);
            let mut told = asked.clone();
            told_within(&mut told, &served);
            assert_eq!(
                told.max_tokens, top,
                "the told widest fire is the ruled top rung"
            );
            assert_eq!(told.max_lanes, top.min(asked.max_lanes));
            assert_eq!(told.buckets, served.buckets);
            assert!(told.buckets.iter().all(|&rows| rows <= top));
        }
        let mut told = asked.clone();
        told_within(&mut told, &crate::top::bounded(&baked, asked.max_tokens));
        assert_eq!(told.max_tokens, asked.max_tokens);
        assert_eq!(told.max_lanes, asked.max_lanes);
    }
}

/// The device's memory is the host's: a host tier would copy slots within
/// the same DRAM, freeing nothing physical and only moving them between
/// budgets. Suspended slots go to disk; a host budget stated for this
/// device is refused by name, not ignored.
fn no_host_tier(host_kv_budget: Option<u64>) -> EngineResult<()> {
    match host_kv_budget.filter(|&budget| budget > 0) {
        Some(budget) => Err(Error::Load(format!(
            "budget_host ({budget} bytes) on Metal: the device's memory is the host's, so \
             there is no host kv tier (a move there would copy within the same memory and \
             free nothing); suspended state goes to the disk tier (budget_disk). Remove \
             budget_host from [engine.memory]"
        ))),
        None => Ok(()),
    }
}

/// A read or write of host tier slots: Metal seats no host tier
/// ([`no_host_tier`]), so there are none to name.
fn no_host_slots() -> Error {
    Error::Invalid(
        "host tier slots on Metal: the device's memory is the host's, so a load seats no host \
         tier; suspended state goes to the disk tier"
            .into(),
    )
}

#[cfg(test)]
mod no_host_tier_tests {
    /// A host budget on a device whose memory is the host's is refused by
    /// name; none stated (or zero) loads.
    #[test]
    fn a_host_budget_on_metal_is_refused_by_name() {
        let refused = super::no_host_tier(Some(8 << 30)).expect_err("refused");
        let text = refused.to_string();
        assert!(
            text.contains("budget_host") && text.contains("the device's memory is the host's"),
            "{text}"
        );
        assert!(super::no_host_tier(None).is_ok());
        assert!(super::no_host_tier(Some(0)).is_ok());
    }
}

#[cfg(test)]
mod placement {
    use super::*;

    /// A fire naming a state slot inside the activation's carve is refused
    /// as a placement, naming the logical chunk: the runtime moves that
    /// state down and submits again, failing no lane.
    #[test]
    fn a_slot_under_the_carve_is_refused_naming_its_chunk() {
        let refused = fault(Fault::UnderCarve {
            logical: 2057,
            physical: 2057,
            carve: 482_998_272,
            range: 4_162_532_352,
        });
        let Error::Placement { chunks, reason } = &refused else {
            panic!("a placement refusal: {refused:?}");
        };
        assert_eq!(chunks, &vec![2057]);
        assert!(
            reason.contains("activation span's backed carve"),
            "{reason}"
        );
        assert!(
            refused.to_string().starts_with("impossible submission: "),
            "{refused}"
        );
    }

    #[test]
    fn readouts_of_returns_multi_row_readout_rows() {
        let step = PendingStep {
            readout: vec![Readout::None, Readout::Last, Readout::Rows(vec![0, 2, 4])],
            landed: Landed {
                seq: 1,
                lanes: 3,
                launches: 1,
            },
            rows: Some(vec![
                (String::new(), 0, 0, Vec::new()),
                ("logits".to_string(), 1, 2, vec![1.0, 2.0]),
                (
                    "logits".to_string(),
                    3,
                    2,
                    vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0],
                ),
            ]),
        };
        let out = readouts_of(&step);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].rows, 0);
        assert_eq!(out[1].rows, 1);
        assert_eq!(out[1].width, 2);
        assert_eq!(out[1].values, vec![1.0, 2.0]);
        assert_eq!(out[2].rows, 3);
        assert_eq!(out[2].width, 2);
        assert_eq!(out[2].output, "logits");
        assert_eq!(out[2].values, vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
    }
}

#[cfg(test)]
mod held_tables {
    use super::{bake_budgets, ceiling_budgets, load_demand};
    use crate::store::streamed::{Shape, mxfp8_rows};
    use engine::chunk::WeightKind;

    /// A held load (the server's) states a token-id table (here an Engram
    /// table's MXFP8 codes and exponents) as a rows shape and charges it at
    /// the floor the weight cache keeps of it, as it does routed banks:
    /// never whole beside the dense planes.
    #[test]
    fn a_held_load_charges_a_token_id_table_at_its_floor() {
        const NAME: &str = "deepseek4(size=v4p1_flash_mini)-u4g64-mxfp4-kv-bf16@experts=mxfp4,layers.*.engram.table=mxfp8";
        let trace = poem_compiler::testing::deployment(NAME).trace(poem_ir::Platform::Metal);
        let host = mxfp8_rows(&trace);
        assert!(host.len() >= 2, "{NAME} gathers no MXFP8 table: {host:?}");
        let budgets = ceiling_budgets();
        let (_, whole, _) = load_demand(&trace, &budgets, false, None, 0).expect("whole demand");
        let (_, held, streamable) =
            load_demand(&trace, &budgets, true, None, 0).expect("held demand");
        let recipe = crate::chunks::recipe(
            &trace,
            &poem_compiler::Budgets::of(bake_budgets(&budgets, &trace)),
        )
        .expect("the recipe");
        let shapes = Shape::of(&trace, &recipe);
        for &p in &host {
            assert!(
                shapes.iter().any(|shape| shape.kind == WeightKind::Rows
                    && shape.planes.iter().any(|plane| plane.param == p)),
                "held, `{}` is stated as no rows shape",
                trace.params[p].name
            );
        }
        let planes = crate::weights::plane_bytes(&trace).expect("plane bytes");
        let aligned = |p: usize| planes[p].next_multiple_of(crate::weights::ALIGN);
        let streamed: u64 = shapes
            .iter()
            .flat_map(|shape| shape.planes.iter().map(|plane| aligned(plane.param)))
            .sum();
        let minimum = |shape: &Shape| shape.minimum_bytes(recipe.chunk_bytes);
        let floor: u64 = shapes.iter().map(minimum).sum();
        assert_eq!(streamable, streamed);
        assert_eq!(held, whole - streamed + floor);
        let table: u64 = host.iter().map(|&p| aligned(p)).sum();
        let table_floor: u64 = shapes
            .iter()
            .filter(|shape| shape.planes.iter().any(|plane| host.contains(&plane.param)))
            .map(minimum)
            .sum();
        assert!(
            held + table <= whole + table_floor,
            "held {held} charges the {table}-byte table past its {table_floor}-byte floor \
             (whole {whole})"
        );
        // A shape the load computes has no file to fill a slot from: whole.
        let shape = (shapes.iter())
            .find(|shape| shape.planes.iter().any(|plane| plane.param == host[0]))
            .expect("the table's shape");
        let bytes: u64 = shape.planes.iter().map(|plane| aligned(plane.param)).sum();
        assert_eq!(
            crate::store::streamed::resident_demand(&trace, &recipe, &planes, |p| p == host[0]),
            (held - minimum(shape) + bytes, streamable - bytes)
        );
    }

    /// A tensor-parallel rank streams its band of a vocab-split Engram
    /// table (its MXFP8 codes and exponents, gathered over the whole
    /// vocabulary) and its routed banks through the weight cache, as one
    /// rank does the whole: none is left to be read whole beside the dense
    /// planes.
    #[test]
    fn a_tensor_parallel_rank_streams_its_band_of_a_table_and_its_routed_banks() {
        use poem_compiler::project::{MeshPlan, project_all_stages};
        const NAME: &str = "deepseek4(size=v4p1_flash_mini)-u4g64-mxfp4-kv-bf16@experts=mxfp4,layers.*.engram.table=mxfp8";
        let dep = poem_compiler::testing::deployment(NAME);
        let whole = dep
            .recorded(poem_ir::Platform::Metal)
            .expect("the miniature traces");
        let one = project_all_stages(&whole, &MeshPlan::new(1, 1, 1)).expect("one rank");
        let two = project_all_stages(&whole, &MeshPlan::new(1, 2, 1)).expect("two ranks");
        let (one, two) = (&one[0].trace, &two[0].trace);
        assert!(!mxfp8_rows(one).is_empty(), "{NAME} gathers no MXFP8 table");
        assert_eq!(mxfp8_rows(two), mxfp8_rows(one), "the rank's band streams");
        let budgets = ceiling_budgets();
        let recipe = crate::chunks::recipe(
            two,
            &poem_compiler::Budgets::of(bake_budgets(&budgets, two)),
        )
        .expect("the recipe");
        let shapes = Shape::of(two, &recipe);
        let stated = |kind: WeightKind, p: usize| {
            shapes.iter().any(|shape| {
                shape.kind == kind && shape.planes.iter().any(|plane| plane.param == p)
            })
        };
        for p in mxfp8_rows(two) {
            assert!(
                stated(WeightKind::Rows, p),
                "`{}` is stated as no rows shape",
                two.params[p].name
            );
        }
        let banks = crate::store::streamed::streamed_experts(two);
        assert!(
            !banks.is_empty(),
            "{NAME} at two ranks streams no routed bank"
        );
        for p in banks {
            assert!(
                stated(WeightKind::Expert, p),
                "`{}` is stated as no expert shape",
                two.params[p].name
            );
        }
    }
}

#[cfg(test)]
mod brought_adapters {
    use super::{ceiling_budgets, load_demand, sequence_demand};

    /// An 8B's `mlp.down` at rank 256: a chunk holds a program's plane of it,
    /// a load that only serves adapters keeps the chunks of one without any,
    /// and the rank a refusal names needs none wider.
    #[test]
    fn a_chunk_holds_the_widest_plane_a_program_brings() {
        let trace = |rank: Option<u32>| {
            let deploy = poem::star::Deploy {
                layers: Some(2),
                ..poem_compiler::catalog::one_rank(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)
            };
            let sites = rank.map(|rank| ("layers.1.mlp.down".to_string(), rank));
            poem_compiler::catalog::target("qwen3(size=8b)", deploy)
                .and_then(|model| {
                    (model.adapting(sites.into_iter().collect())).recorded(poem_ir::Platform::Metal)
                })
                .unwrap_or_else(|why| panic!("{}", why.0))
        };
        let budgets = ceiling_budgets();
        let rows = |trace: &poem_ir::Trace, plane: u64| {
            load_demand(trace, &budgets, true, None, plane)
                .expect("the demand")
                .0
        };
        let (none, wide) = (trace(None), trace(Some(256)));
        let plane = crate::chunks::widest_adapter_plane(&wide);
        assert_eq!(plane, 12_288 * 256 * 2);
        assert_eq!(crate::chunks::widest_adapter_plane(&none), 0);

        let (plain, served, brought) = (rows(&none, 0), rows(&wide, 0), rows(&wide, plane));
        assert_eq!(served.chunk_bytes, plain.chunk_bytes);
        assert!(plain.chunk_bytes < plane && brought.chunk_bytes >= plane);
        let page = budgets.page_size;
        let least = |rows| sequence_demand(rows, page, page).expect("a page's sequence");
        assert!(least(&brought) > least(&plain));

        let rank = crate::chunks::rank_within(&wide, plain.chunk_bytes).expect("too wide");
        assert!(rank > 0 && rank < 256);
        assert!(plane / 256 * rank <= plain.chunk_bytes);
        assert!(plane / 256 * (rank + 1) > plain.chunk_bytes);
        assert_eq!(crate::chunks::rank_within(&wide, plane), None);
    }
}
