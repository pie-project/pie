//! Reference CPU backend implementing [`engine::wire::Backend`] over
//! [`Forward`] and [`eta_exec`] for deterministic GPU-less CI
//! verification and real end-to-end CPU `PP x TP` serving (Rev 7 §2.2).

pub mod exchange;
pub mod forward;
mod guest;

pub use exchange::{CommEndpoint, Exchange, MeshComm, P2pPayload, P2pPipe};
pub use forward::{Forward, Group};

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use crate::forward::Values;
use engine::caps::{
    Capabilities, DeviceFacts, FireLimits, GuestCost, HostOps, LibraryForms, MixedLanes, PoolFacts,
};
use engine::chunk::{
    ChunkFacts, Growth, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole, SlotShape,
};
use engine::error::{Error, Result};
use engine::fire::{FireId, FireTicket, LaneReadout, Readout};
use engine::load::{Checkpoint, FireCeiling, LoadFacts, Loaded};
use engine::program::{FireFacts, ReadoutFacts};
use engine::transfer::MemoryDomain;
use engine::wire::{
    ApplyAck, ApplyResult, Backend, ControlPlan, EventSink, FrameAck, FramePacket, PageKind,
    ShardEvent, ShardFacts, ShardLoadPlan, ShardMutation, StepControl, UnpinMode,
};
use engine::{StatedSteps, StepDone, StepOutcome};
use eta_exec::Value as EtaValue;
use eta_ir::registry::{GeometryClass, PortMask, Stage};
use poem_ir::Trace;

use guest::GuestPlane;

/// Weight source supplying dense f32 planes for a [`Trace`].
pub type WeightFn = Arc<dyn Fn(&str, usize) -> Vec<f32> + Send + Sync>;

/// Deterministic pseudo-random weight generator keyed by `(name, element_index)`
/// so GPU-less CI tests get reproducible non-trivial activations across ranks.
#[must_use]
pub fn deterministic_weights(seed: u64) -> WeightFn {
    Arc::new(move |name: &str, count: usize| {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut out = Vec::with_capacity(count);
        let mut state = h.max(1);
        for _ in 0..count {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Small bounded values in [-0.05, 0.05] to keep activations numerically well-scaled.
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((unit * 2.0 - 1.0) * 0.05);
        }
        out
    })
}

/// Decodes an IEEE-754 binary16 (f16) bit pattern into f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let fbits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                // Subnormal
                let mut m = mant;
                let mut e = 127i32 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                sign | ((e as u32) << 23) | (m << 13)
            }
        }
        31 => sign | (0xff << 23) | (mant << 13),
        _ => sign | ((exp + (127 - 15)) << 23) | (mant << 13),
    };
    f32::from_bits(fbits)
}

/// Decodes raw little-endian tensor bytes from a `.zt` file into dense `Vec<f32>`.
fn decode_zt_leaf_f32(leaf: ztensor::Leaf, bytes: &[u8], expected: usize) -> Result<Vec<f32>> {
    fn decode<const N: usize>(
        tag: &str,
        bytes: &[u8],
        expected: usize,
        f: impl Fn([u8; N]) -> f32,
    ) -> Result<Vec<f32>> {
        let need = expected * N;
        if bytes.len() != need {
            return Err(Error::Load(format!(
                "ztensor {tag} plane holds {} bytes, not the {need} of {expected} elements",
                bytes.len()
            )));
        }
        Ok(bytes.as_chunks::<N>().0.iter().copied().map(f).collect())
    }
    // A table of whole numbers (experts, ids) is held as `f32` too, which
    // tells them apart below 2^24.
    fn whole(values: Vec<f32>) -> Result<Vec<f32>> {
        match values.iter().find(|v| v.abs() >= 16_777_216.0) {
            Some(past) => Err(Error::Load(format!(
                "cpu backend holds a whole number as f32, exact below 2^24, and a plane holds {past}"
            ))),
            None => Ok(values),
        }
    }
    match leaf {
        ztensor::Leaf::F32 => decode::<4>("F32", bytes, expected, f32::from_le_bytes),
        ztensor::Leaf::BF16 => decode::<2>("BF16", bytes, expected, |c| {
            f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16)
        }),
        ztensor::Leaf::F16 => decode::<2>("F16", bytes, expected, |c| {
            f16_to_f32(u16::from_le_bytes(c))
        }),
        ztensor::Leaf::F64 => decode::<8>("F64", bytes, expected, |c| f64::from_le_bytes(c) as f32),
        ztensor::Leaf::I32 => whole(decode::<4>("I32", bytes, expected, |c| {
            i32::from_le_bytes(c) as f32
        })?),
        ztensor::Leaf::I64 => whole(decode::<8>("I64", bytes, expected, |c| {
            i64::from_le_bytes(c) as f32
        })?),
        other => Err(Error::Load(format!(
            "cpu backend does not yet decode ztensor leaf {other:?}"
        ))),
    }
}

/// The code width of a scheme of offset-binary codes under f16 gains.
fn offset_binary_bits(scheme: checkpoint::types::QuantScheme) -> Option<u32> {
    match scheme {
        checkpoint::types::QuantScheme::Int4B8 => Some(4),
        checkpoint::types::QuantScheme::Int8B128 => Some(8),
        _ => None,
    }
}

/// `expected` weights `g·(c − 2^(bits−1))`: `codes` packed low nibble first
/// at four bits, one f16 gain in `gains` a `group` of them.
fn offset_binary_f32(
    bits: u32,
    group: u32,
    codes: &[u8],
    gains: &[u8],
    expected: usize,
) -> std::result::Result<Vec<f32>, String> {
    let group = group as usize;
    let per_byte = (8 / bits) as usize;
    if group == 0 || codes.len() * per_byte != expected || gains.len() * group != expected * 2 {
        return Err(format!(
            "{} code bytes and {} gain bytes are not {expected} {bits}-bit codes under one \
             f16 gain a {group}",
            codes.len(),
            gains.len()
        ));
    }
    let mid = (1i32 << (bits - 1)) as f32;
    let mask = (1u16 << bits) - 1;
    Ok((0..expected)
        .map(|i| {
            let byte = u16::from(codes[i / per_byte]);
            let code = (byte >> ((i % per_byte) as u32 * bits)) & mask;
            let at = i / group * 2;
            let gain = f16_to_f32(u16::from_le_bytes([gains[at], gains[at + 1]]));
            gain * (f32::from(code) - mid)
        })
        .collect())
}

/// The contract a load reads a checkpoint onto a trace's params by (the
/// runtime's `contract_for`): how a canonical artifact, its weights by their
/// canonical names, lands as the planes the trace reads.
#[cfg(not(target_arch = "wasm32"))]
pub type ContractFor = checkpoint::contract::ContractFor<Trace>;

/// The planes of `trace` read from the canonical artifact at `path` by the
/// contract `contract` states for it: its weights by their canonical names
/// laid out, in memory, as the trace's params.
#[cfg(not(target_arch = "wasm32"))]
fn weights_by_contract(
    path: &Path,
    trace: &Trace,
    contract: &checkpoint::contract::ModelContract,
) -> Result<(WeightFn, u64)> {
    let said = |what: &str, why: &dyn std::fmt::Display| {
        Error::Load(format!("checkpoint {}: {what}: {why}", path.display()))
    };
    let metadata = checkpoint::file::zt::parse(path).map_err(|e| said("read its header", &e))?;
    let plan = checkpoint::plan::compile(
        &metadata,
        contract,
        checkpoint::plan::StorageTarget::default(),
    )
    .map_err(|e| said("plan its load", &e))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let host = checkpoint::executor::Execution::new(&plan, dir)
        .run()
        .map_err(|e| said("load it", &e))?;
    let mut decoded: BTreeMap<String, Arc<Vec<f32>>> = BTreeMap::new();
    let mut weight_bytes = 0u64;
    for param in &trace.params {
        if decoded.contains_key(&param.name) {
            continue;
        }
        let decl = plan
            .tensors
            .iter()
            .find(|d| d.name == param.name)
            .ok_or_else(|| said(&format!("`{}`", param.name), &"no plane of its load"))?;
        let lands: Vec<u64> = decl
            .shape
            .iter()
            .map(|&d| u64::try_from(d).unwrap_or(u64::MAX))
            .collect();
        let shape = forward::by_weights(param.clone()).shape;
        if lands != shape {
            return Err(said(
                &format!("`{}`", param.name),
                &format!(
                    "lands as {:?}, but the trace declares {shape:?}",
                    decl.shape
                ),
            ));
        }
        let bytes = host
            .tensors
            .get(&param.name)
            .ok_or_else(|| said(&format!("`{}`", param.name), &"not landed"))?;
        let expected: usize = shape.iter().copied().product::<u64>() as usize;
        if let checkpoint::types::Encoding::Quant(spec) = &decl.encoding
            && (offset_binary_bits(spec.scheme).is_some()
                || spec.scheme == checkpoint::types::QuantScheme::Mxfp4E2M1E8M0)
        {
            let gains = plan
                .attachments
                .iter()
                .find(|a| a.tensor == decl.id)
                .and_then(|a| plan.tensors.iter().find(|d| d.id == a.scale_tensor))
                .and_then(|d| host.tensors.get(&d.name))
                .ok_or_else(|| said(&format!("`{}`", param.name), &"lands no gains"))?;
            let vals = match offset_binary_bits(spec.scheme) {
                Some(bits) => {
                    offset_binary_f32(bits, spec.normalized_group_size(), bytes, gains, expected)
                }
                None => checkpoint::codec::mxfp4::decode(bytes, gains).map_err(|e| e.to_string()),
            }
            .map_err(|why| said(&format!("`{}`", param.name), &why))?;
            weight_bytes = weight_bytes.saturating_add((bytes.len() + gains.len()) as u64);
            decoded.insert(param.name.clone(), Arc::new(vals));
            continue;
        }
        // The exponents of coded blocks, a plane beside them: each the power
        // of two it holds.
        if decl.encoding == checkpoint::types::Encoding::Raw(checkpoint::types::DType::E8m0) {
            let vals = (bytes.iter())
                .map(|&e| checkpoint::codec::mxfp8::e8m0_scale(e))
                .collect();
            weight_bytes = weight_bytes.saturating_add(bytes.len() as u64);
            decoded.insert(param.name.clone(), Arc::new(vals));
            continue;
        }
        let leaf = match decl.encoding {
            checkpoint::types::Encoding::Raw(checkpoint::types::DType::Bf16) => ztensor::Leaf::BF16,
            checkpoint::types::Encoding::Raw(checkpoint::types::DType::F16) => ztensor::Leaf::F16,
            checkpoint::types::Encoding::Raw(checkpoint::types::DType::F32) => ztensor::Leaf::F32,
            checkpoint::types::Encoding::Raw(checkpoint::types::DType::I32) => ztensor::Leaf::I32,
            checkpoint::types::Encoding::Raw(checkpoint::types::DType::I64) => ztensor::Leaf::I64,
            ref other => {
                return Err(said(
                    &format!("`{}`", param.name),
                    &format!(
                        "lands {other:?}, which the cpu engine does not decode: import its \
                         release at floats, `ztensor import --arch <file.poem> -a dtype=bf16 \
                         <release> -o <out.zt>` (or `dtype=f32`)"
                    ),
                ));
            }
        };
        let vals = decode_zt_leaf_f32(leaf, bytes, expected)?;
        weight_bytes = weight_bytes.saturating_add(bytes.len() as u64);
        decoded.insert(param.name.clone(), Arc::new(vals));
    }
    Ok((served_weights(decoded), weight_bytes))
}

/// The params of `trace` from a rank-slice cache at `path`
/// (`checkpoint::stream::fetch_rank_slices_to_cache`), which stores each
/// under the param's own name.
#[cfg(not(target_arch = "wasm32"))]
fn weights_of_slices(path: &Path, trace: &Trace) -> Result<(WeightFn, u64)> {
    let src = ztensor::Source::open(path)
        .map_err(|e| Error::Load(format!("cannot open ztensor {}: {e}", path.display())))?;

    let mut decoded: BTreeMap<String, Arc<Vec<f32>>> = BTreeMap::new();
    let mut weight_bytes = 0u64;

    for param in &trace.params {
        if decoded.contains_key(&param.name) {
            continue;
        }
        let tensor = src.tensor(&param.name).map_err(|e| {
            Error::Load(format!(
                "checkpoint {} missing parameter `{}`: {e}",
                path.display(),
                param.name
            ))
        })?;
        let slice = tensor.bytes().map_err(|e| {
            Error::Load(format!(
                "checkpoint {} cannot decode `{}`: {e}",
                path.display(),
                param.name
            ))
        })?;
        let stored = &tensor.entry().shape;
        let shape = forward::by_weights(param.clone()).shape;
        if *stored != shape {
            return Err(Error::Load(format!(
                "checkpoint {} stores `{}` as {stored:?}, but the trace declares {shape:?}",
                path.display(),
                param.name
            )));
        }
        let expected: usize = stored.iter().copied().product::<u64>() as usize;
        let leaf = match tensor.term() {
            Some(ztensor::Term::Leaf(l)) => *l,
            other => {
                return Err(Error::Load(format!(
                    "cpu backend expects dense leaf tensor for `{}`, got {other:?}",
                    param.name
                )));
            }
        };
        let vals = decode_zt_leaf_f32(leaf, &slice, expected)?;
        weight_bytes = weight_bytes.saturating_add(slice.len() as u64);
        decoded.insert(param.name.clone(), Arc::new(vals));
    }

    Ok((served_weights(decoded), weight_bytes))
}

/// The weights `decoded` holds, by name: every param of the loaded trace.
fn served_weights(decoded: BTreeMap<String, Arc<Vec<f32>>>) -> WeightFn {
    let decoded = Arc::new(decoded);
    Arc::new(move |name: &str, count: usize| {
        // Every param the trace names was loaded, so a name or size outside
        // it is a caller's bug: fail loudly rather than serve zeros.
        let v = decoded
            .get(name)
            .unwrap_or_else(|| panic!("weight `{name}` is not a parameter of the loaded trace"));
        assert_eq!(
            v.len(),
            count,
            "weight `{name}` holds {} values, but {count} were asked for",
            v.len()
        );
        (**v).clone()
    })
}

/// Logical page residency state tracked for Phase 0b Pin/Unpin verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    Pinned,
    Unpinned(UnpinMode),
}

/// Reference CPU [`Backend`] wrapping per-slot [`crate::Forward`] runners,
/// host-interpreted [`GuestPlane`] (solely on Stage `P-1` Rank 0), and logical
/// VM `Pin`/`Unpin` state tracking.
pub struct CpuBackend {
    weights: Option<WeightFn>,
    /// How a canonical artifact lands as a trace's planes, where the boot
    /// gives one.
    #[cfg(not(target_arch = "wasm32"))]
    contract: Option<ContractFor>,
    mesh: Option<MeshComm>,
    auth_token: Option<String>,
    trace: Option<Trace>,
    owns_eta: bool,
    pp_stage: u32,
    /// Stage-local direct-exit bulk output ports (`PortKind::BulkOutput`, Rev 7 §2.3).
    bulk_output_ports: BTreeMap<String, poem_ir::PortId>,
    guest: GuestPlane,
    page_size: u32,
    max_context: u32,
    max_fire_tokens: u32,
    /// Shared template `Forward` built once at `Open` so slots fork `Arc`-backed
    /// weights in O(1) without reloading or duplicating f32 weight tensors.
    template_forward: Option<Forward>,
    /// The guest inputs the loaded model reads, by the id a lane's feed names.
    input_decls: Vec<poem_ir::InputDecl>,
    /// Each of [`Self::input_decls`]' place among its trace's inputs.
    input_ids: Vec<u32>,
    /// The loaded model's lane classes: a voxel lane's patch, where its
    /// token rows are patches of its clip.
    lane_classes: poem_ir::LaneClasses,
    /// What the loaded model reads of a lane beside its tokens.
    feeds: poem_exec::feeds::Feeds,
    /// Per-lane-slot stateful `Forward` instances (each keeps its own KV/conv state).
    slots: BTreeMap<u32, Forward>,
    /// Physical page IDs currently hydrated in `slots[slot]`.
    slot_pages: BTreeMap<u32, Vec<u32>>,
    /// What each page holds, by its physical `page_id`: rows shared with the
    /// slot's forward that made them.
    kv_page_store: BTreeMap<u32, crate::forward::Page>,
    /// Canonical per-shard layout populated at `Open`.
    shard_layout: Option<state::ShardLayout>,
    /// Per-`WaveSlot` last staged [`StepControl`].
    wave_controls: BTreeMap<u32, StepControl>,
    /// Logical pages tracked per [`PageKind`].
    pages: BTreeMap<(PageKind, u32), PageState>,
    /// Logical records tracked by ID.
    records: BTreeMap<u32, PageState>,
    /// The recurrent state each record holds, as its last fire left it: a
    /// fire takes its lane's from here and leaves it here, a slot's forward
    /// carrying none between fires.
    states: BTreeMap<u32, Arc<crate::forward::Carried>>,
    /// The bytes one of them takes ([`forward::record_bytes`]).
    record_bytes: u64,
    /// Simulated device page capacity for budget/eviction testing.
    target_capacity_pages: u32,
    next_fire_id: u64,
    /// Optional deterministic fault injected on a specific `FrameId` (for fault-isolation tests).
    fault_on_frame: Option<(u64, String)>,
    /// Instances whose `Stage::Prologue` already ran during `ResolveStepControl` for the upcoming fire.
    resolved_prologues: BTreeSet<engine::program::InstanceId>,
    sink: Option<EventSink>,
    events: Vec<ShardEvent>,
}

impl CpuBackend {
    /// Creates a [`CpuBackend`] that loads its weights from the canonical `.zt`
    /// checkpoint path supplied in `ShardLoadPlan::request.checkpoint`.
    #[must_use]
    pub fn from_checkpoint() -> Self {
        Self {
            weights: None,
            #[cfg(not(target_arch = "wasm32"))]
            contract: None,
            mesh: None,
            auth_token: None,
            trace: None,
            owns_eta: true,
            pp_stage: 0,
            bulk_output_ports: BTreeMap::new(),
            guest: GuestPlane::default(),
            page_size: 16,
            max_context: 4096,
            max_fire_tokens: 2048,
            template_forward: None,
            input_decls: Vec::new(),
            input_ids: Vec::new(),
            lane_classes: poem_ir::LaneClasses::default(),
            feeds: poem_exec::feeds::Feeds::default(),
            slots: BTreeMap::new(),
            slot_pages: BTreeMap::new(),
            kv_page_store: BTreeMap::new(),
            shard_layout: None,
            wave_controls: BTreeMap::new(),
            pages: BTreeMap::new(),
            records: BTreeMap::new(),
            states: BTreeMap::new(),
            record_bytes: 0,
            target_capacity_pages: 4096,
            next_fire_id: 1,
            fault_on_frame: None,
            resolved_prologues: BTreeSet::new(),
            sink: None,
            events: Vec::new(),
        }
    }

    /// This backend, landing a canonical artifact (its weights by their
    /// canonical names) by the contract `contract` states.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_contract(mut self, contract: ContractFor) -> Self {
        self.contract = Some(contract);
        self
    }

    /// Creates a checkpoint-backed [`CpuBackend`] wired into a `PP x TP x EP` [`MeshComm`] grid.
    #[must_use]
    pub fn from_checkpoint_with_mesh(mesh: MeshComm) -> Self {
        Self {
            mesh: Some(mesh),
            ..Self::from_checkpoint()
        }
    }

    /// The weights of `plan`'s trace from the artifact at `path`: a wasm32
    /// build plans no checkpoint load, so it reads none.
    fn artifact_weights(&self, path: &Path, plan: &ShardLoadPlan) -> Result<(WeightFn, u64)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.weights_of(path, &plan.request.trace, plan.request.contract.as_ref())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = plan;
            Err(Error::Load(format!(
                "checkpoint {}: a wasm32 build plans no checkpoint load",
                path.display()
            )))
        }
    }

    /// The weights of `trace` from the artifact at `path`, laid out by the
    /// contract the load sent, else the one the boot's contract function
    /// states for it; a load with neither is refused.
    #[cfg(not(target_arch = "wasm32"))]
    fn weights_of(
        &self,
        path: &Path,
        trace: &Trace,
        sent: Option<&checkpoint::contract::ModelContract>,
    ) -> Result<(WeightFn, u64)> {
        if let Some(contract) = sent {
            return weights_by_contract(path, trace, contract);
        }
        let contract_for = self.contract.ok_or_else(|| {
            Error::Load(format!(
                "checkpoint {}: the load sent no contract and the backend holds none",
                path.display()
            ))
        })?;
        let contract = contract_for(trace, path).map_err(|e| {
            Error::Load(format!(
                "checkpoint {}: no contract reads it: {e}",
                path.display()
            ))
        })?;
        weights_by_contract(path, trace, &contract)
    }

    /// Creates a [`CpuBackend`] backed by a custom weight generator.
    #[must_use]
    pub fn with_weights(weights: WeightFn) -> Self {
        Self {
            weights: Some(weights),
            ..Self::from_checkpoint()
        }
    }

    /// Creates a [`CpuBackend`] wired into an in-process `PP x TP x EP` [`MeshComm`] grid.
    #[must_use]
    pub fn with_mesh(weights: WeightFn, mesh: MeshComm) -> Self {
        Self {
            weights: Some(weights),
            mesh: Some(mesh),
            ..Self::from_checkpoint()
        }
    }

    /// Configures a deterministic fault returned when firing `frame_id` (testing helper).
    #[must_use]
    pub fn with_fault_on_frame(mut self, frame_id: u64, reason: impl Into<String>) -> Self {
        self.fault_on_frame = Some((frame_id, reason.into()));
        self
    }

    /// Configures the local shared-secret bearer token used to authenticate to
    /// cross-process `comm::HostCoordinator` channels described in `ShardLoadPlan::comm`.
    #[must_use]
    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.auth_token = Some(token.into());
        self
    }

    /// Creates a [`CpuBackend`] with deterministic pseudo-random weights.
    #[must_use]
    pub fn deterministic(seed: u64) -> Self {
        Self::with_weights(deterministic_weights(seed))
    }

    /// Last [`StepControl`] executed on `wave_slot`.
    #[must_use]
    pub fn last_control(&self, wave_slot: u32) -> Option<&StepControl> {
        self.wave_controls.get(&wave_slot)
    }

    fn emit(&mut self, event: ShardEvent) {
        if let Some(sink) = &self.sink {
            sink(event);
        } else {
            self.events.push(event);
        }
    }

    fn build_forward(&self, trace: Trace) -> Result<Forward> {
        let weights = self
            .weights
            .as_ref()
            .cloned()
            .ok_or_else(|| Error::Load("CpuBackend has no weights loaded".into()))?;
        let fwd = if let Some(mesh) = &self.mesh {
            Forward::with_mesh(trace, mesh.clone(), &move |name, n| weights(name, n))
        } else {
            Forward::new(trace, None, &move |name, n| weights(name, n))
        }
        .map_err(Error::Device)?;
        Ok(fwd.at_context(self.max_context, self.page_size))
    }

    fn ensure_slot(&mut self, slot: u32) -> Result<&mut Forward> {
        if !self.slots.contains_key(&slot) {
            let fwd = self
                .template_forward
                .as_ref()
                .ok_or_else(|| Error::Invalid("CpuBackend fired before Open".into()))?
                .fork_empty_state();
            self.slots.insert(slot, fwd);
        }
        Ok(self.slots.get_mut(&slot).expect("slot just inserted"))
    }

    /// The kv pages' room `pages` pages and `records` records take.
    fn room_of(&self, pages: usize, records: usize) -> u32 {
        let records = (records as u64).saturating_mul(u64::from(self.pool_shape().record_pages()));
        u32::try_from((pages as u64).saturating_add(records)).unwrap_or(u32::MAX)
    }

    fn reclaim_droppable_if_over_budget(&mut self) {
        let mut over = self
            .room_of(self.pages.len(), self.records.len())
            .saturating_sub(self.target_capacity_pages);
        let a_record = self.pool_shape().record_pages();
        let mut to_evict: BTreeMap<PageKind, Vec<u32>> = BTreeMap::new();
        let idle = |state: PageState| matches!(state, PageState::Unpinned(mode) if mode.is_idle());
        for (&(kind, page), &state) in &self.pages {
            if over == 0 {
                break;
            }
            if idle(state) {
                to_evict.entry(kind).or_default().push(page);
                over -= 1;
            }
        }
        for (&id, &state) in &self.records {
            if over == 0 {
                break;
            }
            if idle(state) {
                to_evict.entry(PageKind::Record).or_default().push(id);
                over = over.saturating_sub(a_record);
            }
        }
        for (kind, pages) in to_evict {
            for &p in &pages {
                match kind {
                    PageKind::Record => {
                        self.records.remove(&p);
                        self.states.remove(&p);
                    }
                    _ => {
                        self.pages.remove(&(kind, p));
                        if kind == PageKind::Kv {
                            self.kv_page_store.remove(&p);
                        }
                    }
                }
            }
            self.emit(ShardEvent::EvictedDroppable { kind, pages });
        }
    }

    fn pinned_page_count(&self) -> u32 {
        let pinned = |state: &&PageState| **state == PageState::Pinned;
        self.room_of(
            self.pages.values().filter(pinned).count(),
            self.records.values().filter(pinned).count(),
        )
    }

    fn resolve_step_control(
        &mut self,
        step: &engine::fire::Step,
        ctrl: &mut StepControl,
        pre_fire: bool,
    ) -> Result<()> {
        for att in &step.attachments {
            let already_resolved = self.resolved_prologues.remove(&att.instance);
            if !already_resolved && self.guest.prologue_runs(att.instance) {
                self.guest
                    .fire_interpreted(att.instance, &[], Stage::Prologue)?;
            }
            if pre_fire {
                self.resolved_prologues.insert(att.instance);
            }
            if already_resolved {
                continue;
            }
            for rel_lane in 0..att.lanes as usize {
                let abs_lane = att.lane as usize + rel_lane;
                if abs_lane + 1 >= ctrl.qo_indptr.len() {
                    continue;
                }
                let start_row = ctrl.qo_indptr[abs_lane] as usize;
                let end_row = ctrl.qo_indptr[abs_lane + 1] as usize;
                let rows = end_row.saturating_sub(start_row);
                if rows == 0 {
                    continue;
                }
                if let Some(tokens) = self.guest.envelope_tokens(att.instance, rows, rel_lane)? {
                    ctrl.tokens[start_row..end_row].copy_from_slice(&tokens);
                }
            }
        }
        Ok(())
    }

    /// How this load's pool is laid ([`PoolShape`]).
    fn pool_shape(&self) -> PoolShape {
        let Some(trace) = &self.trace else {
            return PoolShape::of(0, 0);
        };
        PoolShape::of(
            crate::forward::page_bytes(trace, self.page_size),
            self.record_bytes,
        )
    }

    fn build_chunk_facts(&self, page_size: u32) -> ChunkFacts {
        let pool = self.pool_shape();
        let state_chunks = (self.target_capacity_pages / pool.pages_a_chunk).max(32);
        let total_chunks = 1u32.saturating_add(state_chunks);
        let shape = |id: u32, kind: SlotKind, slot_bytes: u64, slots_per_chunk: u32| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes,
            slots_per_chunk,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::State,
        };
        let kv = SlotKind::List {
            tokens: page_size,
            rate: 1,
            window: None,
        };
        let mut shapes = vec![shape(0, kv, pool.page_bytes, pool.pages_a_chunk)];
        if pool.record_bytes > 0 {
            let pieces = pool.record_pieces();
            let kind = SlotKind::Fixed { pieces };
            shapes.push(match pieces {
                1 => shape(1, kind, pool.record_bytes, pool.records_a_chunk()),
                _ => shape(1, kind, pool.chunk_bytes, 1),
            });
        }
        ChunkFacts {
            chunk_bytes: pool.chunk_bytes,
            total_chunks,
            segment_chunks: total_chunks,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes,
            record_bytes: pool.record_bytes,
            ..ChunkFacts::default()
        }
    }
}

/// How the pool is laid: kv pages and records in one run of chunks. It is
/// logical here (a page's rows lie in its slot's lanes and in
/// `kv_page_store`, a record's in `states`; no chunk is allocated), and the
/// room of both is counted in kv pages, as the runtime counts a budget.
#[derive(Clone, Copy, Debug)]
struct PoolShape {
    /// A kv page as the page store holds it ([`forward::page_bytes`]).
    page_bytes: u64,
    /// A record as `states` holds it ([`forward::record_bytes`]); 0 where
    /// the load carries no recurrent state.
    record_bytes: u64,
    /// At least 2 MiB, as a GPU's pool, so a guest's program over a large
    /// vocabulary (152K logits and more) fits its state room.
    chunk_bytes: u64,
    /// 1 where no record shares the chunks: the runtime counts a budget in
    /// whole chunks, so every page of the target is one a take reaches.
    /// Beside records as many as fill one, so a page and a record are
    /// counted at their own bytes.
    pages_a_chunk: u32,
}

impl PoolShape {
    fn of(page_bytes: u64, record_bytes: u64) -> PoolShape {
        let chunk_bytes = page_bytes.max(2 * 1024 * 1024);
        let pages_a_chunk = match (record_bytes, page_bytes) {
            (0, _) | (_, 0) => 1,
            _ => u32::try_from(chunk_bytes / page_bytes).unwrap_or(u32::MAX),
        };
        PoolShape {
            page_bytes,
            record_bytes,
            chunk_bytes,
            pages_a_chunk,
        }
    }

    /// The chunk-sized pieces a record is cut in where it fills more than
    /// one chunk, else 1.
    fn record_pieces(self) -> u32 {
        u32::try_from(self.record_bytes.div_ceil(self.chunk_bytes)).unwrap_or(u32::MAX)
    }

    fn records_a_chunk(self) -> u32 {
        u32::try_from(self.chunk_bytes / self.record_bytes.max(1))
            .unwrap_or(u32::MAX)
            .max(1)
    }

    fn record_chunks(self, records: u32) -> u32 {
        match self.record_pieces() {
            0 => 0,
            1 => records.div_ceil(self.records_a_chunk()),
            pieces => records.saturating_mul(pieces),
        }
    }

    /// The kv pages whose room a record takes.
    fn record_pages(self) -> u32 {
        match self.record_pieces() {
            0 => 0,
            1 => self.pages_a_chunk.div_ceil(self.records_a_chunk()),
            pieces => pieces.saturating_mul(self.pages_a_chunk),
        }
    }

    /// The kv pages that count the room of `lanes` sequences of `pages`
    /// pages, each with its records, in whole chunks.
    fn target(self, pages: u32, lanes: u32) -> u32 {
        (pages.saturating_mul(lanes))
            .div_ceil(self.pages_a_chunk)
            .saturating_add(
                self.record_chunks(lanes.saturating_mul(crate::forward::RECORDS_A_SEQUENCE)),
            )
            .saturating_mul(self.pages_a_chunk)
    }

    /// The kv pages that count what `bytes` hold, at least one.
    fn target_of(self, bytes: u64) -> u32 {
        let pages = match (self.record_bytes, self.page_bytes) {
            (0, 0) => bytes / self.chunk_bytes,
            (0, page) => bytes / page,
            _ => (bytes / self.chunk_bytes).saturating_mul(u64::from(self.pages_a_chunk)),
        };
        u32::try_from(pages.max(1)).unwrap_or(u32::MAX)
    }
}

/// The picture of lane `at` of `step`, where it has one, as lane `of`'s.
fn picture_of(
    step: &engine::fire::Step,
    at: usize,
    of: usize,
) -> impl Iterator<Item = engine::fire::StepMedia> {
    (step.media.iter())
        .filter(move |media| media.lane as usize == at)
        .cloned()
        .map(move |mut media| {
            media.lane = of as u32;
            media
        })
}

/// Whether `layer` is a recurrent state's, which a record holds and no page.
#[cfg(not(target_arch = "wasm32"))]
fn is_state(layer: &state::LayerLayout) -> bool {
    matches!(layer.kind, state::LayerKind::Recurrent { .. })
}

/// The recurrent states of `layout`, each number the `f32` this engine holds
/// it as, whatever its cache states it in.
#[cfg(not(target_arch = "wasm32"))]
fn states_of(layout: &state::ShardLayout) -> state::ShardLayout {
    let mut kept = layout.of_layers(is_state);
    for layer in &mut kept.layers {
        if let state::LayerKind::Recurrent { state_bytes } = &mut layer.kind
            && let state::ElementEncoding::Dense { dtype_bits } = &mut layer.encoding
        {
            *state_bytes = *state_bytes * 32 / u64::from((*dtype_bits).max(1));
            *dtype_bits = 32;
        }
    }
    kept
}

/// Each state of `kept`: its cache, and where its bytes lie, and how many.
#[cfg(not(target_arch = "wasm32"))]
fn laid(kept: &state::ShardLayout) -> impl Iterator<Item = (usize, usize, usize)> {
    let (offsets, _) = transport::reshard::shard_layer_offsets(kept);
    (offsets.into_iter()).map(|(layer, (from, of))| {
        let bytes = transport::reshard::layer_page_bytes(1, &of);
        (layer as usize, from, bytes)
    })
}

/// The state `bytes` holds, laid as `kept` lays it.
#[cfg(not(target_arch = "wasm32"))]
fn state_of(bytes: &[u8], kept: &state::ShardLayout) -> crate::forward::Carried {
    let mut state = crate::forward::Carried::new();
    for (layer, from, len) in laid(kept) {
        state.resize(state.len().max(layer + 1), Vec::new());
        let (held, _) = bytes[from..from + len].as_chunks::<4>();
        state[layer] = held.iter().map(|&v| f32::from_le_bytes(v)).collect();
    }
    state
}

fn select_readout(out: &crate::forward::Output, readout: &Readout) -> Option<LaneReadout> {
    if matches!(readout, Readout::None) {
        return None;
    }
    let values: Vec<f32> = match &out.values {
        Values::F32(v) => v.clone(),
        Values::I32(v) => v.iter().map(|&x| x as f32).collect(),
    };
    let width = out.width;
    if width == 0 || out.rows == 0 {
        return Some(LaneReadout {
            output: out.name.clone(),
            rows: 0,
            width: u32::try_from(width).unwrap_or(u32::MAX),
            values: Vec::new(),
            clips: Vec::new(),
        });
    }
    let selected_rows: Vec<usize> = match readout {
        Readout::Last => vec![out.rows - 1],
        Readout::Rows(idxs) => idxs
            .iter()
            .filter_map(|&idx| {
                let i = idx as usize;
                (i < out.rows).then_some(i)
            })
            .collect(),
        Readout::None => Vec::new(),
    };
    let mut picked = Vec::with_capacity(selected_rows.len() * width);
    for r in &selected_rows {
        let start = r * width;
        if start + width <= values.len() {
            picked.extend_from_slice(&values[start..start + width]);
        }
    }
    Some(LaneReadout {
        output: out.name.clone(),
        rows: u32::try_from(selected_rows.len()).unwrap_or(u32::MAX),
        width: u32::try_from(width).unwrap_or(u32::MAX),
        values: picked,
        clips: Vec::new(),
    })
}

fn output_to_le_bytes(out: &crate::forward::Output) -> Vec<u8> {
    match &out.values {
        Values::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Values::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// A stream unit's members' rows on each axis an output may lie on.
struct MemberRows {
    tokens: Vec<usize>,
    readouts: Vec<usize>,
    voxels: Vec<usize>,
}

/// A stream unit's outputs apart by member, by the row axis each output
/// declares (`axis_of` its name): its token rows, its readouts, a row a
/// lane, or its voxels; to the members that write it alone (`writes`, a
/// member and the output's name). An output that lies on none of them, or
/// whose rows are not its members' on its axis (a clip pooled), is not split;
/// it goes whole to the first member that writes it, so it is tapped and read
/// out once.
fn split_outputs(
    outs: Vec<crate::forward::Output>,
    axis_of: impl Fn(&str) -> Option<poem_ir::Dim>,
    writes: impl Fn(usize, &str) -> bool,
    rows: &MemberRows,
) -> Vec<Vec<crate::forward::Output>> {
    use poem_ir::Dim;
    let members = rows.tokens.len();
    let mut parts: Vec<Vec<crate::forward::Output>> = vec![Vec::new(); members.max(1)];
    for out in outs {
        let counts: Option<Vec<usize>> = match axis_of(&out.name) {
            Some(Dim::Tokens) => Some(rows.tokens.clone()),
            Some(Dim::TokensTimes(k)) => {
                Some(rows.tokens.iter().map(|&n| n * k as usize).collect())
            }
            Some(Dim::Readouts) => Some(rows.readouts.clone()),
            Some(Dim::Lanes | Dim::Capturing) => Some(vec![1; members]),
            Some(Dim::Voxels) => Some(rows.voxels.clone()),
            _ => None,
        };
        // (one no class states is every member's)
        let stated = (0..members).any(|member| writes(member, &out.name));
        let own = |member: usize| !stated || writes(member, &out.name);
        // (its writers' rows, or every member's, the others' unwritten)
        let written = counts.as_ref().map(|counts| {
            (counts.iter().enumerate())
                .map(|(member, &rows)| if own(member) { rows } else { 0 })
                .collect()
        });
        let counts = [written, counts].into_iter().flatten().find(|counts| {
            members > 1 && out.layers <= 1 && counts.iter().sum::<usize>() == out.rows
        });
        match counts {
            Some(counts) => {
                let mut from = 0;
                for (member, (part, rows)) in parts.iter_mut().zip(counts).enumerate() {
                    if !own(member) {
                        from += rows;
                        continue;
                    }
                    let span = from * out.width..(from + rows) * out.width;
                    part.push(crate::forward::Output {
                        name: out.name.clone(),
                        layers: out.layers,
                        rows,
                        width: out.width,
                        values: match &out.values {
                            Values::F32(v) => Values::F32(v[span].to_vec()),
                            Values::I32(v) => Values::I32(v[span].to_vec()),
                        },
                    });
                    from += rows;
                }
            }
            None => {
                let writer = (0..members).find(|&member| own(member)).unwrap_or(0);
                parts[writer].push(out);
            }
        }
    }
    parts
}

/// A step's stream units ([`CpuBackend::stream_unit`]): each lane that
/// feeds guest inputs, carries a clip or a picture, states a mask over its
/// group, or has rows whose positions are not their places in its kv (those past a picture), with
/// every lane of its attention group, and each lane's unit.
fn stream_units(
    step: &engine::fire::Step,
    control: &StepControl,
) -> (Vec<Vec<usize>>, Vec<Option<usize>>) {
    let lanes = &step.lanes;
    let apart = |at: usize| {
        let rows = control.qo_indptr[at] as usize..control.qo_indptr[at + 1] as usize;
        let stated = control.positions.get(rows).unwrap_or_default();
        !lanes[at].kv_less && (stated.iter().zip(lanes[at].kv.held..)).any(|(&p, slot)| p != slot)
    };
    let carries = |at: usize| {
        !lanes[at].inputs.is_empty()
            || (lanes[at].kv_less && lanes[at].mask.is_some())
            || step.voxels.iter().any(|v| v.lane as usize == at)
            || step.media.iter().any(|m| m.lane as usize == at)
            || apart(at)
    };
    let mut unit_of: Vec<Option<usize>> = vec![None; lanes.len()];
    let mut units: Vec<Vec<usize>> = Vec::new();
    for at in 0..lanes.len() {
        if unit_of[at].is_some() || !carries(at) {
            continue;
        }
        let members: Vec<usize> = match lanes[at].group {
            Some(group) => (0..lanes.len())
                .filter(|&other| lanes[other].group == Some(group))
                .collect(),
            None => vec![at],
        };
        for &member in &members {
            unit_of[member] = Some(units.len());
        }
        units.push(members);
    }
    (units, unit_of)
}

/// The mask `lane` states, over its group's rows where it keeps no state, or
/// the places of its cache each of its `rows` rows reads: those committed,
/// and of the rest the ones the mask admits.
fn masks_of(
    lane: &engine::fire::Lane,
    rows: usize,
) -> (
    Option<poem_exec::fire::LaneMask>,
    Option<poem_exec::fire::LaneMask>,
) {
    let Some(masking) = &lane.mask else {
        return (None, None);
    };
    if lane.kv_less {
        let rows = masking.masks().iter();
        let rows = rows
            .map(|mask| mask.admitted(0..mask.total).collect())
            .collect();
        return (Some(poem_exec::fire::LaneMask { rows }), None);
    }
    let folded = u64::from(lane.kv.folded.min(lane.kv.held));
    let places = |mask: &engine::Mask| {
        let buffered =
            (mask.admitted(0..mask.total)).map(|span| span.start + folded..span.end + folded);
        std::iter::once(0..folded).chain(buffered).collect()
    };
    let rows = match masking {
        engine::Masking::Extent(mask) => vec![places(mask); rows],
        engine::Masking::Rows(masks) => masks.iter().map(places).collect(),
    };
    (None, Some(poem_exec::fire::LaneMask { rows }))
}

fn eta_value(out: &crate::forward::Output) -> EtaValue {
    match &out.values {
        Values::F32(v) => EtaValue::F32(v.clone()),
        Values::I32(v) => EtaValue::I32(v.clone()),
    }
}

/// The rows of `out` a lane's program reads: those its readout names (a
/// text encoder's every row, read out), else its last.
fn read_out_eta_value(out: &crate::forward::Output, readout: &Readout) -> EtaValue {
    let w = out.width;
    let rows: Vec<usize> = match readout {
        Readout::Rows(rows) => rows
            .iter()
            .map(|&row| row as usize)
            .filter(|&row| row < out.rows)
            .collect(),
        Readout::Last | Readout::None => vec![out.rows.saturating_sub(1)],
    };
    fn pick<T: Copy>(values: &[T], w: usize, rows: &[usize]) -> Vec<T> {
        if w == 0 {
            return values.to_vec();
        }
        (rows.iter())
            .filter_map(|&row| values.get(row * w..(row + 1) * w))
            .flatten()
            .copied()
            .collect()
    }
    match &out.values {
        Values::F32(v) => EtaValue::F32(pick(v, w, &rows)),
        Values::I32(v) => EtaValue::I32(pick(v, w, &rows)),
    }
}

/// Whether a reading of `trace` reads patches of pictures.
fn reads_patches(trace: &Trace) -> bool {
    trace.values.iter().any(|decl| {
        matches!(&decl.ty, poem_ir::Ty::Tensor { shape, .. }
            if shape.first().and_then(|dim| dim.axis()) == Some(poem_ir::RowAxis::Patches))
    })
}

/// The doubling patch rungs to `top`, `top` the last.
fn patch_rungs(top: u32) -> Vec<u32> {
    std::iter::successors(Some(poem_compiler::PATCH_LATTICE_FLOOR), |r| {
        r.checked_mul(2)
    })
    .take_while(|&r| r < top)
    .chain(std::iter::once(top))
    .collect()
}

/// The axes the cpu engine compiles `trace` at under `budgets`: its token
/// budget; where one reads patches, their ceiling as stated, else the least
/// ([`fit_budgets`] states what fits); and, where a reading reads a voxel
/// axis, its voxel ladder, the
/// ceiling stated (`max_voxels`) or fitted to the room `host` leaves its
/// fires beside its lanes' sequences ([`poem_compiler::fit_voxels_by`], as
/// every engine that carves no device store of its own fits it), a fire
/// priced as this engine's forward holds it ([`forward::held_bytes`]).
///
/// # Errors
///
/// Where the ladder is left to the load and the host's room cannot be read.
pub fn compile_axes_of(
    trace: &Trace,
    budgets: &engine::load::Budgets,
    host: HostRoom,
) -> std::result::Result<poem_compiler::Budgets, String> {
    let max_lanes = budgets.max_lanes.max(1);
    let max_tokens = budgets.max_tokens.max(1);
    let mut b = poem_compiler::Budget {
        max_lanes,
        max_tokens,
        buckets: budgets.buckets.clone(),
        readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
        lane_readouts: poem_compiler::arena::lane_readouts(trace),
    };
    if b.buckets.is_empty() {
        b.buckets = rungs_to(max_tokens);
    }
    let mut axes = poem_compiler::Budgets::of(b);
    if reads_patches(trace) {
        let most = (budgets
            .max_patches
            .unwrap_or(poem_compiler::PATCH_LATTICE_FLOOR))
        .max(poem_compiler::PATCH_LATTICE_FLOOR);
        axes = axes.with_patches(poem_compiler::PatchLadder {
            max_patches: most,
            buckets: patch_rungs(most),
            max_images: (budgets.max_images)
                .unwrap_or(most / poem_compiler::PATCH_LATTICE_FLOOR)
                .max(1),
        });
    }
    let Some(ladder) =
        poem_compiler::VoxelLadder::of(trace, budgets.max_voxels, budgets.max_clips, max_lanes)
    else {
        return Ok(axes);
    };
    let axes = axes.with_voxels(ladder);
    if axes.max_voxels() > 0 {
        return Ok(axes);
    }
    let room = host.of(trace).map_err(|why| {
        format!(
            "the cpu engine fits `{}`'s voxel rows to the host's room, which it cannot read \
             ({why}); state `max_voxels`",
            trace.name
        )
    })?;
    // the lanes' sequences beside the fire, each at the full context
    let room = room.saturating_sub(
        crate::forward::sequence_bytes(trace, budgets.max_context, budgets.page_size)
            .saturating_mul(u64::from(max_lanes)),
    );
    let axes = poem_compiler::fit_voxels_by(
        trace,
        axes,
        &poem_compiler::DeviceProfile::default(),
        room,
        |compiled, at| {
            crate::forward::held_bytes(trace, compiled, at, budgets.max_context, budgets.page_size)
        },
    );
    tracing::info!(
        "the voxel rung derived: {} rows of the widest voxel value, {} clips a fire, fit {} \
         MiB of the host (its values held as f32) beside {max_tokens} tokens and {max_lanes} \
         lanes' sequences",
        axes.max_voxels(),
        axes.max_clips(),
        room >> 20
    );
    Ok(axes)
}

/// Where the cpu engine's fires find their room. The host is this engine's
/// device: a load may hold what the process has available (less the safety
/// floor), no more than `[engine.memory] budget_device` where stated, and
/// its fires the room that leaves past the weights, each element an `f32`
/// as this engine holds them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostRoom {
    /// `[engine.memory] budget_device`, the load's whole allowance.
    pub device: engine::load::Allowance,
    /// The weights are resident already, so what the host reports
    /// available no longer counts them.
    pub weights_held: bool,
}

impl HostRoom {
    /// The room of a load stated so, its weights resident already or not.
    ///
    /// # Errors
    ///
    /// A host tier stated (`[engine.memory] budget_host`): this engine's
    /// device is the host, and its budget is `budget_device`.
    pub fn stated(
        residency: &engine::Residency,
        weights_held: bool,
    ) -> std::result::Result<HostRoom, String> {
        engine::DeviceMemory::Hosts.host_tier(residency.host_kv_budget)?;
        Ok(HostRoom {
            device: residency.device,
            weights_held,
        })
    }

    /// The bytes `trace`'s fires may take.
    ///
    /// # Errors
    ///
    /// Where the host's available memory cannot be read.
    pub fn of(self, trace: &Trace) -> std::result::Result<u64, String> {
        let available = engine::host_memory::available()?
            .bytes()
            .saturating_sub(engine::SAFETY_FLOOR_BYTES);
        let weights: u64 = trace
            .params
            .iter()
            .map(|param| {
                let held = forward::by_weights(param.clone());
                held.shape.iter().product::<u64>().saturating_mul(4)
            })
            .sum();
        let resident = if self.weights_held { weights } else { 0 };
        Ok(self
            .device
            .ceiling(available.saturating_add(resident))
            .saturating_sub(weights))
    }
}

/// The doubling rungs to `top`, `top` the last.
fn rungs_to(top: u32) -> Vec<u32> {
    std::iter::successors(Some(1u32), |r| r.checked_mul(2))
        .take_while(|&r| r < top)
        .chain(std::iter::once(top.max(1)))
        .collect()
}

/// The voxel ceiling a load must hold for the input that asks the most of it.
struct LeastVoxels {
    /// Rows of the widest voxel value.
    rows: u32,
    input: String,
    /// The voxels of `input` a lane always brings: its exact count, or a tile.
    needs: u64,
}

/// The least voxel ceiling at which every input of `trace` that states an
/// exact count or a tile is read; `None` where none does, or where the model
/// draws nothing and serves its text without them.
///
/// # Errors
///
/// Where a ceiling is stated and holds less, by the input's name.
fn least_voxels(
    trace: &Trace,
    budgets: &engine::load::Budgets,
    host: HostRoom,
) -> std::result::Result<Option<LeastVoxels>, String> {
    let clips = budgets.max_clips.unwrap_or(1).max(1);
    if poem_compiler::VoxelLadder::of(trace, None, Some(clips), 1).is_none() {
        return Ok(None);
    }
    let mut rows = budgets.max_voxels.unwrap_or(1);
    let mut least = None;
    loop {
        let mut at = budgets.clone();
        (at.max_tokens, at.max_lanes, at.buckets) = (1, 1, vec![1]);
        at.max_voxels = Some(rows);
        let axes = compile_axes_of(trace, &at, host)?;
        // (a model no plan holds is refused by the fit, which says why)
        let Ok(compiled) =
            poem_compiler::compile_axes(trace, &axes, &poem_compiler::DeviceProfile::default())
        else {
            return Ok(None);
        };
        let past = (poem_exec::feeds::exact_past(trace, &compiled).into_iter())
            .chain(poem_exec::feeds::tiles_past(trace, &compiled))
            .max_by_key(|past| past.needs.div_ceil(past.holds.max(1)));
        let Some(past) = past else {
            return Ok(least);
        };
        // (the text a drawing program reads alone is its prompt, no answer)
        if !trace.facts.draws && poem_exec::feeds::serves_text(trace, &compiled) {
            tracing::warn!(
                "`{}` is not held to the {} voxels of input `{}`: it serves its text alone where \
                 they do not fit",
                trace.name,
                past.needs,
                past.input
            );
            return Ok(None);
        }
        if budgets.max_voxels.is_some() {
            return Err(format!(
                "the voxel rows stated for `{}` (`max_voxels`, {rows}) hold {} voxels of input \
                 `{}`, and a request always brings {}",
                trace.name, past.holds, past.input, past.needs
            ));
        }
        let more = u64::from(rows)
            .saturating_mul(past.needs)
            .div_ceil(past.holds.max(1));
        rows = u32::try_from(more).map_err(|_| {
            format!(
                "`{}` always reads {} voxels of input `{}`, more than a fire can count",
                trace.name, past.needs, past.input
            )
        })?;
        least = Some(LeastVoxels {
            rows,
            input: past.input,
            needs: past.needs,
        });
    }
}

/// The lanes one request of `trace` fires together: a lane for each of its
/// streams that keeps no sequence of its own (a prompt's rows, a clip's, its
/// sound's, which attend one another in one fire), over the reading of the
/// most of them, twice where a prompt goes beside its negative
/// ([`poem_ir::DefaultFire::lanes`], a pair where the program states no
/// default size). One where its lanes fire alone.
fn request_lanes(trace: &Trace, budgets: &engine::load::Budgets, host: HostRoom) -> u32 {
    let Some(streams) = trace.facts.declared("stream") else {
        return 1;
    };
    let mut at = budgets.clone();
    (at.max_tokens, at.max_lanes, at.buckets) = (1, 1, vec![1]);
    at.max_voxels = Some(budgets.max_voxels.unwrap_or(1));
    let read = compile_axes_of(trace, &at, host).and_then(|axes| metadata_at(trace, &at, &axes));
    // (a model no plan holds is refused by the fit, which says why)
    let Ok((classes, inputs, _)) = read else {
        return 1;
    };
    let mut requests = vec![poem_ir::Request::new(2, false)];
    for switch in trace.facts.switches.iter().filter(|s| s.name != "stream") {
        requests = (requests.iter())
            .flat_map(|request| {
                (switch.values.iter())
                    .map(move |value| request.clone().switched(&switch.name, value))
            })
            .collect();
    }
    let together = |request: &poem_ir::Request| {
        let beside = (streams.values.iter()).filter(|stream| {
            let word = trace
                .facts
                .word(&request.clone().switched("stream", stream));
            inputs.iter().any(|input| input.read_by(word))
                && (classes.of(word)).is_some_and(|class| !class.reads_kv && !class.reads_state)
        });
        beside.count()
    };
    let most = requests.iter().map(together).max().unwrap_or(1);
    if most < 2 {
        return 1;
    }
    let pair = trace.facts.default_fire.map_or(2, |fire| fire.lanes.max(1));
    u32::try_from(most).unwrap_or(u32::MAX).saturating_mul(pair)
}

/// `budgets` with the cpu engine's fire limits for `trace` fitted to the
/// room `host` leaves, as a device's are fitted to its own: the token top
/// is the widest rung (doubling, to the context) whose fire, held as this
/// engine's forward holds it ([`forward::held_bytes`]), fits with the lanes
/// one request fires together ([`request_lanes`]), a sequence at the full
/// context each, or the pass no guest cuts at the program's
/// default size ([`poem_ir::Facts::default_pass`]) where that is wider and
/// fits; the lanes the most (doubling, to the top)
/// whose sequences fit beside that fire, and a seat each; then the voxel
/// ceiling, where the trace reads voxels and none is stated
/// ([`compile_axes_of`]); and, before the lanes, the patches a fire's
/// pictures may hold where the trace reads any. A group fits once and
/// states them, so every
/// shard compiles at them.
///
/// # Errors
///
/// Where the host's room cannot be read, or holds no fire of one row, or of
/// the lanes one request fires together (and,
/// for a voxel model, its voxel ceiling as stated, else what its inputs
/// always read, else its least rung) beside one sequence, by name.
pub fn fit_budgets(
    trace: &Trace,
    budgets: &mut engine::load::Budgets,
    host: HostRoom,
) -> std::result::Result<(), String> {
    let room = host.of(trace).map_err(|why| {
        format!(
            "the cpu engine fits `{}`'s fires to the host's room, which it cannot read ({why})",
            trace.name
        )
    })?;
    // why the room is what it is: the host, and a memory cgroup capping it
    let told = engine::host_memory::available().map_or_else(|why| why, |host| host.to_string());
    let context = budgets.max_context.max(1);
    let sequence = crate::forward::sequence_bytes(trace, context, budgets.page_size);
    let profile = poem_compiler::DeviceProfile::default();
    let least = least_voxels(trace, budgets, host)?;
    let together = request_lanes(trace, budgets, host);
    // A fire of `tokens` rows and `lanes` lanes beside the lanes' sequences,
    // its voxels (where it reads them) at their stated ceiling, or the least
    // its inputs always read, or their floor.
    let price = |tokens: u32, lanes: u32, patches| -> std::result::Result<u64, String> {
        let mut at = budgets.clone();
        at.max_patches = patches;
        at.max_tokens = tokens;
        at.max_lanes = lanes;
        at.buckets = rungs_to(tokens);
        at.max_voxels = Some(budgets.max_voxels.unwrap_or_else(|| {
            let floor = budgets.max_clips.unwrap_or(lanes).max(1);
            least.as_ref().map_or(floor, |least| least.rows.max(floor))
        }));
        let axes = compile_axes_of(trace, &at, host)?;
        let compiled =
            poem_compiler::compile_axes(trace, &axes, &profile).map_err(|why| why.to_string())?;
        let held = crate::forward::held_bytes(trace, &compiled, &axes, context, budgets.page_size);
        Ok(held.saturating_add(sequence.saturating_mul(u64::from(lanes))))
    };
    let fits =
        |tokens, lanes, patches| price(tokens, lanes, patches).is_ok_and(|bytes| bytes <= room);
    let stated = budgets.max_patches;
    let whole = trace.facts.default_pass().filter(|&rows| rows > 0);
    let mut tops = rungs_to(context);
    tops.extend(whole);
    // (a lane a row at least)
    tops.push(together);
    tops.retain(|&tokens| tokens >= together);
    tops.sort_unstable();
    let tokens = (tops.iter().copied().rev())
        .find(|&tokens| fits(tokens, together, stated))
        .ok_or_else(|| {
            let takes = match price(tops[0], together, stated) {
                Ok(takes) => takes,
                // no plan of it at all: the room is not why
                Err(why) => {
                    return format!(
                        "the cpu engine plans no fire of `{}`, even of one row: {why}",
                        trace.name
                    );
                }
            };
            // a voxel model's least fire carries its voxels too: name them
            let voxels =
                poem_compiler::VoxelLadder::of(trace, budgets.max_voxels, budgets.max_clips, 1)
                    .map_or(String::new(), |ladder| match budgets.max_voxels {
                        Some(rows) => {
                            format!(" and its {rows} voxel rows as stated (`max_voxels`)")
                        }
                        None => match &least {
                            Some(least) => format!(
                                " and the {} voxels of input `{}` a request always brings",
                                least.needs, least.input
                            ),
                            None => {
                                format!(" and its least voxel rung ({} rows)", ladder.max_clips)
                            }
                        },
                    });
            let (fire, beside) = match together {
                1 => ("one row".to_string(), "one sequence".to_string()),
                n => (
                    format!("the {n} lanes one request fires together"),
                    format!("{n} sequences"),
                ),
            };
            format!(
                "the host's room ({} MiB past `{}`'s weights) holds no fire of {fire}{voxels} \
                 beside {beside} of {context} rows, which take {} MiB, {} of them the \
                 sequences' (the host: {told}); allow the engine \
                 more (`[engine.memory] budget_device`, a cgroup's limit) or state a shorter \
                 context",
                room >> 20,
                trace.name,
                takes >> 20,
                sequence.saturating_mul(u64::from(together)) >> 20
            )
        })?;
    // The patches a fire's pictures may hold, as every engine derives them
    // where none are stated, or the most of them that fit.
    let patches = stated.or_else(|| {
        if !reads_patches(trace) {
            return None;
        }
        let most = tokens.min(4096).max(trace.stated_patches().unwrap_or(0));
        let rungs = patch_rungs(most.max(poem_compiler::PATCH_LATTICE_FLOOR));
        (rungs.into_iter().rev()).find(|&patches| fits(tokens, together, Some(patches)))
    });
    let lanes = (rungs_to(tokens).into_iter().rev())
        .take_while(|&lanes| lanes > together)
        .find(|&lanes| fits(tokens, lanes, patches))
        .unwrap_or(together);
    if let Some(rows) = whole.filter(|&rows| rows > tokens) {
        tracing::warn!(
            "`{}` at its default size fires {rows} rows, and the host's room ({} MiB past its \
             weights) holds {tokens}: a longer request is refused",
            trace.name,
            room >> 20
        );
    }
    budgets.max_tokens = tokens;
    budgets.max_lanes = lanes;
    budgets.max_patches = patches;
    budgets.buckets = rungs_to(tokens);
    budgets.slots = lanes;
    tracing::info!(
        "the cpu engine's fires fit {} MiB of the host: {tokens} tokens, {lanes} lanes, a \
         sequence of {context} rows a lane (the host: {told})",
        room >> 20
    );
    if let Some(ladder) = compile_axes_of(trace, budgets, host)?.voxels {
        // (priced above, so it fits where the ladder's rung falls short of it)
        let least = least.map_or(0, |least| least.rows);
        budgets.max_voxels = Some(ladder.max_voxels.max(least));
        budgets.max_clips = Some(ladder.max_clips);
    }
    Ok(())
}

/// Compiles whole-model `LaneClasses` and guest `InputDecl`s for `trace` under `budgets`.
///
/// # Errors
///
/// The compiler's refusal of the model under this engine's budgets, by
/// name: a model served with no lanes would answer every reading as empty.
pub fn compile_trace_metadata(
    trace: &Trace,
    budgets: &engine::load::Budgets,
) -> std::result::Result<(poem_ir::LaneClasses, Vec<poem_ir::InputDecl>), String> {
    metadata_at(
        trace,
        budgets,
        &compile_axes_of(trace, budgets, HostRoom::default())?,
    )
    .map(|(classes, inputs, _)| (classes, inputs))
}

fn metadata_at(
    trace: &Trace,
    budgets: &engine::load::Budgets,
    axes: &poem_compiler::Budgets,
) -> std::result::Result<
    (
        poem_ir::LaneClasses,
        Vec<poem_ir::InputDecl>,
        poem_exec::feeds::Feeds,
    ),
    String,
> {
    let compiled =
        poem_compiler::compile_axes(trace, axes, &poem_compiler::DeviceProfile::default())
            .map_err(|why| format!("the cpu engine does not compile `{}`: {why}", trace.name))?;
    let exports = poem_exec::feeds::class_outputs(
        trace,
        &compiled,
        budgets.max_context.max(budgets.page_size.max(1)),
        budgets.page_size.max(1),
    )
    .map_err(|why| format!("the cpu engine reads no outputs of `{}`: {why}", trace.name))?;
    let classes = poem_exec::feeds::lane_classes(trace, &compiled, &exports);
    let feeds = poem_exec::feeds::Feeds::of(trace, &compiled);
    let inputs = feeds.decls(trace, &compiled);
    Ok((classes, inputs, feeds))
}

impl Backend for CpuBackend {
    fn kind(&self) -> &str {
        "cpu"
    }

    fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        plan.handshake
            .verify(&engine::wire::ShardHandshake::default())?;
        // The host reads a weight at the values its storage holds, never
        // rounded to an f16 product's dtype first: its f16 products read f16
        // weights only.
        plan.request.residency.adapters.refuse("cpu")?;
        engine::load::refuse_unserved_products(
            "cpu",
            &plan.request.trace,
            engine::load::f16_reads_f16,
        )?;
        #[cfg(not(target_arch = "wasm32"))]
        if self.mesh.is_none() && !plan.comm.channels.is_empty() {
            let mesh =
                MeshComm::from_comm_config(plan.coord, &plan.comm, self.auth_token.as_deref())
                    .map_err(Error::Load)?;
            self.mesh = Some(mesh);
        }
        let host = HostRoom::stated(&plan.request.residency, true).map_err(Error::Load)?;
        let page_size = plan.request.budgets.page_size.max(1);
        let max_context = plan.request.budgets.max_context.max(page_size);
        let max_lanes = plan.request.budgets.max_lanes.max(1);
        let max_tokens = plan.request.budgets.max_tokens.max(1);
        let trace_name = plan.request.trace.name.clone();

        let mut weight_bytes = 0u64;
        if self.weights.is_none() {
            match &plan.request.checkpoint {
                Checkpoint::Path(path) => {
                    let (wfn, bytes) = self.artifact_weights(path, &plan)?;
                    self.weights = Some(wfn);
                    weight_bytes = bytes;
                }
                Checkpoint::Remote {
                    local_path,
                    stream_addr,
                    model_tag,
                } => {
                    let (wfn, bytes) = if local_path.is_file() {
                        self.artifact_weights(local_path, &plan)?
                    } else {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let cache_dir = std::env::temp_dir().join("pie-blob-cache");
                            let params = plan
                                .request
                                .trace
                                .params
                                .iter()
                                .map(|p| checkpoint::stream::ParamSliceRequest {
                                    name: p.name.clone(),
                                    block_group: 1,
                                    cut: match &p.shard {
                                        poem_ir::Split::Cut {
                                            axis,
                                            segments,
                                            heads,
                                        } => Some(checkpoint::stream::ParamCut {
                                            axis: *axis,
                                            segments: segments.clone(),
                                            heads: heads.clone(),
                                        }),
                                        _ => None,
                                    },
                                })
                                .collect();
                            let req = checkpoint::stream::RankSliceRequest {
                                model_tag: model_tag.clone(),
                                tp_rank: plan.coord.tp_rank,
                                tp_world: plan.coord.tp_size.max(1),
                                params,
                                have_key: None,
                                auth_token: self.auth_token.clone(),
                            };
                            let mat = checkpoint::stream::fetch_rank_slices_to_cache(
                                stream_addr,
                                &req,
                                &cache_dir,
                                checkpoint::stream::DEFAULT_BLOB_CACHE_BYTES,
                            )
                            .map_err(|e| Error::Load(format!("remote weight slice stream: {e}")))?;
                            weights_of_slices(&mat.path, &plan.request.trace)?
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            let _ = (stream_addr, model_tag);
                            return Err(Error::Load(
                                "remote weight streaming is unavailable on wasm32".into(),
                            ));
                        }
                    };
                    self.weights = Some(wfn);
                    weight_bytes = bytes;
                }
                Checkpoint::None => {
                    self.weights = Some(deterministic_weights(1));
                }
            }
        }

        self.page_size = page_size;
        self.max_context = max_context;
        self.max_fire_tokens = max_tokens;
        // Build shared template Forward once at Open time so every slot forks Arc weights in O(1).
        let template = self
            .build_forward(plan.request.trace.clone())
            .map_err(|e| Error::Load(e.to_string()))?;
        self.template_forward = Some(template);

        let axes = compile_axes_of(&plan.request.trace, &plan.request.budgets, host)
            .map_err(Error::Load)?;
        let (classes, inputs, feeds) =
            metadata_at(&plan.request.trace, &plan.request.budgets, &axes).map_err(Error::Load)?;
        self.input_decls = inputs.clone();
        // (an input no reading takes is none of them)
        self.input_ids = feeds.inputs.iter().map(|(seat, _)| seat.id).collect();
        self.input_ids.sort_unstable();
        self.input_ids.dedup();
        self.lane_classes = classes.clone();
        self.feeds = feeds;
        let facts = plan.request.trace.facts.clone();
        let owns_eta = plan.coord.owns_eta();

        let shard_layout = Some(engine::wire::shard_layout_from_trace(
            &plan.request.trace,
            plan.coord,
            page_size,
        ));

        self.record_bytes = crate::forward::record_bytes(&plan.request.trace);
        self.trace = Some(plan.request.trace);
        self.shard_layout = shard_layout.clone();
        // the sequences its lanes were fitted beside, each at the full context
        self.target_capacity_pages = self
            .pool_shape()
            .target(max_context.div_ceil(page_size), max_lanes.max(1));
        self.owns_eta = owns_eta;
        self.pp_stage = plan.coord.pp_stage;
        self.bulk_output_ports.clear();
        if let Some(ga) = &plan.global_analysis {
            for port in &ga.ports {
                if port.kind == poem_ir::PortKind::BulkOutput
                    && port.producer_stage == Some(plan.coord.pp_stage)
                {
                    self.bulk_output_ports.insert(port.name.clone(), port.id);
                }
            }
        }
        self.slots.clear();
        self.slot_pages.clear();
        self.kv_page_store.clear();
        self.states.clear();
        self.wave_controls.clear();
        self.resolved_prologues.clear();

        self.emit(ShardEvent::CapacityChanged {
            target_capacity_pages: self.target_capacity_pages,
            guest_chunks: 0,
            guest_open: 0,
            refused_at: None,
            pinned_pages: 0,
            max_fire_tokens: self.max_fire_tokens,
            pressure: 0.0,
            host_room: None,
        });

        let chunks = self.build_chunk_facts(page_size);
        let device = DeviceFacts {
            backend: "cpu".into(),
            // Its pages are this load's own, apart from the host tier's slots.
            domain: MemoryDomain::Device {
                ordinal: 0,
                reach: engine::DeviceReach::HostShared,
            },
            sms: 1,
            unified_memory: true,
            fp8_native: false,
            native_mxfp4_moe: false,
            storage_alignment: 64,
            storage_max_tile_bytes: u64::MAX,
            codegen_backend: None,
            library_forms: LibraryForms::ALL,
        };
        let step_facts = engine::StepFacts::of(
            &chunks,
            max_lanes,
            max_tokens,
            0,
            engine::Attachments::served(false, !inputs.is_empty(), false),
        );
        let steps = StatedSteps {
            shapes: engine::StepShapes::of(&plan.request.steps, &step_facts),
            eager: Vec::new(),
        };
        let frames_in_flight = u32::from(plan.request.frames_in_flight.max(1));

        let caps = Capabilities {
            device: device.clone(),
            pools: PoolFacts::default(),
            chunks,
            limits: FireLimits {
                max_lanes,
                max_tokens,
                max_page_refs: max_context.div_ceil(page_size).max(1) * max_lanes,
                max_context,
                prefill_rows: 0,
                beside_rows: 0,
                prefill_lanes: 0,
                max_readouts: 0,
                max_plane_readouts: 0,
                replayed_rows: 0,
                dispatch_depth: frames_in_flight,
                max_images: axes.max_images(),
                max_patch_rows: axes.max_patches(),
                max_clips: axes.max_clips(),
                mask_bits: 0,
            },
            ports: PortMask::DECODE_ENVELOPE,
            geometry: GeometryClass::DecodeEnvelope,
            kv_handle: None,
            media_encode: false,
            rs_verbs: false,
            windowed_state: false,
            rs_snapshots: 0,
            picture_row_cuts: false,
            picture_ceilings: true,
            bidirectional_attention: false,
            adapter_attachments: false,
            has_lora: false,
            has_attn_page_mask: false,
            facts,
            inputs,
            classes,
            guest_cost: GuestCost::default(),
            frames_in_flight,
            mixed_lanes: MixedLanes::default(),
            host_ops: HostOps::default(),
            ring_cells: None,
            steps,
            pages_per_lane: false,
            hold_for_arrivals: false,
        };

        Ok(ShardFacts {
            kind: "cpu".into(),
            page_size,
            loaded: Loaded {
                facts: LoadFacts {
                    trace_name,
                    weight_bytes,
                    ..LoadFacts::default()
                },
                caps,
            },
            device_facts: Some(device),
            readout_facts: ReadoutFacts::default(),
            fire_ceiling: Some(FireCeiling {
                lanes: max_lanes,
                tokens: max_tokens,
                page_size: Some(page_size),
                context: Default::default(),
            }),
            tap_groups: Some(vec![vec![(0, u64::from(page_size) * 4)]]),
            cover_fingerprint: None,
            kernel_consensus_digest: None,
            committed_covers: Vec::new(),
            skips_measuring: true,
            measured_at_load: Vec::new(),
            asynchronous: false,
            disk_kv_tier: false,
            supports_programs: owns_eta,
            supports_channels: owns_eta,
            channel_hold_policy: if owns_eta {
                engine::wire::ChannelHoldPolicy::All
            } else {
                engine::wire::ChannelHoldPolicy::None
            },
            supports_peers: true,
            supports_taps: true,
            supports_vm_memory: true,
            vm_packs_records: false,
            vm_swap_pages: 0,
            vm_host_chunks: 0,
            vm_disk_chunks: 0,
            shard_layout,
        })
    }

    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let saved_pages = self.pages.clone();
        let saved_records = self.records.clone();
        let saved_states = self.states.clone();
        let res = self.apply_inner(mutations);
        if res.is_err() {
            self.pages = saved_pages;
            self.records = saved_records;
            self.states = saved_states;
        }
        res
    }

    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let res = self.fire_inner(packet);
        // Never leave sticky prologue markers behind if fire() failed mid-step.
        self.resolved_prologues.clear();
        res
    }

    fn drain_events(&mut self) -> Vec<ShardEvent> {
        std::mem::take(&mut self.events)
    }

    fn set_event_sink(&mut self, sink: EventSink) {
        self.sink = Some(sink);
    }

    fn live(&self) -> engine::live::Live {
        self.guest.live()
    }
}

impl CpuBackend {
    fn apply_inner(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let mut results = Vec::with_capacity(mutations.len());
        for m in mutations {
            let res = match m {
                ShardMutation::AllocPages {
                    kind: PageKind::Record,
                    pages,
                } => {
                    for id in pages {
                        self.records.insert(id, PageState::Pinned);
                        self.states.remove(&id);
                    }
                    ApplyResult::Unit
                }
                ShardMutation::AllocPages { kind, pages } => {
                    for p in pages {
                        self.pages.insert((kind, p), PageState::Pinned);
                    }
                    ApplyResult::Unit
                }
                ShardMutation::ClonePages {
                    kind: PageKind::Record,
                    pairs,
                } => {
                    for (src, dst) in pairs {
                        if !self.records.contains_key(&src) {
                            return Err(Error::Invalid(format!("unknown source record {src}")));
                        }
                        self.records.insert(dst, PageState::Pinned);
                        match self.states.get(&src).cloned() {
                            Some(state) => self.states.insert(dst, state),
                            None => self.states.remove(&dst),
                        };
                    }
                    ApplyResult::Unit
                }
                ShardMutation::ClonePages { kind, pairs } => {
                    for (src, dst) in pairs {
                        if !self.pages.contains_key(&(kind, src)) {
                            return Err(Error::Invalid(format!(
                                "ClonePages({kind:?}, {src} -> {dst}): unknown source page"
                            )));
                        }
                        self.pages.insert((kind, dst), PageState::Pinned);
                        if kind == PageKind::Kv {
                            self.copy_kv_page(src, dst);
                        }
                    }
                    ApplyResult::Unit
                }
                ShardMutation::UnpinPages {
                    kind: PageKind::Record,
                    pages,
                    mode,
                } => {
                    for id in pages {
                        if let Some(state) = self.records.get_mut(&id) {
                            *state = PageState::Unpinned(mode);
                        }
                    }
                    self.reclaim_droppable_if_over_budget();
                    ApplyResult::Unit
                }
                ShardMutation::UnpinPages { kind, pages, mode } => {
                    for p in pages {
                        if let Some(state) = self.pages.get_mut(&(kind, p)) {
                            *state = PageState::Unpinned(mode);
                        }
                    }
                    self.reclaim_droppable_if_over_budget();
                    ApplyResult::Unit
                }
                ShardMutation::PinPages {
                    kind: PageKind::Record,
                    pages,
                } => {
                    if pages.iter().any(|id| !self.records.contains_key(id)) {
                        return Err(Error::Exhausted {
                            resource: "state_slots",
                            wanted: 1,
                            available: 0,
                        });
                    }
                    for id in pages {
                        self.records.insert(id, PageState::Pinned);
                    }
                    ApplyResult::Unit
                }
                ShardMutation::PinPages { kind, pages } => {
                    if pages.iter().any(|&p| !self.pages.contains_key(&(kind, p))) {
                        return Err(Error::Exhausted {
                            resource: "kv_pages",
                            wanted: 1,
                            available: 0,
                        });
                    }
                    for p in pages {
                        self.pages.insert((kind, p), PageState::Pinned);
                    }
                    ApplyResult::Unit
                }
                ShardMutation::FreePages {
                    kind: PageKind::Record,
                    pages,
                } => {
                    for id in pages {
                        self.records.remove(&id);
                        self.states.remove(&id);
                    }
                    ApplyResult::Unit
                }
                ShardMutation::FreePages { kind, pages } => {
                    for p in pages {
                        self.pages.remove(&(kind, p));
                        if kind == PageKind::Kv {
                            self.kv_page_store.remove(&p);
                        }
                    }
                    ApplyResult::Unit
                }
                ShardMutation::EnsureFireTokens(min_tokens) => {
                    self.max_fire_tokens = self.max_fire_tokens.max(min_tokens);
                    ApplyResult::U32(self.max_fire_tokens)
                }
                // No weight cache of its own: nothing lent.
                ShardMutation::CapWeightLoan(_) => ApplyResult::U64(0),
                ShardMutation::BackMore { .. } => ApplyResult::Unit,
                ShardMutation::UpdateBudget {
                    device_bytes,
                    yield_ratio,
                } => {
                    if let Some(bytes) = device_bytes {
                        self.target_capacity_pages = self.pool_shape().target_of(bytes);
                    }
                    self.reclaim_droppable_if_over_budget();
                    let pinned = self.pinned_page_count();
                    self.emit(ShardEvent::CapacityChanged {
                        target_capacity_pages: self.target_capacity_pages,
                        guest_chunks: 0,
                        guest_open: 0,
                        refused_at: None,
                        pinned_pages: pinned,
                        max_fire_tokens: self.max_fire_tokens,
                        pressure: yield_ratio.clamp(0.0, 1.0),
                        host_room: None,
                    });
                    ApplyResult::Unit
                }
                ShardMutation::RegisterProgram { reg, prewarm_only } if self.owns_eta => {
                    if prewarm_only {
                        self.guest.prewarm(&[reg])?;
                        ApplyResult::Unit
                    } else {
                        ApplyResult::ProgramRegistered {
                            id: self.guest.register(&reg)?,
                            fire_facts: FireFacts::default(),
                        }
                    }
                }
                ShardMutation::CloseProgram(id) if self.owns_eta => {
                    self.guest.close_program(id)?;
                    ApplyResult::Unit
                }
                ShardMutation::BindInstance(b) if self.owns_eta => {
                    ApplyResult::BoundInstance(self.guest.bind(&b)?)
                }
                ShardMutation::CloseInstance(id) if self.owns_eta => {
                    ApplyResult::U64(self.guest.close_instance(id)?)
                }
                ShardMutation::OpenChannel(reg) if self.owns_eta => {
                    ApplyResult::RegisteredChannel(self.guest.open_channel(&reg)?)
                }
                ShardMutation::CloseChannel(id) if self.owns_eta => {
                    self.guest.close_channel(id)?;
                    ApplyResult::Unit
                }
                ShardMutation::PublishChannel {
                    instance,
                    channel,
                    cell,
                } if self.owns_eta => {
                    ApplyResult::Bool(self.guest.publish(instance, channel, &cell)?)
                }
                ShardMutation::TakeChannel { instance, channel } if self.owns_eta => {
                    ApplyResult::OptBytes(self.guest.take(instance, channel)?)
                }
                ShardMutation::ResolveStepControl { step, mut control } if self.owns_eta => {
                    self.resolve_step_control(&step, &mut control, true)?;
                    ApplyResult::StepControl(Box::new(control))
                }
                ShardMutation::ResolveStepControl { control, .. } => {
                    ApplyResult::StepControl(Box::new(control))
                }
                ShardMutation::ExportKvToPool {
                    pool_addr,
                    logical_keys,
                    pages,
                    record,
                } => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let layout = self.shard_layout.clone().ok_or_else(|| {
                            Error::Invalid(
                                "ExportKvToPool before Open (missing shard_layout)".into(),
                            )
                        })?;
                        self.moves_whole("export_kv_to_pool", record)?;
                        let paged = layout.of_layers(|layer| !is_state(layer));
                        if logical_keys.len() != pages.len() {
                            return Err(Error::Invalid(format!(
                                "ExportKvToPool: {} keys != {} pages",
                                logical_keys.len(),
                                pages.len()
                            )));
                        }
                        let (_, page_bytes) = transport::reshard::shard_layer_offsets(&paged);
                        let mut data = Vec::with_capacity(page_bytes * pages.len());
                        for &p in &pages {
                            let bytes = self.kv_page_store.get(&p).ok_or_else(|| {
                                Error::Invalid(format!(
                                    "CpuBackend ExportKvToPool: page {p} not present in shard KV store"
                                ))
                            })?;
                            let bytes = bytes.to_bytes(self.page_size, &paged);
                            if bytes.len() != page_bytes {
                                return Err(Error::Invalid(format!(
                                    "CpuBackend ExportKvToPool: page {p} has {} B, expected {page_bytes} B",
                                    bytes.len()
                                )));
                            }
                            data.extend_from_slice(&bytes);
                        }
                        let mut transferred = transport::reshard::push_shard_to_pool_sync(
                            &pool_addr,
                            &paged,
                            &logical_keys,
                            data,
                        )
                        .map_err(Error::Device)?;
                        let key = transport::reshard::record_key(&logical_keys);
                        if let Some((record, key)) = record.zip(key) {
                            let kept = states_of(&layout);
                            let held = self.state_bytes(record, &kept)?;
                            transferred += transport::reshard::push_shard_to_pool_sync(
                                &pool_addr,
                                &kept,
                                &[key],
                                held,
                            )
                            .map_err(Error::Device)?;
                        }
                        ApplyResult::KvExported {
                            bytes_transferred: transferred,
                            layout: Box::new(layout),
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        let _ = (pool_addr, logical_keys, pages, record);
                        return Err(Error::unsupported("cpu", "export_kv_to_pool"));
                    }
                }
                ShardMutation::ImportKvFromPool {
                    pool_addr,
                    src_layouts,
                    logical_keys,
                    local_pages,
                    record,
                } => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let layout = self.shard_layout.clone().ok_or_else(|| {
                            Error::Invalid(
                                "ImportKvFromPool before Open (missing shard_layout)".into(),
                            )
                        })?;
                        self.moves_whole("import_kv_from_pool", record)?;
                        let paged = layout.of_layers(|layer| !is_state(layer));
                        let sources = |of: &dyn Fn(&state::ShardLayout) -> state::ShardLayout| {
                            src_layouts.iter().map(of).collect::<Vec<_>>()
                        };
                        if logical_keys.len() != local_pages.len() {
                            return Err(Error::Invalid(format!(
                                "ImportKvFromPool: {} keys != {} local_pages",
                                logical_keys.len(),
                                local_pages.len()
                            )));
                        }
                        let (_, page_bytes) = transport::reshard::shard_layer_offsets(&paged);
                        let (buf, mut transferred) =
                            transport::reshard::fetch_resharded_from_pool_sync(
                                &pool_addr,
                                &sources(&|src| src.of_layers(|layer| !is_state(layer))),
                                &paged,
                                &logical_keys,
                            )
                            .map_err(Error::Device)?;
                        if buf.len() != page_bytes * local_pages.len() {
                            return Err(Error::Invalid(format!(
                                "CpuBackend ImportKvFromPool: resharded {} B != expected {} B",
                                buf.len(),
                                page_bytes * local_pages.len()
                            )));
                        }
                        for (idx, &page_id) in local_pages.iter().enumerate() {
                            self.kv_page_store.insert(
                                page_id,
                                crate::forward::Page::from_bytes(
                                    self.page_size,
                                    &paged,
                                    &buf[idx * page_bytes..(idx + 1) * page_bytes],
                                ),
                            );
                        }
                        let key = transport::reshard::record_key(&logical_keys);
                        if let Some((record, key)) = record.zip(key) {
                            let kept = states_of(&layout);
                            let (held, moved) = transport::reshard::fetch_resharded_from_pool_sync(
                                &pool_addr,
                                &sources(&states_of),
                                &kept,
                                &[key],
                            )
                            .map_err(Error::Device)?;
                            transferred += moved;
                            self.states.insert(record, Arc::new(state_of(&held, &kept)));
                        }
                        ApplyResult::KvImported {
                            bytes_transferred: transferred,
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        let _ = (pool_addr, src_layouts, logical_keys, local_pages, record);
                        return Err(Error::unsupported("cpu", "import_kv_from_pool"));
                    }
                }
                _ => return Err(Error::unsupported("cpu", "apply_mutation")),
            };
            results.push(res);
        }
        Ok(ApplyAck { results })
    }

    /// Refuses to move a sequence that keeps more than what is moved: a
    /// pool, which the layout it moves in does not state, or a recurrent
    /// state, which no page holds, where its `record` is not named.
    #[cfg(not(target_arch = "wasm32"))]
    fn moves_whole(&self, what: &'static str, record: Option<u32>) -> Result<()> {
        if (self.trace.as_ref()).is_some_and(crate::forward::keeps_pools) {
            return Err(Error::unsupported("cpu, over a pool,", what));
        }
        match (self.pool_shape().record_bytes > 0, record) {
            (true, None) => Err(Error::Invalid(format!(
                "{what}: a sequence of this load keeps a recurrent state no page holds, and its \
                 record is not named"
            ))),
            (false, Some(record)) => Err(Error::Invalid(format!(
                "{what}: a sequence of this load keeps no record, and {record} is named"
            ))),
            _ => Ok(()),
        }
    }

    /// The state `record` holds, as `kept` ([`states_of`]) lays it.
    #[cfg(not(target_arch = "wasm32"))]
    fn state_bytes(&self, record: u32, kept: &state::ShardLayout) -> Result<Vec<u8>> {
        let state = (self.states.get(&record))
            .ok_or_else(|| Error::Invalid(format!("record {record} holds no state to move")))?;
        let mut out = Vec::new();
        for (layer, from, bytes) in laid(kept) {
            let held = state.get(layer).map_or(&[][..], Vec::as_slice);
            if held.len() * 4 != bytes {
                return Err(Error::Invalid(format!(
                    "record {record} holds {} numbers of cache {layer}, whose state is {}",
                    held.len(),
                    bytes / 4
                )));
            }
            debug_assert_eq!(out.len(), from);
            out.extend(held.iter().flat_map(|v| v.to_le_bytes()));
        }
        Ok(out)
    }

    /// Runs `run` over the recurrent state `lane`'s record holds, and leaves
    /// there what it makes of it: the state of `run` where the record is
    /// written in place, a copy of it where the lane writes a record of its
    /// own (`cow`, a fork's), none before a sequence's first fire. A fire
    /// that fails leaves a record written in place without a state, and the
    /// next that reads it is refused.
    fn over_state<T>(
        &mut self,
        lane: Option<&engine::fire::Lane>,
        run: impl FnOnce(&mut Self, &mut crate::forward::Carried) -> Result<T>,
    ) -> Result<T> {
        use engine::fire::{LaneRecord, RsReset};
        let stated = match lane {
            Some(lane) if self.pool_shape().record_bytes > 0 => match &lane.record {
                LaneRecord::Pieces(pieces) => Some((lane, pieces)),
                LaneRecord::Null => None,
                LaneRecord::Unstated => {
                    let class = self.lane_classes.of(lane.word);
                    if class.is_some_and(|class| class.reads_state) {
                        return Err(Error::Invalid(format!(
                            "the lane in slot {} reads a recurrent state and states no record",
                            lane.slot
                        )));
                    }
                    None
                }
            },
            _ => None,
        };
        let Some((lane, pieces)) = stated else {
            return run(self, &mut Vec::new());
        };
        let [(_, refs)] = pieces.as_slice() else {
            return Err(Error::Invalid("a lane's record is one shape here".into()));
        };
        let &[[from, to]] = refs.as_slice() else {
            return Err(Error::Invalid("a lane's record is named whole here".into()));
        };
        let starts = match lane.rs_reset {
            RsReset::Fresh => true,
            RsReset::Held => false,
            RsReset::Inferred => !lane.kv_less && lane.kv.held == 0,
        };
        let mut carried = if starts {
            Vec::new()
        } else {
            let held = if from == to {
                self.states.remove(&from)
            } else {
                self.states.get(&from).cloned()
            };
            Arc::unwrap_or_clone(held.ok_or_else(|| {
                Error::Invalid(format!(
                    "the lane in slot {} goes on from record {from}, which holds no state",
                    lane.slot
                ))
            })?)
        };
        let made = run(self, &mut carried)?;
        self.states.insert(to, Arc::new(carried));
        Ok(made)
    }

    /// Lays page `src`'s rows in page `dst`.
    fn copy_kv_page(&mut self, src: u32, dst: u32) {
        if let Some(data) = self.kv_page_store.get(&src).cloned() {
            self.kv_page_store.insert(dst, data);
            // A slot that held `dst` before reads it again.
            self.slot_pages.retain(|_, held| !held.contains(&dst));
        }
    }

    /// Runs `run` on `lane`'s slot forward, its kv the lane's pages as the
    /// fire states them: a fresh sequence's reset, a prefix of pages this
    /// engine holds hydrated where the slot's forward does not hold them, and
    /// the pages its `rows` from `start_pos` write exported after. It goes on
    /// from the recurrent state `carried`, which it leaves as `run` does.
    fn on_slot<T>(
        &mut self,
        lane: &engine::fire::Lane,
        start_pos: u32,
        rows: usize,
        carried: &mut crate::forward::Carried,
        run: impl FnOnce(&mut Forward) -> std::result::Result<T, String>,
    ) -> Result<T> {
        // Fresh sequence starting at position 0 resets the slot's Forward KV state in place
        // (retaining Arc-shared weights with zero re-allocation).
        if start_pos == 0 && lane.kv.held == 0 {
            if let Some(fwd) = self.slots.get_mut(&lane.slot) {
                fwd.reset_state();
            }
            self.slot_pages.remove(&lane.slot);
        }

        let lane_pages: &[u32] = lane
            .tables
            .first()
            .map(|(_, ids)| ids.as_slice())
            .unwrap_or(&[]);
        // every page holding a row before `start_pos`, the one it starts in among them
        let prefix_pages = start_pos.div_ceil(self.page_size.max(1)) as usize;
        let needs_hydrate = start_pos > 0
            && !lane_pages.is_empty()
            && prefix_pages <= lane_pages.len()
            && self.slot_pages.get(&lane.slot).is_none_or(|loaded| {
                loaded.len() < prefix_pages || loaded[..prefix_pages] != lane_pages[..prefix_pages]
            });
        if needs_hydrate {
            let all_present = lane_pages[..prefix_pages]
                .iter()
                .all(|p| self.kv_page_store.contains_key(p));
            if all_present {
                let page_size = self.page_size;
                let held: Vec<crate::forward::Page> = (0..prefix_pages)
                    .map(|at| self.kv_page_store[&lane_pages[at]].clone())
                    .collect();
                let fwd = self.ensure_slot(lane.slot)?;
                fwd.reset_state();
                for (at, page) in held.iter().enumerate() {
                    fwd.lay_page(at, page_size, page);
                }
                self.slot_pages
                    .insert(lane.slot, lane_pages[..prefix_pages].to_vec());
            }
        }

        let page_size = self.page_size.max(1);
        let fwd = self.ensure_slot(lane.slot)?;
        fwd.put_state(std::mem::take(carried));
        let made = run(fwd);
        *carried = fwd.take_state();
        let made = made.map_err(Error::Device)?;
        if !lane_pages.is_empty() {
            let end_pos = start_pos.saturating_add(rows as u32);
            let first_p = (start_pos / page_size) as usize;
            let last_p = end_pos.div_ceil(page_size) as usize;
            let mut kept = Vec::new();
            for (p_idx, &page_id) in lane_pages
                .iter()
                .enumerate()
                .skip(first_p)
                .take(last_p.saturating_sub(first_p))
            {
                kept.push((page_id, fwd.page(p_idx, page_size)));
            }
            // Another slot's forward that holds a page written here holds it
            // as it was.
            self.slot_pages.retain(|_, held| {
                (held.iter()).all(|page| kept.iter().all(|(written, _)| written != page))
            });
            self.kv_page_store.extend(kept);
            self.slot_pages.insert(lane.slot, lane_pages.to_vec());
        }
        Ok(made)
    }

    /// A step's lanes `members` ([`stream_units`]) as one stream step
    /// ([`Forward::stream_fire`]), each member's outputs apart. The step
    /// carries each member's tokens (zeros for a lane of patches fed none) at
    /// its positions and its places in the kv, its picture, its clip's grid,
    /// each input its feeds name (the cell
    /// its channel holds) and its clip's payload as the voxel inputs its
    /// word reads, every input laid over the members' rows (zeros where a
    /// member reads none), and reads out the rows each member states. A
    /// member whose class reads kv runs on its slot's forward, its pages
    /// kept as a step's are ([`Self::on_slot`]); the others on a fork
    /// holding no state. One forward holds one sequence, so two members that
    /// each hold kv are refused by name, as is a member of more than one
    /// clip.
    fn stream_unit(
        &mut self,
        step: &engine::fire::Step,
        members: &[usize],
        tokens: &[u32],
        positions: &[u32],
        indptr: &[u32],
    ) -> Result<Vec<Vec<crate::forward::Output>>> {
        use poem_ir::InputAxis;
        let mut lanes = Vec::with_capacity(members.len());
        let (mut rows_of, mut voxels_of, mut readouts_of) = (vec![], vec![], vec![]);
        let (mut toks, mut at_rows, mut readout): (Vec<u32>, Vec<i32>, Vec<i32>) =
            (vec![], vec![], vec![]);
        let (mut slots, mut media) = (Vec::new(), Vec::new());
        let (mut group_masks, mut kv_masks) = (Vec::new(), Vec::new());
        // (by the input's id: two readings may each read an input of one name)
        let mut fed: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        let mut kv: Option<(usize, u32, usize)> = None;
        for (m, &at) in members.iter().enumerate() {
            let lane = &step.lanes[at];
            let (s, e) = (indptr[at] as usize, indptr[at + 1] as usize);
            let lane_tokens = &tokens[s..e];
            let clips: Vec<[u32; 3]> = (step.voxels.iter())
                .filter(|voxels| voxels.lane as usize == at)
                .flat_map(|voxels| voxels.clips.iter().copied())
                .collect();
            if clips.len() > 1 {
                return Err(Error::unsupported("cpu", "a lane of more than one clip"));
            }
            let class = self.lane_classes.of(lane.word);
            // A lane whose token rows are patches of its clip, fed no tokens,
            // carries a row a patch.
            let rows = match (clips.first(), class.and_then(|class| class.patch)) {
                (Some(clip), Some(p)) if lane_tokens.is_empty() => {
                    (0..3).map(|d| (clip[d] / p[d].max(1)) as usize).product()
                }
                _ => lane_tokens.len(),
            };
            let first = lane.kv.held;
            let lane_at: Vec<i32> = if lane_tokens.is_empty() {
                (0..rows as i32).collect()
            } else if positions.len() >= e {
                positions[s..e].iter().map(|&p| p as i32).collect()
            } else {
                (0..rows as u32).map(|r| (first + r) as i32).collect()
            };
            if !lane.kv_less
                && class.is_some_and(|class| class.reads_kv)
                && kv.replace((at, first, rows)).is_some()
            {
                return Err(Error::unsupported(
                    "cpu",
                    "a pass of two lanes that each hold kv (a forward holds one sequence)",
                ));
            }
            // (a lane that holds no kv keeps nothing: its places are its positions)
            if lane.kv_less {
                slots.extend(&lane_at);
            } else {
                slots.extend((0..rows as u32).map(|r| (first + r) as i32));
            }
            media.extend(picture_of(step, at, m));
            let (over_group, over_kv) = masks_of(lane, rows);
            group_masks.push(over_group);
            kv_masks.push(over_kv);
            let offset = at_rows.len() as i32;
            let read: Vec<i32> = match &lane.readout {
                Readout::Rows(read) => read.iter().map(|&r| offset + r as i32).collect(),
                Readout::Last => rows
                    .checked_sub(1)
                    .map(|r| offset + r as i32)
                    .into_iter()
                    .collect(),
                Readout::None => Vec::new(),
            };
            readouts_of.push(read.len());
            readout.extend(read);
            for feed in &lane.inputs {
                let id = feed.id as usize;
                if id >= self.input_decls.len() {
                    return Err(Error::Invalid(format!(
                        "lane {at} feeds input {id}, past the {} this model reads",
                        self.input_decls.len()
                    )));
                }
                fed.push((m, id, self.guest.input_values(feed.channel)?));
            }
            // A host payload feeds the voxel input it names.
            for voxels in (step.voxels.iter())
                .filter(|voxels| voxels.lane as usize == at && !voxels.payload.is_empty())
            {
                let decl = (self.input_decls.get(voxels.input as usize))
                    .filter(|decl| decl.axis == InputAxis::Voxel)
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "lane {at}'s voxel payload names input {}, which is no voxel input \
                             of this model",
                            voxels.input
                        ))
                    })?;
                let id = voxels.input as usize;
                if decl.read_by(lane.word) && !fed.iter().any(|(n, held, _)| (*n, *held) == (m, id))
                {
                    fed.push((m, id, voxels.payload.clone()));
                }
            }
            toks.extend(lane_tokens);
            toks.resize(at_rows.len() + rows, 0);
            at_rows.extend(lane_at);
            rows_of.push(rows);
            voxels_of.push(clips.first().map_or(0, |[t, h, w]| (t * h * w) as usize));
            lanes.push(crate::forward::StreamLane {
                word: lane.word,
                rows,
                clip: clips.first().copied(),
            });
        }
        // Each input over the members' rows on its axis, zeros where one
        // feeds none.
        let mut inputs: Vec<(usize, Vec<f32>)> = Vec::new();
        for (m, id, values) in fed {
            let decl = &self.input_decls[id];
            let width = decl.width as usize;
            let (counts, axis): (&[usize], &str) = match decl.axis {
                InputAxis::Row => (&rows_of, "rows"),
                InputAxis::Voxel => (&voxels_of, "voxels"),
                InputAxis::Lane => (&[], "lanes"),
            };
            let (offset, count, total) = if counts.is_empty() {
                (m, 1, members.len())
            } else {
                (counts[..m].iter().sum(), counts[m], counts.iter().sum())
            };
            if values.len() != count * width {
                return Err(Error::Invalid(format!(
                    "input `{}`: {} values for {count} {axis} of {width}",
                    decl.name,
                    values.len()
                )));
            }
            let at = match inputs.iter().position(|(held, _)| *held == id) {
                Some(at) => at,
                None => {
                    inputs.push((id, vec![0.0; total * width]));
                    inputs.len() - 1
                }
            };
            inputs[at].1[offset * width..(offset + count) * width].copy_from_slice(&values);
        }
        let ids: Vec<u32> = inputs.iter().map(|(id, _)| self.input_ids[*id]).collect();
        let decls = self.input_decls.clone();
        let stream = crate::forward::StreamStep {
            lanes,
            inputs: (inputs.into_iter())
                .map(|(id, values)| (decls[id].name.as_str(), values))
                .collect(),
            tokens: toks,
        };
        // The forward carries one sequence's state: the one lane's that holds
        // a record.
        let mut carrying = (members.iter())
            .map(|&at| &step.lanes[at])
            .filter(|lane| !lane.record.pieces().is_empty());
        let carrier = carrying.next();
        if carrying.next().is_some() {
            return Err(Error::unsupported(
                "cpu",
                "a pass of two lanes that each hold a recurrent state",
            ));
        }
        // (one sequence: the lanes that hold no kv sit beside it)
        let seats = vec![0; members.len()];
        let fire = crate::forward::Fire {
            positions: Some(&at_rows),
            slots: Some(&slots),
            readout: Some(&readout),
            seats: Some(&seats),
            media: &media,
            inputs: Some(&ids),
            group_masks: &group_masks,
            kv_masks: &kv_masks,
            ..Default::default()
        };
        let outs = self.over_state(carrier, |engine, carried| match kv {
            Some((at, start, rows)) => {
                engine.on_slot(&step.lanes[at], start, rows, carried, |fwd| {
                    fwd.stream_fire(&stream, &fire)
                })
            }
            None => {
                let mut fwd = (engine.template_forward.as_ref())
                    .ok_or_else(|| Error::Invalid("the cpu engine fires before it opens".into()))?
                    .fork_empty_state();
                fwd.put_state(std::mem::take(carried));
                let made = fwd.stream_fire(&stream, &fire);
                *carried = fwd.take_state();
                made.map_err(Error::Device)
            }
        })?;
        let rows = MemberRows {
            tokens: rows_of,
            readouts: readouts_of,
            voxels: voxels_of,
        };
        let writes = |member: usize, name: &str| {
            let class = self.lane_classes.of(step.lanes[members[member]].word);
            class.is_none_or(|class| class.outputs.iter().any(|out| out.name == name))
        };
        Ok(split_outputs(
            outs,
            |name| self.axis_of(name),
            writes,
            &rows,
        ))
    }

    /// The row axis the output `name` declares.
    fn axis_of(&self, name: &str) -> Option<poem_ir::Dim> {
        let trace = self.trace.as_ref()?;
        let output = trace.outputs.iter().find(|output| output.name == name)?;
        match &trace.values[output.value.0 as usize].ty {
            poem_ir::Ty::Tensor { shape, .. } => shape.first().copied(),
            _ => None,
        }
    }

    /// The rows of `out` a lane reading `readout` takes: every one of an
    /// output on the readout axis, whose rows are the named ones already.
    fn rows_read(&self, out: &crate::forward::Output, readout: &Readout) -> Readout {
        match (readout, self.axis_of(&out.name)) {
            (Readout::Rows(_), Some(poem_ir::Dim::Readouts)) => {
                Readout::Rows((0..out.rows as u32).collect())
            }
            _ => readout.clone(),
        }
    }

    /// Whether the forward holds a lane of `word` that keeps its state to a
    /// mask: some attention over its cache reads one, and each that does
    /// applies it (a selection's and a relative bias's do not).
    fn applies_mask(&self, word: u64) -> bool {
        let mut reading = (self.trace.iter())
            .flat_map(|trace| &trace.nodes)
            .filter(|node| node.guard.holds(word))
            .filter_map(|node| match &node.op {
                poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                    mask: Some(_),
                    selection,
                    bias,
                    ..
                }) => Some(selection.is_none() && bias.is_none()),
                _ => None,
            })
            .peekable();
        reading.peek().is_some() && reading.all(|applies| applies)
    }

    /// Refuses, by name, each lane of `step` that states a mask no attention
    /// here holds it to.
    fn refuse_unread_masks(&self, step: &engine::fire::Step) -> Result<()> {
        let rows: Vec<poem_exec::fire::LaneRow> = (0..step.lanes.len() as u32)
            .map(|source| poem_exec::fire::LaneRow {
                source,
                ..Default::default()
            })
            .collect();
        let grouped = |lane: &engine::fire::Lane| lane.kv_less && lane.mask.is_some();
        let unread = (self.feeds)
            .check_group_masks(&rows, |lane| grouped(&step.lanes[lane as usize]))
            .err();
        step.refuse_lanes(|lane| match &unread {
            Some(why) if grouped(lane) => Some(why.to_string()),
            _ if lane.kv_less || lane.mask.is_none() || self.applies_mask(lane.word) => None,
            _ => Some(format!(
                "the lane in slot {} states an attention mask, and the cpu engine applies \
                 one in no attention of its reading: state none",
                lane.slot
            )),
        })
    }

    fn fire_inner(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if let Some((fault_frame, reason)) = &self.fault_on_frame
            && packet.frame_id.0 == *fault_frame
        {
            let msg = reason.clone();
            if let Some(mesh) = &self.mesh {
                mesh.abort_outgoing(&msg);
            }
            self.emit(ShardEvent::Fault(msg.clone()));
            return Err(Error::Device(msg));
        }
        if packet.steps.is_empty() {
            return Err(Error::Invalid("FramePacket carries no steps".into()));
        }
        // (before a step of the frame runs)
        for step in &packet.steps {
            self.refuse_unread_masks(&step.step)?;
        }
        let mut tickets = Vec::with_capacity(packet.steps.len());

        for (step_idx, step_pkt) in packet.steps.into_iter().enumerate() {
            let overlay_mask = match &step_pkt.control {
                ControlPlan::Overlay {
                    device_lane_mask, ..
                } => Some(device_lane_mask.clone()),
                ControlPlan::Inline(_) => None,
            };
            let mut ctrl = step_pkt.control.base().clone();
            if ctrl.lanes() != step_pkt.step.lanes.len() {
                return Err(Error::Invalid(format!(
                    "StepControl lane count ({}) != Step lane count ({})",
                    ctrl.lanes(),
                    step_pkt.step.lanes.len()
                )));
            }
            let total_rows = ctrl.rows();
            if total_rows > self.max_fire_tokens {
                return Err(Error::Exhausted {
                    resource: "chunks",
                    wanted: u64::from(total_rows),
                    available: u64::from(self.max_fire_tokens),
                });
            }

            if self.owns_eta {
                for (instance, channel, cell) in &step_pkt.inbound_cells {
                    let _ = self.guest.publish(*instance, *channel, cell)?;
                }
                self.resolve_step_control(&step_pkt.step, &mut ctrl, false)?;
                // `ControlPlan::Overlay` (`ControlSource::CommRecv`): broadcast ONLY the
                // device-fed lanes selected by `device_lane_mask` to upstream/TP peer shards.
                if let Some(mask) = &overlay_mask
                    && let Some(mesh) = &self.mesh
                {
                    let mut overlay_tokens = Vec::new();
                    for lane_idx in 0..ctrl.lanes() {
                        let word = lane_idx / 64;
                        let bit = lane_idx % 64;
                        if mask.get(word).is_some_and(|w| (w & (1u64 << bit)) != 0) {
                            let s = ctrl.qo_indptr[lane_idx] as usize;
                            let e = ctrl.qo_indptr[lane_idx + 1] as usize;
                            overlay_tokens.extend_from_slice(&ctrl.tokens[s..e]);
                        }
                    }
                    mesh.send_control_overlay(packet.wave_slot.0, &overlay_tokens);
                }
            } else if let Some(mask) = &overlay_mask
                && let Some(mesh) = &self.mesh
            {
                let incoming = mesh
                    .recv_control_overlay(packet.wave_slot.0)
                    .map_err(Error::Device)?;
                let mut cursor = 0usize;
                for lane_idx in 0..ctrl.lanes() {
                    let word = lane_idx / 64;
                    let bit = lane_idx % 64;
                    if mask.get(word).is_some_and(|w| (w & (1u64 << bit)) != 0) {
                        let s = ctrl.qo_indptr[lane_idx] as usize;
                        let e = ctrl.qo_indptr[lane_idx + 1] as usize;
                        let need = e.saturating_sub(s);
                        if cursor + need > incoming.len() {
                            return Err(Error::Device(format!(
                                "ControlPlan::Overlay short payload: need {} tokens, got {}",
                                cursor + need,
                                incoming.len()
                            )));
                        }
                        ctrl.tokens[s..e].copy_from_slice(&incoming[cursor..cursor + need]);
                        cursor += need;
                    }
                }
            }

            // Every lane's page copies land before any lane reads or writes.
            // (kv is the one list a lane shares partly written here)
            for (_, pairs) in step_pkt
                .step
                .lanes
                .iter()
                .flat_map(|lane| &lane.slot_copies)
            {
                for &[src, dst] in pairs {
                    self.copy_kv_page(src, dst);
                }
            }

            let mut seen_slots = BTreeSet::new();
            let mut streamed = vec![false; step_pkt.step.lanes.len()];
            // The stream units: the lanes a plain step of tokens is not.
            let (units, unit_of) = stream_units(&step_pkt.step, &ctrl);
            let mut unit_outs: BTreeMap<usize, Vec<crate::forward::Output>> = BTreeMap::new();
            let mut step_readouts = Vec::new();
            let mut lane_outputs: Vec<Vec<crate::forward::Output>> =
                Vec::with_capacity(step_pkt.step.lanes.len());
            for (lane_idx, lane) in step_pkt.step.lanes.iter().enumerate() {
                if !lane.kv_less && !seen_slots.insert(lane.slot) {
                    return Err(Error::Invalid(format!(
                        "slot {} appears twice in step {step_idx}",
                        lane.slot
                    )));
                }
                let start_row = ctrl.qo_indptr[lane_idx] as usize;
                let end_row = ctrl.qo_indptr[lane_idx + 1] as usize;
                let tokens = &ctrl.tokens[start_row..end_row];

                // A lane feeding guest inputs or clips runs as a stream step
                // with the lanes of its attention group.
                if let Some(unit) = unit_of[lane_idx] {
                    if !unit_outs.contains_key(&lane_idx) {
                        let parts = self.stream_unit(
                            &step_pkt.step,
                            &units[unit],
                            &ctrl.tokens,
                            &ctrl.positions,
                            &ctrl.qo_indptr,
                        )?;
                        unit_outs.extend(units[unit].iter().copied().zip(parts));
                    }
                    let outs = unit_outs.remove(&lane_idx).unwrap_or_default();
                    for out in &outs {
                        if let Some(&port_id) = self.bulk_output_ports.get(&out.name) {
                            self.emit(ShardEvent::Tapped(engine::Tapped {
                                tag: packet.frame_id.0,
                                group: port_id.0,
                                bytes: Ok(output_to_le_bytes(out)),
                            }));
                        } else if !matches!(lane.readout, Readout::None) {
                            // the pass's rows read out already: every row is its readout
                            let rows = (0..u32::try_from(out.rows).unwrap_or(u32::MAX)).collect();
                            step_readouts.extend(select_readout(out, &Readout::Rows(rows)));
                        }
                    }
                    streamed[lane_idx] = true;
                    lane_outputs.push(outs);
                    continue;
                }
                // (its rows stand at their places in the kv: one whose do not is a unit)
                let start_pos = match lane.kv_less {
                    false => lane.kv.held,
                    true => (ctrl.positions.get(start_row).copied()).unwrap_or(lane.kv.held),
                };

                tracing::debug!(
                    slot = lane.slot,
                    start_pos,
                    kv_held = lane.kv.held,
                    word = lane.word,
                    n_tokens = tokens.len(),
                    first_tokens = ?&tokens[..tokens.len().min(6)],
                    "cpu forward step"
                );
                let outs = if lane.mask.is_some() {
                    // (a stream step's rows are held to their masks)
                    let of = (&ctrl.tokens, &ctrl.positions, &ctrl.qo_indptr);
                    let mut parts =
                        self.stream_unit(&step_pkt.step, &[lane_idx], of.0, of.1, of.2)?;
                    parts.swap_remove(0)
                } else {
                    self.over_state(Some(lane), |engine, carried| {
                        engine.on_slot(lane, start_pos, tokens.len(), carried, |fwd| {
                            match &lane.readout {
                                Readout::Rows(read) => {
                                    fwd.step_reading(tokens, start_pos, lane.word, read)
                                }
                                Readout::Last | Readout::None => {
                                    fwd.step(tokens, start_pos, lane.word)
                                }
                            }
                        })
                    })?
                };
                let mut direct_taps: Vec<engine::Tapped> = Vec::new();
                for out in &outs {
                    if let Some(&port_id) = self.bulk_output_ports.get(&out.name) {
                        direct_taps.push(engine::Tapped {
                            tag: packet.frame_id.0,
                            group: port_id.0,
                            bytes: Ok(output_to_le_bytes(out)),
                        });
                    } else if let Some(ro) =
                        select_readout(out, &self.rows_read(out, &lane.readout))
                    {
                        step_readouts.push(ro);
                    }
                }
                if let Some(tap) = &lane.tap {
                    let mut raw = Vec::new();
                    raw.extend_from_slice(&self.pp_stage.to_le_bytes());
                    raw.extend_from_slice(&lane.slot.to_le_bytes());
                    for &tok in tokens {
                        raw.extend_from_slice(&tok.to_le_bytes());
                    }
                    direct_taps.push(engine::Tapped {
                        tag: tap.tag,
                        group: self.pp_stage,
                        bytes: Ok(raw),
                    });
                }
                for tapped in direct_taps {
                    self.emit(ShardEvent::Tapped(tapped));
                }
                lane_outputs.push(outs);
            }

            let mut outcome = StepOutcome::committed();
            if self.owns_eta {
                for att in &step_pkt.step.attachments {
                    let wanted = self.guest.outputs_of(att.instance);
                    let mut pass_outputs: Vec<(String, u32, EtaValue)> = Vec::new();
                    for (name, rel_lane) in wanted {
                        let abs_lane = (att.lane + rel_lane) as usize;
                        if let Some(outs) = lane_outputs.get(abs_lane)
                            && let Some(out) = outs.iter().find(|o| o.name == name)
                        {
                            let value = if streamed[abs_lane] {
                                eta_value(out)
                            } else {
                                let readout = &step_pkt.step.lanes[abs_lane].readout;
                                read_out_eta_value(out, &self.rows_read(out, readout))
                            };
                            pass_outputs.push((name, rel_lane, value));
                        }
                    }
                    if let Err(err) =
                        self.guest
                            .fire_interpreted(att.instance, &pass_outputs, Stage::Epilogue)
                    {
                        outcome.fault_lanes(
                            att.lane..att.lane + att.lanes,
                            Some(att.instance),
                            &err.to_string(),
                        );
                    }
                }
            }

            self.wave_controls.insert(packet.wave_slot.0, ctrl);
            self.guest.live().fired(step_pkt.step.shape);
            let fire_id = FireId(self.next_fire_id);
            self.next_fire_id = self.next_fire_id.wrapping_add(1).max(1);
            tickets.push(FireTicket {
                id: fire_id,
                readouts: step_readouts,
            });

            self.emit(ShardEvent::StepSettled {
                done: StepDone {
                    frame: packet.frame_id,
                    step: u32::try_from(step_idx).unwrap_or(u32::MAX),
                },
                outcome,
                outbound_cells: Vec::new(),
                outbound_drained: false,
            });
        }

        Ok(FrameAck {
            frame_id: packet.frame_id,
            steps: tickets,
            refused: Vec::new(),
            live_tallies: self.guest.live().snapshot(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::fire::{FrameSubmission, KvDelta, Lane, Step};
    use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
    use engine::wire::{ControlPlan, ShardCoord, ShardHandshake, StepPacket, WaveSlot};
    use engine::{FrameId, StepRules};
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
    use shard::Shard;

    const VOCAB: u32 = 32;
    const WIDTH: u64 = 32;
    const HEAD_DIM: u32 = 16;
    const HEADS: u32 = 2;
    const PAGE: u32 = 16;

    struct TinyCausal;

    impl ForwardHybrid for TinyCausal {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            spec.kv("kv", Dtype::F32, [plane, plane], HEAD_DIM);
            spec
        }

        fn forward(&self, inputs: Input) {
            let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::F32);
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            let table = w("embed", u64::from(VOCAB), WIDTH);
            let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
            let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
            let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
            ops::attn::kv_append(
                &k,
                Some(&v),
                inputs.kv("kv"),
                &inputs.write_page("kv"),
                &inputs.write_offset("kv"),
            );
            let a = ops::attn::attend(
                &q, &inputs, "kv", HEADS, HEADS, HEAD_DIM, 0.25, None, None, None, true, None,
                None, false, false,
            );
            let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
            let y = ops::elemwise::residual_add(&x, &h);
            let logits = ops::linear::lm_head(&y, &table);
            poem::output("logits", &logits, None);
        }
    }

    fn load_request(trace: Trace) -> LoadRequest {
        LoadRequest {
            trace,
            checkpoint: Checkpoint::None,
            budgets: Budgets {
                max_lanes: 4,
                max_tokens: 64,
                buckets: vec![1, 16, 64],
                page_size: PAGE,
                max_context: 128,
                context_from: Default::default(),
                slots: 4,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: None,
            },
            residency: Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: StepRules::default(),
            contract: None,
        }
    }

    fn step_for(slot: u32, tokens: Vec<u32>, positions: Vec<u32>, held: u32) -> Step {
        Step {
            lanes: vec![Lane {
                slot,
                tokens,
                positions,
                kv: KvDelta {
                    held,
                    ..Default::default()
                },
                readout: Readout::Last,
                ..Lane::default()
            }],
            ..Step::default()
        }
    }

    /// What the lanes of `step` read out, or the lanes it is refused for.
    fn answers(
        shard: &mut Shard,
        step: &Step,
    ) -> std::result::Result<Vec<Vec<f32>>, Vec<(u32, String)>> {
        match shard.submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step.clone())) {
            Ok(ticket) => Ok((ticket.steps[0].readouts.iter())
                .map(|out| out.values.to_vec())
                .collect()),
            Err(Error::Lanes(lanes)) => Err((lanes.into_iter())
                .map(|fault| (fault.lane, fault.reason))
                .collect()),
            Err(why) => panic!("the step is refused whole: {why}"),
        }
    }

    fn loaded(trace: Trace) -> Shard {
        let weights = deterministic_weights(42);
        let mut shard = Shard::local(Box::new(CpuBackend::with_weights(weights)));
        shard.load(load_request(trace)).expect("it loads");
        shard
    }

    /// A model that places no row but by its mask answers a prompt whose first
    /// rows are hidden as it answers the prompt without them, in the pass
    /// that writes them and in the next.
    #[test]
    fn a_lane_reads_the_places_its_mask_admits_alone() {
        use engine::{Mask, Masking};
        let mut shard = loaded(poem::trace_hybrid(
            "tiny-causal",
            &TinyCausal,
            Platform::Cuda,
        ));
        let mut step = step_for(0, vec![1, 4, 9, 12], vec![0, 1, 2, 3], 0);
        let plain = answers(&mut shard, &step).expect("no mask");
        step.lanes[0].mask = Some(Masking::Extent(Mask::new(vec![2, 2], 4)));
        let hidden = answers(&mut shard, &step).expect("a mask");
        let alone = step_for(1, vec![9, 12], vec![0, 1], 0);
        assert_eq!(Ok(&hidden), answers(&mut shard, &alone).as_ref());
        assert_ne!(hidden, plain);

        // (the first two places committed: read whatever the mask says, whose
        // columns are the places after them)
        let mut next = step_for(0, vec![7], vec![4], 4);
        next.lanes[0].kv.folded = 2;
        next.lanes[0].mask = Some(Masking::Rows(vec![Mask::new(vec![2, 1], 3)]));
        let next = answers(&mut shard, &next).expect("a mask");
        let alone = step_for(2, vec![1, 4, 7], vec![0, 1, 2], 0);
        assert_eq!(Ok(next), answers(&mut shard, &alone));
    }

    /// Rows that attend their group: under the masks its lanes state, or
    /// whole.
    struct TinyGroup {
        mask: poem_ir::RaggedMask,
    }

    impl ForwardHybrid for TinyGroup {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let table = Weight::sym("embed", [u64::from(VOCAB), WIDTH], Dtype::F32);
            let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            let (bounds, perm) = (inputs.group_indptr(), inputs.row_permutation());
            let packed = ops::gather::pack_rows(&x, &perm);
            let y = ops::attn::ragged(
                &packed, &packed, &packed, &bounds, &bounds, HEAD_DIM, 100.0, self.mask,
            )
            .expect("the heads group");
            poem::output("rows", &ops::gather::unpack_rows(&y, &perm), None);
        }
    }

    /// Two groups of two lanes, the first of three rows: a lane's row reads
    /// the rows of its group its mask admits, and every one where its lane
    /// states none, as an attention written out here does.
    #[test]
    fn a_groups_rows_read_what_their_lanes_masks_admit() {
        use engine::{Mask, Masking};
        const LANES: [(u32, &[u32]); 4] = [(0, &[1, 4]), (0, &[9]), (1, &[3, 7]), (1, &[5, 2])];
        // (each row's columns of its group, hidden and admitted by turns)
        let masks = [
            Some(vec![vec![0, 1, 2], vec![0, 2, 1]]),
            Some(vec![vec![1, 2]]),
            None,
            Some(vec![vec![2, 1, 1], vec![0, 1, 2, 1]]),
        ];
        let mut step = Step::default();
        for (slot, ((group, tokens), mask)) in (0u32..).zip(LANES.iter().zip(&masks)) {
            let rows = tokens.len() as u32;
            let mut lane = step_for(slot, tokens.to_vec(), (0..rows).collect(), 0)
                .lanes
                .remove(0);
            lane.kv_less = true;
            lane.group = Some(*group);
            lane.readout = Readout::Rows((0..rows).collect());
            lane.mask = (mask.as_ref()).map(|rows| {
                let row = |runs: &Vec<u32>| {
                    Mask::new(runs.clone(), runs.iter().map(|&run| u64::from(run)).sum())
                };
                Masking::Rows(rows.iter().map(row).collect())
            });
            step.lanes.push(lane);
        }
        let trace = |mask| poem::trace_hybrid("tiny-group", &TinyGroup { mask }, Platform::Cuda);
        let got = answers(&mut loaded(trace(poem_ir::RaggedMask::Stated)), &step).expect("masks");
        let table = deterministic_weights(42)("embed", (u64::from(VOCAB) * WIDTH) as usize);
        let row_of = |token: u32| &table[token as usize * WIDTH as usize..][..WIDTH as usize];
        let mut want = Vec::new();
        for (at, (group, tokens)) in LANES.iter().enumerate() {
            let keys: Vec<u32> = (LANES.iter().filter(|(of, _)| of == group))
                .flat_map(|(_, tokens)| tokens.iter().copied())
                .collect();
            let mut out = Vec::new();
            for (r, &token) in tokens.iter().enumerate() {
                let reads: Vec<u32> = match &masks[at] {
                    None => keys.clone(),
                    Some(rows) => (rows[r].iter().enumerate())
                        .flat_map(|(run, &n)| std::iter::repeat_n(run % 2 == 1, n as usize))
                        .zip(&keys)
                        .filter_map(|(admits, &key)| admits.then_some(key))
                        .collect(),
                };
                for head in 0..HEADS as usize {
                    let part =
                        |token| &row_of(token)[head * HEAD_DIM as usize..][..HEAD_DIM as usize];
                    let score = |key| -> f32 {
                        let dot: f32 = part(token).iter().zip(part(key)).map(|(a, b)| a * b).sum();
                        (dot * 100.0).exp()
                    };
                    let sum: f32 = reads.iter().map(|&key| score(key)).sum();
                    out.extend((0..HEAD_DIM as usize).map(|d| -> f32 {
                        reads
                            .iter()
                            .map(|&key| score(key) / sum * part(key)[d])
                            .sum()
                    }));
                }
            }
            want.push(out);
        }
        assert_eq!(got.len(), want.len());
        for (lane, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got.len(), want.len(), "lane {lane}");
            let far = (got.iter().zip(want))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(far < 1e-6, "lane {lane} is {far} from its reference");
        }

        // (a model whose attention reads no mask refuses the lanes that state one)
        let whole = trace(poem_ir::RaggedMask::GroupBlockDiagonal);
        let refused = answers(&mut loaded(whole), &step).expect_err("no attention reads a mask");
        let named: Vec<u32> = refused.iter().map(|(lane, _)| *lane).collect();
        assert_eq!(named, [0, 1, 3], "{refused:?}");
    }

    #[test]
    fn cpu_backend_local_and_loopback_match_reference_forward_bitwise() {
        let trace = poem::trace_hybrid("tiny-causal", &TinyCausal, Platform::Cuda);
        let weights = deterministic_weights(42);

        // Reference direct `crate::Forward`.
        let mut reference =
            Forward::new(trace.clone(), None, &|n, c| weights(n, c)).expect("reference forward");
        reference = reference.at_context(128, PAGE);
        let prompt = vec![1u32, 4, 9, 12];
        let ref_prefill = reference.step(&prompt, 0, 0).expect("ref prefill");
        let Values::F32(ref_p_vals) = &ref_prefill[0].values else {
            panic!("expected f32 logits");
        };
        let ref_p_last = &ref_p_vals[(prompt.len() - 1) * VOCAB as usize..];
        let ref_decode = reference.step(&[7], 4, 0).expect("ref decode");
        let Values::F32(ref_d_vals) = &ref_decode[0].values else {
            panic!("expected f32 logits");
        };

        // Shard::local over CpuBackend.
        let mut local = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
        local.load(load_request(trace.clone())).expect("local load");
        let t1 = local
            .submit(&FrameSubmission::of(
                engine::fire::TOP_RUNG,
                step_for(0, prompt.clone(), vec![0, 1, 2, 3], 0),
            ))
            .expect("local prefill");
        assert_eq!(t1.steps[0].readouts[0].values.as_slice(), ref_p_last);
        let t2 = local
            .submit(&FrameSubmission::of(
                engine::fire::TOP_RUNG,
                step_for(0, vec![7], vec![4], 4),
            ))
            .expect("local decode");
        assert_eq!(
            t2.steps[0].readouts[0].values.as_slice(),
            ref_d_vals.as_slice()
        );

        // Shard::loopback over CpuBackend (dedicated thread + compact binary wire framing).
        let mut loopback =
            Shard::loopback(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
        loopback.load(load_request(trace)).expect("loopback load");
        let l1 = loopback
            .submit(&FrameSubmission::of(
                engine::fire::TOP_RUNG,
                step_for(0, prompt, vec![0, 1, 2, 3], 0),
            ))
            .expect("loopback prefill");
        assert_eq!(l1.steps[0].readouts[0].values.as_slice(), ref_p_last);
        let l2 = loopback
            .submit(&FrameSubmission::of(
                engine::fire::TOP_RUNG,
                step_for(0, vec![7], vec![4], 4),
            ))
            .expect("loopback decode");
        assert_eq!(
            l2.steps[0].readouts[0].values.as_slice(),
            ref_d_vals.as_slice()
        );
    }

    /// A table's rows, those read out alone through its head.
    struct TinyHead;

    impl ForwardHybrid for TinyHead {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let table = Weight::sym("embed", [u64::from(VOCAB), WIDTH], Dtype::F32);
            let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            let y = ops::gather::gather_rows(&x, &inputs.readout_rows());
            poem::output("logits", &ops::linear::lm_head(&y, &table), None);
        }
    }

    /// gpt-oss cut to a layer opens on its stored experts: a bank of MXFP4,
    /// which its trace declares by its stored blocks, is held by its weights,
    /// each its code times its block's power of two, and a pass reads them.
    #[test]
    fn a_bank_stored_in_mxfp4_is_held_decoded() {
        let trace = poem_compiler::testing::deployment(
            "gpt_oss(experts=4,head_dim=32,hidden=64,inter=64,kv_heads=1,layers=1,q_heads=2,\
             size=20b,vocab=128)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        )
        .trace(Platform::Cuda);
        let dir = std::env::temp_dir().join(format!("pie_mxfp4_bank_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("model.zt");
        let mut writer = ztensor::Writer::create(&path).expect("the container opens");
        let small = deterministic_weights(3);
        let mut banks = Vec::new();
        let mut params: Vec<_> = trace.params.iter().collect();
        params.sort_by(|a, b| a.name.cmp(&b.name));
        for param in params {
            let of = param.name.strip_suffix(".scales");
            if of.is_some_and(|of| trace.params.iter().any(|p| p.name == of)) {
                continue;
            }
            let shape = forward::by_weights(param.clone()).shape;
            let count = shape.iter().product::<u64>() as usize;
            if param.dtype != Dtype::Mxfp4 {
                let bytes: Vec<u8> = (small(&param.name, count).iter())
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                writer
                    .add(&param.name, shape, ztensor::Leaf::BF16, &bytes)
                    .expect("a dense weight lands");
                continue;
            }
            let codes: Vec<u8> = (0..count / 2).map(|i| (i * 73 % 256) as u8).collect();
            let powers: Vec<u8> = (0..count / 32).map(|i| 118 + (i % 5) as u8).collect();
            let term = ztensor::Term::parse(Dtype::Mxfp4.term()).expect("a type");
            writer
                .object(&param.name, |o| {
                    (o.shape(shape).term(term)).planes([&codes[..], &powers[..]])
                })
                .expect("a bank lands");
            banks.push((param.name.clone(), codes, powers));
        }
        writer.finish().expect("the container closes");
        assert!(!banks.is_empty(), "the trace holds coded experts");

        let source = ztensor::Source::open(&path).expect("it reads back");
        let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("the artifact's contract");
        let (weights, _) = weights_by_contract(&path, &trace, &contract).expect("it lands");
        std::fs::remove_dir_all(&dir).expect("the scratch directory goes");
        const LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (name, codes, powers) in &banks {
            let held = weights(name, codes.len() * 2);
            for (i, &value) in held.iter().enumerate() {
                let code = codes[i / 2] >> (i % 2 * 4) & 0xF;
                let sign = if code < 8 { 1.0 } else { -1.0 };
                let power = 2f32.powi(i32::from(powers[i / 32]) - 127);
                let want = sign * LEVELS[usize::from(code % 8)] * power;
                assert_eq!(value, want, "`{name}` at {i}");
            }
        }
        let word = trace.facts.word(&poem_ir::Request::new(3, false));
        let mut forward = Forward::new(trace, None, &|name, count| weights(name, count))
            .expect("the forward builds");
        let outs = forward.step(&[5, 9, 2], 0, word).expect("a pass runs");
        let logits = outs.iter().find(|out| out.name == "logits");
        let Values::F32(logits) = &logits.expect("logits").values else {
            panic!("float logits");
        };
        assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
    }

    /// A lane that reads several rows out has the logits of each, not the
    /// last row's alone.
    #[test]
    fn a_lane_reads_out_the_logits_of_every_row_it_names() {
        let trace = poem::trace_hybrid("tiny-head", &TinyHead, Platform::Cuda);
        let mut local = Shard::local(Box::new(CpuBackend::with_weights(deterministic_weights(
            42,
        ))));
        local.load(load_request(trace)).expect("local load");
        let mut read = |tokens: Vec<u32>, readout: Readout| {
            let positions = (0..tokens.len() as u32).collect();
            let mut step = step_for(0, tokens, positions, 0);
            step.lanes[0].readout = readout;
            let ticket = local
                .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
                .expect("a step");
            ticket.steps[0].readouts[0].values.to_vec()
        };
        let named = read(vec![1, 4, 9, 12], Readout::Rows(vec![0, 2]));
        let each = [read(vec![1], Readout::Last), read(vec![9], Readout::Last)];
        assert_eq!(named, each.concat());
    }

    /// A slot continuing a sequence another slot wrote, from a position
    /// mid-page, reads every row before it: the page it starts in is
    /// hydrated too, not only the whole pages before it.
    #[test]
    fn a_slot_continuing_mid_page_reads_the_rows_of_its_page() {
        let trace = poem::trace_hybrid("tiny-causal", &TinyCausal, Platform::Cuda);
        let weights = deterministic_weights(42);
        let mut local = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
        local.load(load_request(trace)).expect("local load");
        let prompt: Vec<u32> = (0..PAGE + 4).map(|t| (t * 5 + 1) % VOCAB).collect();
        let held = prompt.len() as u32;
        let tables = vec![(engine::ShapeId(0), vec![7, 9])];
        let on = |slot: u32, tokens: Vec<u32>, from: u32, held: u32| {
            let mut step = step_for(
                slot,
                tokens.clone(),
                (from..from + tokens.len() as u32).collect(),
                held,
            );
            step.lanes[0].tables = tables.clone();
            FrameSubmission::of(engine::fire::TOP_RUNG, step)
        };
        local
            .submit(&on(0, prompt, 0, 0))
            .expect("slot 0 writes the prompt");
        let own = local
            .submit(&on(0, vec![3], held, held))
            .expect("slot 0 continues");
        let foreign = local
            .submit(&on(1, vec![3], held, held))
            .expect("slot 1 continues from the pages");
        assert_eq!(
            foreign.steps[0].readouts[0].values, own.steps[0].readouts[0].values,
            "the slot that wrote the pages and one that reads them answer alike"
        );
    }

    /// A sequence forked inside a page goes on as one that read its prefix
    /// itself: whatever its parent writes in the page after, and whatever its
    /// own slot last held under the page's number.
    #[test]
    fn a_fork_inside_a_page_answers_as_its_whole_sequence() {
        let trace = poem::trace_hybrid("tiny-causal", &TinyCausal, Platform::Cuda);
        let mut backend = CpuBackend::with_weights(deterministic_weights(42));
        backend
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_request(trace),
                comm: Default::default(),
                global_analysis: None,
            })
            .expect("open");
        backend
            .apply(vec![ShardMutation::AllocPages {
                kind: PageKind::Kv,
                pages: vec![1, 2, 4, 5, 9],
            }])
            .expect("pages");
        let fire = |backend: &mut CpuBackend, slot, tokens: &[u32], held: u32, pages: [u32; 2]| {
            let positions = (held..held + tokens.len() as u32).collect();
            let mut step = step_for(slot, tokens.to_vec(), positions, held);
            step.lanes[0].tables = vec![(engine::ShapeId(0), pages.to_vec())];
            let ack = backend
                .fire(FramePacket {
                    frame_id: FrameId(0),
                    wave_slot: WaveSlot(0),
                    steps: vec![StepPacket {
                        control: ControlPlan::Inline(StepControl::from_step(&step, PAGE)),
                        step,
                        inbound_cells: Vec::new(),
                    }],
                    barrier: false,
                    cleared: engine::fire::TOP_RUNG,
                })
                .expect("the step runs");
            ack.steps[0].readouts[0].values.to_vec()
        };
        let prompt: Vec<u32> = (0..PAGE + 3).map(|t| t * 7 % VOCAB).collect();
        let other: Vec<u32> = (0..PAGE + 3).map(|t| (t * 5 + 1) % VOCAB).collect();
        let held = PAGE + 3;
        fire(&mut backend, 1, &other, 0, [1, 9]);
        fire(&mut backend, 0, &prompt, 0, [1, 2]);
        backend
            .apply(vec![ShardMutation::ClonePages {
                kind: PageKind::Kv,
                pairs: vec![(2, 9)],
            }])
            .expect("the page is cloned");
        fire(&mut backend, 0, &[5], held, [1, 2]);
        let forked = fire(&mut backend, 1, &[11], held, [1, 9]);
        let whole = fire(&mut backend, 2, &[&prompt[..], &[11]].concat(), 0, [4, 5]);
        assert_eq!(forked, whole);
        // a page moved to another engine is laid there as it is here
        let layout = backend.shard_layout.clone().expect("a layout");
        let bytes = backend.kv_page_store[&1].to_bytes(PAGE, &layout);
        assert!(bytes.iter().any(|&byte| byte != 0));
        let moved = crate::forward::Page::from_bytes(PAGE, &layout, &bytes);
        backend.kv_page_store.insert(1, moved);
        assert_eq!(fire(&mut backend, 3, &[11], held, [1, 9]), forked);
    }

    /// Attention over a kv cache, then a causal convolution over a
    /// recurrent state.
    struct TinyHybrid;

    impl ForwardHybrid for TinyHybrid {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            spec.kv("kv", Dtype::F32, [plane, plane], HEAD_DIM);
            spec.state("conv", [4, WIDTH], Dtype::F32);
            spec
        }

        fn forward(&self, inputs: Input) {
            let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::F32);
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            let table = w("embed", u64::from(VOCAB), WIDTH);
            let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
            ops::attn::kv_append(
                &q,
                Some(&q),
                inputs.kv("kv"),
                &inputs.write_page("kv"),
                &inputs.write_offset("kv"),
            );
            let a = ops::attn::attend(
                &q, &inputs, "kv", HEADS, HEADS, HEAD_DIM, 0.25, None, None, None, true, None,
                None, false, false,
            );
            let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
            let y = ops::elemwise::residual_add(&x, &h);
            let taps = w("conv", WIDTH, 4);
            let c = ops::ssm::causal_conv1d(&y, &taps, None, inputs.state("conv"), 4);
            let z = ops::elemwise::residual_add(&y, &c);
            poem::output("logits", &ops::linear::lm_head(&z, &table), None);
        }
    }

    /// A record forked where a page ends, its owner gone on past it in
    /// place, is gone on from there by another lane, which answers as one
    /// that read the whole itself; a record freed holds nothing to go on
    /// from.
    #[test]
    fn a_lane_goes_on_from_the_record_it_names() {
        let trace = poem::trace_hybrid("tiny-hybrid", &TinyHybrid, Platform::Cuda);
        let mut backend = CpuBackend::with_weights(deterministic_weights(42));
        let facts = backend
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_request(trace),
                comm: Default::default(),
                global_analysis: None,
            })
            .expect("open");
        facts
            .loaded
            .caps
            .chunks
            .validate()
            .expect("the pool is laid");
        assert_eq!(facts.loaded.caps.chunks.record_bytes, 4 * WIDTH * 4);
        let fire = |backend: &mut CpuBackend, slot, tokens: &[u32], held: u32, pages, record| {
            let positions = (held..held + tokens.len() as u32).collect();
            let mut step = step_for(slot, tokens.to_vec(), positions, held);
            step.lanes[0].tables = vec![(engine::ShapeId(0), pages)];
            step.lanes[0].record =
                engine::fire::LaneRecord::Pieces(vec![(engine::ShapeId(u32::MAX), vec![record])]);
            let ack = backend.fire(FramePacket {
                frame_id: FrameId(0),
                wave_slot: WaveSlot(0),
                cleared: engine::fire::TOP_RUNG,
                steps: vec![StepPacket {
                    control: ControlPlan::Inline(StepControl::from_step(&step, PAGE)),
                    step,
                    inbound_cells: Vec::new(),
                }],
                barrier: false,
            })?;
            Ok::<_, Error>(ack.steps[0].readouts[0].values.to_vec())
        };
        let opening: Vec<u32> = (0..PAGE).map(|t| t * 7 % VOCAB).collect();
        let b = &mut backend;
        fire(b, 0, &opening, 0, vec![1, 2], [1, 1]).expect("the opening");
        // its owner writes record 3 from here, and leaves record 1 as it is
        fire(b, 0, &[5, 9, 2], PAGE, vec![1, 2], [1, 3]).expect("a fork");
        fire(b, 0, &[8], PAGE + 3, vec![1, 2], [3, 3]).expect("in place");
        let resumed = fire(b, 1, &[11, 4], PAGE, vec![1, 4], [1, 5]).expect("resumed");
        let whole = [&opening[..], &[11, 4]].concat();
        let whole = fire(b, 2, &whole, 0, vec![6, 7], [6, 6]).expect("whole");
        assert_eq!(resumed, whole);
        b.apply(vec![ShardMutation::AllocPages {
            kind: PageKind::Record,
            pages: vec![1],
        }])
        .expect("the record is another's now");
        let refused = fire(b, 3, &[11], PAGE, vec![1, 8], [1, 1]).unwrap_err();
        assert!(refused.to_string().contains("record 1"), "{refused}");
    }

    /// An attention over a pool of every two rows' entries, gathered from
    /// what each row brings.
    struct TinyPooled;

    impl ForwardHybrid for TinyPooled {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            spec.kv("rows", Dtype::F32, [WIDTH], WIDTH as u32);
            spec.kv("pool", Dtype::F32, [WIDTH], WIDTH as u32);
            spec
        }

        fn forward(&self, inputs: Input) {
            use ops::attn;
            let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::F32);
            let (head, plane) = (WIDTH as u32, WIDTH);
            let table = w("embed", u64::from(VOCAB), WIDTH);
            let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            let at = |cache: &str| (inputs.write_page(cache), inputs.write_offset(cache));
            let (closes, of, _) = attn::pool_boundary(&inputs.positions(), &inputs.row_valid(), 2);
            let (rows, (page, offset)) = (inputs.kv("rows"), at("rows"));
            let score = ops::linear::matmul(&x, &w("score", plane, WIDTH));
            attn::pool_state_write(&x, &score, rows, &page, &offset, head, 2);
            let entries = attn::pool_gather(&closes, &of, rows, None, head, 2, Dtype::F32);
            let (pool, (page, offset)) = (inputs.kv("pool"), at("pool"));
            attn::pool_kv_append(&entries, &closes, &of, pool, &page, &offset, 2);
            let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
            let lanes = inputs.request_of_token();
            let (a, _) = attn::pool_lse(
                &q,
                &inputs.positions(),
                &lanes,
                pool,
                2,
                1,
                head,
                0.5,
                None,
                None,
            )
            .expect("every closed entry is read");
            let y = ops::elemwise::residual_add(&x, &a);
            poem::output("logits", &ops::linear::lm_head(&y, &table), None);
        }
    }

    /// A sequence going on from pages another slot wrote reads the pool
    /// entries closed in them and the rows its next entry is gathered from
    /// (an odd opening leaves one open), as one that read the whole itself.
    #[test]
    fn a_page_read_back_carries_its_pool() {
        let trace = poem::trace_hybrid("tiny-pooled", &TinyPooled, Platform::Cuda);
        let mut backend = CpuBackend::with_weights(deterministic_weights(42));
        backend
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_request(trace),
                comm: Default::default(),
                global_analysis: None,
            })
            .expect("open");
        let mut fire = |slot, tokens: &[u32], held: u32, pages: [u32; 2]| {
            let positions = (held..held + tokens.len() as u32).collect();
            let mut step = step_for(slot, tokens.to_vec(), positions, held);
            step.lanes[0].tables = vec![(engine::ShapeId(0), pages.to_vec())];
            let ack = backend
                .fire(FramePacket {
                    frame_id: FrameId(0),
                    wave_slot: WaveSlot(0),
                    cleared: engine::fire::TOP_RUNG,
                    steps: vec![StepPacket {
                        control: ControlPlan::Inline(StepControl::from_step(&step, PAGE)),
                        step,
                        inbound_cells: Vec::new(),
                    }],
                    barrier: false,
                })
                .expect("the step runs");
            ack.steps[0].readouts[0].values.to_vec()
        };
        let opening: Vec<u32> = (0..PAGE + 3).map(|t| t * 7 % VOCAB).collect();
        fire(0, &opening, 0, [1, 2]);
        let resumed = fire(1, &[11, 4], PAGE + 3, [1, 2]);
        let whole = fire(2, &[&opening[..], &[11, 4]].concat(), 0, [4, 5]);
        assert_eq!(resumed, whole);
    }

    /// A plane of whole numbers (the experts a hash routes a token to) is
    /// read as they are, or refused where an `f32` would blur them.
    #[test]
    fn a_plane_of_whole_numbers_is_read_exactly() {
        let read = |values: [i64; 2]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            decode_zt_leaf_f32(ztensor::Leaf::I64, &bytes, 2)
        };
        assert_eq!(read([255, -1]).expect("small ones"), [255.0, -1.0]);
        assert!(read([0, (1 << 24) + 1]).is_err());
    }

    fn out(name: &str, rows: usize) -> crate::forward::Output {
        crate::forward::Output {
            name: name.into(),
            layers: 1,
            rows,
            width: 1,
            values: Values::F32((0..rows).map(|r| r as f32).collect()),
        }
    }

    /// A lane's program reads the rows its readout names (a text encoder's
    /// hidden rows, every one read out), not its last row alone.
    #[test]
    fn a_lane_s_program_reads_the_rows_its_readout_names() {
        let rows = |value: EtaValue| match value {
            EtaValue::F32(values) => values,
            other => panic!("the output is f32: {other:?}"),
        };
        let hidden = out("hidden", 3);
        assert_eq!(
            rows(read_out_eta_value(&hidden, &Readout::Rows(vec![0, 1, 2]))),
            [0.0, 1.0, 2.0]
        );
        assert_eq!(rows(read_out_eta_value(&hidden, &Readout::Last)), [2.0]);
    }

    /// A stream unit's output splits by the row axis it declares, not by
    /// whichever count happens to sum to its rows: two members of a token
    /// row each, the second alone read out, split a token-row output a row
    /// each.
    #[test]
    fn a_stream_unit_splits_an_output_by_its_row_axis() {
        let rows = MemberRows {
            tokens: vec![1, 1],
            readouts: vec![0, 2],
            voxels: vec![0, 0],
        };
        let axis_of = |name: &str| {
            Some(match name {
                "h" => poem_ir::Dim::Tokens,
                _ => poem_ir::Dim::Readouts,
            })
        };
        let parts = split_outputs(
            vec![out("h", 2), out("logits", 2)],
            axis_of,
            |_, _| true,
            &rows,
        );
        let rows_of = |part: &[crate::forward::Output], name: &str| {
            part.iter().find(|o| o.name == name).map(|o| o.rows)
        };
        assert_eq!(rows_of(&parts[0], "h"), Some(1));
        assert_eq!(rows_of(&parts[1], "h"), Some(1));
        assert_eq!(rows_of(&parts[0], "logits"), Some(0));
        assert_eq!(rows_of(&parts[1], "logits"), Some(2));
    }

    /// An output a stream unit cannot split by its members goes to one
    /// member that writes it, so it is tapped and read out once, not once a
    /// member.
    #[test]
    fn a_stream_unit_delivers_an_unsplit_output_once() {
        let rows = MemberRows {
            tokens: vec![2, 3],
            readouts: vec![1, 1],
            voxels: vec![0, 0],
        };
        let parts = split_outputs(
            vec![out("pooled", 4)],
            |_| Some(poem_ir::Dim::Const(4)),
            |member, _| member == 1,
            &rows,
        );
        assert_eq!(parts.iter().map(Vec::len).collect::<Vec<_>>(), [0, 1]);
    }

    struct VoxelPool;

    impl ForwardHybrid for VoxelPool {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let g = inputs.grid();
            let x = inputs.input("voxels", Dtype::Bf16, poem_ir::InputAxis::Voxel, 3, None);
            let (y, yg) = poem::ops::conv::max_down(&x, &g, [2, 2, 2]);
            poem::output("y", &y, Some(&yg));
        }
    }

    /// A lane carrying a clip fires through the served path: its payload is
    /// the voxel input its word reads, and its rows come back read out.
    #[test]
    fn a_lane_carrying_a_clip_fires_its_payload() {
        let trace = poem::trace_hybrid("voxel-pool", &VoxelPool, Platform::Cuda);
        let mut request = load_request(trace);
        request.budgets.max_voxels = Some(64);
        let mut local = Shard::local(Box::new(CpuBackend::deterministic(1)));
        local.load(request).expect("a voxel model loads");
        // a 2 x 2 x 4 clip, three channels a voxel: two 2 x 2 x 2 blocks
        let payload: Vec<f32> = (0..16 * 3).map(|i| ((i * 7) % 23) as f32).collect();
        let step = Step {
            lanes: vec![Lane {
                kv_less: true,
                readout: Readout::Last,
                ..Lane::default()
            }],
            voxels: vec![engine::fire::StepVoxels {
                lane: 0,
                clips: vec![[2, 2, 4]],
                payload: payload.clone(),
                input: 0,
            }],
            ..Step::default()
        };
        let ticket = local
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .expect("the clip's lane fires");
        let want: Vec<f32> = (0..2)
            .flat_map(|block| {
                let payload = &payload;
                (0..3).map(move |c| {
                    (0..16)
                        .filter(|v| (v % 4) / 2 == block)
                        .map(|v| payload[v * 3 + c])
                        .fold(f32::MIN, f32::max)
                })
            })
            .collect();
        assert_eq!(ticket.steps[0].readouts[0].values, want);
    }

    /// A reading over rows and one over voxels, each of an input `latents`.
    struct OneName;

    impl ForwardHybrid for OneName {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            (inputs.recorder()).declare_switch("reading", &["rows", "clip"]);
            let on = |name| inputs.on(poem::fact::switch_is("reading", name));
            let (rows, clip) = (on("rows"), on("clip"));
            let x = rows.input("latents", Dtype::Bf16, poem_ir::InputAxis::Row, 3, None);
            poem::output("twice", &ops::elemwise::residual_add(&x, &x), None);
            let x = clip.input("latents", Dtype::Bf16, poem_ir::InputAxis::Voxel, 3, None);
            let (y, yg) = ops::conv::max_down(&x, &clip.grid(), [1, 1, 2]);
            poem::output("most", &y, Some(&yg));
        }
    }

    /// Two readings of one fire each read an input of one name, as many values
    /// of it: each is answered of its own.
    #[test]
    fn two_readings_of_one_fire_each_read_their_own_input_of_a_name() {
        use std::sync::atomic::Ordering;
        let trace = poem::trace_hybrid("one-name", &OneName, Platform::Cuda);
        let word = |reading| {
            let request = poem_ir::Request::new(2, false).switched("reading", reading);
            trace.facts.word(&request)
        };
        let (rows, clip) = (word("rows"), word("clip"));
        let mut request = load_request(trace);
        request.budgets.max_voxels = Some(64);
        let mut local = Shard::local(Box::new(CpuBackend::deterministic(1)));
        local.load(request).expect("the model loads");
        let own = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let channel = engine::channel::ChannelId(7);
        let opened = local
            .open_channel(&engine::channel::ChannelRegistration {
                id: channel,
                shape: vec![2, 3],
                host_role: eta_ir::container::HostRole::Writer,
                capacity: 1,
                ..Default::default()
            })
            .expect("a channel opens");
        let ring = opened.mirror.expect("the host writes it").memory;
        let bytes = own.iter().flat_map(|v| v.to_le_bytes());
        for (cell, byte) in ring.cells().iter().zip(bytes) {
            cell.store(byte, Ordering::Relaxed);
        }
        ring.words()[1].store(1, Ordering::Release);
        let lane = |word| Lane {
            word,
            group: Some(0),
            kv_less: true,
            ..Lane::default()
        };
        let step = Step {
            lanes: vec![
                Lane {
                    tokens: vec![0, 0],
                    positions: vec![0, 1],
                    readout: Readout::Rows(vec![0, 1]),
                    inputs: vec![engine::fire::InputFeed { id: 0, channel }],
                    ..lane(rows)
                },
                lane(clip),
            ],
            voxels: vec![engine::fire::StepVoxels {
                lane: 1,
                clips: vec![[1, 1, 2]],
                payload: vec![70.0, 20.0, 50.0, 40.0, 80.0, 60.0],
                input: 1,
            }],
            ..Step::default()
        };
        let ticket = local
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .expect("both readings fire");
        let answered: Vec<&[f32]> = (ticket.steps[0].readouts.iter())
            .map(|read| read.values.as_slice())
            .collect();
        let twice = own.map(|v| 2.0 * v);
        assert_eq!(answered, [&twice[..], &[70.0, 80.0, 60.0]]);
    }

    /// The runtime counts the kv budget a load states in whole chunks of its
    /// list (`target / slots a chunk`, floored): every page of the target
    /// must be in them, or the pool closes short of it and the next ask
    /// fits nowhere.
    #[test]
    fn every_page_of_the_kv_target_is_in_whole_chunks() {
        let trace = poem::trace_hybrid("tiny-causal", &TinyCausal, Platform::Cuda);
        for pages in (1..=300).chain([2048, 4096]) {
            let mut request = load_request(trace.clone());
            request.budgets.max_lanes = 1;
            request.budgets.max_context = pages * PAGE;
            let mut backend = CpuBackend::deterministic(7);
            let facts = backend
                .open(ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord::default(),
                    request,
                    comm: Default::default(),
                    global_analysis: None,
                })
                .expect("open");
            let target = backend
                .drain_events()
                .iter()
                .find_map(|e| match e {
                    ShardEvent::CapacityChanged {
                        target_capacity_pages,
                        ..
                    } => Some(*target_capacity_pages),
                    _ => None,
                })
                .expect("capacity stated at open");
            let chunks = &facts.loaded.caps.chunks;
            let list = &chunks.shapes[0];
            let budget_chunks = target / list.slots_per_chunk;
            assert!(
                budget_chunks * list.slots_per_chunk >= pages,
                "{pages} pages stated as {target}: {budget_chunks} chunks of {}",
                list.slots_per_chunk
            );
            assert!(
                chunks.total_chunks > budget_chunks,
                "the null chunk and the budget's"
            );
            assert!(list.slot_bytes > 0, "a page at its layout's bytes");
            assert!(list.slot_bytes * u64::from(list.slots_per_chunk) <= chunks.chunk_bytes);
        }
    }

    #[test]
    fn cpu_backend_vm_pin_unpin_eviction_and_budget_events() {
        let trace = poem::trace_hybrid("tiny-causal", &TinyCausal, Platform::Cuda);
        let mut backend = CpuBackend::deterministic(7);
        backend
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_request(trace),
                comm: Default::default(),
                global_analysis: None,
            })
            .expect("open");
        let _ = backend.drain_events();

        // Allocate 6 KV pages, mark 4 as Droppable, shrink budget to 3 pages -> 3 evicted!
        let page_bytes = backend.pool_shape().page_bytes;
        backend
            .apply(vec![
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages: vec![10, 11, 12, 13, 14, 15],
                },
                ShardMutation::UnpinPages {
                    kind: PageKind::Kv,
                    pages: vec![12, 13, 14, 15],
                    mode: UnpinMode::Droppable,
                },
                ShardMutation::UpdateBudget {
                    device_bytes: Some(3 * page_bytes),
                    yield_ratio: 0.75,
                },
            ])
            .expect("apply budget shrink");

        let events = backend.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            ShardEvent::EvictedDroppable {
                kind: PageKind::Kv,
                pages
            } if pages.len() == 3
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            ShardEvent::CapacityChanged {
                target_capacity_pages: 3,
                pinned_pages: 2,
                ..
            }
        )));

        // Re-pinning an evicted page fails cleanly with Error::Exhausted.
        let err = backend
            .apply(vec![ShardMutation::PinPages {
                kind: PageKind::Kv,
                pages: vec![12],
            }])
            .expect_err("evicted page must fail PinPages");
        assert!(matches!(err, Error::Exhausted { .. }));

        // Fire with explicit StepControl on WaveSlot(2) records control cleanly.
        let step = step_for(0, vec![1, 2], vec![0, 1], 0);
        let ctrl = StepControl::from_step(&step, PAGE);
        let ack = backend
            .fire(FramePacket {
                frame_id: FrameId(9),
                wave_slot: WaveSlot(2),
                steps: vec![StepPacket {
                    step,
                    control: ControlPlan::Inline(ctrl.clone()),
                    inbound_cells: Vec::new(),
                }],
                barrier: false,
                cleared: engine::fire::TOP_RUNG,
            })
            .expect("fire");
        assert_eq!(ack.frame_id, FrameId(9));
        assert_eq!(backend.last_control(2), Some(&ctrl));
    }

    #[test]
    fn apply_rolls_back_on_error_and_free_evicts_kv_page_store() {
        let trace = poem::trace_hybrid("tiny-causal", &TinyCausal, Platform::Cuda);
        let mut backend = CpuBackend::deterministic(7);
        backend
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_request(trace),
                comm: Default::default(),
                global_analysis: None,
            })
            .expect("open");

        // Transactional apply: AllocPages followed by failing PinPages rolls back AllocPages.
        let err = backend
            .apply(vec![
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages: vec![42],
                },
                ShardMutation::PinPages {
                    kind: PageKind::Kv,
                    pages: vec![999],
                },
            ])
            .expect_err("PinPages(999) must fail");
        assert!(matches!(err, Error::Exhausted { .. }));
        assert!(
            !backend.pages.contains_key(&(PageKind::Kv, 42)),
            "failed apply batch must roll back earlier AllocPages(42)"
        );

        // FreePages must evict stale bytes from kv_page_store.
        backend.kv_page_store.insert(42, Default::default());
        backend
            .apply(vec![
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages: vec![42],
                },
                ShardMutation::FreePages {
                    kind: PageKind::Kv,
                    pages: vec![42],
                },
            ])
            .unwrap();
        assert!(
            !backend.kv_page_store.contains_key(&42),
            "FreePages must evict kv_page_store entry"
        );
    }
}
