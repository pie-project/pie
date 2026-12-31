//! Value-stream protocol types and shard-internal [`Backend`] trait (Rev 7 §2.2).
//!
//! Every wire type in this module is strictly value-only (`Serialize + Deserialize`):
//! zero closures, zero `Box<dyn Any>`, zero `&'static` borrows, zero I/O, and zero
//! thread primitives.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::adapter::AdapterRegistration;
use crate::caps::DeviceFacts;
use crate::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use crate::engine::{LaneFault, StepDone, StepOutcome, TapGroups, Tapped};
use crate::error::{Error, Result};
use crate::fire::{FireTicket, FrameId, Masking, Readout, Step};
use crate::load::{FireCeiling, LoadRequest, Loaded};
use crate::program::{
    BoundInstance, FireFacts, InstanceBinding, InstanceId, ProgramId, ProgramRegistration,
    ReadoutFacts,
};

pub const WIRE_PROTOCOL_VERSION: u32 = 1;

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let (mut hash, mut i) = (0xcbf2_9ce4_8422_2325u64, 0);
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

pub const POEM_IR_SCHEMA_HASH: u64 =
    fnv1a_64(concat!("pie-poem-ir:v1:", env!("CARGO_PKG_VERSION")).as_bytes());
pub const ETA_IR_SCHEMA_HASH: u64 =
    fnv1a_64(concat!("pie-eta-ir:v1:", env!("CARGO_PKG_VERSION")).as_bytes());

/// Handshake metadata verified by a shard before loading a trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardHandshake {
    pub protocol_version: u32,
    pub poem_ir_schema_hash: u64,
    pub eta_ir_schema_hash: u64,
    pub build_abi_stamp: String,
}

impl Default for ShardHandshake {
    fn default() -> Self {
        Self {
            protocol_version: WIRE_PROTOCOL_VERSION,
            poem_ir_schema_hash: POEM_IR_SCHEMA_HASH,
            eta_ir_schema_hash: ETA_IR_SCHEMA_HASH,
            build_abi_stamp: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

impl ShardHandshake {
    pub fn verify(&self, expected: &Self) -> Result<()> {
        if self.protocol_version != expected.protocol_version {
            return Err(Error::Load(format!(
                "wire protocol version mismatch: expected {}, got {}",
                expected.protocol_version, self.protocol_version
            )));
        }
        if self.poem_ir_schema_hash != expected.poem_ir_schema_hash {
            return Err(Error::Load(format!(
                "poem-ir schema hash mismatch: expected {:#018x}, got {:#018x}",
                expected.poem_ir_schema_hash, self.poem_ir_schema_hash
            )));
        }
        if self.eta_ir_schema_hash != expected.eta_ir_schema_hash {
            return Err(Error::Load(format!(
                "eta-ir schema hash mismatch: expected {:#018x}, got {:#018x}",
                expected.eta_ir_schema_hash, self.eta_ir_schema_hash
            )));
        }
        if self.build_abi_stamp != expected.build_abi_stamp {
            return Err(Error::Load(format!(
                "build ABI stamp mismatch: expected {:?}, got {:?}",
                expected.build_abi_stamp, self.build_abi_stamp
            )));
        }
        Ok(())
    }
}

/// Logical 4D mesh coordinate of a shard (`DP x EP x PP x TP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardCoord {
    pub dp_rank: u32,
    pub ep_rank: u32,
    pub ep_size: u32,
    pub pp_stage: u32,
    pub pp_size: u32,
    pub tp_rank: u32,
    pub tp_size: u32,
}

impl Default for ShardCoord {
    fn default() -> Self {
        Self {
            dp_rank: 0,
            ep_rank: 0,
            ep_size: 1,
            pp_stage: 0,
            pp_size: 1,
            tp_rank: 0,
            tp_size: 1,
        }
    }
}

impl ShardCoord {
    #[must_use]
    pub const fn pipeline_role(&self) -> PipelineRole {
        PipelineRole::from_stage(self.pp_stage, self.pp_size)
    }
    #[must_use]
    pub const fn owns_eta(&self) -> bool {
        self.pipeline_role().owns_eta() && self.tp_rank == 0
    }
}

pub use poem_ir::{CommId, PortId};

/// Explicit 4D parallelism dimensions (`--dp G --ep E --tp T --pp P`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshDims {
    pub dp: u32,
    pub ep: u32,
    pub pp: u32,
    pub tp: u32,
}

impl MeshDims {
    pub const fn single() -> Self {
        Self {
            dp: 1,
            ep: 1,
            pp: 1,
            tp: 1,
        }
    }
    #[must_use]
    pub const fn replica_shards(&self) -> u32 {
        self.pp.saturating_mul(self.tp)
    }
    #[must_use]
    pub const fn total_shards(&self) -> u32 {
        self.dp
            .saturating_mul(self.ep)
            .saturating_mul(self.pp)
            .saturating_mul(self.tp)
    }
    pub fn validate(&self) -> Result<()> {
        if self.dp == 0 || self.ep == 0 || self.pp == 0 || self.tp == 0 {
            return Err(Error::Invalid(format!(
                "MeshDims dimensions must all be >= 1, got {self:?}"
            )));
        }
        Ok(())
    }
}

impl Default for MeshDims {
    fn default() -> Self {
        Self::single()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PipelineRole {
    Solo,
    Head,
    Interior,
    Tail,
}

impl PipelineRole {
    #[must_use]
    pub const fn from_stage(pp_stage: u32, pp_size: u32) -> Self {
        if pp_size <= 1 {
            Self::Solo
        } else if pp_stage == 0 {
            Self::Head
        } else if pp_stage + 1 >= pp_size {
            Self::Tail
        } else {
            Self::Interior
        }
    }
    #[must_use]
    pub const fn owns_eta(self) -> bool {
        matches!(self, Self::Solo | Self::Tail)
    }
    #[must_use]
    pub const fn receives_upstream(self) -> bool {
        matches!(self, Self::Interior | Self::Tail)
    }
    #[must_use]
    pub const fn sends_downstream(self) -> bool {
        matches!(self, Self::Head | Self::Interior)
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct CohortId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAssignment {
    pub pp_stage: u32,
    pub tp_size: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub shard_ids: Vec<u32>,
    pub backend_kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardGroupPlan {
    pub replica_id: u32,
    pub mesh: MeshDims,
    pub stages: Vec<StageAssignment>,
    pub wave_depth: u32,
    #[serde(default)]
    pub comm: comm::CommConfig,
}

impl ShardGroupPlan {
    pub fn validate(&self) -> Result<()> {
        self.mesh.validate()?;
        if self.stages.len() != self.mesh.pp as usize {
            return Err(Error::Invalid(format!(
                "ShardGroupPlan has {} stages, expected pp={}",
                self.stages.len(),
                self.mesh.pp
            )));
        }
        if self.wave_depth < self.mesh.pp {
            return Err(Error::Invalid(format!(
                "ShardGroupPlan wave_depth ({}) must be >= pp ({})",
                self.wave_depth, self.mesh.pp
            )));
        }
        for (idx, s) in self.stages.iter().enumerate() {
            if s.pp_stage != idx as u32 {
                return Err(Error::Invalid(format!(
                    "stage index mismatch: expected {idx}, got {}",
                    s.pp_stage
                )));
            }
            if s.tp_size == 0 || s.shard_ids.len() != s.tp_size as usize {
                return Err(Error::Invalid(format!(
                    "stage {} has {} shard_ids for tp_size={}",
                    s.pp_stage,
                    s.shard_ids.len(),
                    s.tp_size
                )));
            }
            if s.layer_end < s.layer_start {
                return Err(Error::Invalid(format!(
                    "stage {} has inverted layer range {}..{}",
                    s.pp_stage, s.layer_start, s.layer_end
                )));
            }
        }
        self.comm
            .validate()
            .map_err(|e| Error::Invalid(e.to_string()))
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct WaveSlot(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PageKind {
    Kv,
    RsBuffer,
    WindowBuffer,
    Record,
}

/// What becomes of a page no fire reads when its device room is wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UnpinMode {
    /// Work set aside: moved to a tier below, never dropped.
    Preserve,
    /// Idle cache: dropped ([`ShardEvent::EvictedDroppable`]).
    Droppable,
    /// Idle cache its retention lets on the host: moved there where the
    /// tier has room past what is set aside, else dropped as
    /// [`UnpinMode::Droppable`] is, and dropped from there, the oldest
    /// first, when the tier's room is wanted. An engine with no host tier
    /// drops it.
    Movable,
}

impl UnpinMode {
    /// Whether the page is idle cache, which may be dropped.
    #[must_use]
    pub const fn is_idle(self) -> bool {
        !matches!(self, UnpinMode::Preserve)
    }
}

/// Static channel-holding policy advertised in [`ShardFacts`] (replaces per-channel RPCs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelHoldPolicy {
    #[default]
    None,
    All,
    DeviceOnly,
}

impl ChannelHoldPolicy {
    #[must_use]
    pub const fn holds(self, reg: &ChannelRegistration) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::DeviceOnly => matches!(reg.host_role, eta_ir::container::HostRole::None),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardLoadPlan {
    pub handshake: ShardHandshake,
    pub coord: ShardCoord,
    pub request: LoadRequest,
    #[serde(default)]
    pub comm: comm::CommConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_analysis: Option<poem_ir::GlobalAnalysis>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardFacts {
    pub kind: String,
    pub page_size: u32,
    pub loaded: Loaded,
    pub device_facts: Option<DeviceFacts>,
    pub readout_facts: ReadoutFacts,
    pub fire_ceiling: Option<FireCeiling>,
    pub tap_groups: Option<TapGroups>,
    pub cover_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_consensus_digest: Option<[u8; 32]>,
    pub committed_covers: Vec<String>,
    pub skips_measuring: bool,
    pub measured_at_load: Vec<String>,
    pub asynchronous: bool,
    pub disk_kv_tier: bool,
    pub supports_programs: bool,
    pub supports_channels: bool,
    #[serde(default)]
    pub channel_hold_policy: ChannelHoldPolicy,
    pub supports_peers: bool,
    pub supports_taps: bool,
    #[serde(default)]
    pub supports_vm_memory: bool,
    /// The shard packs the records of partly filled chunks to free whole ones.
    #[serde(default)]
    pub vm_packs_records: bool,
    #[serde(default)]
    pub vm_swap_pages: u32,
    #[serde(default)]
    pub vm_host_chunks: u32,
    #[serde(default)]
    pub vm_disk_chunks: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_layout: Option<state::ShardLayout>,
}

fn dtype_elem_bytes(dtype: poem_ir::Dtype) -> u64 {
    match dtype {
        poem_ir::Dtype::F32 | poem_ir::Dtype::I32 | poem_ir::Dtype::U32 => 4,
        poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16 | poem_ir::Dtype::I16 | poem_ir::Dtype::U16 => 2,
        poem_ir::Dtype::E4m3
        | poem_ir::Dtype::E5m2
        | poem_ir::Dtype::U8
        | poem_ir::Dtype::I8
        | poem_ir::Dtype::E8m0 => 1,
        _ => 2,
    }
}

/// Derives an immutable [`state::ShardLayout`] from a shard's loaded [`poem_ir::Trace`].
#[must_use]
pub fn shard_layout_from_trace(
    trace: &poem_ir::Trace,
    coord: ShardCoord,
    page_tokens: u32,
) -> state::ShardLayout {
    let tp_size = coord.tp_size.max(1);
    let tp_rank = coord.tp_rank.min(tp_size - 1);
    let shard_id = coord
        .pp_stage
        .saturating_mul(tp_size)
        .saturating_add(tp_rank);

    let (mut layers, mut recurrent_layers, mut windowed_layers) = (
        Vec::with_capacity(trace.caches.len()),
        Vec::new(),
        Vec::new(),
    );
    let mut recurrent_state_bytes = 0u64;

    for (idx, cache) in trace.caches.iter().enumerate() {
        let layer = idx as u32;
        match cache {
            poem_ir::CacheRow::Kv {
                planes,
                dtype,
                window,
                head_dim,
                shard,
                rows,
                ..
            } => {
                let plane_count = u32::try_from(planes.len()).unwrap_or(2);
                let hd = (*head_dim).max(1);
                let first_plane = planes.first().copied().unwrap_or(u64::from(hd));
                let local_heads = if plane_count == 1 {
                    1
                } else {
                    u32::try_from((first_plane / u64::from(hd)).max(1)).unwrap_or(1)
                };
                let kind = if let Some(w) = *window {
                    windowed_layers.push((layer, w));
                    state::LayerKind::WindowedKv { window: w }
                } else if plane_count == 1 {
                    state::LayerKind::Latent {
                        latent_dim: u32::try_from(first_plane).unwrap_or(hd),
                    }
                } else {
                    state::LayerKind::FullKv
                };
                let heads = if plane_count == 1 {
                    state::HeadDistribution::Replicated
                } else if matches!(shard, poem_ir::Split::Replicated) {
                    state::HeadDistribution::HeadSharded {
                        total_heads: local_heads,
                        head_start: 0,
                        head_count: local_heads,
                    }
                } else {
                    state::HeadDistribution::HeadSharded {
                        total_heads: local_heads.saturating_mul(tp_size),
                        head_start: tp_rank.saturating_mul(local_heads),
                        head_count: local_heads,
                    }
                };
                let encoding = match rows {
                    Some(poem_ir::KvRows::Fp8Mla576) => {
                        state::ElementEncoding::BlockScaled(state::BlockScaleFormat::Fp8Mla576)
                    }
                    Some(poem_ir::KvRows::Mx8) => {
                        state::ElementEncoding::BlockScaled(state::BlockScaleFormat::Mx8)
                    }
                    Some(poem_ir::KvRows::Nv4) => {
                        state::ElementEncoding::BlockScaled(state::BlockScaleFormat::Nv4)
                    }
                    Some(poem_ir::KvRows::Fp4Keys) => {
                        state::ElementEncoding::BlockScaled(state::BlockScaleFormat::Fp4Keys)
                    }
                    Some(poem_ir::KvRows::Fp8 { width }) => {
                        state::ElementEncoding::BlockScaled(state::BlockScaleFormat::Fp8 {
                            width: *width,
                        })
                    }
                    None => state::ElementEncoding::Dense {
                        dtype_bits: (dtype_elem_bytes(*dtype) * 8) as u32,
                    },
                };
                layers.push(state::LayerLayout {
                    layer,
                    kind,
                    planes: plane_count,
                    heads,
                    head_dim: if plane_count == 1 {
                        u32::try_from(first_plane).unwrap_or(hd)
                    } else {
                        hd
                    },
                    axis_order: state::PageAxisOrder::Nhd,
                    encoding,
                });
            }
            poem_ir::CacheRow::State { slab, dtype, .. } => {
                let elem_bytes = match dtype {
                    poem_ir::Dtype::F32 | poem_ir::Dtype::I32 | poem_ir::Dtype::U32 => 4,
                    poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16 => 2,
                    _ => 1,
                };
                let state_bytes = slab
                    .iter()
                    .copied()
                    .product::<u64>()
                    .saturating_mul(elem_bytes);
                recurrent_layers.push(layer);
                recurrent_state_bytes = recurrent_state_bytes.saturating_add(state_bytes);
                layers.push(state::LayerLayout {
                    layer,
                    kind: state::LayerKind::Recurrent { state_bytes },
                    planes: 0,
                    heads: state::HeadDistribution::Replicated,
                    head_dim: 0,
                    axis_order: state::PageAxisOrder::Nhd,
                    encoding: state::ElementEncoding::Dense {
                        dtype_bits: (elem_bytes * 8) as u32,
                    },
                });
            }
        }
    }

    let hybrid_boundary = (!recurrent_layers.is_empty() || !windowed_layers.is_empty()).then_some(
        state::HybridBoundaryLayout {
            recurrent_layers,
            windowed_layers,
            recurrent_state_bytes,
        },
    );
    state::ShardLayout {
        shard_id,
        pp_stage: coord.pp_stage,
        tp_rank,
        tp_size,
        page_tokens: page_tokens.max(1),
        layers,
        hybrid_boundary,
    }
}

mod u32_vec_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(values: &[u32], serializer: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        serializer.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u32>, D::Error> {
        if deserializer.is_human_readable() {
            return Vec::<u32>::deserialize(deserializer);
        }
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Vec<u32>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("packed le u32 bytes or seq")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                let (chunks, rem) = v.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(E::custom("u32 byte slice length not divisible by 4"));
                }
                Ok(chunks.iter().map(|&c| u32::from_le_bytes(c)).collect())
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(v) = seq.next_element::<u32>()? {
                    out.push(v);
                }
                Ok(out)
            }
        }
        deserializer.deserialize_bytes(V)
    }
}

/// Contiguous control buffer consumed by model Forward kernels (§2.2).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepControl {
    #[serde(default, with = "u32_vec_bytes")]
    pub tokens: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub qo_indptr: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub positions: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub kv_len: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub write_page: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub write_offset: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub fold_counts: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub readout_indices: Vec<u32>,
    #[serde(default)]
    pub mask_bits: Vec<Option<Masking>>,
    #[serde(default, with = "u32_vec_bytes")]
    pub beam_parents: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub rs_commit_bits: Vec<u32>,
    #[serde(default, with = "u32_vec_bytes")]
    pub adapter_slots: Vec<u32>,
}

impl StepControl {
    pub const NO_ADAPTER: u32 = u32::MAX;

    #[must_use]
    pub fn from_step(step: &Step, page_size: u32) -> StepControl {
        let page_size = page_size.max(1);
        let lane_count = step.lanes.len();
        let total_rows: usize = step.lanes.iter().map(|l| l.rows() as usize).sum();
        let has_mask = step.lanes.iter().any(|l| l.mask.is_some());
        let has_adapter = step.lanes.iter().any(|l| l.adapter.is_some());
        let has_fold = step
            .lanes
            .iter()
            .any(|l| matches!(l.rs, crate::fire::RsVerb::Fold));

        let mut c = StepControl {
            tokens: Vec::with_capacity(total_rows),
            qo_indptr: Vec::with_capacity(lane_count + 1),
            positions: Vec::with_capacity(total_rows),
            kv_len: Vec::with_capacity(lane_count),
            write_page: Vec::with_capacity(total_rows),
            write_offset: Vec::with_capacity(total_rows),
            fold_counts: if has_fold {
                Vec::with_capacity(lane_count)
            } else {
                Vec::new()
            },
            readout_indices: Vec::new(),
            mask_bits: if has_mask {
                Vec::with_capacity(lane_count)
            } else {
                Vec::new()
            },
            beam_parents: Vec::new(),
            rs_commit_bits: Vec::with_capacity(lane_count),
            adapter_slots: if has_adapter {
                Vec::with_capacity(lane_count)
            } else {
                Vec::new()
            },
        };
        c.qo_indptr.push(0);
        let mut cursor = 0u32;

        for lane in &step.lanes {
            let rows = lane.rows();
            c.tokens.extend_from_slice(&lane.tokens);
            if lane.tokens.len() < rows as usize {
                c.tokens
                    .resize(c.tokens.len() + (rows as usize - lane.tokens.len()), 0);
            }
            c.positions.extend_from_slice(&lane.positions);
            for i in lane.positions.len()..rows as usize {
                c.positions.push(lane.kv.held.saturating_add(i as u32));
            }
            let held = lane.kv.held;
            c.kv_len.push(held.saturating_add(rows));

            let kv_pages = lane.tables.first().map_or(&[][..], |(_, p)| p.as_slice());
            for r in 0..rows {
                let slot = held.saturating_add(r);
                c.write_page.push(
                    kv_pages
                        .get((slot / page_size) as usize)
                        .copied()
                        .unwrap_or(0),
                );
                c.write_offset.push(slot % page_size);
            }
            if has_fold {
                c.fold_counts
                    .push(if matches!(lane.rs, crate::fire::RsVerb::Fold) {
                        rows
                    } else {
                        0
                    });
            }
            match &lane.readout {
                Readout::Last if rows > 0 => c.readout_indices.push(cursor + rows - 1),
                Readout::Rows(idxs) => c
                    .readout_indices
                    .extend(idxs.iter().map(|&i| cursor.saturating_add(i))),
                Readout::Last | Readout::None => {}
            }
            if has_mask {
                c.mask_bits.push(lane.mask.clone());
            }
            c.rs_commit_bits.push(1);
            if has_adapter {
                c.adapter_slots
                    .push(lane.adapter.unwrap_or(Self::NO_ADAPTER));
            }
            cursor = cursor.saturating_add(rows);
            c.qo_indptr.push(cursor);
        }
        c
    }

    #[must_use]
    pub fn lanes(&self) -> usize {
        self.qo_indptr.len().saturating_sub(1)
    }
    #[must_use]
    pub fn rows(&self) -> u32 {
        self.qo_indptr.last().copied().unwrap_or(0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlPlan {
    Inline(StepControl),
    Overlay {
        host_base: StepControl,
        device_lane_mask: Vec<u64>,
        comm_id: CommId,
    },
}

impl ControlPlan {
    #[must_use]
    pub fn base(&self) -> &StepControl {
        match self {
            ControlPlan::Inline(c) | ControlPlan::Overlay { host_base: c, .. } => c,
        }
    }
    #[must_use]
    pub fn into_base(self) -> StepControl {
        match self {
            ControlPlan::Inline(c) | ControlPlan::Overlay { host_base: c, .. } => c,
        }
    }
    #[must_use]
    pub fn is_device_lane(&self, lane: usize) -> bool {
        match self {
            ControlPlan::Inline(_) => false,
            ControlPlan::Overlay {
                device_lane_mask, ..
            } => device_lane_mask
                .get(lane / 64)
                .is_some_and(|w| (w & (1u64 << (lane % 64))) != 0),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPacket {
    pub step: Step,
    pub control: ControlPlan,
    #[serde(default)]
    pub inbound_cells: Vec<(InstanceId, u32, Vec<u8>)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FramePacket {
    pub frame_id: FrameId,
    pub wave_slot: WaveSlot,
    pub steps: Vec<StepPacket>,
    /// [`crate::FrameSubmission::cleared`].
    pub cleared: u32,
    #[serde(default)]
    pub barrier: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameAck {
    pub frame_id: FrameId,
    pub steps: Vec<FireTicket>,
    #[serde(default)]
    pub refused: Vec<LaneFault>,
    #[serde(default)]
    pub live_tallies: Vec<(String, u64)>,
}

/// Declarative state transition or query sent in a batched `Apply(Vec<ShardMutation>)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShardMutation {
    RegisterProgram {
        reg: ProgramRegistration,
        #[serde(default)]
        prewarm_only: bool,
    },
    CloseProgram(ProgramId),
    BindInstance(InstanceBinding),
    CloseInstance(InstanceId),
    BeamList {
        instance: InstanceId,
        beam: u32,
    },
    RegisterAdapter(AdapterRegistration),
    OpenChannel(ChannelRegistration),
    CloseChannel(ChannelId),
    PublishChannel {
        instance: InstanceId,
        channel: u32,
        cell: Vec<u8>,
    },
    TakeChannel {
        instance: InstanceId,
        channel: u32,
    },
    /// Pushes `pages` to a pool under `logical_keys`, and beside them what
    /// the sequence holds where they end and no page does: its record
    /// (`record`, a [`PageKind::Record`] id), which a load whose sequences
    /// keep a recurrent state or a window must name.
    ExportKvToPool {
        pool_addr: String,
        logical_keys: Vec<[u8; 32]>,
        pages: Vec<u32>,
        #[serde(default)]
        record: Option<u32>,
    },
    /// Fetches such a run into `local_pages`, and its record into `record`.
    ImportKvFromPool {
        pool_addr: String,
        src_layouts: Vec<state::ShardLayout>,
        logical_keys: Vec<[u8; 32]>,
        local_pages: Vec<u32>,
        #[serde(default)]
        record: Option<u32>,
    },
    /// Keeps the shard's share of `slots` in its snapshot store
    /// ([`SnapshotSlots`]): each unit's bytes under their content, linked
    /// from the snapshot's own directory. A turn of it each time it is sent
    /// ([`ApplyResult::SlotsPending`]), the same until it is kept.
    SaveSlots(SnapshotSlots),
    /// Writes the shard's kept share of a snapshot into `slots` (fresh
    /// logical ids, unit for unit as saved); `digest` is what its save
    /// answered ([`ApplyResult::SlotsSaved`]), checked before a byte lands.
    /// A turn of it each time it is sent, as a save.
    LoadSlots {
        slots: SnapshotSlots,
        digest: [u8; 32],
    },
    /// The save or load `job` ([`SnapshotSlots::job`]) is asked for no
    /// more, whether it ended: what it holds goes, and what a save cut
    /// short wrote.
    EndSlots {
        job: u64,
    },
    /// Gives back the shard's share of a snapshot: its links, and each
    /// unit no other snapshot links.
    DropSlots {
        space: String,
        snapshot: String,
        shard: u32,
    },
    ResolveStepControl {
        step: Step,
        control: StepControl,
    },
    AllocPages {
        kind: PageKind,
        pages: Vec<u32>,
    },
    ClonePages {
        kind: PageKind,
        pairs: Vec<(u32, u32)>,
    },
    UnpinPages {
        kind: PageKind,
        pages: Vec<u32>,
        mode: UnpinMode,
    },
    PinPages {
        kind: PageKind,
        pages: Vec<u32>,
    },
    FreePages {
        kind: PageKind,
        pages: Vec<u32>,
    },
    EnsureFireTokens(u32),
    UpdateBudget {
        device_bytes: Option<u64>,
        yield_ratio: f32,
    },
    /// Asks the device again for the segments it refused, for a need of
    /// `chunks` free ones: one segment at least, then more until so many are
    /// free, it refuses again or the budget ends. Nothing where none was
    /// refused; what it backs is told as [`ShardEvent::CapacityChanged`].
    BackMore {
        chunks: u32,
    },
    /// The bytes of pool chunks the shard lends the engine's own weight
    /// caches (`WeightShape::lendable`), cut to at most `cap` where given
    /// (the loan split again within it): answers the bytes lent after, as
    /// `ApplyResult::U64`. The ranks of one tensor-parallel stage fire in
    /// lockstep, so the group cuts each to the least of them.
    CapWeightLoan(Option<u64>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ApplyResult {
    Unit,
    Bool(bool),
    U32(u32),
    U64(u64),
    OptBytes(Option<Vec<u8>>),
    U32Vec(Vec<u32>),
    ProgramRegistered {
        id: ProgramId,
        fire_facts: FireFacts,
    },
    BoundInstance(BoundInstance),
    RegisteredChannel(RegisteredChannel),
    StepControl(Box<StepControl>),
    KvExported {
        bytes_transferred: u64,
        layout: Box<state::ShardLayout>,
    },
    KvImported {
        bytes_transferred: u64,
    },
    /// A shard's share of a snapshot kept: the digest of its units' hashes
    /// in order, what they take, and what of that was not on disk before.
    SlotsSaved {
        digest: [u8; 32],
        bytes: u64,
        fresh: u64,
    },
    /// A turn of a snapshot's save or load is done and more is left: sent
    /// again, it goes on. `waits`: for the shard's disk, not its device.
    SlotsPending {
        waits: bool,
    },
}

/// What a shard answers of its share of a snapshot once kept
/// ([`ApplyResult::SlotsSaved`]): its digest, the bytes it takes, and what of
/// them was not on disk before.
pub type ShareKept = ([u8; 32], u64, u64);

/// What a turn of a snapshot's save or load came to, over every shard: the
/// whole of it, or that it is to be asked again, `waits` where each shard
/// not done waits for its disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotsTurn<T> {
    Done(T),
    Again { waits: bool },
}

/// A snapshot's slots as a shard keeps them (`ShardMutation::SaveSlots`).
///
/// A unit is one logical id: a kv, rs-list or window page, or a whole
/// record (every fixed shape's pieces). Each shard keeps its own share of
/// each unit (its heads, its layers) on its own machine, in the snapshot
/// store that machine names for itself (`pie shard --snapshot-dir`), in
/// `space` there (a tenant's): the units by content, `snapshot`'s directory
/// linking them in order, its own under `shard`. A load is to the same
/// topology: shard `k` reads what shard `k` kept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotSlots {
    /// The save or load these slots are of, its own until it ends
    /// ([`ShardMutation::EndSlots`]).
    pub job: u64,
    /// One path component: the space in each shard's store.
    pub space: String,
    pub snapshot: String,
    pub shard: u32,
    /// Logical ids, kind by kind, in the order the units are kept.
    pub slots: Vec<(PageKind, Vec<u32>)>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApplyAck {
    pub results: Vec<ApplyResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShardEvent {
    StepSettled {
        done: StepDone,
        outcome: StepOutcome,
        #[serde(default)]
        outbound_cells: Vec<(InstanceId, u32, Vec<u8>)>,
        #[serde(default)]
        outbound_drained: bool,
    },
    Tapped(Tapped),
    EvictedDroppable {
        kind: PageKind,
        pages: Vec<u32>,
    },
    CapacityChanged {
        target_capacity_pages: u32,
        /// [`crate::CapacityUpdate::guest_chunks`].
        guest_chunks: u32,
        /// [`crate::CapacityUpdate::guest_open`].
        guest_open: u32,
        /// [`crate::CapacityUpdate::refused_at`].
        refused_at: Option<u32>,
        pinned_pages: u32,
        max_fire_tokens: u32,
        pressure: f32,
        host_room: Option<i64>,
    },
    Fault(String),
}

/// Serializable error mirror of [`crate::Error`] with zero `&'static str` borrows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireError {
    Unsupported {
        verb: String,
        engine: String,
    },
    Invalid(String),
    NotResident {
        kind: String,
        id: u32,
    },
    Closed {
        what: String,
        id: u64,
    },
    Exhausted {
        resource: String,
        wanted: u64,
        available: u64,
    },
    GuestShort {
        runs: Vec<(u32, u32)>,
        singles: u32,
        free: u32,
        lacks: u32,
    },
    Impossible(String),
    Placement {
        chunks: Vec<u32>,
        reason: String,
    },
    DoesNotFit {
        needed: u64,
        room: u64,
        detail: String,
    },
    Load(String),
    Program(String),
    Device(String),
    Disconnected(String),
    TierFull(String),
    Lanes(Vec<LaneFault>),
    Claimed(String),
}

impl From<&Error> for WireError {
    fn from(err: &Error) -> Self {
        match err {
            Error::Unsupported { verb, engine } => Self::Unsupported {
                verb: (*verb).into(),
                engine: (*engine).into(),
            },
            Error::Invalid(s) => Self::Invalid(s.clone()),
            Error::NotResident { kind, id } => Self::NotResident {
                kind: (*kind).into(),
                id: *id,
            },
            Error::Closed { what, id } => Self::Closed {
                what: (*what).into(),
                id: *id,
            },
            Error::Exhausted {
                resource,
                wanted,
                available,
            } => Self::Exhausted {
                resource: (*resource).into(),
                wanted: *wanted,
                available: *available,
            },
            Error::GuestShort {
                runs,
                singles,
                free,
                lacks,
            } => Self::GuestShort {
                runs: runs.clone(),
                singles: *singles,
                free: *free,
                lacks: *lacks,
            },
            Error::Impossible(s) => Self::Impossible(s.clone()),
            Error::Placement { chunks, reason } => Self::Placement {
                chunks: chunks.clone(),
                reason: reason.clone(),
            },
            Error::DoesNotFit {
                needed,
                room,
                detail,
            } => Self::DoesNotFit {
                needed: *needed,
                room: *room,
                detail: detail.clone(),
            },
            Error::Load(s) => Self::Load(s.clone()),
            Error::Program(s) => Self::Program(s.clone()),
            Error::Device(s) => Self::Device(s.clone()),
            Error::Disconnected(s) => Self::Disconnected(s.clone()),
            Error::TierFull(s) => Self::TierFull(s.clone()),
            Error::Lanes(l) => Self::Lanes(l.clone()),
            Error::Claimed(r) => Self::Claimed(r.to_string()),
        }
    }
}

impl From<Error> for WireError {
    fn from(err: Error) -> Self {
        Self::from(&err)
    }
}

const KNOWN_KINDS: &[&str] = &[
    "cuda", "rocm", "metal", "vulkan", "wgpu", "xla", "cerebras", "cpu",
];
const KNOWN_RESOURCES: &[&str] = &[
    "kv_pages",
    "rs_buffer",
    "window_buffer",
    "records",
    "state_slots",
    "segments",
    "chunks",
    "contiguous_chunks",
    crate::error::FIRE_RUNG,
    "scratch_chunks",
    "channel_ring",
    "page_slots",
    "device",
    "host",
    "disk",
    "device memory",
    "adapter slots",
];
const KNOWN_VERBS: &[&str] = &[
    "register_program",
    "prewarm_programs",
    "close_program",
    "program_facts",
    "adapter_key",
    "fire_facts",
    "guest_state",
    "standing_after",
    "rebind_slots",
    "bind_instance",
    "close_instance",
    "beam_list",
    "register_adapter",
    "ring_facts",
    "register_channel",
    "close_channel",
    "publish_channel",
    "take_channel",
    "read_host_kv",
    "write_host_kv",
    "export_kv_to_pool",
    "import_kv_from_pool",
    "commit_segments",
    "release_segments",
    "evacuate",
    "copy_slots",
    "copy_kv",
    "copy_state",
    "weight_residency",
    "weight_uses",
];

fn intern(table: &'static [&'static str], s: &str, fallback: &'static str) -> &'static str {
    table.iter().copied().find(|&k| k == s).unwrap_or(fallback)
}

impl WireError {
    #[must_use]
    pub fn into_engine_error(self) -> Error {
        match self {
            Self::Unsupported { verb, engine } => {
                match KNOWN_VERBS.iter().copied().find(|&v| v == verb) {
                    Some(v) => Error::unsupported(intern(KNOWN_KINDS, &engine, "shard"), v),
                    None => Error::Invalid(format!("the {engine} engine does not serve `{verb}`")),
                }
            }
            Self::Invalid(s) => Error::Invalid(s),
            Self::NotResident { kind, id } => Error::NotResident {
                kind: intern(&["Kv", "RsBuffer", "WindowBuffer", "Record"], &kind, "page"),
                id,
            },
            Self::Closed { what, id } => Error::Closed {
                what: intern(&["instance", "channel", "program"], &what, "handle"),
                id,
            },
            Self::Exhausted {
                resource,
                wanted,
                available,
            } => Error::Exhausted {
                resource: intern(KNOWN_RESOURCES, &resource, "shard_resource"),
                wanted,
                available,
            },
            Self::GuestShort {
                runs,
                singles,
                free,
                lacks,
            } => Error::GuestShort {
                runs,
                singles,
                free,
                lacks,
            },
            Self::Impossible(s) => Error::Impossible(s),
            Self::Placement { chunks, reason } => Error::Placement { chunks, reason },
            Self::DoesNotFit {
                needed,
                room,
                detail,
            } => Error::DoesNotFit {
                needed,
                room,
                detail,
            },
            Self::Load(s) => Error::Load(s),
            Self::Program(s) => Error::Program(s),
            Self::Device(s) => Error::Device(s),
            Self::Disconnected(s) => Error::Disconnected(s),
            Self::TierFull(s) => Error::TierFull(s),
            Self::Lanes(l) => Error::Lanes(l),
            Self::Claimed(s) => Error::Program(format!("guest::claims refused: {s}")),
        }
    }
}

pub type EventSink = Arc<dyn Fn(ShardEvent) + Send + Sync>;

/// Shard-internal execution backend trait (§2.2).
pub trait Backend: Send {
    fn kind(&self) -> &str;
    fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts>;
    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck>;
    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck>;
    /// Solo (`P = 1`) local fast path avoiding per-fire `StepControl` and
    /// `live_tallies` allocations that are only consumed across process
    /// boundaries. Defaults to wrapping `frame` in a `FramePacket` and calling
    /// [`Self::fire`].
    fn fire_local(
        &mut self,
        frame_id: FrameId,
        frame: &crate::fire::FrameSubmission,
        page_size: u32,
        barrier: bool,
    ) -> Result<crate::fire::FrameTicket> {
        let steps = frame
            .steps
            .iter()
            .map(|step| StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(step, page_size)),
                step: step.clone(),
                inbound_cells: Vec::new(),
            })
            .collect();
        let ack = self.fire(FramePacket {
            frame_id,
            wave_slot: WaveSlot(0),
            steps,
            cleared: frame.cleared,
            barrier,
        })?;
        Ok(crate::fire::FrameTicket {
            id: ack.frame_id,
            steps: ack.steps,
            refused: ack.refused,
        })
    }
    fn drain_events(&mut self) -> Vec<ShardEvent> {
        Vec::new()
    }
    fn set_event_sink(&mut self, _sink: EventSink) {}
    fn bind_thread(&mut self) -> Result<()> {
        Ok(())
    }
    fn live(&self) -> crate::live::Live {
        crate::live::Live::armed()
    }
    fn host_room(&self) -> Option<crate::HostRoom> {
        None
    }
    /// The widest fire the engine serves, stated before any load
    /// ([`crate::driver::DeviceDriver::fire_ceiling`]): what a coordinator
    /// asks this shard's load for.
    fn fire_ceiling(&self) -> Option<FireCeiling> {
        None
    }
    fn committed_covers_static(&self) -> &'static [&'static str] {
        &[]
    }
    fn set_piggyback_channels(&mut self, _enabled: bool) {}
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WireRequest {
    Open(Box<ShardLoadPlan>),
    Apply(Vec<ShardMutation>),
    DrainEvents,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WireResponse {
    Opened(std::result::Result<Box<ShardFacts>, WireError>),
    Applied(std::result::Result<ApplyAck, WireError>),
    Events(Vec<ShardEvent>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::{KvDelta, Lane};

    #[test]
    fn step_control_round_trips_mixed_lanes() {
        let step = Step {
            lanes: vec![
                Lane {
                    slot: 0,
                    tokens: vec![10, 11, 12],
                    positions: vec![0, 1, 2],
                    kv: KvDelta {
                        held: 0,
                        ..KvDelta::default()
                    },
                    readout: Readout::Last,
                    adapter: Some(2),
                    ..Lane::default()
                },
                Lane {
                    slot: 1,
                    tokens: vec![99],
                    positions: vec![16],
                    kv: KvDelta {
                        held: 16,
                        ..KvDelta::default()
                    },
                    readout: Readout::Last,
                    ..Lane::default()
                },
            ],
            ..Step::default()
        };
        let ctrl = StepControl::from_step(&step, 16);
        assert_eq!((ctrl.lanes(), ctrl.rows()), (2, 4));
        assert_eq!(ctrl.qo_indptr, vec![0, 3, 4]);
        assert_eq!(ctrl.kv_len, vec![3, 17]);
        assert_eq!(ctrl.readout_indices, vec![2, 3]);
        assert_eq!(ctrl.adapter_slots, vec![2, StepControl::NO_ADAPTER]);

        let plan = ControlPlan::Overlay {
            host_base: ctrl,
            device_lane_mask: vec![0b10],
            comm_id: CommId(7),
        };
        assert!(!plan.is_device_lane(0) && plan.is_device_lane(1));
    }
}
