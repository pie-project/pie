//! Value-stream protocol types and shard-internal [`Backend`] trait (Rev 7 §2.2).
//!
//! Every wire type in this module is strictly value-only (`Serialize + Deserialize`):
//! zero closures, zero `Box<dyn Any>`, zero `&'static` borrows, zero I/O, and zero
//! thread primitives. `crates/shard` transports these types over `Shard::local`,
//! `Shard::loopback`, or remote network links.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::adapter::AdapterRegistration;
use crate::caps::DeviceFacts;
use crate::channel::{ChannelId, ChannelRegistration, RegisteredChannel};
use crate::chunk::{ChunkTable, Evacuation, ShapeId, SlotCopy, WeightResidency, WeightUses};
use crate::engine::{Landing, LaneFault, StepDone, StepOutcome, TapGroups, Tapped};
use crate::error::{Error, Result};
use crate::fire::{FireTicket, FrameId, Masking, Readout, Step};
use crate::load::{FireCeiling, LoadRequest, Loaded, Reload, Reloaded};
use crate::program::{
    BindExtents, BoundInstance, FireFacts, GuestState, InstanceBinding, InstanceId, ProgramFacts,
    ProgramId, ProgramRegistration, ReadoutFacts, Rebind, RingFacts,
};
use crate::transfer::{KvCopy, KvHandle, StateCopy};

/// Current wire protocol version verified during `Open(ShardLoadPlan)` and TLS handshake.
pub const WIRE_PROTOCOL_VERSION: u32 = 1;

/// Deterministic compile-time FNV-1a 64-bit hash helper for IR schema stamps.
const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

/// Frozen `poem-ir` wire schema hash validated across remote shard connections.
pub const POEM_IR_SCHEMA_HASH: u64 = fnv1a_64(concat!("pie-poem-ir:v1:", env!("CARGO_PKG_VERSION")).as_bytes());

/// Frozen `eta-ir` wire schema hash validated across remote shard connections.
pub const ETA_IR_SCHEMA_HASH: u64 = fnv1a_64(concat!("pie-eta-ir:v1:", env!("CARGO_PKG_VERSION")).as_bytes());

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
    /// Verifies that `self` matches `expected` across protocol version, IR schema
    /// hashes, and build ABI stamp.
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
    /// Pipeline role of this shard's stage within `0..pp_size`.
    #[must_use]
    pub const fn pipeline_role(&self) -> PipelineRole {
        PipelineRole::from_stage(self.pp_stage, self.pp_size)
    }

    /// True if this shard is the sole Eta/sampling owner for its replica
    /// (`Stage P-1, TP Rank 0`, Rev 7 §2.3).
    #[must_use]
    pub const fn owns_eta(&self) -> bool {
        self.pipeline_role().owns_eta() && self.tp_rank == 0
    }
}

/// Canonical communicator and global port IDs frozen in `pie-poem-ir`.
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

    /// Number of shards participating in a single `ShardGroup` replica (`PP x TP`).
    #[must_use]
    pub const fn replica_shards(&self) -> u32 {
        self.pp.saturating_mul(self.tp)
    }

    /// Total shards across all replicas and EP peers (`DP x EP x PP x TP`).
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

/// Role of a pipeline stage within a `P`-stage `ShardGroup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PipelineRole {
    /// Single-stage pipeline (`P == 1`): receives inputs and owns Eta.
    Solo,
    /// First stage (`pp_stage == 0, P > 1`): receives inputs, sends activations downstream.
    Head,
    /// Middle stage (`0 < pp_stage < P-1`): receives upstream, sends downstream.
    Interior,
    /// Final stage (`pp_stage == P-1, P > 1`): receives upstream and owns Eta on Rank 0.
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

/// Micro-batch cohort identifier for `P`-quorum pipeline scheduling (`0..W`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct CohortId(pub u32);

/// Value-only addressable peer transfer endpoint for sharded P/D and Pool handoff.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PeerTransferEndpoint {
    pub shard_id: u32,
    pub node_id: String,
    pub address: String,
    pub transport: comm::CommTransportKind,
}

/// Layer and shard assignment for one pipeline stage inside a [`ShardGroupPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAssignment {
    pub pp_stage: u32,
    pub tp_size: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub shard_ids: Vec<u32>,
    pub backend_kind: String,
}

/// Complete declarative plan for one model replica (`1 Runtime Process = 1 ShardGroup`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardGroupPlan {
    pub replica_id: u32,
    pub mesh: MeshDims,
    pub stages: Vec<StageAssignment>,
    /// Number of in-flight pipeline wave slots (`W >= mesh.pp`).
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
        for (idx, stage) in self.stages.iter().enumerate() {
            if stage.pp_stage != idx as u32 {
                return Err(Error::Invalid(format!(
                    "stage index mismatch: expected {idx}, got {}",
                    stage.pp_stage
                )));
            }
            if stage.tp_size == 0 || stage.shard_ids.len() != stage.tp_size as usize {
                return Err(Error::Invalid(format!(
                    "stage {} has {} shard_ids for tp_size={}",
                    stage.pp_stage,
                    stage.shard_ids.len(),
                    stage.tp_size
                )));
            }
            if stage.layer_end < stage.layer_start {
                return Err(Error::Invalid(format!(
                    "stage {} has inverted layer range {}..{}",
                    stage.pp_stage, stage.layer_start, stage.layer_end
                )));
            }
        }
        self.comm
            .validate()
            .map_err(|e| Error::Invalid(e.to_string()))?;
        Ok(())
    }
}

/// Pipeline wave slot index (`0..W`) indexing per-shard `StepControl[wave_slot]` rings.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct WaveSlot(pub u32);

/// Logical page pool kind in the VM `Pin`/`Unpin` contract (§2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PageKind {
    Kv,
    RsBuffer,
    WindowBuffer,
}

/// Reclamation mode for `UnpinPages` / `UnpinRecords` (§2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnpinMode {
    /// Must be swapped to an off-device tier before physical reclamation.
    Preserve,
    /// May be dropped outright under memory pressure (emits `EvictedDroppable`).
    Droppable,
}

/// Request sent on `Open`: verifies ABI/version and loads the shard's trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardLoadPlan {
    pub handshake: ShardHandshake,
    pub coord: ShardCoord,
    pub request: LoadRequest,
    /// Communicator channels (`TP`, `PP` edges, `EP`, `OverlayFeedback`) bound to this shard.
    #[serde(default)]
    pub comm: comm::CommConfig,
    /// Frozen whole-model analysis (`ClassTable`, `Facts`, global `decoder_layers`, `PortRoute`s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_analysis: Option<poem_ir::GlobalAnalysis>,
}

/// Immutable post-load facts returned by value once from `Open(ShardLoadPlan)`.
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
    pub committed_covers: Vec<String>,
    pub skips_measuring: bool,
    pub measured_at_load: Vec<String>,
    pub asynchronous: bool,
    pub disk_kv_tier: bool,
    pub supports_programs: bool,
    pub supports_channels: bool,
    pub supports_pool: bool,
    pub supports_tiers: bool,
    pub supports_weights: bool,
    pub supports_peers: bool,
    pub supports_taps: bool,
    /// True when the shard autonomously owns physical chunks, segments, rungs,
    /// guest roles, and tiers behind the logical VM `Pin`/`Unpin` contract.
    #[serde(default)]
    pub supports_vm_memory: bool,
    /// Immutable per-shard state layout descriptor published for direct P/D
    /// resharding and Pool transfers (`state::reshard::plan`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_layout: Option<state::ShardLayout>,
}

/// Derives an immutable [`state::ShardLayout`] from a shard's loaded [`poem_ir::Trace`],
/// mesh [`ShardCoord`], and `page_tokens` so every backend publishes accurate state
/// geometry in [`ShardFacts::shard_layout`] for `state::reshard::plan` (Rev 7 §2.7).
#[must_use]
pub fn shard_layout_from_trace(
    trace: &poem_ir::Trace,
    coord: ShardCoord,
    page_tokens: u32,
) -> state::ShardLayout {
    let tp_size = coord.tp_size.max(1);
    let tp_rank = coord.tp_rank.min(tp_size - 1);
    let shard_id = coord.pp_stage.saturating_mul(tp_size).saturating_add(tp_rank);

    let mut layers = Vec::with_capacity(trace.caches.len());
    let mut recurrent_layers = Vec::new();
    let mut windowed_layers = Vec::new();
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
                let heads = if plane_count == 1 || matches!(shard, poem_ir::Split::Replicated) {
                    if plane_count == 1 {
                        state::HeadDistribution::Replicated
                    } else {
                        state::HeadDistribution::HeadSharded {
                            total_heads: local_heads,
                            head_start: 0,
                            head_count: local_heads,
                        }
                    }
                } else {
                    state::HeadDistribution::HeadSharded {
                        total_heads: local_heads.saturating_mul(tp_size),
                        head_start: tp_rank.saturating_mul(local_heads),
                        head_count: local_heads,
                    }
                };
                let encoding = match rows {
                    Some(poem_ir::KvRows::V4) => {
                        state::ElementEncoding::BlockScaled(state::BlockScaleFormat::V4)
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
                    None => {
                        let bits = match dtype {
                            poem_ir::Dtype::F32 | poem_ir::Dtype::I32 | poem_ir::Dtype::U32 => 32,
                            poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16 | poem_ir::Dtype::I16 | poem_ir::Dtype::U16 => 16,
                            poem_ir::Dtype::E4m3 | poem_ir::Dtype::E5m2 | poem_ir::Dtype::U8 | poem_ir::Dtype::I8 | poem_ir::Dtype::E8m0 => 8,
                            _ => 16,
                        };
                        state::ElementEncoding::Dense { dtype_bits: bits }
                    }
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
                let elems: u64 = slab.iter().copied().product();
                let elem_bytes: u64 = match dtype {
                    poem_ir::Dtype::F32 | poem_ir::Dtype::I32 | poem_ir::Dtype::U32 => 4,
                    poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16 => 2,
                    _ => 1,
                };
                let state_bytes = elems.saturating_mul(elem_bytes);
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

    let hybrid_boundary = if !recurrent_layers.is_empty() || !windowed_layers.is_empty() {
        Some(state::HybridBoundaryLayout {
            recurrent_layers,
            windowed_layers,
            recurrent_state_bytes,
        })
    } else {
        None
    };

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

/// Encodes `Vec<u32>` as a single little-endian byte buffer on binary formats
/// (1 header + bulk copy instead of per-element MessagePack tags).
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
        struct BytesVisitor;
        impl<'de> serde::de::Visitor<'de> for BytesVisitor {
            type Value = Vec<u32>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("packed little-endian u32 byte slice or u32 sequence")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                let (chunks, rem) = v.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(E::custom("u32 byte slice length not divisible by 4"));
                }
                let mut out = Vec::with_capacity(chunks.len());
                for &chunk in chunks {
                    out.push(u32::from_le_bytes(chunk));
                }
                Ok(out)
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
        if deserializer.is_human_readable() {
            Vec::<u32>::deserialize(deserializer)
        } else {
            deserializer.deserialize_bytes(BytesVisitor)
        }
    }
}

/// Contiguous control buffer consumed by model Forward kernels (§2.2).
///
/// Covers all 9 `eta_ir::registry::Port` roles plus execution metadata so
/// Forward kernels never reference `Programs`, `Channels`, or `Adapters`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepControl {
    /// Packed token IDs across all lanes of this step.
    #[serde(default, with = "u32_vec_bytes")]
    pub tokens: Vec<u32>,
    /// Row indptr per lane (`len == lanes + 1`).
    #[serde(default, with = "u32_vec_bytes")]
    pub qo_indptr: Vec<u32>,
    /// Position IDs aligned with `tokens`.
    #[serde(default, with = "u32_vec_bytes")]
    pub positions: Vec<u32>,
    /// Per-lane KV length (including this step's rows).
    #[serde(default, with = "u32_vec_bytes")]
    pub kv_len: Vec<u32>,
    /// Per-row KV write target page index.
    #[serde(default, with = "u32_vec_bytes")]
    pub write_page: Vec<u32>,
    /// Per-row KV write offset within page.
    #[serde(default, with = "u32_vec_bytes")]
    pub write_offset: Vec<u32>,
    /// Per-lane fold counts (when Eta Prologue/Epilogue sets `Fold`).
    #[serde(default, with = "u32_vec_bytes")]
    pub fold_counts: Vec<u32>,
    /// Packed row indices to read out into logits/readout buffers.
    #[serde(default, with = "u32_vec_bytes")]
    pub readout_indices: Vec<u32>,
    /// Per-lane optional attention mask (empty when no lane sets a mask).
    #[serde(default)]
    pub mask_bits: Vec<Option<Masking>>,
    /// Per-lane beam parent indices (empty when beam search is inactive).
    #[serde(default, with = "u32_vec_bytes")]
    pub beam_parents: Vec<u32>,
    /// Per-lane recurrent-state commit words (`Run::lay_gate`).
    #[serde(default, with = "u32_vec_bytes")]
    pub rs_commit_bits: Vec<u32>,
    /// Per-lane adapter slot IDs (`u32::MAX` = no adapter; empty when none active).
    #[serde(default, with = "u32_vec_bytes")]
    pub adapter_slots: Vec<u32>,
}

impl StepControl {
    /// Sentinel value in `adapter_slots` indicating a lane has no active adapter.
    pub const NO_ADAPTER: u32 = u32::MAX;

    /// Builds a host-staged [`StepControl`] from an existing [`Step`] and `page_size`.
    #[must_use]
    pub fn from_step(step: &Step, page_size: u32) -> StepControl {
        let page_size = page_size.max(1);
        let lane_count = step.lanes.len();
        let total_rows: usize = step.lanes.iter().map(|l| l.rows() as usize).sum();

        let mut tokens = Vec::with_capacity(total_rows);
        let mut qo_indptr = Vec::with_capacity(lane_count + 1);
        let mut positions = Vec::with_capacity(total_rows);
        let mut kv_len = Vec::with_capacity(lane_count);
        let mut write_page = Vec::with_capacity(total_rows);
        let mut write_offset = Vec::with_capacity(total_rows);
        let mut fold_counts = Vec::new();
        let mut readout_indices = Vec::new();
        let has_any_mask = step.lanes.iter().any(|l| l.mask.is_some());
        let has_any_adapter = step.lanes.iter().any(|l| l.adapter.is_some());
        let has_any_fold = step
            .lanes
            .iter()
            .any(|l| matches!(l.rs, crate::fire::RsVerb::Fold));
        let mut mask_bits = if has_any_mask {
            Vec::with_capacity(lane_count)
        } else {
            Vec::new()
        };
        let mut rs_commit_bits = Vec::with_capacity(lane_count);
        let mut adapter_slots = if has_any_adapter {
            Vec::with_capacity(lane_count)
        } else {
            Vec::new()
        };
        if has_any_fold {
            fold_counts.reserve(lane_count);
        }

        qo_indptr.push(0);
        let mut row_cursor: u32 = 0;

        for lane in &step.lanes {
            let rows = lane.rows();
            tokens.extend_from_slice(&lane.tokens);
            if lane.tokens.len() < rows as usize {
                tokens.resize(tokens.len() + (rows as usize - lane.tokens.len()), 0);
            }
            positions.extend_from_slice(&lane.positions);
            if lane.positions.len() < rows as usize {
                for i in lane.positions.len()..rows as usize {
                    positions.push(lane.kv.held.saturating_add(i as u32));
                }
            }

            let held = lane.kv.held;
            kv_len.push(held.saturating_add(rows));

            let kv_pages = lane
                .tables
                .first()
                .map(|(_, pages)| pages.as_slice())
                .unwrap_or(&[]);
            for r in 0..rows {
                let slot = held.saturating_add(r);
                let page_idx = (slot / page_size) as usize;
                let offset = slot % page_size;
                write_page.push(kv_pages.get(page_idx).copied().unwrap_or(0));
                write_offset.push(offset);
            }

            if has_any_fold {
                let fold = match lane.rs {
                    crate::fire::RsVerb::Fold => rows,
                    _ => 0,
                };
                fold_counts.push(fold);
            }

            match &lane.readout {
                Readout::Last if rows > 0 => {
                    readout_indices.push(row_cursor + rows - 1);
                }
                Readout::Rows(idxs) => {
                    for &idx in idxs {
                        readout_indices.push(row_cursor.saturating_add(idx));
                    }
                }
                Readout::Last | Readout::None => {}
            }

            if has_any_mask {
                mask_bits.push(lane.mask.clone());
            }
            rs_commit_bits.push(1);
            if has_any_adapter {
                adapter_slots.push(lane.adapter.unwrap_or(Self::NO_ADAPTER));
            }

            row_cursor = row_cursor.saturating_add(rows);
            qo_indptr.push(row_cursor);
        }

        StepControl {
            tokens,
            qo_indptr,
            positions,
            kv_len,
            write_page,
            write_offset,
            fold_counts,
            readout_indices,
            mask_bits,
            beam_parents: Vec::new(),
            rs_commit_bits,
            adapter_slots,
        }
    }

    /// Number of lanes encoded in this control buffer.
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.qo_indptr.len().saturating_sub(1)
    }

    /// Total rows across all lanes encoded in this control buffer.
    #[must_use]
    pub fn rows(&self) -> u32 {
        self.qo_indptr.last().copied().unwrap_or(0)
    }
}

/// How a shard obtains [`StepControl`] for a step (§2.2 mixed-batch safe).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlPlan {
    /// Complete host-staged or in-process Eta-resolved control buffer.
    Inline(StepControl),
    /// Pure or mixed `DecodeEnvelope` GPU loop: `host_base` carries host-known
    /// prefill lanes and decode append geometry; lanes marked in `device_lane_mask`
    /// overlay device-generated tokens and commit bits received on `comm_id`.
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
            ControlPlan::Inline(ctrl) => ctrl,
            ControlPlan::Overlay { host_base, .. } => host_base,
        }
    }

    #[must_use]
    pub fn into_base(self) -> StepControl {
        match self {
            ControlPlan::Inline(ctrl) => ctrl,
            ControlPlan::Overlay { host_base, .. } => host_base,
        }
    }

    /// Returns whether lane `lane` receives its token/commit overlay from `comm_id`.
    #[must_use]
    pub fn is_device_lane(&self, lane: usize) -> bool {
        match self {
            ControlPlan::Inline(_) => false,
            ControlPlan::Overlay {
                device_lane_mask, ..
            } => device_lane_mask
                .get(lane / 64)
                .is_some_and(|word| (word & (1u64 << (lane % 64))) != 0),
        }
    }
}

/// Single step payload inside a [`FramePacket`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPacket {
    pub step: Step,
    pub control: ControlPlan,
    /// Inbound channel cells delivered synchronously ahead of this step.
    #[serde(default)]
    pub inbound_cells: Vec<(InstanceId, u32, Vec<u8>)>,
}

/// Sole execution trigger sent on `Fire(FramePacket)` (§2.2).
///
/// Preserves multi-step frames (`1..=Runahead::STEPS_MAX`) for exact `P = 1`
/// identity with `main`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FramePacket {
    pub frame_id: FrameId,
    pub wave_slot: WaveSlot,
    pub steps: Vec<StepPacket>,
}

/// Acknowledgement returned from `Fire(FramePacket)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameAck {
    pub frame_id: FrameId,
    pub steps: Vec<FireTicket>,
    #[serde(default)]
    pub refused: Vec<LaneFault>,
}

/// Declarative state transition or query sent in a batched `Apply(Vec<ShardMutation>)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShardMutation {
    // --- Programs & Instances ---
    RegisterProgram(ProgramRegistration),
    PrewarmPrograms(Vec<ProgramRegistration>),
    CloseProgram(ProgramId),
    ProgramFacts(ProgramId),
    AdapterKey(InstanceBinding),
    FireFacts {
        program: ProgramId,
        extents: BindExtents,
    },
    GuestState {
        program: ProgramId,
        extents: BindExtents,
        geometry: eta_ir::registry::GeometryClass,
    },
    StandingAfter(InstanceBinding),
    RebindSlots(Rebind),
    BindInstance(InstanceBinding),
    CloseInstance(InstanceId),
    BeamList {
        instance: InstanceId,
        beam: u32,
    },
    RegisterAdapter(AdapterRegistration),

    // --- Channels ---
    ChannelHolds(ChannelRegistration),
    RingFacts(ChannelRegistration),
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

    // --- Phase 0a #1709 Pool / Tiers / Weights / Peers Adapter Verbs ---
    CommitSegments(u32),
    ReleaseSegments(u32),
    CommitSpan(u32),
    ReleaseSpan(u32),
    SetRung {
        from: u32,
        to: u32,
    },
    Evacuate(Evacuation),
    ChunkTable,
    SetWeightResidency(WeightResidency),
    WeightUses,
    ReloadWeights(Reload),
    CopySlots(SlotCopy),
    CopySlotsLanding {
        copy: SlotCopy,
        token: u64,
    },
    SettleTiers,
    ReadTierSlots(Vec<(ShapeId, Vec<u32>)>),
    WriteTierSlots {
        slots: Vec<(ShapeId, Vec<u32>)>,
        bytes: Vec<u8>,
    },
    CopyKv(KvCopy),
    CopyState(StateCopy),
    ReadPeerKv(Vec<u32>),
    WritePeerKv {
        slots: Vec<u32>,
        bytes: Vec<u8>,
    },
    /// Export local KV (+ hybrid) pages directly from this shard to a TCP `pie pool`
    /// (Rev 7 §4.1, zero KV bytes returned to the Runtime process).
    ExportKvToPool {
        pool_addr: String,
        logical_keys: Vec<[u8; 32]>,
        pages: Vec<u32>,
    },
    /// Import and reshard KV (+ hybrid) pages directly from a TCP `pie pool` into
    /// this shard's local pages using `state::reshard::plan` (Rev 7 §4.1, zero KV bytes
    /// routed through the Runtime process).
    ImportKvFromPool {
        pool_addr: String,
        src_layouts: Vec<state::ShardLayout>,
        logical_keys: Vec<[u8; 32]>,
        local_pages: Vec<u32>,
    },

    // --- Execution / Settlement Control ---
    ExpectFire(Step),
    PublishLanded,
    SettleFrame(FrameId),
    /// Resolve `Stage::Prologue` + `DecodeEnvelope` ports (`Port::EmbedTokens`)
    /// on the Eta owner (Stage `P-1` Rank 0) ahead of broadcasting a concrete
    /// [`StepControl`] across `PP x TP` shards.
    ResolveStepControl {
        step: Step,
        control: StepControl,
    },
    /// Snapshot of this shard's [`crate::live::Live`] serving fire counters.
    LiveTallies,

    // --- Phase 0b Logical VM Pin/Unpin & Budget Contract (§2.4) ---
    AllocPages {
        kind: PageKind,
        pages: Vec<u32>,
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
    AllocRecord(u32),
    ForkRecord {
        src: u32,
        dst: u32,
    },
    UnpinRecords {
        records: Vec<u32>,
        mode: UnpinMode,
    },
    PinRecords(Vec<u32>),
    FreeRecords(Vec<u32>),
    EnsureFireTokens(u32),
    UpdateBudget {
        device_bytes: Option<u64>,
        yield_ratio: f32,
    },
}

/// Per-mutation response inside [`ApplyAck`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ApplyResult {
    Unit,
    Bool(bool),
    U32(u32),
    U64(u64),
    OptU128(Option<u128>),
    Bytes(Vec<u8>),
    OptBytes(Option<Vec<u8>>),
    U32Vec(Vec<u32>),
    ProgramId(ProgramId),
    ProgramFacts(ProgramFacts),
    FireFacts(FireFacts),
    GuestState(GuestState),
    BoundInstance(BoundInstance),
    RingFacts(Option<RingFacts>),
    RegisteredChannel(RegisteredChannel),
    ChunkTable(ChunkTable),
    WeightUses(WeightUses),
    Reloaded(Reloaded),
    SettledFrame(Vec<FireTicket>),
    StepControl(Box<StepControl>),
    LiveTallies(Vec<(String, u64)>),
    /// Metadata-only ack for [`ShardMutation::ExportKvToPool`] (zero raw KV bytes).
    KvExported {
        bytes_transferred: u64,
        layout: Box<state::ShardLayout>,
    },
    /// Metadata-only ack for [`ShardMutation::ImportKvFromPool`] (zero raw KV bytes).
    KvImported {
        bytes_transferred: u64,
    },
}

/// Batched acknowledgement returned from `Apply(Vec<ShardMutation>)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApplyAck {
    pub results: Vec<ApplyResult>,
}

/// Server-push event emitted by a shard on its event stream (§2.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShardEvent {
    StepSettled {
        done: StepDone,
        outcome: StepOutcome,
        #[serde(default)]
        outbound_cells: Vec<(InstanceId, u32, Vec<u8>)>,
        /// True when the shard drained all ready host-reader channels into
        /// `outbound_cells` on settlement, eliminating fallback `TakeChannel` RPCs.
        #[serde(default)]
        outbound_drained: bool,
    },
    Tapped(Tapped),
    CopyLanded {
        token: u64,
        landing: Landing,
    },
    EvictedDroppable {
        kind: PageKind,
        pages: Vec<u32>,
    },
    CapacityChanged {
        target_capacity_pages: u32,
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
    Closed {
        what: String,
        id: u64,
    },
    Exhausted {
        resource: String,
        wanted: u64,
        available: u64,
    },
    Impossible(String),
    Placement {
        chunks: Vec<u32>,
        reason: String,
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
            Error::Unsupported { verb, engine } => WireError::Unsupported {
                verb: (*verb).to_string(),
                engine: (*engine).to_string(),
            },
            Error::Invalid(s) => WireError::Invalid(s.clone()),
            Error::Closed { what, id } => WireError::Closed {
                what: (*what).to_string(),
                id: *id,
            },
            Error::Exhausted {
                resource,
                wanted,
                available,
            } => WireError::Exhausted {
                resource: (*resource).to_string(),
                wanted: *wanted,
                available: *available,
            },
            Error::Impossible(s) => WireError::Impossible(s.clone()),
            Error::Placement { chunks, reason } => WireError::Placement {
                chunks: chunks.clone(),
                reason: reason.clone(),
            },
            Error::Load(s) => WireError::Load(s.clone()),
            Error::Program(s) => WireError::Program(s.clone()),
            Error::Device(s) => WireError::Device(s.clone()),
            Error::Disconnected(s) => WireError::Disconnected(s.clone()),
            Error::TierFull(s) => WireError::TierFull(s.clone()),
            Error::Lanes(lanes) => WireError::Lanes(lanes.clone()),
            Error::Claimed(refusal) => WireError::Claimed(refusal.to_string()),
        }
    }
}

impl From<Error> for WireError {
    fn from(err: Error) -> Self {
        WireError::from(&err)
    }
}

fn static_known_kind(s: &str) -> &'static str {
    match s {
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

fn static_known_resource(s: &str) -> &'static str {
    match s {
        "kv_pages" => "kv_pages",
        "state_slots" => "state_slots",
        "segments" => "segments",
        "chunks" => "chunks",
        "device" => "device",
        "host" => "host",
        "disk" => "disk",
        _ => "shard_resource",
    }
}

impl WireError {
    #[must_use]
    pub fn into_engine_error(self) -> Error {
        match self {
            WireError::Unsupported { verb, engine } => {
                // Keep exact verb string when unmatched via Invalid? No, map well-known verbs
                // or preserve descriptive detail on Unsupported/Invalid.
                match verb.as_str() {
                    "register_program" => {
                        Error::unsupported(static_known_kind(&engine), "register_program")
                    }
                    "register_channel" => {
                        Error::unsupported(static_known_kind(&engine), "register_channel")
                    }
                    "register_adapter" => {
                        Error::unsupported(static_known_kind(&engine), "register_adapter")
                    }
                    "bind_instance" => {
                        Error::unsupported(static_known_kind(&engine), "bind_instance")
                    }
                    "close_instance" => {
                        Error::unsupported(static_known_kind(&engine), "close_instance")
                    }
                    "commit_segments" => {
                        Error::unsupported(static_known_kind(&engine), "commit_segments")
                    }
                    "release_segments" => {
                        Error::unsupported(static_known_kind(&engine), "release_segments")
                    }
                    "evacuate" => Error::unsupported(static_known_kind(&engine), "evacuate"),
                    "copy_slots" => Error::unsupported(static_known_kind(&engine), "copy_slots"),
                    "copy_kv" => Error::unsupported(static_known_kind(&engine), "copy_kv"),
                    "copy_state" => Error::unsupported(static_known_kind(&engine), "copy_state"),
                    "weight_residency" => {
                        Error::unsupported(static_known_kind(&engine), "weight_residency")
                    }
                    "weight_uses" => Error::unsupported(static_known_kind(&engine), "weight_uses"),
                    _ => Error::Invalid(format!("the {engine} engine does not serve `{verb}`")),
                }
            }
            WireError::Invalid(s) => Error::Invalid(s),
            WireError::Closed { what, id } => {
                let what = match what.as_str() {
                    "instance" => "instance",
                    "channel" => "channel",
                    "program" => "program",
                    _ => "handle",
                };
                Error::Closed { what, id }
            }
            WireError::Exhausted {
                resource,
                wanted,
                available,
            } => Error::Exhausted {
                resource: static_known_resource(&resource),
                wanted,
                available,
            },
            WireError::Impossible(s) => Error::Impossible(s),
            WireError::Placement { chunks, reason } => Error::Placement { chunks, reason },
            WireError::Load(s) => Error::Load(s),
            WireError::Program(s) => Error::Program(s),
            WireError::Device(s) => Error::Device(s),
            WireError::Disconnected(s) => Error::Disconnected(s),
            WireError::TierFull(s) => Error::TierFull(s),
            WireError::Lanes(lanes) => Error::Lanes(lanes),
            WireError::Claimed(s) => Error::Program(format!("guest::claims refused: {s}")),
        }
    }
}

/// Callback sink for server-pushed [`ShardEvent`]s.
pub type EventSink = Arc<dyn Fn(ShardEvent) + Send + Sync>;

/// Shard-internal execution backend trait (§2.2).
///
/// Backends (`backend-cpu`, `backend-cuda`, `backend-metal`, ...) implement this
/// trait and are hosted behind `crates/shard` (`Shard::local`, `Shard::loopback`,
/// or a remote `pie-shard` listener).
pub trait Backend: Send {
    fn kind(&self) -> &str;

    fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts>;

    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck>;

    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck>;

    fn drain_events(&mut self) -> Vec<ShardEvent> {
        Vec::new()
    }

    fn set_event_sink(&mut self, sink: EventSink) {
        let _ = sink;
    }

    fn bind_thread(&mut self) -> Result<()> {
        Ok(())
    }

    fn live(&self) -> crate::live::Live {
        crate::live::Live::armed()
    }

    fn host_room(&self) -> Option<crate::HostRoom> {
        None
    }

    fn export_kv_handle(&self) -> Option<KvHandle> {
        None
    }

    fn peer_layout(&self) -> Option<state::PageLayout> {
        None
    }

    /// Static committed host covers (matches [`crate::Engine::committed_covers`]).
    fn committed_covers_static(&self) -> &'static [&'static str] {
        &[]
    }

    fn set_poison_queue(&mut self, queue: crate::chunk::PoisonQueue) {
        let _ = queue;
    }

    /// Enables or disables piggybacking host-reader channel cells onto
    /// `ShardEvent::StepSettled::outbound_cells` (enabled on wire/loopback transports
    /// where `HostMirror` pointers do not cross the transport boundary).
    fn set_piggyback_channels(&mut self, enabled: bool) {
        let _ = enabled;
    }
}

/// Wire-level RPC envelope used by `Shard::loopback` and remote `Shard::connect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WireRequest {
    Open(Box<ShardLoadPlan>),
    Apply(Vec<ShardMutation>),
    Fire(FramePacket),
    DrainEvents,
}

/// Wire-level RPC response paired with [`WireRequest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WireResponse {
    Opened(std::result::Result<Box<ShardFacts>, WireError>),
    Applied(std::result::Result<ApplyAck, WireError>),
    Fired(std::result::Result<FrameAck, WireError>),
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
        assert_eq!(ctrl.lanes(), 2);
        assert_eq!(ctrl.rows(), 4);
        assert_eq!(ctrl.qo_indptr, vec![0, 3, 4]);
        assert_eq!(ctrl.kv_len, vec![3, 17]);
        assert_eq!(ctrl.readout_indices, vec![2, 3]);
        assert_eq!(ctrl.adapter_slots, vec![2, StepControl::NO_ADAPTER]);

        let plan = ControlPlan::Overlay {
            host_base: ctrl,
            device_lane_mask: vec![0b10],
            comm_id: CommId(7),
        };
        assert!(!plan.is_device_lane(0));
        assert!(plan.is_device_lane(1));
    }

    #[test]
    fn mesh_and_group_plan_contracts_validate_and_roundtrip() {
        let dims = MeshDims {
            dp: 2,
            ep: 1,
            pp: 3,
            tp: 2,
        };
        dims.validate().unwrap();
        assert_eq!(dims.replica_shards(), 6);
        assert_eq!(dims.total_shards(), 12);

        let coord_head = ShardCoord {
            pp_stage: 0,
            pp_size: 3,
            tp_rank: 0,
            tp_size: 2,
            ..ShardCoord::default()
        };
        assert_eq!(coord_head.pipeline_role(), PipelineRole::Head);
        assert!(!coord_head.owns_eta());

        let coord_tail_r0 = ShardCoord {
            pp_stage: 2,
            pp_size: 3,
            tp_rank: 0,
            tp_size: 2,
            ..ShardCoord::default()
        };
        assert_eq!(coord_tail_r0.pipeline_role(), PipelineRole::Tail);
        assert!(coord_tail_r0.owns_eta());

        let coord_tail_r1 = ShardCoord {
            tp_rank: 1,
            ..coord_tail_r0
        };
        assert!(!coord_tail_r1.owns_eta());

        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: dims,
            stages: vec![
                StageAssignment {
                    pp_stage: 0,
                    tp_size: 2,
                    layer_start: 0,
                    layer_end: 10,
                    shard_ids: vec![0, 1],
                    backend_kind: "cuda".into(),
                },
                StageAssignment {
                    pp_stage: 1,
                    tp_size: 2,
                    layer_start: 10,
                    layer_end: 20,
                    shard_ids: vec![2, 3],
                    backend_kind: "cuda".into(),
                },
                StageAssignment {
                    pp_stage: 2,
                    tp_size: 2,
                    layer_start: 20,
                    layer_end: 32,
                    shard_ids: vec![4, 5],
                    backend_kind: "metal".into(),
                },
            ],
            wave_depth: 3,
            comm: comm::CommConfig::default(),
        };
        plan.validate().unwrap();
        let json = serde_json::to_string(&plan).unwrap();
        let back: ShardGroupPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back, plan);

        // Verify CommId in engine::wire is literally poem_ir::CommId.
        let id: poem_ir::CommId = CommId::DEFAULT_TP;
        assert_eq!(id, CommId(0));
    }
}
