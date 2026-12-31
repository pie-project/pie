use serde::{Deserialize, Serialize};

use crate::contract::UnaryOp;
use crate::error::Result;
use crate::types::{
    BackendKind, BufferId, CheckpointFormat, DType, Encoding, FileId, InstrId, QuantGranularity,
    QuantScheme, RepackSpec, ScaleForm, TensorDecl, TensorId,
};

pub mod build;
pub mod constant;
pub(crate) mod geometry;
pub mod group;
pub mod index;
pub mod pass;
pub mod passes;

pub use crate::extent::{Dim, Extent};
pub use passes::tile::{CONVERT_TILE_MAP_MASK, CUDA_TILE_MAP_MASK, HOST_TILE_MAP_MASK};

pub const TILE_MAP_CAST: u32 = 1 << 0;
pub const TILE_MAP_DECODE: u32 = 1 << 1;
pub const TILE_MAP_ENCODE: u32 = 1 << 2;
pub const TILE_MAP_TRANSCODE: u32 = 1 << 3;
pub const TILE_MAP_REBLOCK: u32 = 1 << 4;
pub const TILE_MAP_REPACK: u32 = 1 << 6;
pub const TILE_MAP_SCALE: u32 = 1 << 7;
pub const TILE_MAP_BIAS: u32 = 1 << 8;
pub const TILE_MAP_UNARY: u32 = 1 << 9;
pub const TILE_MAP_GATHER: u32 = 1 << 10;
pub const TILE_MAP_SUM: u32 = 1 << 11;
pub const TILE_MAP_SPLIT: u32 = 1 << 12;
pub const TILE_MAP_CODED: u32 = 1 << 13;

pub fn compile(
    metadata: &crate::file::Metadata,
    contract: &crate::contract::ModelContract,
    target: StorageTarget,
) -> Result<LoadPlan> {
    compile_through(metadata, contract, target, pass::run_all)
}

pub fn compile_streaming(
    metadata: &crate::file::Metadata,
    contract: &crate::contract::ModelContract,
    target: StorageTarget,
) -> Result<LoadPlan> {
    compile_through(metadata, contract, target, pass::run_arenaless)
}

fn compile_through(
    metadata: &crate::file::Metadata,
    contract: &crate::contract::ModelContract,
    target: StorageTarget,
    passes: fn(&mut LoadPlan) -> Result<Vec<pass::PassStats>>,
) -> Result<LoadPlan> {
    let (metadata, contract) = constant::mounted(metadata, contract)?;
    let (metadata, contract) = (metadata.as_ref(), contract.as_ref());
    let contract = &crate::contract::rewrite::cast_block_scaled_fp8_legs_apart(contract, metadata)?;
    let contract = &crate::contract::rewrite::push_affine_into_scale(contract, metadata, &target)?;
    let rewritten =
        crate::contract::rewrite::coalesce_direct_row_shards(contract, metadata, &target)?;
    let mut plan = build::build(metadata, &rewritten, target.clone())?;
    plan.passes = passes(&mut plan)?;
    plan.groups = group::compile_all(metadata, contract, &target)?;
    Ok(plan)
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub persistent_bytes: u64,
    #[serde(default)]
    pub scratch_bytes: u64,
    pub temporary_peak_bytes: u64,
    pub transform_scratch_peak_bytes: u64,
    pub checkpoint_read_bytes: u64,
    pub device_write_bytes: u64,
}

impl MemoryPlan {
    #[must_use]
    pub fn arena_bytes(&self) -> u64 {
        self.persistent_bytes.saturating_add(self.scratch_bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageTarget {
    pub backend: BackendKind,
    pub tp_rank: u32,
    pub tp_size: u32,
    /// The expert-parallel rank whose slots of each routed bank it loads.
    pub ep_rank: u32,
    pub max_tile_bytes: u64,
    pub preferred_alignment: u32,
    pub tile_map_mask: u32,
    pub native_mxfp4_moe: bool,
}

impl StorageTarget {
    #[must_use]
    pub fn for_backend(backend: BackendKind, tp_rank: u32, tp_size: u32) -> Self {
        Self {
            backend,
            tp_rank,
            tp_size: tp_size.max(1),
            ep_rank: 0,
            preferred_alignment: 256,
            max_tile_bytes: 64 * 1024 * 1024,
            tile_map_mask: passes::tile::compilable_tile_maps(backend),
            native_mxfp4_moe: false,
        }
    }
}

impl Default for StorageTarget {
    fn default() -> Self {
        Self {
            backend: BackendKind::Unknown,
            tp_rank: 0,
            ep_rank: 0,
            tp_size: 1,
            max_tile_bytes: 0,
            preferred_alignment: 1,
            tile_map_mask: HOST_TILE_MAP_MASK,
            native_mxfp4_moe: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDecl {
    pub id: BufferId,
    pub tensor: Option<TensorId>,
    pub ty: crate::contract::TensorType,
    pub bytes: u64,
    pub alignment: u32,
    pub temporary: bool,
    pub persistent_offset: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratch_offset: Option<u64>,
}

impl BufferDecl {
    #[must_use]
    pub fn arena_offset(&self) -> Option<u64> {
        self.persistent_offset.or(self.scratch_offset)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointFileDecl {
    pub id: FileId,
    pub path: String,
    pub size_bytes: u64,
    pub format: CheckpointFormat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceTensorDecl {
    pub id: TensorId,
    pub name: String,
    pub file_id: FileId,
    pub file_offset: u64,
    pub span_bytes: u64,
    pub shape: Vec<i64>,
    pub encoding: crate::types::Encoding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantAttachment {
    pub tensor: TensorId,
    pub scale_tensor: TensorId,
    pub zero_point_tensor: Option<TensorId>,
    pub granularity: QuantGranularity,
    pub group_size: u32,
    pub channel_axis: u32,
    pub scale_form: ScaleForm,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceExtent {
    pub file_id: FileId,
    pub tensor_id: TensorId,
    pub file_offset: u64,
    pub span_bytes: u64,
    pub stride: Extent,
    pub dtype: DType,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DestExtent {
    pub buffer: BufferId,
    pub offset: u64,
    pub stride: Extent,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TileMapKind {
    Cast,
    Decode,
    Encode,
    Transcode,
    Reblock,
    Repack,
    Scale,
    Bias,
    Unary,
    /// The input's blocks permuted along one axis (`TransformSpec::gather`),
    /// a gather over a computed buffer rather than the checkpoint.
    Gather,
    /// The input summed over some of its axes (`TransformSpec::sum`), in f32.
    Sum,
    /// The input's blocks (`TransformSpec::from`) landed as the codes of
    /// `TransformSpec::to` and, in the second output, their gains.
    Split,
    /// A release's own codes, the first input with the planes beside it,
    /// read out as values (`TransformSpec::coded`).
    Coded,
}

impl TileMapKind {
    pub const fn capability_bit(self) -> u32 {
        match self {
            Self::Cast => TILE_MAP_CAST,
            Self::Decode => TILE_MAP_DECODE,
            Self::Encode => TILE_MAP_ENCODE,
            Self::Transcode => TILE_MAP_TRANSCODE,
            Self::Reblock => TILE_MAP_REBLOCK,
            Self::Repack => TILE_MAP_REPACK,
            Self::Scale => TILE_MAP_SCALE,
            Self::Bias => TILE_MAP_BIAS,
            Self::Unary => TILE_MAP_UNARY,
            Self::Gather => TILE_MAP_GATHER,
            Self::Sum => TILE_MAP_SUM,
            Self::Split => TILE_MAP_SPLIT,
            Self::Coded => TILE_MAP_CODED,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSpec {
    pub max_tile_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformSpec {
    pub from: Option<QuantScheme>,
    pub to: Option<QuantScheme>,
    /// The bits an affine code is stored in and those it lands in, where a
    /// Transcode widens the codes of one scheme ([`QuantSpec::widens_to`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_bits: Option<(u8, u8)>,
    pub repack: Option<RepackSpec>,
    pub scratch_bytes: u64,
    pub metadata_source: Option<TensorId>,
    /// The shards a block-scaled FP8 source's rows are stored cut into, each
    /// under a factor grid of its own (0: one grid, or the one cut its
    /// factors account for).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub fp8_chunks: u32,
    pub scale_factor_bits: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub bias_bits: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scale_blocks: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unary: Option<UnaryOp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gather: Option<GatherSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum: Option<Box<SumSpec>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coded: Option<Box<CodedSpec>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StorageInstr {
    Allocate {
        id: InstrId,
        buffer: BufferId,
    },
    Fill {
        id: InstrId,
        buffer: BufferId,
    },
    ExtentWrite {
        id: InstrId,
        source: SourceExtent,
        dest: DestExtent,
    },
    BulkExtentWrite {
        id: InstrId,
        source: SourceExtent,
        dest_offset: u64,
    },
    GatherWrite {
        id: InstrId,
        source: SourceExtent,
        dest: DestExtent,
        gather: GatherSpec,
    },
    TileMap {
        id: InstrId,
        kind: TileMapKind,
        source: Option<SourceExtent>,
        dest: Option<DestExtent>,
        inputs: Vec<BufferId>,
        outputs: Vec<BufferId>,
        tile: TileSpec,
        transform: TransformSpec,
    },
    CreateView {
        id: InstrId,
        input: BufferId,
        output: BufferId,
        view: DestExtent,
    },
    Finalize {
        id: InstrId,
        tensor: BufferId,
        name: String,
    },
}

/// How a release's codes are read, what each plane read holds, and what they
/// land as.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodedSpec {
    pub code: crate::codec::coded::Code,
    pub planes: Vec<crate::contract::TensorType>,
    pub to: Encoding,
}

/// A sum's operand shape and the axes it sums over (each kept at extent 1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SumSpec {
    pub shape: Vec<i64>,
    pub axes: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatherSpec {
    pub indices: Vec<i64>,
    pub block_bytes: u64,
    pub rows: u64,
    pub src_row_bytes: u64,
}

impl GatherSpec {
    pub fn dst_row_bytes(&self) -> u64 {
        self.indices.len() as u64 * self.block_bytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPlan {
    pub target: StorageTarget,
    pub passes: Vec<pass::PassStats>,
    pub files: Vec<CheckpointFileDecl>,
    pub sources: Vec<SourceTensorDecl>,
    pub tensors: Vec<TensorDecl>,
    pub buffers: Vec<BufferDecl>,
    pub instrs: Vec<StorageInstr>,
    pub schedule: Vec<InstrId>,
    pub memory: MemoryPlan,
    pub attachments: Vec<QuantAttachment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<GroupPlan>,
    /// The tensors that land the values of plain float8 planes, stored beside
    /// no factor: what no reader tells from one whose factor was lost.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub float8: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupPlan {
    pub name: String,
    pub arity: u32,
    pub plan: LoadPlan,
    pub bindings: Vec<Vec<SourceBinding>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceBinding {
    pub instr: InstrId,
    pub file_id: FileId,
    pub tensor_id: TensorId,
    pub file_offset: u64,
}

impl LoadPlan {
    /// The bytes this plan publishes: each public tensor at its own shape and
    /// encoding (a dequantized or widened tensor at its output's, not at the
    /// source bytes it reads), each group's once a binding.
    #[must_use]
    pub fn published_bytes(&self) -> u64 {
        let own: u64 = self
            .tensors
            .iter()
            .filter(|tensor| tensor.visibility.is_public())
            .filter_map(|tensor| crate::types::encoding_nbytes(&tensor.shape, &tensor.encoding))
            .sum();
        let groups: u64 = self
            .groups
            .iter()
            .map(|group| group.plan.published_bytes() * group.bindings.len() as u64)
            .sum();
        own + groups
    }

    pub fn empty(target: StorageTarget) -> Self {
        Self {
            target,
            passes: Vec::new(),
            files: Vec::new(),
            sources: Vec::new(),
            tensors: Vec::new(),
            buffers: Vec::new(),
            instrs: Vec::new(),
            schedule: Vec::new(),
            memory: MemoryPlan::default(),
            attachments: Vec::new(),
            groups: Vec::new(),
            float8: Vec::new(),
        }
    }

    #[must_use]
    pub fn affine_point_of(&self, name: &str) -> Option<(u32, u32)> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| match &t.encoding {
                Encoding::Quant(spec) => spec.affine_point(),
                _ => None,
            })
    }
}
