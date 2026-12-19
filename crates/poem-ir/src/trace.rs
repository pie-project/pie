use serde::{Deserialize, Serialize};

use crate::guard::Guard;
use crate::ops::Operation;
use crate::value::{Dtype, InputAxis, ValueDecl, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Platform {
    Cuda,
    Metal,
    Wgpu,
    Vulkan,
    Xla,
    Cerebras,
}

impl Platform {
    #[must_use]
    pub fn backend(self) -> &'static str {
        match self {
            Platform::Cuda => "cuda",
            Platform::Metal => "metal",
            Platform::Wgpu => "wgpu",
            Platform::Vulkan => "vulkan",
            Platform::Xla => "xla",
            Platform::Cerebras => "cerebras",
        }
    }

    #[must_use]
    pub fn reads_placement(self, dtype: Dtype) -> bool {
        match dtype {
            Dtype::U4g64tiled => matches!(self, Platform::Cuda),
            other => {
                assert!(!other.placed(), "{other:?} is placed and has no row here");
                true
            }
        }
    }

    #[must_use]
    pub fn placement(self, dtype: Dtype) -> Dtype {
        if self.reads_placement(dtype) {
            dtype
        } else {
            dtype.canonical()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Split {
    #[default]
    Replicated,
    Cut {
        axis: u32,
        segments: Vec<u64>,
        /// The heads each segment holds, whole, when the model states them;
        /// a segment of fewer heads than ranks is copied to each rank of a
        /// group rather than cut mid-head. Empty when the ranks cut each
        /// segment evenly.
        heads: Vec<u64>,
    },
    /// The model states no cut and leaves it to the compiler, which reads
    /// it off the trace's dataflow before it splits the trace; no trace a
    /// rank runs holds one.
    Inferred,
}

impl Split {
    /// How many ways the ranks cut a segment of `heads` heads (none stated:
    /// every rank's own share): `world`, or the head count when there are
    /// fewer heads than ranks, each head then held by `world / heads` ranks.
    pub fn parts(heads: Option<u64>, world: u64) -> Result<u64, String> {
        match heads {
            None => Ok(world),
            Some(h) if h >= world && h.is_multiple_of(world) => Ok(world),
            Some(h) if h > 0 && h < world && world.is_multiple_of(h) => Ok(h),
            Some(h) => Err(format!("{h} heads do not split {world} ways")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ParamLayout {
    #[default]
    Natural,
    ConvTapsMajor {
        c_in: u32,
        taps: u32,
    },
    /// A joined `[gate | up]` weight (its gate's rows, then its up's, as
    /// many of each) stored with the two interleaved in `block`-row blocks:
    /// the gate's block `j`, then the up's block `j`. Its logical rows are
    /// still `[gate | up]`; the stored order is the one the gated unit's
    /// kernel reads, one contiguous run a tile ([`gate_up_row`]), as that
    /// kernel's pattern states it (`TensorReq::gate_up_block`).
    GateUpBlocks {
        block: u32,
    },
}

impl ParamLayout {
    /// Whether the plane is stored in this order, so an artifact written
    /// under another lays its bytes elsewhere: a convolution weight is
    /// stored as it lies and relabelled at load.
    #[must_use]
    pub fn stored(self) -> bool {
        matches!(self, ParamLayout::GateUpBlocks { .. })
    }

    /// The text an artifact's stamp states the stored order by.
    #[must_use]
    pub fn word(self) -> Option<String> {
        match self {
            ParamLayout::GateUpBlocks { block } => Some(format!("gate_up_blocks:{block}")),
            ParamLayout::Natural | ParamLayout::ConvTapsMajor { .. } => None,
        }
    }
}

/// The stored row of logical row `row` of a `[gate | up]` weight of `rows`
/// rows laid in `block`-row blocks ([`ParamLayout::GateUpBlocks`]).
#[must_use]
pub fn gate_up_row(row: u64, rows: u64, block: u64) -> u64 {
    let half = rows / 2;
    let (unit, up) = if row < half {
        (row, 0)
    } else {
        (row - half, 1)
    };
    (unit / block) * 2 * block + up * block + unit % block
}

/// The params `params` stores in an order of their own, as an artifact's
/// stamp states them: `name=order`, by name, `;` between. Empty where every
/// plane is stored as it lies.
#[must_use]
pub fn stored_layouts(params: &[Param]) -> String {
    let mut laid: Vec<String> = params
        .iter()
        .filter_map(|p| p.layout.word().map(|w| format!("{}={w}", p.name)))
        .collect();
    laid.sort();
    laid.join(";")
}

/// Where a plane may be served from. `Host`: read only by row gathers (a
/// hashed table), so a card whose profile asks serves it from pinned,
/// device-mapped host memory; otherwise it lives in device memory. Inferred
/// from the ops that read the plane ([`crate::residency::placement`]), never
/// declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ParamPlacement {
    #[default]
    Device,
    Host,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub shape: Vec<u64>,
    pub shard: Split,
    pub dtype: Dtype,
    #[serde(default)]
    pub layout: ParamLayout,
    #[serde(default)]
    pub placement: ParamPlacement,
    /// A routed bank an expert-parallel group spreads (axis 0, its
    /// experts): each rank holds `slots` planes, which experts by its
    /// engine's placement of MoE layer `layer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<ExpertSlots>,
}

/// How an expert-parallel group holds a routed bank ([`Param::experts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertSlots {
    pub layer: u32,
    pub ep: u32,
    pub experts: u32,
    pub slots: u32,
}

/// The quantized KV rows a u8 plane holds, a row of its format's bytes a
/// position (`CacheRow::Kv::rows`): DeepSeek's and vLLM's standard fp8
/// ones. A page of `p` positions holds `p` data rows, then `p` scale rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvRows {
    /// FlashMLA `fp8_ds_mla`: 448 e4m3 codes under one ue8m0 exponent per 64,
    /// then 64 rotated dims in bf16; 576 data bytes and 8 scale bytes.
    Fp8Mla576,
    /// MXFP8 compressed rows: 512 e4m3 codes under one ue8m0 exponent per 32;
    /// 512 data bytes and 16 scale bytes.
    Mx8,
    /// NVFP4 compressed rows: 512 e2m1 codes (two a byte, lower dim in the
    /// low nibble) under one e4m3 scale per 16; 256 data bytes and 32 scale bytes.
    Nv4,
    /// FP4 index keys: 128 e2m1 codes under one ue8m0 exponent per 32;
    /// 64 data bytes and 4 scale bytes.
    Fp4Keys,
    /// Standard FP8 e4m3 rows (an MLA latent and its rotated dims): each
    /// of `width` columns e4m3 under unit scale, a byte a column and no
    /// scale bytes.
    Fp8 { width: u32 },
}

impl KvRows {
    /// The data bytes of a row.
    #[must_use]
    pub const fn data(self) -> u64 {
        match self {
            Self::Fp8Mla576 => 576,
            Self::Mx8 => 512,
            Self::Nv4 => 256,
            Self::Fp4Keys => 64,
            Self::Fp8 { width } => width as u64,
        }
    }

    /// The scale bytes of a row.
    #[must_use]
    pub const fn scales(self) -> u64 {
        match self {
            Self::Fp8Mla576 => 8,
            Self::Mx8 => 16,
            Self::Nv4 => 32,
            Self::Fp4Keys => 4,
            Self::Fp8 { .. } => 0,
        }
    }

    /// The bytes of a position: its data and its scales.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.data() + self.scales()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheRow {
    Kv {
        name: String,
        planes: Vec<u64>,
        dtype: Dtype,
        /// The rows the reading attention keeps: `None` every row of the
        /// sequence; `Some(w)` its last `w`, the row's own window list.
        #[serde(default)]
        window: Option<u32>,
        /// The attention head_dim this cache stores. It is the packing block of
        /// the `KvU4` codec (a head packs to `head_dim/2 + 2` bytes), so the
        /// pre-facts demand estimate needs it to size a packed cache exactly at
        /// any head_dim rather than falling back to the codec's 256 anchor.
        /// `#[serde(default)]` keeps traces serialized before this field
        /// readable (they deserialize to 0, which reproduces the old anchor).
        #[serde(default)]
        head_dim: u32,
        /// Where heads are zero-padded to `head_dim`: the widths a key head
        /// and a value head carry, the rest zeros an engine may skip.
        #[serde(default)]
        live: Option<[u32; 2]>,
        /// `Cut { axis: 0, .. }` when every plane holds heads the ranks
        /// split between them.
        #[serde(default)]
        shard: Split,
        /// The block-scaled rows a u8 plane holds, a position's row each:
        /// the element format the deployment declares, fixed at compile
        /// time. `None` for planes of `dtype`'s own elements.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rows: Option<KvRows>,
    },
    State {
        name: String,
        slab: Vec<u64>,
        dtype: Dtype,
        /// The slab axis the ranks split between them, if any.
        #[serde(default)]
        shard: Split,
    },
}

/// A value the model reads out to its guest under `name`. `grid` lays out a
/// voxel output's own clips.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Output {
    pub name: String,
    pub value: ValueId,
    #[serde(default)]
    pub grid: Option<ValueId>,
    /// How one entry's `width` values factor, outermost first (each run
    /// contiguous): `[q_heads, kv_max]` for `attn.scores`. Empty: one flat
    /// run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub planes: Vec<u32>,
}

impl Output {
    /// The value, and its grid where it has one.
    pub fn values(&self) -> impl Iterator<Item = ValueId> {
        core::iter::once(self.value).chain(self.grid)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut ValueId> {
        core::iter::once(&mut self.value).chain(self.grid.as_mut())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub op: Operation,
    pub guard: Guard,
}

/// Semantic role of a multi-slot [`Def::Bank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BankKind {
    /// Tier-2 streamed MoE expert collection.
    Experts,
    /// Dynamic per-request PEFT adapter bank (LoRA / DoRA / IA3 / VeRA).
    Adapter,
}

/// Multi-slot indexed weight bank declared in [`Trace::banks`] and referenced
/// by [`Def::Bank`]. Static checkpoint weights live in [`Trace::params`] /
/// [`Def::Weight`]. All banks are read-only and reloadable from host/storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankDecl {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: Dtype,
    pub shard: Split,
    pub kind: BankKind,
}

/// Model-declared named ragged row axis (`0..MAX_RAGGED_AXES`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RaggedAxisDecl {
    pub id: crate::AxisId,
    pub name: String,
}

/// Provenance hint emitted by a Stage-0 scheme `module` tagging its contiguous
/// node span with an expected `.piepack` Cover role for $O(1)$ anchoring and
/// pinpoint miss diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CoverHint {
    pub role: String,
    pub nodes: core::ops::Range<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    pub name: String,
    pub platform: Platform,
    pub params: Vec<Param>,
    pub caches: Vec<CacheRow>,
    pub values: Vec<ValueDecl>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<Output>,
    #[serde(default)]
    pub drafter: Option<BlockDrafter>,
    /// The facts the trace's guards branch on, and the bits each takes.
    #[serde(default)]
    pub facts: crate::Facts,
    /// Indexed by [`crate::RuntimeInput::Guest`] id.
    #[serde(default)]
    pub inputs: Vec<GuestInput>,
    /// Contiguous laminar tree of backend kernel claims over `nodes`
    /// (Poem 3.0 Axiom 1; empty when unannotated).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covers: Vec<crate::cover::Cover>,
    /// Provenance hints attached by Stage-0 scheme modules (Poem v3.5 §5.2).
    #[serde(default)]
    pub cover_hints: Vec<CoverHint>,
    /// Multi-slot indexed banks referenced by [`Def::Bank`] (Poem v3.5 §3).
    #[serde(default)]
    pub banks: Vec<BankDecl>,
    /// Model-declared named ragged row axes (`AxisId(u8)`, Poem v3.5 §6.2).
    #[serde(default)]
    pub ragged_axes: Vec<RaggedAxisDecl>,
}

impl Trace {
    /// Approximate decoder depth: the number of distinct sequence-mixer
    /// blocks (attention / SSM recurrences, deduplicating mutually-exclusive
    /// regime arms that read the same primary input) in `self`.
    #[must_use]
    pub fn decoder_layers(&self) -> u32 {
        use crate::ops::{Attn, Ssm};
        let mut seen: Vec<(u8, ValueId)> = Vec::new();
        for node in &self.nodes {
            let key = match &node.op {
                Operation::Attn(
                    Attn::Paged { q, .. }
                    | Attn::Dense { q, .. }
                    | Attn::Ragged { q, .. }
                    | Attn::MlaPaged { q, .. },
                ) => (0u8, *q),
                Operation::Ssm(Ssm::GatedDelta { qkv, .. }) => (1u8, *qkv),
                Operation::Ssm(Ssm::Kda { mixed, .. }) => (2u8, *mixed),
                Operation::Ssm(Ssm::Mamba2 { xbc, .. }) => (3u8, *xbc),
                _ => continue,
            };
            if !seen.contains(&key) {
                seen.push(key);
            }
        }
        u32::try_from(seen.len()).unwrap_or(u32::MAX)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestInput {
    pub name: String,
    #[serde(default)]
    pub rows: Option<RowCount>,
}

/// The rows a lane binding an input carries; the guest pads its rows on device to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RowCount {
    Exact(u32),
    /// The fewest rows, a multiple of this, that hold the guest's own.
    Multiple(u32),
}

/// `readers` are the lane words, under `mask`, whose class reads the input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputDecl {
    pub name: String,
    pub axis: InputAxis,
    pub width: u32,
    pub dtype: Dtype,
    pub rows: Option<RowCount>,
    pub mask: u64,
    pub readers: Vec<u64>,
}

impl InputDecl {
    #[must_use]
    pub fn read_by(&self, word: u64) -> bool {
        self.readers.contains(&(word & self.mask))
    }
}

/// An output as a lane reads it: `width` values of `dtype` per `axis` entry,
/// stacked `layers` deep when it is written per layer (0 when it is not).
/// `readout`: its rows are the lane's readout rows. `tail`: the last rows of
/// a lane it is computed over, which a lane's last fire must hold. `planes`:
/// how one entry's `width` factors, outermost first ([`Output::planes`]);
/// empty when flat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputDecl {
    pub name: String,
    pub axis: InputAxis,
    pub width: u32,
    pub dtype: Dtype,
    pub layers: u32,
    pub readout: bool,
    #[serde(default)]
    pub tail: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub planes: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneClass {
    pub words: Vec<u64>,
    pub reads_kv: bool,
    /// A lane of it carries a recurrent state.
    #[serde(default)]
    pub reads_state: bool,
    pub embeds: bool,
    pub wide: bool,
    pub outputs: Vec<OutputDecl>,
    /// A voxel lane of it attends as one token row per patch of its voxels.
    #[serde(default)]
    pub patch: Option<[u32; 3]>,
}

/// `mask` covers the word bits that tell the classes apart.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneClasses {
    pub mask: u64,
    pub classes: Vec<LaneClass>,
}

impl LaneClasses {
    #[must_use]
    pub fn of(&self, word: u64) -> Option<&LaneClass> {
        let word = word & self.mask;
        self.classes
            .iter()
            .find(|class| class.words.contains(&word))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockDrafter {
    pub rows: u32,
    pub mask_token: u32,
    #[serde(default = "one")]
    pub proposals_from: u32,
}

fn one() -> u32 {
    1
}
