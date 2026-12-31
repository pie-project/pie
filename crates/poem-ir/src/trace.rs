use serde::{Deserialize, Serialize};

use crate::guard::Guard;
use crate::ops::Operation;
use crate::value::{Def, Dtype, InputAxis, RuntimeInput, ValueDecl, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Platform {
    Cuda,
    Metal,
    Wgpu,
    Vulkan,
    Xla,
    Cerebras,
}

/// A stored format an engine has no kernel for, though the platform it lowers
/// for reads it as stored: such a weight is held widened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unread {
    pub dtype: Dtype,
    /// The columns a kernel steps a row by, where only a row that is no
    /// whole number of them goes unread.
    pub step: Option<u64>,
    /// Whether a dense product's weight alone (of two axes) goes unread, a
    /// routed bank's being read.
    pub dense: bool,
}

impl Unread {
    /// Whether a weight of `shape` stored at `dtype` is one.
    #[must_use]
    pub fn holds(&self, dtype: Dtype, shape: &[u64]) -> bool {
        let whole = |step| shape.last().is_none_or(|k| k.is_multiple_of(step));
        dtype == self.dtype && !self.step.is_some_and(whole) && !(self.dense && shape.len() >= 3)
    }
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

    /// The dtype this platform's kernels read a weight of `axes` axes stored
    /// at `dtype` as, its codes as they are; `None` where it lands widened.
    /// Each engine's tests hold this to what its load accepts.
    #[must_use]
    pub fn reads_stored(self, dtype: Dtype, axes: usize) -> Option<Dtype> {
        use Platform::{Cuda, Metal, Vulkan, Wgpu, Xla};
        let routed = axes >= 3;
        let as_stored = match dtype {
            // Offset-binary codes under f16 gains CUDA alone reads. i4g32 is
            // the u4g32 of the same codes elsewhere, its gains in bf16.
            Dtype::I4g32 if self != Cuda => return Some(Dtype::U4g32),
            Dtype::I8g32 if self == Metal && !routed => return Some(Dtype::U8g32),
            Dtype::I8g32 => self == Cuda,
            Dtype::U8g32 => self == Metal && !routed,
            // A ternary weight only these decode in the dot, Metal no routed one.
            Dtype::Ptq1_0 => self == Cuda || (self == Metal && !routed),
            // Block FP8 under f32 factors, one a 128x128 block.
            Dtype::E4m3tile128 => matches!(self, Cuda | Xla | Metal),
            Dtype::E4m3g128 => self == Cuda || (self == Metal && !routed),
            Dtype::E4m3tensor => self == Cuda,
            Dtype::Nvfp4 => matches!(self, Cuda | Metal),
            // Vulkan and WebGPU have a kernel for a routed product alone.
            Dtype::Mxfp4 => !matches!(self, Vulkan | Wgpu) || routed,
            // Block FP8 under exponents.
            Dtype::Fp8b128 | Dtype::Fp8b32 | Dtype::Mxfp8 => !matches!(self, Vulkan | Wgpu | Xla),
            // GGUF's Q2_K and Q3_K blocks, of a dense product alone; Q4_K to
            // Q6_K land widened on every engine (an import lands them in
            // affine codes).
            Dtype::U2g16k | Dtype::I3g16k => self == Cuda || (self == Xla && !routed),
            Dtype::U4g32k | Dtype::U5g32k | Dtype::I6g16k => false,
            _ => true,
        };
        as_stored.then_some(dtype)
    }

    /// Whether this platform's kernels read a weight of `shape` stored at
    /// `dtype`, one [`Platform::reads_stored`] keeps: a block FP8 row may end
    /// part way through its last block, its factor covering what is left,
    /// where CUDA and Metal step it 64 columns at a time; the others step
    /// whole blocks.
    #[must_use]
    pub fn reads_extents(self, dtype: Dtype, shape: &[u64]) -> bool {
        let step = match self {
            Platform::Cuda | Platform::Metal => 64,
            _ => 128,
        };
        // (the other blocks' rows end at a whole step on Metal too)
        let stepped = dtype == Dtype::E4m3tile128
            || (self == Platform::Metal
                && matches!(dtype, Dtype::E4m3g128 | Dtype::Fp8b128 | Dtype::Fp8b32));
        !stepped || shape.last().is_none_or(|k| k.is_multiple_of(step))
    }

    /// Whether this platform's token row gather (`gather.embed`, its plain
    /// form) reads a table its kernels read as `read`
    /// ([`Platform::reads_stored`]) as it is; a table it does not lands at
    /// the model's own precision, and a head tied to it with it. Each
    /// engine's tests hold this to what its gather serves.
    #[must_use]
    pub fn gathers_stored(self, read: Dtype) -> bool {
        use Platform::{Cerebras, Cuda, Metal, Vulkan, Wgpu, Xla};
        match read {
            Dtype::Bf16 => true,
            // CUDA's gather reads rows of the activations' own float; the
            // wafer cuts its rows to bf16 from bf16 or f32.
            Dtype::F16 => matches!(self, Cuda | Metal | Xla),
            Dtype::F32 => matches!(self, Metal | Xla | Cerebras),
            // Affine codes under scales and biases: CUDA's and Metal's gathers
            // decode 4 and 8 bits, the wafer decodes at load no u8g32.
            Dtype::U4g64 | Dtype::U4g32 | Dtype::U8g64 => true,
            Dtype::U8g32 => self != Cerebras,
            Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128 => {
                matches!(self, Xla | Vulkan | Wgpu | Cerebras)
            }
            // Offset-binary codes under f16 gains.
            Dtype::I4g32 | Dtype::I8g32 => self == Cuda,
            // A ternary table, its blocks decoded as its rows land.
            Dtype::Ptq1_0 => matches!(self, Cuda | Metal),
            // GGUF's Q2_K and Q3_K blocks.
            Dtype::U2g16k | Dtype::I3g16k => self == Cuda,
            _ => false,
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

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// The format of the weight whose codes this plane is, where its dtype
    /// is not it: block FP8 and MXFP8 codes are all raw `e4m3`, and what
    /// their factors cover tells one from another. An artifact states it of
    /// the plane. Left out of a written trace and of its `Debug` text, which
    /// digests of a trace are taken of: nothing a trace runs reads it.
    #[serde(skip)]
    pub format: Option<Dtype>,
}

impl std::fmt::Debug for Param {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Param {
            name,
            shape,
            shard,
            dtype,
            layout,
            placement,
            experts,
            format: _,
        } = self;
        f.debug_struct("Param")
            .field("name", name)
            .field("shape", shape)
            .field("shard", shard)
            .field("dtype", dtype)
            .field("layout", layout)
            .field("placement", placement)
            .field("experts", experts)
            .finish()
    }
}

impl Param {
    /// The format of the weight this plane is the codes of.
    #[must_use]
    pub fn weight_format(&self) -> Dtype {
        self.format.unwrap_or(self.dtype)
    }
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

    /// The columns a row codes: the width of the head it stands for.
    #[must_use]
    pub const fn columns(self) -> u64 {
        match self {
            Self::Fp8Mla576 | Self::Mx8 | Self::Nv4 => 512,
            Self::Fp4Keys => 128,
            Self::Fp8 { width } => width as u64,
        }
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
        /// demand estimate made from the trace alone sizes a packed cache
        /// exactly at any head_dim; 0 states none, and the estimate takes the
        /// codec's 256 anchor.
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
    /// Multi-slot indexed banks referenced by [`Def::Bank`] (Poem v3.5 §3).
    #[serde(default)]
    pub banks: Vec<BankDecl>,
    /// Model-declared named ragged row axes (`AxisId(u8)`, Poem v3.5 §6.2).
    #[serde(default)]
    pub ragged_axes: Vec<RaggedAxisDecl>,
    /// The params, caches and banks, by name, the program's drafting heads
    /// hold alone (`program(..., drafting = [...])`): what no trunk layer
    /// reads.
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub drafting: std::collections::BTreeSet<String>,
    /// The rows a lane of a token input has, where the program states them
    /// (`arm.tokens(most = n)`, `arm.tokens(default = n)`), and the rows
    /// each is stated over.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_rows: Vec<TokenRows>,
    /// The patch rows one fire's pictures carry at most, where the program
    /// states them (`inputs.pixels(width, rows = most(n))`): a wish its
    /// deployment seats as far as the card holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patches: Option<RowCount>,
}

/// What a program states of a token input's rows a lane ([`Trace::token_rows`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenRows {
    pub over: Guard,
    /// The most its lane has: a longer one is refused by name, and one pass
    /// holds it (a prompt its release cuts at so many tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub most: Option<u32>,
    /// Its lane's at the program's default size: what a load's fire holds
    /// where it can, no bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<u32>,
}

impl Trace {
    /// The learned position tables: each node that looks a weight's rows up
    /// at a lane's positions, and the positions it holds a row for (its rows
    /// less the offset the program adds to a position: BART's 2). A device
    /// reads a position past them as a wrong row, the table's first, and
    /// says nothing.
    ///
    /// A table read at a position less a row input of the guest's (an
    /// encoder-decoder's token, at its position past the memory less the
    /// memory's rows) holds a row for each such count instead
    /// ([`Self::position_read_less`]).
    #[must_use]
    pub fn position_tables(&self) -> Vec<(usize, u32)> {
        self.position_reads()
            .map(|(at, held, _)| (at, held))
            .collect()
    }

    /// The weights (by their entries of [`Self::params`]) that name each
    /// token's experts, and how many experts the route they are read by has.
    #[must_use]
    pub fn expert_tables(&self) -> Vec<(u32, u32)> {
        use crate::{Linear, Operation, RouteScore};
        (self.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Linear(Linear::MoeRoute {
                    table: Some(table),
                    experts,
                    score: RouteScore::Hash { .. },
                    ..
                }) => match self.values.get(table.0 as usize)?.def {
                    Def::Weight(param) => Some((param, *experts)),
                    _ => None,
                },
                _ => None,
            })
            .collect()
    }

    /// The guest input (by its entry of [`Self::inputs`]) each row's position
    /// is read less of by the position table at node `at`, where it is read
    /// so ([`Self::position_tables`]).
    #[must_use]
    pub fn position_read_less(&self, at: usize) -> Option<u32> {
        self.position_reads()
            .find(|&(table, ..)| table == at)
            .and_then(|(.., less)| less)
    }

    fn position_reads(&self) -> impl Iterator<Item = (usize, u32, Option<u32>)> + '_ {
        let tables = self.nodes.iter().enumerate();
        tables.filter_map(|(at, node)| match node.op {
            Operation::Gather(crate::Gather::Embed { ids, vocab, .. }) => {
                let (offset, less) = self.position_offset(ids)?;
                let held = i64::from(vocab) - offset;
                Some((at, u32::try_from(held).unwrap_or(0), less))
            }
            _ => None,
        })
    }

    /// What `value` adds to its lane's positions, and the guest row input it
    /// takes from them, if one; `None` where it is no position moved by a
    /// constant (and that input).
    fn position_offset(&self, value: ValueId) -> Option<(i64, Option<u32>)> {
        use crate::{BinaryOp, Elemwise};
        let op = |value: ValueId| match self.values.get(value.0 as usize)?.def {
            Def::Op(node) => match &self.nodes.get(node as usize)?.op {
                Operation::Elemwise(op) => Some(op),
                _ => None,
            },
            _ => None,
        };
        if let Def::Input(RuntimeInput::Positions) = self.values.get(value.0 as usize)?.def {
            return Some((0, None));
        }
        // A guest's row input, through its casts.
        let guest = |mut value: ValueId| loop {
            match &self.values.get(value.0 as usize)?.def {
                Def::Input(RuntimeInput::Guest {
                    id,
                    axis: crate::InputAxis::Row,
                    width: 1,
                    ..
                }) => return Some(*id),
                Def::Op(_) => match op(value)? {
                    Elemwise::Cast { x, .. } => value = *x,
                    _ => return None,
                },
                _ => return None,
            }
        };
        let constant = |value| match op(value)? {
            Elemwise::Fill { value, .. } => Some(*value as i64),
            _ => None,
        };
        match *op(value)? {
            Elemwise::Cast { x, .. } => self.position_offset(x),
            Elemwise::Binary {
                x,
                y,
                op: BinaryOp::Add,
                ..
            } => {
                let moved = |by, position| {
                    let (offset, less) = self.position_offset(position)?;
                    Some((constant(by)? + offset, less))
                };
                moved(y, x).or_else(|| moved(x, y))
            }
            Elemwise::Binary {
                x,
                y,
                op: BinaryOp::Sub,
                ..
            } => match self.position_offset(x)? {
                (offset, None) => Some((offset, Some(guest(y)?))),
                _ => None,
            },
            _ => None,
        }
    }

    /// The longest lane of tokens the learned position tables hold a row
    /// for each position of; `None` where a lane of tokens reads none.
    #[must_use]
    pub fn position_limit(&self) -> Option<u32> {
        let tables = self.position_tables();
        if tables.is_empty() {
            return None;
        }
        // (a program whose classes do not resolve fails its compile: none here
        // says nothing of its tables)
        let classes = crate::resolve_classes(self).ok()?;
        let mut inputs = Vec::new();
        let embeds: Vec<usize> = (self.nodes.iter().enumerate())
            .filter(|(_, node)| {
                inputs.clear();
                crate::Operands::inputs(&node.op, &mut inputs);
                (inputs.iter()).any(|v| {
                    matches!(
                        self.values[v.0 as usize].def,
                        Def::Input(RuntimeInput::Tokens)
                    )
                })
            })
            .map(|(at, _)| at)
            .collect();
        (0..classes.classes.len())
            .filter(|&class| (embeds.iter()).any(|&at| classes.node_mask[at].contains(class)))
            .map(|class| {
                (tables.iter())
                    .filter(|&&(at, _)| classes.node_mask[at].contains(class))
                    .map(|&(_, rows)| rows)
                    .min()
            })
            .try_fold(0, |longest, rows| rows.map(|rows| longest.max(rows)))
            .filter(|&rows| rows > 0)
    }

    /// The first op that computes in f16 (lands an f16 value), by name: a
    /// program stating `dtype.f16` compute, which an engine with no f16
    /// kernels refuses by that name at load rather than reading the rows at
    /// another width.
    #[must_use]
    pub fn computes_f16(&self) -> Option<&'static str> {
        use crate::Operands;
        let mut outs = Vec::new();
        self.nodes.iter().find_map(|node| {
            outs.clear();
            node.op.outputs(&mut outs);
            outs.iter()
                .any(|v| {
                    matches!(
                        self.values.get(v.0 as usize).map(|d| &d.ty),
                        Some(crate::Ty::Tensor {
                            dtype: Dtype::F16,
                            ..
                        })
                    )
                })
                .then(|| node.op.name())
        })
    }

    /// The first product whose compute dtype (its activations') over its
    /// weight's stored dtype `serves` refuses: the weight's name, the
    /// compute dtype and the stored one. A product computes in its
    /// activations' dtype and reads its weight dequantized to it, so an
    /// engine names each pair it has a kernel for.
    #[must_use]
    pub fn unserved_product(
        &self,
        serves: impl Fn(Dtype, Dtype) -> bool,
    ) -> Option<(&str, Dtype, Dtype)> {
        use crate::ops::Linear;
        let dtype = |v: ValueId| match self.values.get(v.0 as usize).map(|d| &d.ty) {
            Some(crate::Ty::Tensor { dtype, .. }) => Some(*dtype),
            _ => None,
        };
        self.nodes.iter().find_map(|node| {
            let Operation::Linear(Linear::Matmul { act, w, .. }) = &node.op else {
                return None;
            };
            let crate::Def::Weight(at) = self.values.get(w.0 as usize)?.def else {
                return None;
            };
            let param = self.params.get(at as usize)?;
            let compute = dtype(*act)?;
            (!serves(compute, param.dtype)).then_some((param.name.as_str(), compute, param.dtype))
        })
    }

    /// The first product over a weight held in FP8 codes whose activations
    /// are read as they are: the weight's name, and what it is stored at.
    #[must_use]
    pub fn plain_fp8_product(&self) -> Option<(&str, Dtype)> {
        use crate::ops::Linear;
        self.nodes.iter().find_map(|node| {
            let Operation::Linear(Linear::Matmul { w, quant: None, .. }) = &node.op else {
                return None;
            };
            let crate::Def::Weight(at) = self.values.get(w.0 as usize)?.def else {
                return None;
            };
            let param = self.params.get(at as usize)?;
            matches!(
                param.dtype,
                Dtype::E4m3 | Dtype::E4m3tile128 | Dtype::E4m3g128
            )
            .then_some((param.name.as_str(), param.dtype))
        })
    }

    /// The weights a token row gather (`gather.embed`, its plain form: no
    /// taps, scales or concatenation) reads whole rows of, each once.
    pub fn gathered_tables(&self) -> impl Iterator<Item = &crate::Param> + '_ {
        let mut seen = std::collections::BTreeSet::new();
        self.nodes.iter().filter_map(move |node| {
            let Operation::Gather(crate::ops::Gather::Embed {
                table,
                weights: None,
                scales: None,
                concat: false,
                ..
            }) = &node.op
            else {
                return None;
            };
            let crate::Def::Weight(at) = self.values.get(table.0 as usize)?.def else {
                return None;
            };
            seen.insert(at).then(|| self.params.get(at as usize))?
        })
    }

    /// How many patch rows fold into one row a tower hands the trunk: the
    /// product of the merges (`gather.merge_rows`, `gather.pool_rows`) one
    /// after another on a path, each `side * side`. Merges side by side
    /// (DeepStack's mergers beside the last) fold the rows once, not again.
    #[must_use]
    pub fn patch_fold(&self) -> u32 {
        self.patch_folds().into_iter().max().unwrap_or(1)
    }

    /// [`Self::patch_fold`] of each value: the patch rows one row of it is
    /// made of, 1 where none is folded. The fire's routes are laid a merged
    /// row each, at the most any value folds.
    #[must_use]
    pub fn patch_folds(&self) -> Vec<u32> {
        use crate::operands::Operands;
        use crate::ops::Gather;
        let mut folds = vec![1u32; self.values.len()];
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for node in &self.nodes {
            reads.clear();
            writes.clear();
            node.op.inputs(&mut reads);
            let mut read = 1;
            while let Some(value) = reads.pop() {
                read = read.max(folds[value.0 as usize]);
                if let Def::Merge(arms) = &self.values[value.0 as usize].def {
                    reads.extend(arms.iter().map(|(arm, _)| *arm));
                }
            }
            let own = match &node.op {
                Operation::Gather(
                    Gather::MergeRows { side, .. } | Gather::PoolRows { side, .. },
                ) => side.saturating_mul(*side).max(1),
                _ => 1,
            };
            node.op.outputs(&mut writes);
            for value in &writes {
                let fold = &mut folds[value.0 as usize];
                *fold = (*fold).max(read.saturating_mul(own));
            }
        }
        let most = folds.iter().copied().max().unwrap_or(1);
        for at in 0..self.values.len() {
            folds[at] = match &self.values[at].def {
                Def::Merge(arms) => {
                    let of = arms.iter().map(|(arm, _)| folds[arm.0 as usize]);
                    of.max().unwrap_or(1)
                }
                Def::Input(crate::RuntimeInput::PatchRoutes) => most,
                _ => continue,
            };
        }
        folds
    }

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

impl Trace {
    /// The columns a lane that reads voxels `wide` columns wide (a latent)
    /// reads of its other voxel inputs, the most of any lane.
    #[must_use]
    pub fn voxels_beside(&self, wide: u32) -> u32 {
        use crate::Operands as _;
        let inputs: Vec<(ValueId, u32)> = (self.values.iter().enumerate())
            .filter_map(|(at, decl)| match decl.def {
                Def::Input(RuntimeInput::Guest {
                    axis: InputAxis::Voxel,
                    width,
                    ..
                }) => Some((ValueId(at as u32), width)),
                _ => None,
            })
            .collect();
        let readers: Vec<(&Node, Vec<ValueId>)> = (self.nodes.iter())
            .map(|node| {
                let mut reads = Vec::new();
                node.op.inputs(&mut reads);
                (node, reads)
            })
            .collect();
        let classes = crate::resolve_classes(self).map_or(Vec::new(), |table| table.classes);
        (classes.iter().flat_map(|class| &class.words))
            .filter_map(|&word| {
                let read: Vec<u32> = (inputs.iter())
                    .filter(|(id, _)| {
                        (readers.iter())
                            .any(|(node, reads)| node.guard.holds(word) && reads.contains(id))
                    })
                    .map(|&(_, width)| width)
                    .collect();
                (read.contains(&wide)).then(|| read.iter().sum::<u32>() - wide)
            })
            .max()
            .unwrap_or(0)
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestInput {
    pub name: String,
    #[serde(default)]
    pub rows: Option<RowCount>,
    /// The voxels or rows a lane of it reads at the program's default size
    /// (a picture's, the size its meta publishes, which a request naming none is drawn at):
    /// the floor a load seats of it where it can, a deployment seating less
    /// said by name. Stated on the readings an ordinary request passes
    /// through, whatever `rows` states; at most its most.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<u32>,
    /// The `[h, w]` every picture of a voxel input is, where the program
    /// reads one size alone (a fixed position table); others are refused
    /// by the input's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<[u32; 2]>,
    /// Each row's value is a slot of its lane's cache behind the row (the
    /// last of an encoder's memory): an attention up to it reads no row
    /// after its own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub behind: bool,
}

/// Its `Debug` text leaves out a `default` it does not state, so a trace
/// stating none reads, and is digested, as before the field was.
impl std::fmt::Debug for GuestInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let GuestInput {
            name,
            rows,
            default,
            grid,
            behind,
        } = self;
        let mut s = f.debug_struct("GuestInput");
        s.field("name", name).field("rows", rows);
        if let Some(default) = default {
            s.field("default", default);
        }
        s.field("grid", grid);
        if *behind {
            s.field("behind", behind);
        }
        s.finish()
    }
}

/// The rows a lane binding an input carries; the guest pads its rows on device to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RowCount {
    Exact(u32),
    /// The fewest rows, a multiple of this, that hold the guest's own.
    Multiple(u32),
    /// At most this many a lane, the most the program serves: a voxel
    /// input's clips' voxels, or a row input's rows (which a float lane
    /// reads out whole). More are refused by the input's name: the most its
    /// release's code reads.
    Most(u32),
    /// A voxel input's clips, a lane's need sized at this many voxels, as
    /// `Most`: the largest its makers state, where its release's code
    /// refuses none larger. Nothing refuses a clip past it by the
    /// statement; a deployment that seats it states its seat as its `Most`
    /// (what one lane can use of the class as laid), one that does not
    /// serves what its own rows hold. With `of`, `most` is one run of a
    /// clip of `of` voxels its release reads a run a pass (`made_for(run,
    /// of = whole)`, a VAE's decode in runs of frames): no clip is refused
    /// by it, but a pass past one run is, by the input's name and the run;
    /// a deployment seating a share `k` of its lanes' needs seats a run of
    /// `min(most, of × k)` and states it here.
    Sized {
        most: u32,
        of: Option<u32>,
    },
    /// A voxel input's clips' patches and `rows` rows after them, which the
    /// program makes from their index (a class token, registers); exactly
    /// `patches` patches where it states them (a fixed position table).
    PatchesPlus {
        rows: u32,
        patches: Option<u32>,
    },
    /// A voxel input's clips, a fire of it reading at most `most` voxels a
    /// lane: the program states the largest clip a lane of it reads, a
    /// deployment what one fire of it seats (at least `tile`). A clip past
    /// what one fire seats is read in tiles of at most `tile` voxels, a fire
    /// each, whose outputs the driver blends as the model's meta states.
    Tiled {
        most: u32,
        tile: u32,
    },
    /// A voxel input a lane reads of what its stated needs leave: each
    /// deployment seats it from the room they leave, at least the smallest
    /// clip the program's convolutions read, and states the seat as its
    /// `Most`: its release states no most a lane.
    Unbounded,
    /// A voxel input's clips of at most `most` voxels a lane, as `Most`,
    /// whose patches the guest pads to the fewest that are a multiple of
    /// `multiple`, as `Multiple`; `sized`: `most` is its makers' largest, as
    /// `Sized`, which refuses nothing.
    MultipleUpTo {
        multiple: u32,
        most: u32,
        sized: bool,
    },
}

impl Trace {
    /// The patch rows one fire's pictures carry at most, as the program
    /// states them ([`Trace::patches`]): a wish, which a deployment seats
    /// as far as its card holds it.
    #[must_use]
    pub fn stated_patches(&self) -> Option<u32> {
        self.patches.and_then(RowCount::most)
    }

    /// The voxels of a picture's one token, where a class reads a voxel
    /// input of a stated default (a picture) beside a token grid: that
    /// grid's patch (a DiT's 2x2 latents, a UNet's one), the widest such.
    #[must_use]
    pub fn picture_patch(&self) -> Option<u64> {
        use crate::Operands as _;
        let mut pictures = Vec::new();
        let mut cut = Vec::new();
        for (at, decl) in self.values.iter().enumerate() {
            let id = ValueId(at as u32);
            match decl.def {
                Def::Input(RuntimeInput::Guest {
                    id: input,
                    axis: InputAxis::Voxel,
                    ..
                }) => {
                    if let Some(input) = self.inputs.get(input as usize)
                        && input.default.is_some()
                    {
                        pictures.push(id);
                    }
                }
                Def::Input(RuntimeInput::TokenGrid { p }) => {
                    cut.push((id, p.iter().copied().map(u64::from).product::<u64>()));
                }
                _ => {}
            }
        }
        if pictures.is_empty() || cut.is_empty() {
            return None;
        }
        let readers: Vec<(&Node, Vec<ValueId>)> = (self.nodes.iter())
            .map(|node| {
                let mut reads = Vec::new();
                node.op.inputs(&mut reads);
                (node, reads)
            })
            .collect();
        let classes = crate::resolve_classes(self).map_or(Vec::new(), |table| table.classes);
        (classes.iter().flat_map(|class| &class.words))
            .filter_map(|&word| {
                let read = |id: ValueId| {
                    (readers.iter())
                        .any(|(node, reads)| node.guard.holds(word) && reads.contains(&id))
                };
                if !pictures.iter().any(|&id| read(id)) {
                    return None;
                }
                (cut.iter())
                    .filter(|(id, _)| read(*id))
                    .map(|&(_, patch)| patch)
                    .max()
            })
            .max()
    }

    /// The token rows of one lane whose every voxel input states its
    /// picture's one size (`grid = [h, w]`): the patches of those pictures,
    /// together, and the rows the program makes past them
    /// ([`RowCount::PatchesPlus`]: a class token). A fire that holds fewer
    /// serves none of them; 0 where no such lane attends its patches.
    #[must_use]
    pub fn whole_pictures(&self) -> u64 {
        use crate::Operands as _;
        let mut sized = Vec::new();
        let mut cut = Vec::new();
        for (at, decl) in self.values.iter().enumerate() {
            let id = ValueId(at as u32);
            match decl.def {
                Def::Input(RuntimeInput::Guest { id: input, .. }) => {
                    let Some(input) = self.inputs.get(input as usize) else {
                        continue;
                    };
                    let past = match input.rows {
                        Some(RowCount::PatchesPlus { rows, .. }) => u64::from(rows),
                        _ => 0,
                    };
                    if let Some([h, w]) = input.grid {
                        sized.push((id, u64::from(h) * u64::from(w), past));
                    }
                }
                Def::Input(RuntimeInput::TokenGrid { p }) => {
                    cut.push((id, p.iter().copied().map(u64::from).product::<u64>()));
                }
                _ => {}
            }
        }
        if sized.is_empty() || cut.is_empty() {
            return 0;
        }
        let readers: Vec<(&Node, Vec<ValueId>)> = (self.nodes.iter())
            .map(|node| {
                let mut reads = Vec::new();
                node.op.inputs(&mut reads);
                (node, reads)
            })
            .collect();
        // A trace whose readings do not resolve is refused by the compiler.
        let classes = crate::resolve_classes(self).map_or(Vec::new(), |table| table.classes);
        (classes.iter().flat_map(|class| &class.words))
            .filter_map(|&word| {
                let read = |id: ValueId| {
                    (readers.iter())
                        .any(|(node, reads)| node.guard.holds(word) && reads.contains(&id))
                };
                let patch = cut.iter().find(|(id, _)| read(*id))?.1;
                let (voxels, past) = (sized.iter().filter(|(id, ..)| read(*id)))
                    .fold((0, 0), |(voxels, past), (_, more, rows)| {
                        (voxels + more, past.max(*rows))
                    });
                (voxels > 0).then(|| voxels.div_ceil(patch.max(1)) + past)
            })
            .max()
            .unwrap_or(0)
    }
}

impl RowCount {
    /// The most voxels a fire of a lane reads, where the input states it
    /// (`most(n)`, a padded one's, a tiled input's one-fire bound, and
    /// `made_for(n)`): what a lane's need is sized at.
    #[must_use]
    pub fn most(self) -> Option<u32> {
        match self {
            RowCount::Most(n)
            | RowCount::Sized { most: n, .. }
            | RowCount::Tiled { most: n, .. }
            | RowCount::MultipleUpTo { most: n, .. } => Some(n),
            _ => None,
        }
    }

    /// The most a lane may bind, past which it is refused by the input's
    /// name: the input's `most`, but where it is its makers' largest
    /// (`made_for(n)`), which refuses nothing; one run of a clip read in
    /// runs a pass past which is refused.
    #[must_use]
    pub fn refused_past(self) -> Option<u32> {
        match self {
            RowCount::Sized { most, of: Some(_) } => Some(most),
            RowCount::Sized { of: None, .. } | RowCount::MultipleUpTo { sized: true, .. } => None,
            rows => rows.most(),
        }
    }

    /// The voxels a run holds, where the input is one run of a clip read
    /// in runs.
    #[must_use]
    pub fn run(self) -> Option<u32> {
        match self {
            RowCount::Sized { most, of: Some(_) } => Some(most),
            _ => None,
        }
    }
}

/// `readers` are the lane words, under `mask`, whose class reads the input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputDecl {
    pub name: String,
    pub axis: InputAxis,
    pub width: u32,
    pub dtype: Dtype,
    pub rows: Option<RowCount>,
    /// [`GuestInput::grid`].
    #[serde(default)]
    pub grid: Option<[u32; 2]>,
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
/// a lane it is computed over, which a lane's last fire must hold (`u32::MAX`:
/// every row, as a pool of each lane's first row or mean is, so a pass reading
/// it is never cut). `planes`:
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
    /// It reads no recurrent state and no windowed kv row: a lane of it
    /// keeps nothing in a record, and names none.
    #[serde(default)]
    pub recordless: bool,
    /// It reads no row of the load's kv list, though it may keep windows or a
    /// state: a lane of it counts its rows and takes no page of the list for
    /// them. An engine says so of the classes it lays the null page for
    /// (`poem_exec::feeds::pageless`).
    #[serde(default)]
    pub pageless: bool,
    /// Which group of a clip's frames it keeps, where the program's readings
    /// keep several in one place of a record (`poem_compiler::frames`): a
    /// working set holds one's alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
    pub embeds: bool,
    pub wide: bool,
    pub outputs: Vec<OutputDecl>,
    /// A voxel lane of it attends as one token row per patch of its voxels.
    #[serde(default)]
    pub patch: Option<[u32; 3]>,
    /// The voxel rows one fire of it carries at most, where it reads voxels:
    /// the load's voxel rung over the class's growth (its widest voxel value
    /// over the voxels it reads), each class its own. A fire of several
    /// voxel classes carries no more than the least of theirs.
    #[serde(default)]
    pub voxel_rows: Option<u64>,
    /// The positions a lane of it holds, where it reads learned position
    /// tables ([`Trace::position_tables`]): the least of theirs.
    #[serde(default)]
    pub positions: Option<u32>,
    /// The guest row input a lane's positions are read less of by the least
    /// of those tables, where they are ([`Trace::position_read_less`]): its
    /// rows hold that many positions past the input's value (an
    /// encoder-decoder's tokens, past its memory's rows).
    #[serde(default)]
    pub positions_less: Option<u32>,
    /// The rows of the table its program gathers by a lane's tokens: an id at
    /// or past it is none of its tokens. `None` where they gather none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u32>,
    /// The most token rows a lane of it has, where its program states them
    /// ([`Trace::token_rows`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub most: Option<u32>,
    /// One fire holds a lane's tokens: its rows read one another
    /// ([`Trace::readings`]), or its program states their most.
    #[serde(default)]
    pub whole: bool,
    /// Its rows are read beside the rows it reads out, as the same ones
    /// ([`crate::pairs_readouts`]): a lane of it reads out every row.
    #[serde(default)]
    pub reads_out_whole: bool,
    /// How far each voxel output of it reads along each voxel input's clip.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reaches: Vec<ClassReach>,
    /// The most token rows of a fire a lane of it is in, every lane's
    /// together, where the load lays its widest fires without its class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fire_rows: Option<u32>,
}

/// How far a class's output `output` reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassReach {
    pub output: String,
    pub reach: crate::reach::Reach,
}

impl LaneClass {
    /// The most token rows a lane of it has, by its program's statement or
    /// its position tables.
    #[must_use]
    pub fn length(&self) -> Option<u32> {
        let tabled = self.positions.filter(|_| self.positions_less.is_none());
        tabled.into_iter().chain(self.most).min()
    }
}

/// `mask` covers the word bits that tell the classes apart.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneClasses {
    pub mask: u64,
    pub classes: Vec<LaneClass>,
}

impl LaneClass {
    /// Whether a lane of it reads its rows where they lie
    /// ([`rows_lie_in_place`]).
    #[must_use]
    pub fn rows_in_place(&self) -> bool {
        rows_lie_in_place(&self.outputs)
    }
}

/// Whether a class writing `outputs` is read at its own rows: it writes a
/// row or voxel output, and none over the fire's readout rows. No kernel
/// gathers the rows a lane of it names, so an engine's table of readout rows
/// holds none of them, and only the fire's tokens bound them.
#[must_use]
pub fn rows_lie_in_place<'a>(outputs: impl IntoIterator<Item = &'a OutputDecl>) -> bool {
    let mut rows = false;
    for output in outputs {
        if output.readout {
            return false;
        }
        rows |= output.axis != InputAxis::Lane;
    }
    rows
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

#[cfg(test)]
mod a_ternary_bank_is_read_as_stored_only_where_decoded_in_the_dot {
    use super::Platform;
    use crate::value::Dtype;

    /// Codes under f16 gains are read as they are on CUDA alone.
    #[test]
    fn codes_under_f16_gains_are_affine_ones_past_cuda() {
        for (platform, four, eight) in [
            (Platform::Cuda, Dtype::I4g32, Some(Dtype::I8g32)),
            (Platform::Metal, Dtype::U4g32, Some(Dtype::U8g32)),
            (Platform::Vulkan, Dtype::U4g32, None),
            (Platform::Wgpu, Dtype::U4g32, None),
            (Platform::Xla, Dtype::U4g32, None),
        ] {
            assert_eq!(platform.reads_stored(Dtype::I4g32, 2), Some(four));
            assert_eq!(platform.reads_stored(Dtype::I8g32, 2), eight);
            let cuda = platform == Platform::Cuda;
            let table = platform.reads_stored(Dtype::E4m3tensor, 2);
            assert_eq!(table, cuda.then_some(Dtype::E4m3tensor));
        }
    }

    /// Vulkan and WebGPU multiply MXFP4 codes in a routed product alone, XLA
    /// in a dense one too; none of them block FP8 under exponents.
    #[test]
    fn a_release_s_codes_are_read_where_a_product_multiplies_them() {
        for platform in [Platform::Vulkan, Platform::Wgpu, Platform::Xla] {
            let reads = |dtype, axes| platform.reads_stored(dtype, axes).is_some();
            assert_eq!(reads(Dtype::Mxfp4, 2), platform == Platform::Xla);
            assert!(reads(Dtype::Mxfp4, 3));
            for fp8 in [Dtype::Fp8b128, Dtype::Fp8b32, Dtype::Mxfp8] {
                assert!(!reads(fp8, 2) && !reads(fp8, 3), "{platform:?} {fp8:?}");
                assert!(Platform::Cuda.reads_stored(fp8, 2).is_some());
            }
        }
        // An engine with the routed product alone holds a dense weight widened.
        let unread = super::Unread {
            dtype: Dtype::Mxfp4,
            step: None,
            dense: true,
        };
        assert!(unread.holds(Dtype::Mxfp4, &[128, 256]));
        assert!(!unread.holds(Dtype::Mxfp4, &[8, 128, 256]));
    }

    /// Block FP8 whose rows end part way through a block.
    #[test]
    fn an_uneven_block_fp8_row_is_read_as_stored_on_cuda_and_metal() {
        let reads =
            |platform: Platform, k| platform.reads_extents(Dtype::E4m3tile128, &[8, 100, k]);
        for platform in [Platform::Cuda, Platform::Metal] {
            assert!(reads(platform, 1856) && !reads(platform, 1840));
        }
        assert!(!reads(Platform::Xla, 1856) && reads(Platform::Xla, 1920));
    }

    /// A PTQ1_0 artifact lands as stored on CUDA and Metal, and widened
    /// (its weights at the model's own precision) on every other platform.
    #[test]
    fn a_ternary_bank_is_read_as_stored_only_where_decoded_in_the_dot() {
        for platform in [
            Platform::Cuda,
            Platform::Metal,
            Platform::Wgpu,
            Platform::Vulkan,
            Platform::Xla,
            Platform::Cerebras,
        ] {
            let decodes = matches!(platform, Platform::Cuda | Platform::Metal);
            assert_eq!(
                platform.reads_stored(Dtype::Ptq1_0, 2).is_some(),
                decodes,
                "{platform:?}"
            );
            assert!(
                platform.reads_stored(Dtype::Bf16, 2).is_some(),
                "{platform:?}"
            );
        }
    }
}
