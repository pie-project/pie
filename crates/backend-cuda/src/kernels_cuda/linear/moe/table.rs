//! Host-only: where a routed bank's experts, and a gathered table's row
//! blocks, lie: the weight cache's location tables (`linear/moe/table.cuh`).
//!
//! A routed bank is one or more planes, each `[experts, ...]` when
//! contiguous. An [`ExpertTable`] names, for every expert, the device address
//! of each of its planes, `table[e * planes + p]` in the plane order of the
//! bank's [`Planes`]. A null table is the contiguous bank (expert `e`'s plane
//! at `base + e * stride`): the degenerate table, which a kernel computes
//! rather than reads. A table equal to the contiguous bank's addresses lands
//! the same bits as no table.

/// The planes of a routed bank's kind, in the order an expert's table
/// entries list them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Planes {
    /// One plane: bf16 / f16 / fp8 weights, `[experts, n, k]`.
    Dense,
    /// `[codes, scales, bias]`: MXFP4 (bias 0 where the bank has none).
    Mxfp4,
    /// `[codes, scales, tensor_scales]`: NVFP4 against bf16 activations.
    Nvfp4,
    /// `[codes, scales, zeros]`: affine u4 (mlx: `[codes, scales, biases]`).
    Affine,
    /// `[codes, scales]`: a block-scaled bank whose scales are their own
    /// plane (W8A16 / W8A8 block FP8, MXFP4 against e4m3 activations, either
    /// laid in atoms).
    Scaled,
    /// `[codes, atoms, tensor_scales, input_scales]`: NVFP4 against NVFP4
    /// activations on the tcgen05 GEMM (sm_120's block-scaled mma.sync reads
    /// the [`Planes::Nvfp4`] table, its input scales where they lie).
    Nvfp4A4,
}

impl Planes {
    /// Entries an expert.
    #[must_use]
    pub const fn count(self) -> u32 {
        match self {
            Planes::Dense => 1,
            Planes::Scaled => 2,
            Planes::Mxfp4 | Planes::Nvfp4 | Planes::Affine => 3,
            Planes::Nvfp4A4 => 4,
        }
    }
}

/// Where a routed bank's experts lie.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertTable {
    /// A device array of [`Planes::count`] u64 addresses an expert; 0 for
    /// the contiguous bank.
    pub table: u64,
    /// The expert tier's u32 hit counter an expert, or 0.
    pub hits: u64,
    /// Whether every entry names device memory (the weight cache's chunks or
    /// staging slots): any select takes such a table. Otherwise an entry may
    /// name mapped host memory (the expert tier's), and only the selects that
    /// read through plain loads take it.
    pub located: bool,
    /// `(base, bytes)`: the span every entry falls in, which a TMA-addressed
    /// kernel maps (an entry's offset past `base` a whole number of the
    /// plane's rows); `(0, 0)` maps the bank's own extent.
    pub window: (u64, u64),
    /// Where a fire copies the experts it misses, or [`Stage::NONE`].
    pub stage: Stage,
}

/// Where a streamed bank's select has the experts it would read over the bus
/// more than once copied first ([`super::stage_misses`]): slots of the pool no
/// expert is held in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stage {
    /// A device array of u64s: how many slots there are, then each one's
    /// address. 0 for a bank that stages none.
    pub slots: u64,
    /// The table a fire writes and its select reads, the bank's own with the
    /// staged experts' addresses in it.
    pub table: u64,
    /// The stream whose selects stage: they run one after another, and share
    /// the slots.
    pub stream: usize,
    /// `(base, bytes)` of the pool: an entry outside it is a miss.
    pub pool: (u64, u64),
    /// Each plane's offset in a slot and an expert's bytes of it, in the
    /// table's order; no bytes for one the bank lacks.
    pub planes: [(u32, u32); 4],
    /// Entries an expert.
    pub entries: u32,
}

impl Stage {
    pub const NONE: Stage = Stage {
        slots: 0,
        table: 0,
        stream: 0,
        pool: (0, 0),
        planes: [(0, 0); 4],
        entries: 0,
    };
}

/// Whether this device runs a kernel that maps a located table's window by
/// TMA, an entry's row taken as its offset past the window over the plane's
/// row: the tcgen05 GEMMs (`gemm_sm100`), Hopper's TMA selects (the FP8
/// W8A8 slice, the bf16 and FP4 wgmma) and the consumer Blackwells' staged
/// W4A8 selects (`moe_select_mxfp4_w4a8_tma`, `_ws`). Elsewhere every select
/// reads a table's entries as addresses, wherever in the pool they lie.
#[cfg(feature = "cuda")]
#[must_use]
pub fn windows_mapped() -> bool {
    crate::kernels_cuda::linear::gemm_sm100::supported()
        || super::hopper_wgmma()
        || crate::kernels_cuda::jit::cache::features().warp_block_scale
}

impl ExpertTable {
    pub const RESIDENT: ExpertTable = ExpertTable {
        table: 0,
        hits: 0,
        located: false,
        window: (0, 0),
        stage: Stage::NONE,
    };

    /// A table of device addresses within `window` (`(0, 0)`: no TMA
    /// reader maps past the bank).
    #[must_use]
    pub const fn located(table: u64, window: (u64, u64)) -> ExpertTable {
        ExpertTable {
            table,
            hits: 0,
            located: true,
            window,
            stage: Stage::NONE,
        }
    }

    /// Whether the table may name mapped host memory: the fast selects
    /// (tensor-core, grouped, TMA) leave such a bank to the per-route GEMV.
    #[must_use]
    pub const fn streams(&self) -> bool {
        self.table != 0 && !self.located
    }

    /// Whether there is a table at all: a select whose kernels take none
    /// leaves any tabled bank to one whose do.
    #[must_use]
    pub const fn tabled(&self) -> bool {
        self.table != 0
    }

    /// The table pointer a kernel takes, 0 for the contiguous bank.
    #[must_use]
    pub const fn at(&self) -> u64 {
        self.table
    }
}

/// Where a token-id-gathered table's (PLE's) row blocks lie: row block `b`'s
/// plane `p` at `table[b * planes + p]`, row `r` within it `(r % block_rows)
/// * row_stride` past that. A null table is the contiguous table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowTable {
    pub table: u64,
    /// Rows a block; any nonzero value under a null table.
    pub block_rows: u32,
    /// A u32 counter a block of the rows a gather reads, or 0: the weight
    /// cache's use record.
    pub hits: u64,
}

impl RowTable {
    pub const RESIDENT: RowTable = RowTable {
        table: 0,
        block_rows: 1,
        hits: 0,
    };

    #[must_use]
    pub const fn located(table: u64, block_rows: u32) -> RowTable {
        RowTable {
            table,
            block_rows,
            hits: 0,
        }
    }

    /// The table counting each block's reads in `hits`.
    #[must_use]
    pub const fn counting(mut self, hits: u64) -> RowTable {
        self.hits = hits;
        self
    }
}

/// The contiguous bank's table: `planes` given as `(base, stride)` in bytes,
/// expert `e`'s entry `p` at `base_p + e * stride_p` (a plane the bank lacks
/// as `(0, 0)`). Uploaded, it lands what no table does.
#[must_use]
pub fn contiguous_entries(experts: u32, planes: &[(u64, u64)]) -> Vec<u64> {
    (0..u64::from(experts))
        .flat_map(|e| planes.iter().map(move |&(base, stride)| base + e * stride))
        .collect()
}
