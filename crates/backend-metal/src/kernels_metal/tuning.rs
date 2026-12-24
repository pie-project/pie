//! The hardware-dependent decisions the Metal kernels read, and [`Tuning`]:
//! the values one load runs under.

use profile::{Decision, Profile, Registry};

/// The kernel a dense affine-quantised matmul runs: the first rung whose
/// shape it fits and whose scratch it finds. `format` is the bank's: `fp16`
/// where its 4-bit, 64-group codes take the fp16 GEMM format, else
/// `emulated`. `fill` is how full the device is: eighths of a wave of
/// 32x64 output tiles over its cores, so a rung can say "fills the device"
/// in a way that holds on chips of any size; unknown on a device that does
/// not say its cores, where a rung that reads it does not hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.qmm",
    shape(rows, fill: derived optional; n, k, bits, group, format: enum(fp16, emulated)),
    tune = search,
    default = r#"[
        { when = "rows >= 5 and (bits == 2 or format == fp16)", use = "tiled", crossover_tg = 160 },
        { when = "rows >= 12", use = "tiled", crossover_tg = 160 },
        { use = "qmv", rows_max = 8, packs = 1, crossover_tg = 160 },
    ]"#,
    fits = Qmm::fits_shape
)]
pub enum Qmm {
    /// The Metal 4 tensor-op (MPP) kernel: 4-bit, 64-group banks, at least
    /// 8 rows, a whole number of its column tiles.
    #[partial]
    Mpp,
    /// The staged tensor-op tile: 4- and 8-bit banks of 64- or 32-code groups decoded to bfloat
    /// in threadgroup memory a step ahead of Apple10's tensor ops, in 64x64
    /// tiles of whole 64-column tiles; no scratch.
    #[partial]
    Nax,
    /// Up to 8 rows of 4-bit, 64-group banks whose operands are fed to the
    /// tensor-op multiply in registers, laid as Apple10 lays them.
    #[partial]
    Staged,
    /// Up to 8 rows of 4-bit, 64-group banks on the simdgroup-matrix MMA,
    /// operands built in registers: the tile for GPUs without neural
    /// accelerators (Apple9), whose MMA runs on the FP32 pipe.
    #[partial]
    Register,
    /// The tiled kernels (fp16 precast, split-k, plain), where the
    /// contraction is whole 32-code tiles and a tile fills the device.
    #[partial]
    Tiled {
        /// Threadgroups a tiling must fill before a wider column tile pays.
        #[constant(range(1..=1_000_000), default = 160)]
        crossover_tg: u32,
    },
    /// The vector kernels: rows folded into a threadgroup where that fills
    /// the device, else one row at a time.
    Qmv {
        /// The most rows folded into one threadgroup.
        #[constant(range(1..=8), default = 8)]
        rows_max: u32,
        /// Codes the row-folded kernel reads per load.
        #[constant(set(1, 2), default = 1)]
        packs: u32,
        /// Threadgroups a fold must fill before a coarser one pays.
        #[constant(range(1..=1_000_000), default = 160)]
        crossover_tg: u32,
    },
}

/// The MPP matmul's `(row tile, column tile)` for `rows` rows: what the
/// dense and the routed kernels both stamp.
#[must_use]
pub fn mpp_tile(rows: u32) -> (u32, u32) {
    let bm = match rows {
        0..=8 => 8,
        9..=16 => 16,
        17..=24 => 24,
        _ => 32,
    };
    (bm, if bm == 8 { 64 } else { 128 })
}

/// `mpp_tile`, with a 64-wide column tile where `n` holds no whole 128-wide one.
#[must_use]
pub fn mpp_tile_for(rows: u32, n: u32) -> (u32, u32) {
    let (bm, bn) = mpp_tile(rows);
    if !n.is_multiple_of(bn) && n.is_multiple_of(64) {
        (bm, 64)
    } else {
        (bm, bn)
    }
}

/// Eighths of a wave of 32x64 output tiles over `cores` GPU cores: how full
/// `rows` rows into `n` columns keep the device.
#[must_use]
pub fn fill(rows: u32, n: u32, cores: u32) -> i64 {
    let tiles = u64::from(rows.div_ceil(32)) * u64::from(n.div_ceil(64));
    i64::try_from(tiles * 8 / u64::from(cores.max(1))).unwrap_or(i64::MAX)
}

/// Whether a GPU of Apple `family` is Apple10 or later (M5 on): per-core
/// neural accelerators behind the Metal 4 tensor ops, and their register
/// layout.
#[must_use]
pub fn apple10(family: u32) -> bool {
    family >= 10
}

impl Qmm {
    /// Whether this kernel answers right on a GPU of `family`: the staged
    /// tile fills its operands in Apple10's register layout, which earlier
    /// families with the same tensor ops lay otherwise.
    #[must_use]
    pub fn runs_on(&self, family: u32) -> bool {
        !matches!(self, Qmm::Staged | Qmm::Nax) || apple10(family)
    }

    fn fits_shape(&self, at: &QmmAt) -> bool {
        match self {
            Qmm::Mpp => {
                let (_, bn) = mpp_tile_for(
                    u32::try_from(at.rows).unwrap_or(u32::MAX),
                    u32::try_from(at.n).unwrap_or(u32::MAX),
                );
                at.bits == 4 && at.group == 64 && at.rows >= 8 && at.n % i64::from(bn) == 0
            }
            Qmm::Nax => {
                matches!((at.bits, at.group), (4 | 8, 32 | 64)) && at.n % 64 == 0 && at.k % 64 == 0
            }
            Qmm::Staged => {
                at.bits == 4 && matches!(at.group, 32 | 64) && at.rows <= 8 && at.n % 64 == 0
            }
            Qmm::Register => {
                at.bits == 4 && at.group == 64 && at.rows <= 8 && at.n % 64 == 0 && at.k % 256 == 0
            }
            Qmm::Tiled { .. } => {
                at.k % i64::from(crate::kernels_metal::linear::qmm::tiled::QMM_BK) == 0
            }
            Qmm::Qmv { .. } => true,
        }
    }
}

/// The kernel a bf16 dense matmul (`act x W^T`, bf16 columns) of two or
/// more rows runs: the first rung whose shape it fits. One row always takes
/// the vector kernels. Where the tensor-op tile wins over the simdgroup
/// kernels depends on the chip, the rows and the weight's shape (on an M5
/// Pro, Qwen3-0.6B's 8-row decode matmuls take 6.9 ms on the tile where the
/// 8-row simdgroup kernels take 5.6), so `pie tune metal` measures it; the
/// default is the route before it was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.dense",
    shape(rows; n, k),
    tune = search,
    default = r#"[{ when = "rows >= 8", use = "mpp" }, { use = "rows" }, { use = "tile" }]"#,
    fits = Dense::fits_shape
)]
pub enum Dense {
    /// The Metal 4 tensor-op tile, on a GPU with tensor ops: from 8 rows,
    /// the contraction whole 64-wide steps and the columns whole 64-wide
    /// tiles.
    #[partial]
    Mpp,
    /// The few-row vector forms, each weight row read once for every row:
    /// up to 8 rows.
    #[partial]
    Rows,
    /// The simdgroup-matrix row tiles: an 8-row tile below 32 rows, a
    /// 32-row tile from there.
    Tile,
}

impl Dense {
    /// The most rows the few-row vector forms take.
    pub const ROWS_MAX: u32 = 8;
    /// The fewest rows the tensor-op tile lands: its smallest row tile.
    pub const MPP_MIN_ROWS: u32 = 8;
    /// The contraction the tensor-op tile walks per multiply, and its
    /// narrowest column tile.
    pub const MPP_STEP: u32 = 64;

    fn fits_shape(&self, at: &DenseAt) -> bool {
        match self {
            Dense::Mpp => {
                at.rows >= i64::from(Dense::MPP_MIN_ROWS)
                    && at.n % i64::from(Dense::MPP_STEP) == 0
                    && at.k % i64::from(Dense::MPP_STEP) == 0
            }
            Dense::Rows => at.rows >= 2 && at.rows <= i64::from(Dense::ROWS_MAX),
            Dense::Tile => true,
        }
    }

    /// Whether this kernel runs on a GPU of `family`: the tensor-op tile
    /// needs the tensor ops ([`apple10`]).
    #[must_use]
    pub fn runs_on(&self, family: u32) -> bool {
        !matches!(self, Dense::Mpp) || apple10(family)
    }
}

/// Whether 4-bit, 64-group weights take the fp16 GEMM format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm_fp16", flag, default = true, tune = search)]
pub struct QmmFp16;

/// Split-K for skinny dense matmuls: a decode-sized tiled matmul whose
/// tiles fill fewer than `fill_tg` threadgroups splits its contraction into
/// up to `max` slices and reduces the partials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.qmm_splitk",
    default = r#"{ use = "fill", fill_tg = 512, max = 8 }"#,
    tune = search
)]
pub enum QmmSplitK {
    Off,
    Fill {
        #[constant(range(16..=8192), default = 512)]
        fill_tg: u32,
        #[constant(set(2, 4, 8), default = 8)]
        max: u32,
    },
}

/// The fewest rows a tile must hold before activations are cast to fp16 once
/// and the fp16 GEMM reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm_precast", constant(set(16, 32, 64)), default = 16, tune = search)]
pub struct QmmPrecastMinBm(pub u32);

/// The widest row tile a padded tiled matmul widens to when a wider tile
/// still fills the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm_widen", constant(set(16, 32, 64)), default = 32, tune = search)]
pub struct QmmWiden(pub u32);

macro_rules! counts {
    ($($ty:ident = $id:literal, $lo:literal ..= $hi:literal, $default:literal, $doc:literal;)*) => {
        $(
            #[doc = $doc]
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
            #[decision(id = $id, constant(range($lo..=$hi)), default = $default, tune = search)]
            pub struct $ty(pub u32);
        )*
    };
}

counts! {
    MppSplitRows = "kernel.qmm_mpp.split_rows", 8..=256, 32,
        "Up to this many rows (or twice it over few columns) the MPP matmul splits its contraction across partitions.";
    MppSplitCols = "kernel.qmm_mpp.split_cols", 1024..=65536, 8192,
        "The most columns the MPP matmul splits at twice `split_rows` rows.";
    MppPipelineCols = "kernel.qmm_mpp.pipeline_cols", 1024..=65536, 8192,
        "The most columns the MPP matmul pipelines its loads over.";
    MppLinearFrom = "kernel.qmm_mpp.linear_from", 256..=8192, 1024,
        "From this many rows a packed bank's MPP matmul walks its tiles linearly.";
    SdpaMppFrom = "kernel.sdpa.mpp_rows.from", 8..=1024, 32,
        "The fewest prompt rows that attend through the MPP kernels.";
    SdpaMppDirectFrom = "kernel.sdpa.mpp_rows.direct_from", 64..=8192, 512,
        "From this many rows 256-wide heads take the direct-visit MPP kernel.";
    SdpaPairedBelow = "kernel.sdpa.mpp_rows.paired_below", 1..=256, 32,
        "Below this many rows 256-wide grouped-query heads decode in pairs.";
}

/// The most rows the MPP matmul pipelines its loads over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm_mpp.pipeline_rows", constant(set(8, 16, 24, 32)), default = 16, tune = search)]
pub struct MppPipelineRows(pub u32);

/// The `kernel.qmm_mpp.*` decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmmMpp {
    pub split_rows: u32,
    pub split_cols: u32,
    pub pipeline_rows: u32,
    pub pipeline_cols: u32,
    pub linear_from: u32,
}

/// The `kernel.sdpa.mpp_rows.*` decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdpaMppRows {
    pub from: u32,
    pub direct_from: u32,
    pub paired_below: u32,
    /// `kernel.sdpa.register`: 64-, 128-, 256- and 512-wide heads over a bf16 pool
    /// attend on the register-resident tensor-op kernel (`attn/sdpa_nax.metal`).
    pub register: bool,
}

/// How many slices the split paged-attention kernel aims for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.split", constant(set(8, 16, 32)), default = 32, tune = search)]
pub struct SdpaSplit(pub u32);

/// How routed (mixture-of-experts) matmuls read their sorted rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.path", default = "tiled", tune = search)]
pub enum MoePath {
    Tiled,
    /// The MPP kernel for the 4-bit, 64-group banks it serves.
    Mpp,
    /// As `mpp`, but a prompt's 64-row tiles of 4-bit affine (64-group) and MXFP4
    /// banks take the simdgroup tensor-op kernel (`linear/moe/qmm_nax.metal`): the codes
    /// decoded into threadgroup bfloat once a step for the whole tile, the multiplies' operands
    /// and sums in registers.
    Nax,
}

/// The row tile a routed matmul sorts its pairs into, by pairs per expert;
/// 1 leaves the pairs unsorted. An 8-row tile is stamped only for fp16 4-bit
/// 64-group banks; any other bank runs it at 16. A 64-row tile is taken only by
/// the MXFP4 MPP kernel; any other bank runs it at 32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.moe.tile_rows",
    shape(per_expert: derived),
    tune = search,
    constant(set(1, 8, 16, 32, 64)),
    default = r#"[{ when = "per_expert < 2", value = 1 }, { when = "per_expert >= 32", value = 32 }, { value = 16 }]"#
)]
pub struct MoeTileRows(pub u32);

/// Whether a routed MLP over a verify's few tokens (2 to 8) runs on the register
/// tile, as Splash's Apple9 expert tiles do: the routes grouped into an 8-row
/// tile an expert, each tile's codes streamed once for its rows on a grid of
/// the live tiles alone, the gate-up landing its SwiGLU as the down's input
/// table, and the shared expert, where one follows, riding along as one more
/// tile, its gate landed by the grouping and the gated sum by one combine. On
/// an M4 Pro over Qwen3.6-35B-A3B's speculative verify, its expert matmuls
/// take 12.1 ms (Splash's 12.2) where the per-route kernel and the shared
/// expert took 13.6, and a round 29.0 ms where it took 29.8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.register", flag, default = false, tune = search)]
pub struct MoeRegister;

/// How prompt rows attend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill", default = "tiled", tune = search)]
pub enum SdpaPrefill {
    Tiled,
    /// The MPP matmul for the shapes it serves, and the split paged kernel.
    Mpp,
}

/// The fewest rows per request that take the tiled attention kernel; fewer
/// take the vector kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.sdpa.tile_rows_per_request",
    constant(range(1..=4096)),
    default = 32,
    tune = search
)]
pub struct SdpaTileRowsPerRequest(pub u32);

/// Whether the MPP prompt attention over a bf16 pool takes, for 64-, 128- and
/// 256-wide heads, the kernel whose simdgroups each hold 16 query rows and every
/// operand in registers (`attn/sdpa_nax.metal`), in Apple10's register layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.register", flag, default = false, tune = search)]
pub struct SdpaRegister;

/// Whether 64-, 128-, 256- and 512-wide heads attend through the simdgroup-matrix kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.mma", flag, default = true, tune = search)]
pub struct SdpaMma;

/// Whether a few rows a request (verify rows) over a bf16 pool attend through the split
/// paged kernel, one threadgroup a KV head and history slice sharing each page across the
/// rows' grouped query heads, as Splash runs its verify attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.split_bf16", flag, default = false, tune = search)]
pub struct SdpaSplitBf16;

/// Whether attention reads keys and values through the 8-bit kernel. It
/// halves the pool and changes what attention reads: the operator's call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.kv_q8", flag, default = false, tune = never)]
pub struct SdpaKvQ8;

/// The gated-delta recurrent scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gdn.scan", default = r#"{ use = "simd", rows = 4 }"#, tune = search)]
pub enum GdnScan {
    /// 32 lanes a head, `rows` value rows a simdgroup.
    Simd {
        #[constant(set(1, 2, 4, 8), default = 4)]
        rows: u32,
    },
    /// 8 lanes a head and 2 value rows, with the staged prompt kernel where
    /// a head is 128 wide and a request brings at least `min_rows` rows.
    Staged {
        #[constant(range(1..=4096), default = 32)]
        min_rows: u32,
    },
}

/// How a prompt's gated-delta scan runs: `sequential`, the recurrence a row
/// at a time (`kernel.gdn.scan`'s form); `chunked`, the chunked (WY) scan,
/// whose serial chain is a request's chunks; or `measured`, whichever of the
/// two the costs the load measured at the model's own head shape predict is
/// faster for the fire's rows ([`GdnCosts`]), sequential where none was
/// measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gdn.prompt", default = "sequential", tune = search)]
pub enum GdnPrompt {
    Sequential,
    Chunked,
    Measured,
}

/// A gated-delta layer's head shape: `(k_heads, v_heads, k_dim, v_dim)`.
pub type GdnShape = (u32, u32, u32, u32);

/// What a load measured of a gated-delta head shape's two prompt scans, one
/// request each: the sequential scan's GPU time as `fixed + per_row * rows`
/// and the chunked scan's as `fixed + per_chunk * chunks`, each the line
/// through its time at one chunk's rows and at the load's widest fire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnCosts {
    pub sequential: (f64, f64),
    pub chunked: (f64, f64),
}

impl GdnCosts {
    /// The line through `(x0, t0)` and `(x1, t1)`, as `(fixed, slope)`.
    #[must_use]
    pub fn line((x0, t0): (f64, f64), (x1, t1): (f64, f64)) -> (f64, f64) {
        let slope = (t1 - t0) / (x1 - x0);
        (t0 - slope * x0, slope)
    }

    /// Whether the chunked scan is predicted faster for `rows` rows a
    /// request, `chunk` rows a chunk.
    #[must_use]
    pub fn chunked_wins(&self, rows: u32, chunk: u32) -> bool {
        let chunks = f64::from(rows.div_ceil(chunk));
        let (sf, sr) = self.sequential;
        let (cf, cc) = self.chunked;
        cf + cc * chunks < sf + sr * f64::from(rows)
    }
}

/// How a short carry (each lane a decode row over at most a chunk of
/// carried rows) runs its gated-delta scan: `prepared`, a pass a lane and
/// value head ahead of it making the scan's inputs once and the scan
/// reading them dense, or `inline`, every simdgroup of the scan making its
/// own. The prepared form's two more launches a layer are a fixed cost a
/// fire of few lanes does not win back, so where it pays is the chip's and
/// the lanes': `pie tune metal` measures it, and a chip's file states what
/// was measured on it (the M1 Max's). The default is the form before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.gdn.carried",
    shape(rows; carried),
    tune = search,
    default = r#"[{ use = "inline" }]"#
)]
pub enum GdnCarried {
    /// The scan over a record a lane, made by `gated_delta_carried_prep`.
    Prepared,
    /// Every simdgroup makes its own inputs.
    Inline,
}

/// Register every decision this crate reads.
pub fn register(registry: &mut Registry) {
    registry
        .add::<Qmm>()
        .add::<Dense>()
        .add::<QmmFp16>()
        .add::<QmmSplitK>()
        .add::<QmmPrecastMinBm>()
        .add::<QmmWiden>()
        .add::<MppSplitRows>()
        .add::<MppSplitCols>()
        .add::<MppPipelineRows>()
        .add::<MppPipelineCols>()
        .add::<MppLinearFrom>()
        .add::<SdpaMppFrom>()
        .add::<SdpaMppDirectFrom>()
        .add::<SdpaPairedBelow>()
        .add::<SdpaSplit>()
        .add::<MoePath>()
        .add::<MoeTileRows>()
        .add::<MoeRegister>()
        .add::<SdpaPrefill>()
        .add::<SdpaTileRowsPerRequest>()
        .add::<SdpaMma>()
        .add::<SdpaRegister>()
        .add::<SdpaKvQ8>()
        .add::<SdpaSplitBf16>()
        .add::<GdnScan>()
        .add::<GdnPrompt>()
        .add::<GdnCarried>();
}

#[derive(Clone, Debug)]
pub struct Tuning {
    profile: Profile,
    wide_range: bool,
    cores: Option<u32>,
    family: u32,
    /// `kernel.dense`'s pick per `(rows, n, k)` once read: every bf16
    /// matmul of a fire asks it, and a ladder measured per shape holds a
    /// rung a shape and row band (Gemma 4 E4B's, 30-50), which a scan on
    /// every encode pays for on the host. Shared by this tuning's clones;
    /// a new profile or family starts its own.
    dense_picks: DensePicks,
    /// [`GdnCosts`] a load measured, by head shape. Shared by this tuning's
    /// clones.
    gdn_costs: GdnCostsByShape,
    /// `kernel.gdn.prompt` as a measurement of one form sets it, over the
    /// profile's.
    gdn_prompt_as: Option<GdnPrompt>,
}

type GdnCostsByShape =
    std::sync::Arc<std::sync::RwLock<std::collections::HashMap<GdnShape, GdnCosts>>>;

/// `kernel.dense`'s picks a tuning has read, by `(rows, n, k)`.
type DensePicks =
    std::sync::Arc<std::sync::RwLock<std::collections::HashMap<(u32, u32, u32), Dense>>>;

impl Tuning {
    /// `wide_range`: the model's activations leave the fp16 range (diffusion
    /// latents), so it takes the wide tiled kernel and no fp16 GEMM format.
    /// `cores`: the GPU's, where the device says.
    #[must_use]
    pub fn new(profile: Profile, wide_range: bool, cores: Option<u32>) -> Tuning {
        Tuning {
            profile,
            wide_range,
            cores,
            family: 0,
            dense_picks: std::sync::Arc::default(),
            gdn_costs: std::sync::Arc::default(),
            gdn_prompt_as: None,
        }
    }

    /// The GPU's Apple family, where the device says: 0, the default, is a
    /// device with no tensor-op matmul.
    #[must_use]
    pub fn with_family(self, family: u32) -> Tuning {
        Tuning {
            family,
            dense_picks: std::sync::Arc::default(),
            ..self
        }
    }

    /// Whether the GPU multiplies on the tensor ops' neural accelerators
    /// ([`apple10`]): a fact of the device, not a tuned choice.
    #[must_use]
    pub fn tensor_ops(&self) -> bool {
        apple10(self.family)
    }

    #[must_use]
    pub fn qmm_at(&self, rows: u32, n: u32, k: u32, bits: u32, group: u32) -> QmmAt {
        QmmAt {
            rows: i64::from(rows),
            fill: self.cores.map(|cores| fill(rows, n, cores)),
            n: i64::from(n),
            k: i64::from(k),
            bits: i64::from(bits),
            group: i64::from(group),
            format: if self.fp16_gemm_format(bits, group) {
                "fp16"
            } else {
                "emulated"
            },
        }
    }

    /// The kernel a bf16 dense matmul of `rows` rows (two or more) into `n`
    /// columns over `k` runs: the first rung of `kernel.dense` that fits
    /// and that this GPU runs, else the simdgroup tiles.
    #[must_use]
    pub fn dense(&self, rows: u32, n: u32, k: u32) -> Dense {
        if let Some(pick) = self
            .dense_picks
            .read()
            .ok()
            .and_then(|picks| picks.get(&(rows, n, k)).copied())
        {
            return pick;
        }
        let at = DenseAt {
            rows: i64::from(rows),
            n: i64::from(n),
            k: i64::from(k),
        };
        let pick = self
            .profile
            .ladder::<Dense>()
            .candidates(&at)
            .find(|d| d.runs_on(self.family))
            .copied()
            .unwrap_or(Dense::Tile);
        if let Ok(mut picks) = self.dense_picks.write() {
            picks.insert((rows, n, k), pick);
        }
        pick
    }

    /// The row counts at which `kernel.dense`'s pick may change, past one:
    /// what a load's walk visits beside its rungs so it builds every
    /// matmul kernel a fire's rows can be routed to.
    #[must_use]
    pub fn dense_row_starts(&self) -> Vec<u32> {
        self.profile
            .ladder::<Dense>()
            .starts(0)
            .into_iter()
            .filter_map(|r| u32::try_from(r).ok())
            .filter(|&r| r > 1)
            .collect()
    }

    /// The GPU's cores, where the device says.
    #[must_use]
    pub fn cores(&self) -> Option<u32> {
        self.cores
    }

    #[must_use]
    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    #[must_use]
    pub fn wide_range(&self) -> bool {
        self.wide_range
    }

    /// The kernels a dense matmul at `at` may run, most preferred first.
    #[must_use]
    pub fn qmm(&self, at: &QmmAt) -> Vec<Qmm> {
        self.profile
            .ladder::<Qmm>()
            .candidates(at)
            .copied()
            .collect()
    }

    /// Whether any dense matmul may take the MPP kernel: its scratch is
    /// reserved at load.
    #[must_use]
    pub fn qmm_mpp(&self) -> bool {
        self.profile
            .ladder::<Qmm>()
            .values()
            .any(|q| *q == Qmm::Mpp)
    }

    /// Whether any dense matmul may take the register tile, whose input
    /// table shares the precast room with no split partials: its partials
    /// are reserved past that room at load.
    #[must_use]
    pub fn qmm_register(&self) -> bool {
        self.profile
            .ladder::<Qmm>()
            .values()
            .any(|q| *q == Qmm::Register)
    }

    #[must_use]
    pub fn fp16_gemm_format(&self, bits: u32, group: u32) -> bool {
        !self.wide_range
            && self.profile.on::<QmmFp16>(&profile::Anywhere)
            && bits == 4
            && group == 64
    }

    #[must_use]
    pub fn moe_mpp(&self) -> bool {
        matches!(*self.profile.get::<MoePath>(), MoePath::Mpp | MoePath::Nax)
    }

    /// Whether a prompt's wide routed tiles take the simdgroup tensor-op kernel.
    #[must_use]
    pub fn moe_nax(&self) -> bool {
        *self.profile.get::<MoePath>() == MoePath::Nax
    }

    /// The row tile `pairs` routed pairs over `experts` experts sort into;
    /// 1 leaves them unsorted.
    #[must_use]
    pub fn moe_tile_rows(&self, pairs: u32, experts: u32) -> u32 {
        if experts == 0 {
            return 1;
        }
        let at = MoeTileRowsAt {
            per_expert: i64::from(pairs / experts),
        };
        self.profile.pick::<MoeTileRows>(&at).0
    }

    /// Whether a routed MLP over 2 to 8 tokens runs on the register expert tiles.
    #[must_use]
    pub fn moe_register(&self) -> bool {
        self.profile.on::<MoeRegister>(&profile::Anywhere)
    }

    #[must_use]
    pub fn sdpa_mpp(&self) -> bool {
        *self.profile.get::<SdpaPrefill>() == SdpaPrefill::Mpp
    }

    #[must_use]
    pub fn sdpa_tile_rows_per_request(&self) -> u32 {
        self.profile.get::<SdpaTileRowsPerRequest>().0
    }

    #[must_use]
    pub fn sdpa_mma(&self) -> bool {
        self.profile.on::<SdpaMma>(&profile::Anywhere)
    }

    #[must_use]
    pub fn sdpa_split_bf16(&self) -> bool {
        self.profile.on::<SdpaSplitBf16>(&profile::Anywhere)
    }

    #[must_use]
    pub fn kv_q8(&self) -> bool {
        self.profile.on::<SdpaKvQ8>(&profile::Anywhere)
    }

    /// `(fill threadgroups, most slices)` of split-K, or `None` when off.
    #[must_use]
    pub fn qmm_splitk(&self) -> Option<(u32, u32)> {
        match *self.profile.get::<QmmSplitK>() {
            QmmSplitK::Off => None,
            QmmSplitK::Fill { fill_tg, max } => Some((fill_tg, max)),
        }
    }

    /// The most slices split-K may cut, whatever a load decides: what its
    /// scratch is sized for.
    #[must_use]
    pub fn qmm_splitk_max(&self) -> u32 {
        self.profile
            .ladder::<QmmSplitK>()
            .values()
            .map(|v| match v {
                QmmSplitK::Off => 1,
                QmmSplitK::Fill { max, .. } => *max,
            })
            .max()
            .unwrap_or(1)
    }

    #[must_use]
    pub fn qmm_precast_min_bm(&self) -> u32 {
        self.profile.get::<QmmPrecastMinBm>().0
    }

    #[must_use]
    pub fn qmm_widen(&self) -> u32 {
        self.profile.get::<QmmWiden>().0
    }

    #[must_use]
    pub fn qmm_mpp_tiles(&self) -> QmmMpp {
        QmmMpp {
            split_rows: self.profile.get::<MppSplitRows>().0,
            split_cols: self.profile.get::<MppSplitCols>().0,
            pipeline_rows: self.profile.get::<MppPipelineRows>().0,
            pipeline_cols: self.profile.get::<MppPipelineCols>().0,
            linear_from: self.profile.get::<MppLinearFrom>().0,
        }
    }

    #[must_use]
    pub fn sdpa_mpp_rows(&self) -> SdpaMppRows {
        SdpaMppRows {
            from: self.profile.get::<SdpaMppFrom>().0,
            direct_from: self.profile.get::<SdpaMppDirectFrom>().0,
            paired_below: self.profile.get::<SdpaPairedBelow>().0,
            register: self.profile.on::<SdpaRegister>(&profile::Anywhere),
        }
    }

    #[must_use]
    pub fn sdpa_split(&self) -> u32 {
        self.profile.get::<SdpaSplit>().0
    }

    #[must_use]
    pub fn gdn_scan(&self) -> GdnScan {
        *self.profile.get::<GdnScan>()
    }

    #[must_use]
    pub fn gdn_prompt(&self) -> GdnPrompt {
        self.gdn_prompt_as
            .unwrap_or_else(|| *self.profile.get::<GdnPrompt>())
    }

    /// This tuning with every prompt's gated-delta scan in `form`: what a
    /// measurement of that form times.
    #[must_use]
    pub fn with_gdn_prompt(&self, form: GdnPrompt) -> Tuning {
        Tuning {
            gdn_prompt_as: Some(form),
            ..self.clone()
        }
    }

    /// Records what a load measured of `shape`'s prompt scans.
    pub fn set_gdn_costs(&self, shape: GdnShape, costs: GdnCosts) {
        if let Ok(mut all) = self.gdn_costs.write() {
            all.insert(shape, costs);
        }
    }

    #[must_use]
    pub fn gdn_costs(&self, shape: GdnShape) -> Option<GdnCosts> {
        self.gdn_costs.read().ok()?.get(&shape).copied()
    }

    /// Whether a prompt fire of `rows` rows a request on `shape` takes the
    /// chunked scan of `chunk` rows a chunk.
    #[must_use]
    pub fn gdn_chunked(&self, shape: GdnShape, rows: u32, chunk: u32) -> bool {
        match self.gdn_prompt() {
            GdnPrompt::Sequential => false,
            GdnPrompt::Chunked => true,
            GdnPrompt::Measured => self
                .gdn_costs(shape)
                .is_some_and(|costs| costs.chunked_wins(rows, chunk)),
        }
    }

    /// The form a short carry of `lanes` lanes (its rows: one a lane), each
    /// carrying up to `carried` rows, runs its gated-delta scan in.
    #[must_use]
    pub fn gdn_carried(&self, lanes: u32, carried: u32) -> GdnCarried {
        let at = GdnCarriedAt {
            rows: i64::from(lanes),
            carried: i64::from(carried),
        };
        self.profile
            .ladder::<GdnCarried>()
            .candidates(&at)
            .next()
            .copied()
            .unwrap_or(GdnCarried::Inline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rung_that_reads_fill_does_not_hold_without_the_cores() {
        let mut registry = Registry::new("metal", &[], &["rows"]);
        register(&mut registry);
        let profile = registry.with_overrides(
            "[kernel]\nqmm = [{ when = \"fill >= 8\", use = \"tiled\", crossover_tg = 160 }, \"qmv\"]\n",
        );
        let first = |cores| {
            let t = Tuning::new(profile.clone(), false, cores);
            t.qmm(&t.qmm_at(64, 4096, 4096, 4, 64))[0]
        };
        assert_eq!(first(Some(10)), Qmm::Tiled { crossover_tg: 160 });
        assert_eq!(
            first(None),
            Qmm::Qmv {
                rows_max: 8,
                packs: 1,
                crossover_tg: 160
            },
            "the next rung serves"
        );
    }
}
