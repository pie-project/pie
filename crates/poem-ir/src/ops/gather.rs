use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Reads, list};
use crate::value::ValueId;

/// Moving rows and columns: embedding lookups, splits and concatenations,
/// row gathers, scatters and permutations, and the ids those read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "gather")]
pub enum Gather {
    /// Each id's row of `table` (`vocab` rows), times its f32 `weights`
    /// where given; `concat` lands the rows of a token's several ids side by
    /// side, and `scales` are an MXFP8 table's ue8m0 exponents, one a 32 of
    /// each row.
    Embed {
        #[input(I32)]
        ids: ValueId,
        #[input(F32)]
        weights: Option<ValueId>,
        #[input]
        table: ValueId,
        #[serde(default)]
        #[input]
        scales: Option<ValueId>,
        vocab: u32,
        concat: bool,
        #[output]
        y: ValueId,
    },
    /// Interleaved per-head split of `x` (`[rows, heads * (left_dim + right_dim)]`)
    /// into `left` (`[rows, heads * left_dim]`) and `right` (`[rows, heads * right_dim]`).
    SplitHeads {
        #[input]
        x: ValueId,
        heads: u32,
        left_dim: u32,
        right_dim: u32,
        #[output]
        left: ValueId,
        #[output]
        right: ValueId,
    },
    /// A packed row of `heads[0]` query heads and `heads[1]` key and value
    /// heads, queries and keys `widths[0]` wide and values `widths[1]`, cut
    /// into q, k and v of `head_dim`-wide heads, each zero past its width.
    SplitQkvPadded {
        #[input]
        packed: ValueId,
        heads: [u32; 2],
        widths: [u32; 2],
        head_dim: u32,
        #[output]
        q: ValueId,
        #[output]
        k: ValueId,
        #[output]
        v: ValueId,
    },
    /// Contiguous N-way column split of `x` into `outs` of widths `widths`.
    SplitCols {
        #[input]
        x: ValueId,
        widths: Vec<u32>,
        #[output]
        outs: Vec<ValueId>,
    },
    /// `[rows, 1]` f32: `csr[g + 1] - csr[g]` for `g = groups[lanes[row]]`.
    GroupRows {
        #[input(I32)]
        csr: ValueId,
        #[input(I32)]
        groups: ValueId,
        #[input(I32)]
        lanes: ValueId,
        #[output]
        y: ValueId,
    },
    /// `x`'s row `csr[g]` for `g = groups[lanes[row]]` (`x` packed by that selection); zeros
    /// where the group has none.
    GroupFirst {
        #[input(F32)]
        x: ValueId,
        #[input(I32)]
        csr: ValueId,
        #[input(I32)]
        groups: ValueId,
        #[input(I32)]
        lanes: ValueId,
        #[output]
        y: ValueId,
    },
    /// `xs` side by side, a row each's columns after the one before's.
    ConcatCols {
        #[input]
        xs: Vec<ValueId>,
        #[output]
        y: ValueId,
    },
    /// The rows of `x` that `rows` names, in its order.
    Rows {
        #[input]
        x: ValueId,
        #[input(I32)]
        rows: ValueId,
        #[output]
        y: ValueId,
    },
    /// One row a lane of `x`'s rows, packed by the selection whose lane
    /// bounds `csr` (`[lanes + 1]`) is, row `k` its `k`-th seated lane's
    /// however the packing orders them: its first, its last, or the f32 mean
    /// of them all, as `pooling` says; `[lanes, x.width]` f32, zeros for a
    /// lane of no rows.
    SegmentPool {
        #[input]
        x: ValueId,
        #[input(I32)]
        csr: ValueId,
        pooling: Pooling,
        #[output]
        y: ValueId,
    },
    /// Contiguous per-row sub-slice `y[row, 0..width] = x[row, offset..offset + width]`.
    /// Folds into `SynthRegion` when aligned; emits `CompileReport::MaterializedView` otherwise.
    Slice {
        #[input]
        x: ValueId,
        offset: u32,
        width: u32,
        #[output]
        y: ValueId,
    },
    /// Permutes static trailing dimensions `dims` (within each row) by `perm`.
    /// Emits `CompileReport::MaterializedView` when materialized outside a fused `Cover`.
    Transpose {
        #[input]
        x: ValueId,
        dims: Vec<u32>,
        perm: Vec<u8>,
        #[output]
        y: ValueId,
    },
    /// `y` with a tower's rows landed on it: of each lane, its `i`-th row of
    /// `src` over the token row its `i`-th `routes` names, or dropped where
    /// that is below zero. A lane's routes past its rows of `src` (a tower
    /// folds its patches) name nothing. Every other row of `y` stands.
    ScatterLiveRows {
        #[input]
        src: ValueId,
        #[input(I32)]
        routes: ValueId,
        #[input]
        y: ValueId,
        #[output(alias = y)]
        y_out: ValueId,
    },
    /// Each `side * side` consecutive rows of `x` as their mean: a square of
    /// patches as an average pool takes it (Gemma 3's `avg_pool` in
    /// `transformers`), the patches laid block by block.
    PoolRows {
        #[input]
        x: ValueId,
        side: u32,
        #[output]
        y: ValueId,
    },
    /// Each `side * side` consecutive rows of `x` side by side as one: a
    /// block of patches, row by row within it, as Qwen2-VL's patch merger
    /// reads it (its `view(-1, side * side * hidden)`).
    MergeRows {
        #[input]
        x: ValueId,
        side: u32,
        #[output]
        y: ValueId,
    },
    PackRows {
        #[input]
        x: ValueId,
        #[input(I32)]
        perm: ValueId,
        #[output]
        y: ValueId,
    },
    UnpackRows {
        #[input]
        x: ValueId,
        #[input(I32)]
        perm: ValueId,
        #[output]
        y: ValueId,
    },
    /// Patch rows of raw RGB bytes, `patch` × `patch` pixels in HWC order,
    /// to the tower's rows: `(v / 255 - mean[c]) / std[c]`, columns in
    /// `order`, the frame repeated `temporal` times.
    Pixels {
        #[input(U8)]
        x: ValueId,
        patch: u32,
        mean: [f32; 3],
        std: [f32; 3],
        order: PixelOrder,
        temporal: u32,
        #[output]
        y: ValueId,
    },
    /// Position-table taps for each patch from its grid position and its
    /// image's grid: `ids` and `weights` for `gather.embed`.
    GridTaps {
        #[input(I32)]
        positions: ValueId,
        #[input(I32)]
        grids: ValueId,
        #[input(I32)]
        segments: ValueId,
        kind: TapKind,
        side: u32,
        #[output(I32)]
        ids: ValueId,
        #[output(F32)]
        weights: ValueId,
    },
    /// Each row's hashed n-gram ids over its lane's last ids: `n` is `mults`'
    /// count, and for each order from 2 to `n` in turn, `heads_per_ngram`
    /// heads. Head `h`, of the order `m`, is
    /// `(mults[0] id_0 ^ .. ^ mults[m-1] id_{m-1}) % primes[h] + offsets[h]`,
    /// `id_0` the row's own id and `id_k` the `k`th behind it, in unsigned 64
    /// bits. The ids behind a lane's first, and those behind an `eos` behind
    /// the row, read `eos` (Qwen 4's per-layer embeddings).
    NgramIds {
        #[input(I32)]
        ids: ValueId,
        /// The window of each lane's last ids the hashes span.
        #[input(CACHE)]
        state: ValueId,
        eos: u32,
        mults: Vec<u64>,
        primes: Vec<u64>,
        offsets: Vec<u64>,
        heads_per_ngram: u32,
        /// An i64 table the ids are mapped through before hashing (Engram's
        /// tokenizer-compressed ids); the window keeps raw ids.
        #[input]
        map: Option<ValueId>,
        #[output(I32)]
        ngram_ids: ValueId,
    },
    /// Floor atom: element-wise codebook LUT gather `y[i] = table[indices[i]]`
    /// over a small 1D codebook (`<= 256` entries, e.g. NF4/FP4/ternary).
    CodebookLut {
        #[input]
        indices: ValueId,
        #[input]
        table: ValueId,
        #[output]
        y: ValueId,
    },
}

impl Gather {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Carried, Fold, Own, Unrowed, Whole};
        match self {
            Gather::Embed {
                ids,
                weights,
                table,
                scales,
                ..
            } => {
                list(sink, Own, [*ids]);
                list(sink, Own, *weights);
                list(sink, Unrowed, [*table]);
                list(sink, Unrowed, *scales);
            }
            Gather::SplitHeads { x, .. }
            | Gather::SplitQkvPadded { packed: x, .. }
            | Gather::SplitCols { x, .. }
            | Gather::Slice { x, .. }
            | Gather::Transpose { x, .. }
            | Gather::Pixels { x, .. } => list(sink, Own, [*x]),
            Gather::ConcatCols { xs, .. } => list(sink, Own, xs.iter().copied()),
            Gather::GroupRows {
                csr, groups, lanes, ..
            } => {
                list(sink, Whole, [*csr, *groups]);
                list(sink, Own, [*lanes]);
            }
            Gather::GroupFirst {
                x,
                csr,
                groups,
                lanes,
                ..
            } => {
                list(sink, Whole, [*x, *csr, *groups]);
                list(sink, Own, [*lanes]);
            }
            Gather::Rows { x, rows, .. } => {
                list(sink, Whole, [*x]);
                list(sink, Own, [*rows]);
            }
            Gather::SegmentPool { x, csr, .. } => list(sink, Whole, [*x, *csr]),
            Gather::ScatterLiveRows { src, routes, y, .. } => {
                list(sink, Whole, [*src]);
                list(sink, Own, [*routes, *y]);
            }
            Gather::PoolRows { x, side, .. } | Gather::MergeRows { x, side, .. } => {
                list(sink, Fold(side * side), [*x]);
            }
            Gather::PackRows { x, perm, .. } | Gather::UnpackRows { x, perm, .. } => {
                list(sink, Whole, [*x, *perm]);
            }
            Gather::GridTaps {
                positions,
                grids,
                segments,
                ..
            } => {
                list(sink, Own, [*positions]);
                list(sink, Whole, [*grids, *segments]);
            }
            Gather::NgramIds {
                ids, state, map, ..
            } => {
                list(sink, Carried, [*ids]);
                list(sink, Unrowed, [*state]);
                list(sink, Unrowed, *map);
            }
            Gather::CodebookLut { indices, table, .. } => {
                list(sink, Own, [*indices]);
                list(sink, Unrowed, [*table]);
            }
        }
    }
}

/// How a patch row's columns are laid out, a frame repeated `temporal`
/// times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PixelOrder {
    /// `(channel, frame, row, column)`.
    Chw,
    /// `(frame, row, column, channel)`.
    Hwc,
}

/// The row [`Gather::SegmentPool`] makes of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pooling {
    /// Its first row (a `[CLS]` token's).
    First,
    /// Its last row.
    Last,
    /// The mean of its rows.
    Mean,
}

impl Pooling {
    /// The kernels' code for it: 0 first, 1 last, 2 mean.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Pooling::First => 0,
            Pooling::Last => 1,
            Pooling::Mean => 2,
        }
    }
}

/// Which taps [`Gather::GridTaps`] takes into a position table: where a
/// patch, `i` of the `n` its image's grid holds on an axis, lies on the
/// table. The table is `side` rows of `side` columns, row by row, but where
/// the kind says otherwise.
///
/// All but `Axes` are bilinear. A patch's place `p` on an axis lies between
/// the entries `floor(p)` and `floor(p) + 1`, which weigh `1 - f` and `f`,
/// `f = p - floor(p)`; its four taps are the row's two by the column's two,
/// each at the product of its weights. They are the ways
/// `transformers` 5.27.1 stretches a learned table bilinearly
/// (`vision_utils.get_vision_interpolation_indices_and_weights`): its
/// `align_corners = True`, and its `False` with `padding` `"zeros"` or
/// `"border"`. They agree only on a grid of the table's own sides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TapKind {
    /// Corner to corner: the first and last patch lie on the first and last
    /// entry, `p = i (side - 1) / (n - 1)`; a lone patch, on the first.
    Corners,
    /// Two unit taps: the column into the first `side` rows, the row into
    /// the next `side`, either held to the last of them.
    Axes,
    /// Half-pixel centres, `p = (i + 0.5) side / n - 0.5`, a tap off the
    /// table weighing nothing (its id clamped into it): the outermost of
    /// more patches than entries weigh less than one in all.
    CentresZeros,
    /// The centres of `CentresZeros`, a tap off the table reading its
    /// nearest entry at its full weight.
    CentresEdge,
}

impl TapKind {
    #[must_use]
    pub const fn taps(self) -> u32 {
        match self {
            TapKind::Corners | TapKind::CentresZeros | TapKind::CentresEdge => 4,
            TapKind::Axes => 2,
        }
    }

    /// The kernels' code for it: 0 corners, 1 axes, 2 centres with zeros past
    /// the table, 3 with its edge.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            TapKind::Corners => 0,
            TapKind::Axes => 1,
            TapKind::CentresZeros => 2,
            TapKind::CentresEdge => 3,
        }
    }
}
