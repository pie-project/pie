//! The pack call an op over voxel clips binds, at the rows each of its values
//! holds: what its dispatch hands the kernel pack, and what a load asks the
//! pack's `configure` for to learn the scratch a fire of a voxel rung takes
//! (`serve::load`'s voxel fit), so the two never state the op apart.

use poem_ir::{Attn, BoundAttr, BoundCall, Conv, Operation, ValueId};

/// The voxels `attn.voxel_window` takes a block, `[frames, height, width]`:
/// neighbours share their boxes' keys.
const VOXEL_TILE: [u32; 3] = [4, 4, 4];

/// How many tiles `boxes` hold, counted from each clip's first voxel.
#[cfg(feature = "device")]
pub(crate) fn voxel_tiles(boxes: &[[u32; 3]]) -> u32 {
    let along = |cells: &[u32; 3], axis: usize| cells[axis].div_ceil(VOXEL_TILE[axis]);
    (boxes.iter())
        .map(|cells| (0..3).map(|axis| along(cells, axis)).product::<u32>())
        .sum()
}

/// `op`'s pack call where it runs on a pack over voxel clips, its row-derived
/// attributes read from `rows` (a value's rows in the fire); `None` for an
/// op bound otherwise.
pub(crate) fn pack_call(op: &Operation, rows: &dyn Fn(ValueId) -> u32) -> Option<BoundCall> {
    match op {
        Operation::Attn(op) => attn_call(op, rows),
        Operation::Conv(op) => conv_call(op, rows),
        _ => None,
    }
}

/// [`pack_call`] of an attention.
pub(crate) fn attn_call(op: &Attn, rows: &dyn Fn(ValueId) -> u32) -> Option<BoundCall> {
    let (symbol, ins, outs, attrs) = match op {
        Attn::RelPos {
            q,
            k,
            v,
            grid,
            rel_k,
            bias_u,
            bias_v,
            heads,
            sm_scale,
            base,
            chunks,
            o,
        } => {
            let (chunk, left) = chunks.map_or((0, 0), |c| (c.size, c.left));
            (
                "attn.rel_pos",
                vec![*q, *k, *v, *grid, *rel_k, *bias_u, *bias_v],
                vec![*o],
                vec![
                    BoundAttr::U32(*heads),
                    BoundAttr::F32(*sm_scale),
                    BoundAttr::F32(*base),
                    BoundAttr::U32(chunk),
                    BoundAttr::U32(left),
                    BoundAttr::U32(rows(*q)),
                    BoundAttr::U32(rows(*grid)),
                ],
            )
        }
        Attn::Channel {
            q,
            k,
            v,
            grid,
            head_dim,
            o,
        } => (
            "attn.channel",
            vec![*q, *k, *v, *grid],
            vec![*o],
            vec![
                BoundAttr::U32(*head_dim),
                BoundAttr::U32(rows(*q)),
                BoundAttr::U32(rows(*grid)),
            ],
        ),
        Attn::VoxelWindow {
            q,
            k,
            v,
            grid,
            window,
            head_dim,
            sm_scale,
            o,
        } => (
            "attn.voxel_window",
            vec![*q, *k, *v, *grid],
            vec![*o],
            vec![
                BoundAttr::U32(window[0]),
                BoundAttr::U32(window[1]),
                BoundAttr::U32(window[2]),
                BoundAttr::U32(*head_dim),
                BoundAttr::F32(*sm_scale),
                BoundAttr::U32(rows(*q)),
                BoundAttr::U32(rows(*grid)),
                BoundAttr::U32(VOXEL_TILE[0]),
                BoundAttr::U32(VOXEL_TILE[1]),
                BoundAttr::U32(VOXEL_TILE[2]),
                // (its tiles: a row each at the most, until a fire counts them)
                BoundAttr::U32(rows(*q)),
            ],
        ),
        _ => return None,
    };
    Some(call(symbol, ins, outs, attrs))
}

/// [`pack_call`] of a convolution's op.
pub(crate) fn conv_call(op: &Conv, _rows: &dyn Fn(ValueId) -> u32) -> Option<BoundCall> {
    let (symbol, ins, outs, attrs) = match op {
        Conv::GroupNorm {
            x,
            grid,
            groups,
            weight,
            bias,
            eps,
            silu,
            y,
        } => (
            "conv.group_norm",
            vec![*x, *grid, *weight, *bias],
            vec![*y],
            vec![
                BoundAttr::U32(*groups),
                BoundAttr::F32(*eps),
                BoundAttr::Bool(*silu),
            ],
        ),
        Conv::Upsample {
            x,
            grid,
            factor,
            keep_first_frame,
            y_grid,
            y,
        } => (
            "conv.upsample",
            vec![*x, *grid, *y_grid],
            vec![*y],
            vec![
                BoundAttr::U32(factor[0]),
                BoundAttr::U32(factor[1]),
                BoundAttr::U32(factor[2]),
                BoundAttr::Bool(*keep_first_frame),
            ],
        ),
        Conv::PixelShuffle {
            x,
            grid,
            r,
            trim_t,
            y_grid,
            y,
        } => (
            "conv.pixel_shuffle",
            vec![*x, *grid, *y_grid],
            vec![*y],
            [r[0], r[1], r[2], *trim_t].map(BoundAttr::U32).into(),
        ),
        Conv::PixelUnshuffle {
            x,
            grid,
            r,
            y_grid,
            y,
        } => (
            "conv.pixel_unshuffle",
            vec![*x, *grid, *y_grid],
            vec![*y],
            r.map(BoundAttr::U32).into(),
        ),
        Conv::AvgDown {
            x,
            grid,
            factor,
            group,
            y_grid,
            y,
        } => (
            "conv.avg_down",
            vec![*x, *grid, *y_grid],
            vec![*y],
            [factor[0], factor[1], factor[2], *group]
                .map(BoundAttr::U32)
                .into(),
        ),
        Conv::ResizeBilinear {
            x,
            grid,
            align_corners,
            y_grid,
            y,
        } => (
            "conv.resize_bilinear",
            vec![*x, *grid, *y_grid],
            vec![*y],
            vec![BoundAttr::Bool(*align_corners)],
        ),
        Conv::MaxDown {
            x,
            grid,
            factor,
            y_grid,
            y,
        } => (
            "conv.max_down",
            vec![*x, *grid, *y_grid],
            vec![*y],
            factor.map(BoundAttr::U32).into(),
        ),
        Conv::Windows {
            x,
            grid,
            tiling,
            y,
            indptr,
        } => (
            "conv.windows",
            vec![*x, *grid],
            vec![*y, *indptr],
            tiling.size.map(BoundAttr::U32).into(),
        ),
        Conv::Unwindows { x, grid, tiling, y } => (
            "conv.unwindows",
            vec![*x, *grid],
            vec![*y],
            tiling.size.map(BoundAttr::U32).into(),
        ),
        // Each has a kernel of its own past what its pack declines, or states
        // a call its rows cannot make a pack decline: named, so an op added
        // is one or the other.
        Conv::Grid { .. }
        | Conv::Conv3d { .. }
        | Conv::CacheStore { .. }
        | Conv::Patchify { .. }
        | Conv::Unpatchify { .. }
        | Conv::OfClip { .. }
        | Conv::Cells { .. } => return None,
    };
    Some(call(symbol, ins, outs, attrs))
}

/// What an `attn.paged` call is bound by besides its op's own fields: the
/// fire's facts its dispatch reads off the run, and the load's off its pool.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Paged {
    pub(crate) q_heads: u32,
    pub(crate) max_lanes: u32,
    pub(crate) k_stride: u32,
    pub(crate) v_stride: u32,
    pub(crate) is_decode: bool,
    pub(crate) hnd_layout: bool,
    pub(crate) has_mask: bool,
    pub(crate) chunk_floor_tokens: u32,
}

/// The `attn.paged` call a plain paged attention binds (`Attn::Paged` with
/// no selection, bias, blocks, relative bias or log-sum-exp out):
/// what its dispatch hands the pack and what a load asks the pack's
/// `configure` the scratch of, one call for both. `None` for any other op.
pub(crate) fn paged_call(op: &Attn, at: Paged) -> Option<BoundCall> {
    let Attn::Paged {
        ahead,
        ceiling,
        q,
        cache,
        window,
        head_dim,
        kv_heads,
        sm_scale,
        o,
        lse: None,
        causal,
        selection: None,
        bias: None,
        floor,
        selected: None,
        rel: None,
        ..
    } = op
    else {
        return None;
    };
    Some(BoundCall {
        symbol: "attn.paged".to_owned(),
        alt: 0,
        ins: vec![Some(*q), Some(*cache), None, *ceiling, *floor].into(),
        outs: vec![Some(*o), None].into(),
        attrs: vec![
            BoundAttr::U32(*head_dim),
            BoundAttr::U32(at.q_heads),
            BoundAttr::U32(*kv_heads),
            BoundAttr::U32(window.unwrap_or(0)),
            BoundAttr::Bool(*causal),
            BoundAttr::F32(*sm_scale),
            BoundAttr::F32(0.0),
            BoundAttr::U32(at.max_lanes),
            BoundAttr::U32(at.k_stride),
            BoundAttr::U32(at.v_stride),
            BoundAttr::Bool(at.is_decode),
            BoundAttr::Bool(at.hnd_layout),
            BoundAttr::Bool(at.has_mask),
            BoundAttr::U32(at.chunk_floor_tokens),
            ahead.map_or(BoundAttr::None, BoundAttr::U32),
        ]
        .into(),
    })
}

fn call(symbol: &str, ins: Vec<ValueId>, outs: Vec<ValueId>, attrs: Vec<BoundAttr>) -> BoundCall {
    BoundCall {
        symbol: symbol.to_owned(),
        alt: 0,
        ins: ins.into_iter().map(Some).collect(),
        outs: outs.into_iter().map(Some).collect(),
        attrs: attrs.into(),
    }
}
