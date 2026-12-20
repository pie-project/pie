//! The pack call an op over voxel clips binds, at the rows each of its values
//! holds: what its dispatch hands the kernel pack, and what a load asks the
//! pack's `configure` for to learn the scratch a fire of a voxel rung takes
//! (`serve::load`'s voxel fit), so the two never state the op apart.

use poem_ir::{Attn, BoundAttr, BoundCall, Conv, Operation, ValueId};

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
        _ => return None,
    };
    Some(call(symbol, ins, outs, attrs))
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
