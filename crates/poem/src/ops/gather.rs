use super::*;

pub fn embed_concat(ids: &Value, table: &Weight, vocab: u32) -> Value {
    let r = ids.rec();
    let y = r.fresh(tensor(
        ids.rows(),
        ids.width() * table.dim(1),
        table.compute_dtype(),
    ));
    r.push(
        Gather::Embed {
            ids: ids.id(),
            table: r.weight(table),
            scales: (table.dtype == Dtype::Mxfp8).then(|| r.weight_plane(table, poem_ir::SCALES)),
            vocab,
            y: y.id(),
            weights: None,
            concat: true,
        },
        &[ids],
    );
    y
}

pub fn embed(ids: &Value, table: &Weight, vocab: u32) -> Value {
    let r = ids.rec();
    let out_rows = match ids.ty() {
        Ty::Tensor { shape, .. } => match shape.as_slice() {
            [Dim::Tokens, Dim::Const(k)] if *k > 1 => {
                Dim::TokensTimes(u32::try_from(*k).expect("embed fan"))
            }
            _ => ids.rows(),
        },
        _ => ids.rows(),
    };
    let y = r.fresh(tensor(out_rows, table.dim(1), table.compute_dtype()));
    r.push(
        Gather::Embed {
            ids: ids.id(),
            table: r.weight(table),
            vocab,
            y: y.id(),
            weights: None,
            scales: None,
            concat: false,
        },
        &[ids],
    );
    // A table stored turned, `row·S·H`, turns its rows back by `S·H`:
    // `H·(H·S·(H·y))`, as `H·H` is one. One stored `row·H·S` (signs after)
    // turns back by `H·S`, the signed Hadamard itself.
    match &table.turn {
        Some(t) if t.after => super::elemwise::hadamard_signed(&y, t.block, &t.signs),
        Some(t) => {
            let hy = super::elemwise::hadamard_plain(&y, t.block);
            let hshy = super::elemwise::hadamard_signed(&hy, t.block, &t.signs);
            super::elemwise::hadamard_plain(&hshy, t.block)
        }
        None => y,
    }
}

pub fn embed_weighted(ids: &Value, weights: &Value, table: &Weight, vocab: u32) -> Value {
    let r = ids.rec();
    let y = r.fresh(tensor(ids.rows(), table.dim(1), table.compute_dtype()));
    r.push(
        Gather::Embed {
            ids: ids.id(),
            weights: Some(weights.id()),
            table: r.weight(table),
            vocab,
            y: y.id(),
            scales: None,
            concat: false,
        },
        &[ids, weights],
    );
    y
}

/// `x`'s columns cut into consecutive pieces of `widths`, which cover its
/// row exactly.
pub fn split_cols(x: &Value, widths: &[u32]) -> Vec<Value> {
    let r = x.rec();
    // (A pattern's holes stand for any count.)
    let covered: u64 = widths.iter().map(|&w| u64::from(w)).sum();
    assert!(
        r.is_pattern() || covered == x.width(),
        "split_cols of a {}-wide row into {widths:?} ({covered} columns): the pieces must cover the row",
        x.width()
    );
    let outs: Vec<Value> = widths
        .iter()
        .map(|&w| r.fresh(tensor(x.rows(), w, x.dtype())))
        .collect();
    r.push(
        Gather::SplitCols {
            x: x.id(),
            widths: widths.to_vec(),
            outs: outs.iter().map(Value::id).collect(),
        },
        &[x],
    );
    outs
}

pub fn split_qkv(packed: &Value, q_width: u32, kv_width: u32) -> (Value, Value, Value) {
    let mut outs = split_cols(packed, &[q_width, kv_width, kv_width]);
    let v = outs.pop().unwrap();
    let k = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    (q, k, v)
}

/// `packed`'s `heads` (query, key-value) heads, queries and keys
/// `widths[0]` wide and values `widths[1]`, as q, k and v of `head_dim`-wide
/// heads zero past their widths.
pub fn split_qkv_padded(
    packed: &Value,
    heads: [u32; 2],
    widths: [u32; 2],
    head_dim: u32,
) -> (Value, Value, Value) {
    let r = packed.rec();
    // (Saturating: a pattern's holes stand for any count.)
    let (q_width, kv_width) = (
        heads[0].saturating_mul(head_dim),
        heads[1].saturating_mul(head_dim),
    );
    let q = r.fresh(tensor(packed.rows(), q_width, packed.dtype()));
    let k = r.fresh(tensor(packed.rows(), kv_width, packed.dtype()));
    let v = r.fresh(tensor(packed.rows(), kv_width, packed.dtype()));
    r.push(
        Gather::SplitQkvPadded {
            packed: packed.id(),
            heads,
            widths,
            head_dim,
            q: q.id(),
            k: k.id(),
            v: v.id(),
        },
        &[packed],
    );
    (q, k, v)
}

pub fn split_heads(x: &Value, heads: u32, left_dim: u32, right_dim: u32) -> (Value, Value) {
    let r = x.rec();
    let (left_w, right_w) = if r.is_pattern()
        && (crate::pattern::Attr::is_u32_sentinel(heads)
            || crate::pattern::Attr::is_u32_sentinel(left_dim)
            || crate::pattern::Attr::is_u32_sentinel(right_dim))
    {
        (x.width() / 2, x.width() / 2)
    } else {
        let heads64 = u64::from(heads);
        (
            heads64.saturating_mul(u64::from(left_dim)),
            heads64.saturating_mul(u64::from(right_dim)),
        )
    };
    let left = r.fresh(tensor(x.rows(), left_w, x.dtype()));
    let right = r.fresh(tensor(x.rows(), right_w, x.dtype()));
    r.push(
        Gather::SplitHeads {
            x: x.id(),
            heads,
            left_dim,
            right_dim,
            left: left.id(),
            right: right.id(),
        },
        &[x],
    );
    (left, right)
}

pub fn split_q_gate(packed: &Value, head_dim: u32) -> (Value, Value) {
    let r = packed.rec();
    let heads = if r.is_pattern() {
        crate::pattern::Attr::ANY_U32
    } else {
        let head_dim64 = u64::from(head_dim);
        (packed.width() / (2 * head_dim64)) as u32
    };
    split_heads(packed, heads, head_dim, head_dim)
}

pub fn split_rows(x: &Value, width: u32) -> (Value, Value) {
    let r = x.rec();
    if r.is_pattern() && crate::pattern::Attr::is_u32_sentinel(width) {
        let rest = x.width().saturating_sub(u64::from(width));
        let left = r.fresh(tensor(x.rows(), width, x.dtype()));
        let right = r.fresh(tensor(x.rows(), rest, x.dtype()));
        r.push(
            Gather::SplitCols {
                x: x.id(),
                widths: vec![width, crate::pattern::Attr::ANY_U32],
                outs: vec![left.id(), right.id()],
            },
            &[x],
        );
        return (left, right);
    }
    let rest = x.width().checked_sub(u64::from(width)).unwrap_or_else(|| {
        panic!(
            "split_rows at {width} of a {}-wide row: the split is past the row",
            x.width()
        )
    });
    let mut outs = split_cols(x, &[width, rest as u32]);
    let right = outs.pop().unwrap();
    let left = outs.pop().unwrap();
    (left, right)
}

/// The rows of `x` at `rows`; a one-axis `rows` (a row's token) gathers to one axis.
pub fn gather_rows(x: &Value, rows: &Value) -> Value {
    let r = x.rec();
    let y = r.fresh(match x.ty() {
        Ty::Tensor { shape, dtype } if shape.len() == 1 => Ty::Tensor {
            shape: vec![rows.rows()],
            dtype: *dtype,
        },
        _ => tensor(rows.rows(), x.width(), x.dtype()),
    });
    r.push(
        Gather::Rows {
            x: x.id(),
            rows: rows.id(),
            y: y.id(),
        },
        &[x, rows],
    );
    y
}

/// Per row of `lanes`, how many rows `csr` packs in its lane's group, `[rows, 1]` f32.
pub fn group_rows(csr: &Value, groups: &Value, lanes: &Value) -> Value {
    for (what, v, rows) in [
        ("csr", csr, Dim::LanesPlus(1)),
        ("groups", groups, Dim::Lanes),
    ] {
        assert!(
            v.rows() == rows && v.dtype() == Dtype::I32,
            "`gather::group_rows`'s {what} is a {rows:?} i32 table, not {:?}",
            v.ty()
        );
    }
    assert!(
        lanes.rows().axis() == Some(poem_ir::RowAxis::Tokens) && lanes.dtype() == Dtype::I32,
        "`gather::group_rows` counts for each token row's lane, not {:?}",
        lanes.ty()
    );
    let r = lanes.rec();
    let y = r.fresh(tensor(lanes.rows(), 1u64, Dtype::F32));
    r.push(
        Gather::GroupRows {
            csr: csr.id(),
            groups: groups.id(),
            lanes: lanes.id(),
            y: y.id(),
        },
        // The indptr is fire-wide: the count lands on `lanes`' rows.
        &[groups, lanes],
    );
    y
}

/// Per row of `lanes`, the first row of `x` packed in its lane's group, `[rows, x.width]` f32;
/// zeros where the group packs none.
pub fn group_first(x: &Value, csr: &Value, groups: &Value, lanes: &Value) -> Value {
    for (what, v, rows) in [
        ("csr", csr, Dim::LanesPlus(1)),
        ("groups", groups, Dim::Lanes),
    ] {
        assert!(
            v.rows() == rows && v.dtype() == Dtype::I32,
            "`gather::group_first`'s {what} is a {rows:?} i32 table, not {:?}",
            v.ty()
        );
    }
    assert!(
        lanes.rows().axis() == Some(poem_ir::RowAxis::Tokens) && lanes.dtype() == Dtype::I32,
        "`gather::group_first` reads for each token row's lane, not {:?}",
        lanes.ty()
    );
    assert!(
        x.dtype() == Dtype::F32 && matches!(x.ty(), Ty::Tensor { shape, .. } if shape.len() == 2),
        "`gather::group_first` reads f32 rows, not {:?}",
        x.ty()
    );
    let r = lanes.rec();
    let y = r.fresh(tensor(lanes.rows(), x.width(), Dtype::F32));
    r.push(
        Gather::GroupFirst {
            x: x.id(),
            csr: csr.id(),
            groups: groups.id(),
            lanes: lanes.id(),
            y: y.id(),
        },
        // Fire-wide tables: the value lands on `lanes`' rows.
        &[groups, lanes],
    );
    y
}

/// One row a lane of `x`'s token rows, the segments `csr` (the lanes' row
/// indptr, `x` packed by its selection) bounds, pooled as `pooling` says:
/// `[lanes, x.width]` f32 in seat order, zeros for a lane of no rows.
pub fn segment_pool(x: &Value, csr: &Value, pooling: Pooling) -> Value {
    assert!(
        csr.rows() == Dim::LanesPlus(1) && csr.dtype() == Dtype::I32,
        "`gather::segment_pool`'s csr is a lanes + 1 i32 indptr, not {:?}",
        csr.ty()
    );
    assert!(
        x.rows().axis() == Some(poem_ir::RowAxis::Tokens)
            && matches!(x.ty(), Ty::Tensor { shape, .. } if shape.len() == 2),
        "`gather::segment_pool` pools token rows, not {:?}",
        x.ty()
    );
    let r = x.rec();
    let y = r.fresh(tensor(Dim::Lanes, x.width(), Dtype::F32));
    r.push(
        Gather::SegmentPool {
            x: x.id(),
            csr: csr.id(),
            pooling,
            y: y.id(),
        },
        &[x, csr],
    );
    y
}

pub fn pool_rows(x: &Value, side: u32) -> Value {
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    r.push(
        Gather::PoolRows {
            x: x.id(),
            side,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn merge_rows(x: &Value, side: u32) -> Value {
    let r = x.rec();
    let y = r.fresh(tensor(
        x.rows(),
        u64::from(side) * u64::from(side) * x.width(),
        x.dtype(),
    ));
    r.push(
        Gather::MergeRows {
            x: x.id(),
            side,
            y: y.id(),
        },
        &[x],
    );
    y
}

/// `xs` side by side: a row's columns of each, in order.
pub fn concat_cols(xs: &[&Value]) -> Value {
    let first = xs.first().expect("a concat of at least one value");
    let r = first.rec();
    let width: u64 = xs.iter().map(|x| x.width()).sum();
    let y = r.fresh(tensor(first.rows(), width, first.dtype()));
    r.push(
        Gather::ConcatCols {
            xs: xs.iter().map(|x| x.id()).collect(),
            y: y.id(),
        },
        xs,
    );
    y
}

pub fn scatter_live_rows(src: &Value, routes: &Value, y: &Value) -> Value {
    let r = y.rec();
    let y_out = r.fresh(y.ty().clone());
    r.push(
        Gather::ScatterLiveRows {
            src: src.id(),
            routes: routes.id(),
            y: y.id(),
            y_out: y_out.id(),
        },
        &[src, routes, y],
    );
    y_out
}

pub fn pack_rows(x: &Value, perm: &Value) -> Value {
    let r = x.rec();
    assert_eq!(
        x.rows(),
        perm.rows(),
        "a permutation is over the rows it packs"
    );
    let y = r.fresh(x.ty().clone());
    r.push(
        Gather::PackRows {
            x: x.id(),
            perm: perm.id(),
            y: y.id(),
        },
        &[x, perm],
    );
    y
}

pub fn unpack_rows(x: &Value, perm: &Value) -> Value {
    let r = x.rec();
    assert_eq!(
        x.rows(),
        perm.rows(),
        "a permutation is over the rows it unpacks"
    );
    let y = r.fresh(x.ty().clone());
    r.push(
        Gather::UnpackRows {
            x: x.id(),
            perm: perm.id(),
            y: y.id(),
        },
        &[x, perm],
    );
    y
}

/// Patch rows of raw RGB bytes (`patch` × `patch` pixels, HWC) to the
/// tower's rows: normalized by `mean` and `std` per channel, columns in
/// `order`, the frame repeated `temporal` times.
pub fn pixels(x: &Value, mean: [f32; 3], std: [f32; 3], order: PixelOrder, temporal: u32) -> Value {
    let r = x.rec();
    let width = x.width();
    let patch = ((width / 3) as f64).sqrt() as u64;
    assert!(
        3 * patch * patch == width,
        "pixel rows are 3 · patch² bytes wide, not {width}"
    );
    let y = r.fresh(tensor(x.rows(), u64::from(temporal) * width, Dtype::Bf16));
    r.push(
        Gather::Pixels {
            x: x.id(),
            patch: patch as u32,
            mean,
            std,
            order,
            temporal,
            y: y.id(),
        },
        &[x],
    );
    y
}

/// Position-table taps for each patch, from its grid position, its image's
/// grid and the patch segments: `(ids, weights)` for `embed_weighted`.
pub fn grid_taps(
    positions: &Value,
    grids: &Value,
    segments: &Value,
    kind: TapKind,
    side: u32,
) -> (Value, Value) {
    let r = positions.rec();
    let taps = u64::from(kind.taps());
    let ids = r.fresh(tensor(positions.rows(), taps, Dtype::I32));
    let weights = r.fresh(tensor(positions.rows(), taps, Dtype::F32));
    r.push(
        Gather::GridTaps {
            positions: positions.id(),
            grids: grids.id(),
            segments: segments.id(),
            kind,
            side,
            ids: ids.id(),
            weights: weights.id(),
        },
        &[positions, grids, segments],
    );
    (ids, weights)
}

#[allow(clippy::too_many_arguments)]
pub fn ngram_ids(
    ids: &Value,
    state: ValueId,
    eos: u32,
    mults: &[u64],
    primes: &[u64],
    offsets: &[u64],
    heads_per_ngram: u32,
    map: Option<&Weight>,
) -> Value {
    let r = ids.rec();
    let ngram_ids = r.fresh(tensor(ids.rows(), primes.len() as u64, Dtype::I32));
    r.push(
        Gather::NgramIds {
            ids: ids.id(),
            state,
            eos,
            mults: mults.to_vec(),
            primes: primes.to_vec(),
            offsets: offsets.to_vec(),
            heads_per_ngram,
            map: map.map(|w| r.weight(w)),
            ngram_ids: ngram_ids.id(),
        },
        &[ids],
    );
    ngram_ids
}

/// Zero-copy Rank-N reshape of trailing static dimensions (`[rows, d1, ..., dk]`).
/// Shares `x`'s `ValueId` with 0 IR nodes, 0 Arena bytes, and 0 kernel launches.
#[must_use]
pub fn reshape(x: &Value, dims: &[u64]) -> Value {
    x.with_static_dims(dims)
}

/// Contiguous per-row sub-slice `y[row, 0..width] = x[row, offset..offset + width]`.
#[must_use]
pub fn slice(x: &Value, offset: u32, width: u32) -> Value {
    assert!(width > 0, "`gather.slice` width must be > 0");
    assert!(
        u64::from(offset) + u64::from(width) <= x.width(),
        "`gather.slice` range {}..{} exceeds input row width {}",
        offset,
        u64::from(offset) + u64::from(width),
        x.width()
    );
    let r = x.rec();
    let y = r.fresh(tensor(x.rows(), u64::from(width), x.dtype()));
    r.push(
        Gather::Slice {
            x: x.id(),
            offset,
            width,
            y: y.id(),
        },
        &[x],
    );
    y
}

/// Permutes the static trailing dimensions of a Rank-N rowed tensor `[rows, d0, d1, ...]`.
/// Accepts either a trailing-only permutation of length `rank - 1` (e.g. `[1, 0]` on `[T, H, D]`)
/// or a full-rank permutation with `perm[0] == 0` (e.g. `[0, 2, 1]`). Identity returns `x` zero-copy.
#[must_use]
pub fn transpose(x: &Value, perm: &[u8]) -> Value {
    let static_dims = x.static_dims();
    let n = static_dims.len();
    assert!(
        n >= 2,
        "`gather.transpose` requires at least 2 static trailing dimensions, got {:?}",
        x.shape()
    );
    let trailing: Vec<u8> = if perm.len() == n {
        perm.to_vec()
    } else if perm.len() == n + 1 && perm[0] == 0 {
        perm[1..]
            .iter()
            .map(|&p| {
                assert!(
                    p >= 1,
                    "`gather.transpose` cannot move the leading row axis"
                );
                p - 1
            })
            .collect()
    } else {
        panic!(
            "`gather.transpose` perm {perm:?} does not match static trailing rank {n} of {:?}",
            x.shape()
        );
    };
    let mut seen = vec![false; n];
    for &p in &trailing {
        let idx = usize::from(p);
        assert!(
            idx < n && !seen[idx],
            "`gather.transpose` invalid permutation {perm:?}"
        );
        seen[idx] = true;
    }
    if trailing
        .iter()
        .enumerate()
        .all(|(i, &p)| usize::from(p) == i)
    {
        return x.clone();
    }
    let dims_u32: Vec<u32> = static_dims
        .iter()
        .map(|&d| u32::try_from(d).expect("transpose static dim exceeds u32"))
        .collect();
    let mut out_shape = Vec::with_capacity(1 + n);
    out_shape.push(x.rows());
    for &p in &trailing {
        out_shape.push(Dim::Const(static_dims[usize::from(p)]));
    }
    let r = x.rec();
    let y = r.fresh(poem_ir::Ty::Tensor {
        shape: out_shape,
        dtype: x.dtype(),
    });
    r.push(
        Gather::Transpose {
            x: x.id(),
            dims: dims_u32,
            perm: trailing,
            y: y.id(),
        },
        &[x],
    );
    y
}

/// Floor atom: element-wise codebook LUT lookup `y[i] = table[indices[i]]`
/// over a 1D codebook `table` (`<= 256` entries, e.g., NF4/FP4/ternary).
pub fn codebook_lut(indices: &Value, table: &Weight) -> Value {
    assert!(
        table.shape.len() == 1 && table.shape[0] <= 256,
        "`gather.codebook_lut` expects 1D codebook of <= 256 entries, got {:?}",
        table.shape
    );
    let r = indices.rec();
    let y = r.fresh(poem_ir::Ty::Tensor {
        shape: indices.shape().to_vec(),
        dtype: table.compute_dtype(),
    });
    r.push(
        Gather::CodebookLut {
            indices: indices.id(),
            table: r.weight(table),
            y: y.id(),
        },
        &[indices],
    );
    y
}
