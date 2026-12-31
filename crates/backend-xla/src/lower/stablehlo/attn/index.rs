#![allow(clippy::too_many_arguments)]
//! The sparse-attention indexer (DeepSeek DSA / V4): a small per-token key,
//! layer-normed and roped, cached in its own paged pool; per query, a
//! ReLU-gated multi-head score against every cached key (or every
//! `ratio`-th), and the `top_k` keys above the k-th largest score, ties at
//! it by index.
//!
//! kernels-slang's counterpart is `attn::index`.

use dtype::Dtype;

use super::paged::with_i;
use super::pool::{
    Entries, cell_of, compact_view, entry_rows, first, paging, put_cols, write_cell,
};
use crate::lower::stablehlo::check::expect;
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Built, Cmp, Combine, Elem, Fold, Func, ScatterDims, Val};
use crate::lower::stablehlo::lanes::{
    DROP, ci, clamp_i, cmp_i, flat_i32, loop_at_most, loop_upto, nonzero,
};
use crate::lower::stablehlo::tensor::{KvPool, Landing, Operand, Stored};

/// Keys per step of the scoring loop.
const KEY_BLOCK: i64 = 512;

fn rotated(op: &'static str, rope_dim: u32, head_dim: u32) -> Result<(), Error> {
    if !rope_dim.is_multiple_of(2) {
        return Err(refuse(
            op,
            format!("the rotated prefix {rope_dim} is odd, and this rotation turns pairs"),
        ));
    }
    if rope_dim > head_dim {
        return Err(refuse(
            op,
            format!("the rotated prefix {rope_dim} is wider than the {head_dim}-wide row"),
        ));
    }
    Ok(())
}

/// Rotates the first `rope_dim` lanes of every `hd`-wide head of `x`
/// (`[rows, heads, hd]` f32) by interleaved pairs, `θ^(-2i/rope_dim)` per
/// pair, at each row's position.
fn rope_heads(f: &mut Func, x: Val, pos: Val, rope_dim: i64, theta: f32) -> Built<Val> {
    if rope_dim == 0 {
        return Ok(x);
    }
    let d = f.dims(x).to_vec();
    let (rows, heads, hd) = (d[0], d[1], d[2]);
    let pairs = rope_dim / 2;
    let freqs: Vec<f64> = (0..pairs)
        .map(|i| f64::from(theta.powf(-2.0 * i as f32 / rope_dim as f32)))
        .collect();
    let fr = f.const_floats(Elem::F32, &freqs, &[pairs])?;
    let fr = f.broadcast(fr, &[rows, pairs], &[1])?;
    let p = f.convert(pos, Elem::F32);
    let p = f.broadcast(p, &[rows, pairs], &[0])?;
    let ang = f.mul(p, fr)?;
    let c = f.cos(ang);
    let s = f.sin(ang);
    let c = f.broadcast(c, &[rows, heads, pairs], &[0, 2])?;
    let s = f.broadcast(s, &[rows, heads, pairs], &[0, 2])?;
    let head = f.slice_axis(x, 2, 0, rope_dim)?;
    let head = f.reshape(head, &[rows, heads, pairs, 2])?;
    let a = f.slice_axis(head, 3, 0, 1)?;
    let a = f.reshape(a, &[rows, heads, pairs])?;
    let b = f.slice_axis(head, 3, 1, 2)?;
    let b = f.reshape(b, &[rows, heads, pairs])?;
    let ac = f.mul(a, c)?;
    let bs = f.mul(b, s)?;
    let a2 = f.sub(ac, bs)?;
    let bc = f.mul(b, c)?;
    let as_ = f.mul(a, s)?;
    let b2 = f.add(bc, as_)?;
    let a2 = f.reshape(a2, &[rows, heads, pairs, 1])?;
    let b2 = f.reshape(b2, &[rows, heads, pairs, 1])?;
    let turned = f.concat(&[a2, b2], 3)?;
    let turned = f.reshape(turned, &[rows, heads, rope_dim])?;
    if rope_dim == hd {
        return Ok(turned);
    }
    let rest = f.slice_axis(x, 2, rope_dim, hd)?;
    f.concat(&[turned, rest], 2)
}

/// The index key layernormed (`w`, `b`), rounded to its bf16 store, then
/// its first `rope_dim` lanes roped at the row's position: the new `k`.
pub fn layernorm_rope(
    f: &mut Func,
    k: Operand,
    positions: Operand,
    weight: Operand,
    bias: Operand,
    eps: f32,
    rope_dim: u32,
    theta: f32,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_layernorm_rope";
    expect(OP, k, &[Dtype::Bf16])?;
    let hd = nonzero(OP, "the index key row's width", k.width)?;
    rotated(OP, rope_dim, hd)?;
    let rows = nonzero(OP, "rows", k.rows)?;
    if weight.elements() != u64::from(hd) || bias.elements() != u64::from(hd) {
        return Err(refuse(
            OP,
            "the norm's weight and bias are not one value per lane",
        ));
    }
    if positions.elements() < u64::from(rows) {
        return Err(refuse(OP, "the position table is shorter than the fire"));
    }
    let (n, hd) = (i64::from(rows), i64::from(hd));
    {
        let x = k.f32(f);
        let w = crate::lower::stablehlo::lanes::flat_f32(f, weight)?;
        let b = crate::lower::stablehlo::lanes::flat_f32(f, bias)?;
        let pos = flat_i32(f, positions)?;
        let pos = first(f, pos, n)?;
        let sum = f.reduce(x, &[1], Fold::Sum)?;
        let mean = f.scale(sum, 1.0 / hd as f64)?;
        let mean = f.broadcast(mean, &[n, hd], &[0])?;
        let c = f.sub(x, mean)?;
        let sq = f.mul(c, c)?;
        let var = f.reduce(sq, &[1], Fold::Sum)?;
        let var = f.scale(var, 1.0 / hd as f64)?;
        let var = f.offset(var, f64::from(eps))?;
        let inv = f.rsqrt(var);
        let inv = f.broadcast(inv, &[n, hd], &[0])?;
        let y = f.mul(c, inv)?;
        let w = f.broadcast(w, &[n, hd], &[1])?;
        let b = f.broadcast(b, &[n, hd], &[1])?;
        let y = f.mul(y, w)?;
        let y = f.add(y, b)?;
        // The normed key is stored before it is roped.
        let y = f.convert(y, Elem::Bf16);
        let y = f.convert(y, Elem::F32);
        let y = f.reshape(y, &[n, 1, hd])?;
        Ok(rope_heads(f, y, pos, i64::from(rope_dim), theta)?)
    }
}

/// The index query with the first `rope_dim` lanes of each head roped: the
/// new `q`.
pub fn rope(
    f: &mut Func,
    q: Operand,
    positions: Operand,
    heads: u32,
    head_dim: u32,
    rope_dim: u32,
    theta: f32,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_rope";
    expect(OP, q, &[Dtype::Bf16])?;
    let h = nonzero(OP, "the head count this rotation states", heads)?;
    let hd = nonzero(OP, "the head width this rotation states", head_dim)?;
    rotated(OP, rope_dim, hd)?;
    let rows = nonzero(OP, "rows", q.rows)?;
    if q.width != h * hd {
        return Err(refuse(OP, "the query row is not heads x head width"));
    }
    if positions.elements() < u64::from(rows) {
        return Err(refuse(OP, "the position table is shorter than the fire"));
    }
    let n = i64::from(rows);
    let x = q.f32(f);
    let pos = flat_i32(f, positions)?;
    let pos = first(f, pos, n)?;
    let x = f.reshape(x, &[n, i64::from(h), i64::from(hd)])?;
    Ok(rope_heads(f, x, pos, i64::from(rope_dim), theta)?)
}

/// Files each row's index key at `write_page · page_size + write_offset`
/// (a negative page or an out-of-page offset drops the row) in the pool's
/// keys plane `plane` (`keys` gives the paging): the new plane.
pub fn kv_append(
    f: &mut Func,
    k: Operand,
    plane: Operand,
    keys: &KvPool<impl Stored>,
    write_page: Operand,
    write_offset: Operand,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_kv_append";
    expect(OP, k, &[Dtype::Bf16])?;
    if keys.page_size <= 0 {
        return Err(refuse(OP, "the kv page size is zero"));
    }
    if keys.seq_stride != u64::from(k.width) || plane.width < k.width {
        return Err(refuse(
            OP,
            format!(
                "the pool's token pitch {} is not the {}-wide row this index writes",
                keys.seq_stride, k.width
            ),
        ));
    }
    let rows = nonzero(OP, "rows", k.rows)?;
    if write_page.elements() < u64::from(rows) || write_offset.elements() < u64::from(rows) {
        return Err(refuse(OP, "the write tables are shorter than the fire"));
    }
    let (n, ps) = (i64::from(rows), i64::from(keys.page_size));
    let wp = flat_i32(f, write_page)?;
    let wo = flat_i32(f, write_offset)?;
    let at = write_cell(f, wp, wo, n, ps, keys.keys_map)?;
    Ok(put_cols(f, plane.val, at, k.val)?)
}

/// Each boundary row's mean of the `ratio` cached keys ending at its
/// position (positions before 0 add nothing; the divisor stays `ratio`);
/// 0 for a row closing no block. `planes` are the index pool's (`keys`
/// gives its paging).
pub fn block_mean(
    f: &mut Func,
    boundary_pos: Operand,
    boundary_req: Operand,
    planes: Entries,
    keys: &KvPool<impl Stored>,
    head_dim: u32,
    ratio: u32,
    entries: Landing,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_block_mean";
    expect(OP, entries, &[Dtype::Bf16])?;
    if keys.page_size <= 0 {
        return Err(refuse(OP, "the index cache page size is zero"));
    }
    let hd = nonzero(OP, "the key width this mean states", head_dim)?;
    if entries.width != hd || planes.keys.width < hd {
        return Err(refuse(
            OP,
            "the stated head width is not the entry's (or the pool's) width",
        ));
    }
    let ratio = i64::from(nonzero(OP, "the block width this mean pools over", ratio)?);
    let rows = nonzero(OP, "rows", boundary_pos.rows)?;
    if boundary_req.elements() < u64::from(rows) || entries.rows != rows {
        return Err(refuse(
            OP,
            "the boundary tables and entries are one row per token row",
        ));
    }
    let (n, hd) = (i64::from(rows), i64::from(hd));
    {
        let (indices, indptr, ps) = paging(
            f,
            OP,
            planes.page_indices,
            planes.page_indptr,
            keys.page_size,
            keys.keys_map,
        )?;
        let bpos = flat_i32(f, boundary_pos)?;
        let breq = flat_i32(f, boundary_req)?;
        let table = planes.keys.val;
        let bpos = first(f, bpos, n)?;
        let breq = first(f, breq, n)?;
        let i = f.iota(Elem::I32, &[n, ratio], 1);
        let bp = f.broadcast(bpos, &[n, ratio], &[0])?;
        let back = f.const_i(Elem::I32, ratio - 1, &[n, ratio]);
        let pos = f.add(bp, i)?;
        let pos = f.sub(pos, back)?;
        let live = cmp_i(f, Cmp::Ge, pos, 0)?;
        let req = f.broadcast(breq, &[n, ratio], &[0])?;
        let cell = cell_of(f, indices, indptr, req, pos, ps)?;
        let cell = f.reshape(cell, &[n * ratio])?;
        let got = f.take_rows(table, cell)?;
        let got = f.slice_axis(got, 1, 0, hd)?;
        let got = f.convert(got, Elem::F32);
        let got = f.reshape(got, &[n, ratio, hd])?;
        let lb = f.broadcast(live, &[n, ratio, hd], &[0, 1])?;
        let zero = f.like_f(got, 0.0);
        let got = f.select(lb, got, zero)?;
        let sum = f.reduce(got, &[1], Fold::Sum)?;
        let mean = f.scale(sum, 1.0 / ratio as f64)?;
        let has = cmp_i(f, Cmp::Ge, bpos, 0)?;
        let has = f.broadcast(has, &[n, hd], &[0])?;
        let z2 = f.like_f(mean, 0.0);
        Ok(f.select(has, mean, z2)?)
    }
}

/// Per query row: scores `Σ_h max(q_h · k_j, 0) · w_h` against the cached
/// keys `j < (pos + 1) / ratio` (key `j` at position `(j + 1) · ratio − 1`),
/// then the `top_k` keys: every key when there are no more than `top_k`,
/// else, in key order, every key above the k-th largest score and the
/// earliest of its equals until `top_k` are taken ([`ranked_select`]);
/// unfilled slots are -1. The GPU's `scores` scratch plane is not an
/// operand: the score row's bound is the pool's `max_pages · page_size /
/// ratio`. `planes` are the index pool's (`keys` gives its paging).
pub fn topk(
    f: &mut Func,
    q: Operand,
    weights: Option<Operand>,
    planes: Entries,
    keys: &KvPool<impl Stored>,
    positions: Operand,
    request_of_token: Operand,
    heads: u32,
    head_dim: u32,
    top_k: u32,
    ratio: u32,
    selection: Landing,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_topk";
    expect(OP, q, &[Dtype::Bf16])?;
    expect(OP, selection, &[Dtype::I32])?;
    let h = nonzero(OP, "the head count this ranking states", heads)?;
    let d = nonzero(OP, "the key width this ranking states", head_dim)?;
    let k = nonzero(OP, "the selection budget this ranking states", top_k)?;
    let stride = i64::from(ratio.max(1));
    if keys.page_size <= 0 {
        return Err(refuse(OP, "the index cache page size is zero"));
    }
    if q.width != h * d || (planes.keys.width < d && planes.keys.width * ratio.max(1) != d) {
        return Err(refuse(OP, "the index query is not heads x key width"));
    }
    if weights.is_some_and(|w| w.width != h) {
        return Err(refuse(
            OP,
            "the index head weights are not one per stated head",
        ));
    }
    if selection.width != k {
        return Err(refuse(OP, "the selection is not the budget it states"));
    }
    let rows = nonzero(OP, "rows", selection.rows)?;
    if q.rows < rows
        || positions.elements() < u64::from(rows)
        || request_of_token.elements() < u64::from(rows)
    {
        return Err(refuse(
            OP,
            "q and the fire tables are shorter than the selection",
        ));
    }
    let nk = i64::from(keys.max_pages) * i64::from(keys.page_size) / stride;
    if nk == 0 {
        return Err(refuse(OP, "the pool's page bound holds no key"));
    }
    let (n, hh, dd, kk) = (i64::from(rows), i64::from(h), i64::from(d), i64::from(k));
    {
        let (indices, indptr, ps) = paging(
            f,
            OP,
            planes.page_indices,
            planes.page_indptr,
            keys.page_size,
            keys.keys_map,
        )?;
        let qv = q.val;
        let w = weights.map(|w| w.f32(f));
        let pos = flat_i32(f, positions)?;
        let req = flat_i32(f, request_of_token)?;
        let (table, ps, div) =
            match compact_view(f, OP, planes.keys.val, planes.keys.width, d, keys.page_size)? {
                Some((t, ps, div)) => (t, ps, div),
                None => (planes.keys.val, ps, 1),
            };
        let qv = f.slice_axis(qv, 0, 0, n)?;
        let qv = f.reshape(qv, &[n, hh, dd])?;
        let w = match w {
            Some(w) => f.slice_axis(w, 0, 0, n)?,
            None => f.const_f(Elem::F32, 1.0, &[n, hh]),
        };
        let pos = first(f, pos, n)?;
        let req = first(f, req, n)?;
        let one = f.like_i(pos, 1);
        let total = f.add(pos, one)?;
        let sv = f.like_i(pos, stride);
        let nkeys = f.div(total, sv)?;
        let zero = f.like_i(pos, 0);
        let pos_t = cmp_i(f, Cmp::Gt, total, 0)?;
        let nkeys = f.select(pos_t, nkeys, zero)?;
        let nkeys = clamp_i(f, nkeys, 0, nk)?;
        let scores = index_scores(
            f, qv, w, table, indices, indptr, req, nkeys, nk, stride, ps, div,
        )?;
        Ok(ranked_select(f, scores, nkeys, kk)?)
    }
}

/// [`topk`]'s blocks read back as the tokens each stands for (block `b`'s
/// are `b · ratio ..= b · ratio + ratio − 1`), then the row's own open
/// block's up to its position: `top_k · ratio + ratio − 1` token indices a
/// row, unused -1 (`attn.index_topk` scored `pooled_tokens`).
pub fn topk_tokens(
    f: &mut Func,
    q: Operand,
    weights: Option<Operand>,
    planes: Entries,
    keys: &KvPool<impl Stored>,
    positions: Operand,
    request_of_token: Operand,
    heads: u32,
    head_dim: u32,
    top_k: u32,
    ratio: u32,
    selection: Landing,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_topk";
    let r = ratio.max(1);
    let width = top_k
        .checked_mul(r)
        .and_then(|w| w.checked_add(r - 1))
        .ok_or_else(|| refuse(OP, "the token selection's width overflows"))?;
    if selection.width != width {
        return Err(refuse(
            OP,
            format!(
                "a {top_k}-block selection at ratio {r} reads back as {width} tokens, not {}",
                selection.width
            ),
        ));
    }
    let blocks = Landing {
        width: top_k,
        ..selection
    };
    let blocks = topk(
        f,
        q,
        weights,
        planes,
        keys,
        positions,
        request_of_token,
        heads,
        head_dim,
        top_k,
        ratio,
        blocks,
    )?;
    let (n, kk, rr) = (i64::from(selection.rows), i64::from(top_k), i64::from(r));
    let pos = flat_i32(f, positions)?;
    let pos = first(f, pos, n)?;
    {
        let b = f.broadcast(blocks, &[n, kk, rr], &[0, 1])?;
        let i = f.iota(Elem::I32, &[n, kk, rr], 2);
        let rv = f.like_i(b, rr);
        let tok = f.mul(b, rv)?;
        let tok = f.add(tok, i)?;
        let live = cmp_i(f, Cmp::Ge, b, 0)?;
        let none = f.like_i(b, -1);
        let tok = f.select(live, tok, none)?;
        let tok = f.reshape(tok, &[n, kk * rr])?;
        if rr == 1 {
            return Ok(tok);
        }
        let one = f.like_i(pos, 1);
        let open = f.add(pos, one)?;
        let rv = f.like_i(pos, rr);
        let open = f.div(open, rv)?;
        let open = f.mul(open, rv)?;
        let open = f.broadcast(open, &[n, rr - 1], &[0])?;
        let i = f.iota(Elem::I32, &[n, rr - 1], 1);
        let at = f.add(open, i)?;
        let q = f.broadcast(pos, &[n, rr - 1], &[0])?;
        let seen = f.compare(Cmp::Le, at, q)?;
        let none = f.like_i(at, -1);
        let tail = f.select(seen, at, none)?;
        Ok(f.concat(&[tok, tail], 1)?)
    }
}

/// Per query row and head `h`: each `block`-wide run of cached keys the row
/// sees scored by its best `q_h · k` (keys past the row's position not
/// counted), then `top_k` blocks per head: every visible block when they
/// fit, else the row's own block and the `top_k − 1` best of the rest (ties
/// to the lower block), ascending; unfilled slots -1 (`attn.index_topk`
/// scored `block_max`, `heads · top_k` wide). The score row's bound is the
/// pool's `max_pages · page_size` keys in blocks.
pub fn topk_block_max(
    f: &mut Func,
    q: Operand,
    planes: Entries,
    keys: &KvPool<impl Stored>,
    positions: Operand,
    request_of_token: Operand,
    heads: u32,
    head_dim: u32,
    top_k: u32,
    block: u32,
    selection: Landing,
) -> Result<Val, Error> {
    const OP: &str = "attn.index_topk";
    expect(OP, q, &[Dtype::Bf16])?;
    expect(OP, selection, &[Dtype::I32])?;
    let h = nonzero(OP, "the head count this ranking states", heads)?;
    let d = nonzero(OP, "the key width this ranking states", head_dim)?;
    let k = nonzero(OP, "the selection budget this ranking states", top_k)?;
    let bw = i64::from(nonzero(OP, "the block width this ranking scores", block)?);
    if keys.page_size <= 0 {
        return Err(refuse(OP, "the index cache page size is zero"));
    }
    if q.width != h * d || planes.keys.width < d {
        return Err(refuse(OP, "the index query is not heads x key width"));
    }
    if u64::from(selection.width) != u64::from(h) * u64::from(k) {
        return Err(refuse(OP, "the selection is not one budget per head"));
    }
    let rows = nonzero(OP, "rows", selection.rows)?;
    if q.rows < rows
        || positions.elements() < u64::from(rows)
        || request_of_token.elements() < u64::from(rows)
    {
        return Err(refuse(
            OP,
            "q and the fire tables are shorter than the selection",
        ));
    }
    let max_kv = i64::from(keys.max_pages) * i64::from(keys.page_size);
    if max_kv == 0 {
        return Err(refuse(OP, "the pool's page bound holds no key"));
    }
    let nbm = (max_kv - 1) / bw + 1;
    let (n, hh, dd, kk) = (i64::from(rows), i64::from(h), i64::from(d), i64::from(k));
    let (indices, indptr, ps) = paging(
        f,
        OP,
        planes.page_indices,
        planes.page_indptr,
        keys.page_size,
        keys.keys_map,
    )?;
    let table = planes.keys.val;
    let qv = f.slice_axis(q.val, 0, 0, n)?;
    let qv = f.reshape(qv, &[n, hh, dd])?;
    let pos = flat_i32(f, positions)?;
    let pos = first(f, pos, n)?;
    let req = flat_i32(f, request_of_token)?;
    let req = first(f, req, n)?;
    // The blocks each row sees, its own the last.
    let bv = f.like_i(pos, bw);
    let nb = f.div(pos, bv)?;
    let nb = with_i(f, nb, 1, Func::add)?;
    let nb = clamp_i(f, nb, 0, nbm)?;

    // Block scores `[n, h, nbm]`, `m` blocks a step.
    let m = (KEY_BLOCK / bw).clamp(1, nbm);
    let steps = (nbm + m - 1) / m;
    let kb = m * bw;
    let mx = f.reduce(nb, &[0], Fold::Max)?;
    let mx = with_i(f, mx, m - 1, Func::add)?;
    let count = with_i(f, mx, m, Func::div)?;
    let count = clamp_i(f, count, 0, steps)?;
    let s0 = f.const_f(Elem::F32, f64::NEG_INFINITY, &[n, hh, steps * m]);
    let out = loop_upto(
        f,
        count,
        &[s0],
        &[qv, table, indices, indptr, req, pos],
        |f, b, cr, inv| {
            let scores = cr[0];
            let (q, table, indices, indptr, req, pos) =
                (inv[0], inv[1], inv[2], inv[3], inv[4], inv[5]);
            let mv = ci(f, m);
            let start = f.mul(b, mv)?;
            let kbv = ci(f, kb);
            let first_key = f.mul(b, kbv)?;
            let j = f.iota(Elem::I32, &[n, kb], 1);
            let fk = f.broadcast(first_key, &[n, kb], &[])?;
            let p = f.add(j, fk)?;
            let rq = f.broadcast(req, &[n, kb], &[0])?;
            let cell = cell_of(f, indices, indptr, rq, p, ps)?;
            let cell = f.reshape(cell, &[n * kb])?;
            let kr = f.take_rows(table, cell)?;
            let kr = f.slice_axis(kr, 1, 0, dd)?;
            let kr = f.convert(kr, Elem::F32);
            let kr = f.reshape(kr, &[n, kb, dd])?;
            let qf = f.convert(q, Elem::F32);
            let dot = f.dot_general(qf, kr, &[0], &[0], &[2], &[2], Elem::F32)?;
            let pb = f.broadcast(pos, &[n, kb], &[0])?;
            let seen = f.compare(Cmp::Le, p, pb)?;
            let seen = f.broadcast(seen, &[n, hh, kb], &[0, 2])?;
            let ninf = f.like_f(dot, f64::NEG_INFINITY);
            let dot = f.select(seen, dot, ninf)?;
            let dot = f.reshape(dot, &[n, hh, m, bw])?;
            let best = f.reduce(dot, &[3], Fold::Max)?;
            let z = ci(f, 0);
            let scores = f.dynamic_update_slice(scores, best, &[z, z, start])?;
            Ok(vec![scores])
        },
    )?;
    let scores = f.slice_axis(out[0], 2, 0, nbm)?;

    // The ranking: the best `top_k − 1` blocks other than the row's own.
    let dims = [n, hh, nbm];
    let j = f.iota(Elem::I32, &dims, 2);
    let nbb = f.broadcast(nb, &dims, &[0])?;
    let own = with_i(f, nbb, -1, Func::add)?;
    let visible = f.compare(Cmp::Lt, j, nbb)?;
    let other = f.compare(Cmp::Ne, j, own)?;
    let ranked = f.and(visible, other)?;
    let ninf = f.like_f(scores, f64::NEG_INFINITY);
    let rank = f.select(ranked, scores, ninf)?;
    let nan = f.compare(Cmp::Ne, rank, rank)?;
    let rank = f.select(nan, ninf, rank)?;
    let rank = f.reshape(rank, &[n * hh, nbm])?;
    let ids = f.iota(Elem::I32, &[n * hh, nbm], 1);
    let sorted = f.sort(&[rank, ids], 1, true, |fq, a, b| {
        let gt = fq.compare(Cmp::Gt, a[0], b[0])?;
        let eq = fq.compare(Cmp::Eq, a[0], b[0])?;
        let lt = fq.compare(Cmp::Lt, a[1], b[1])?;
        let tie = fq.and(eq, lt)?;
        fq.or(gt, tie)
    })?;
    let take = (kk - 1).min(nbm);
    let big = i64::from(i32::MAX);
    let mut runs = Vec::new();
    if take > 0 {
        let v = f.slice(sorted[0], &[0, 0], &[n * hh, take], &[1, 1])?;
        let i = f.slice(sorted[1], &[0, 0], &[n * hh, take], &[1, 1])?;
        let lo = f.like_f(v, f64::NEG_INFINITY);
        let picked = f.compare(Cmp::Gt, v, lo)?;
        let none = f.like_i(i, big);
        runs.push(f.select(picked, i, none)?);
    }
    let own_id = f.broadcast(nb, &[n, hh], &[0])?;
    let own_id = with_i(f, own_id, -1, Func::add)?;
    runs.push(f.reshape(own_id, &[n * hh, 1])?);
    let run = if runs.len() == 1 {
        runs[0]
    } else {
        f.concat(&runs, 1)?
    };
    let width = f.dims(run)[1];
    let run = f.sort(&[run], 1, true, |fq, a, b| fq.compare(Cmp::Lt, a[0], b[0]))?[0];
    let run = if width < kk {
        let pad = ci(f, big);
        f.pad(run, pad, &[0, 0], &[0, kk - width], &[0, 0])?
    } else {
        run
    };
    let unset = cmp_i(f, Cmp::Eq, run, big)?;
    let neg = f.like_i(run, -1);
    let run = f.select(unset, neg, run)?;
    let run = f.reshape(run, &[n, hh, kk])?;

    // Every visible block when they fit; nothing before position 0.
    let at = f.iota(Elem::I32, &[n, hh, kk], 2);
    let nbk = f.broadcast(nb, &[n, hh, kk], &[0])?;
    let fits = f.compare(Cmp::Lt, at, nbk)?;
    let neg = f.like_i(at, -1);
    let all = f.select(fits, at, neg)?;
    let few = cmp_i(f, Cmp::Le, nb, kk)?;
    let few = f.broadcast(few, &[n, hh, kk], &[0])?;
    let out = f.select(few, all, run)?;
    let live = cmp_i(f, Cmp::Ge, pos, 0)?;
    let live = f.broadcast(live, &[n, hh, kk], &[0])?;
    let out = f.select(live, out, neg)?;
    Ok(f.reshape(out, &[n, hh * kk])?)
}

/// The `[n, nk]` score rows (entries past a row's `nkeys` are garbage).
fn index_scores(
    f: &mut Func,
    q: Val,
    w: Val,
    table: Val,
    indices: Val,
    indptr: Val,
    req: Val,
    nkeys: Val,
    nk: i64,
    stride: i64,
    ps: i64,
    div: i64,
) -> Built<Val> {
    let compact = div > 1;
    let qd = f.dims(q).to_vec();
    let (n, hh, dd) = (qd[0], qd[1], qd[2]);
    let kb = KEY_BLOCK.min(nk);
    let nb = (nk + kb - 1) / kb;
    let mx = f.reduce(nkeys, &[0], Fold::Max)?;
    let kbm = ci(f, kb - 1);
    let mx = f.add(mx, kbm)?;
    let kbv = ci(f, kb);
    let count = f.div(mx, kbv)?;
    let count = clamp_i(f, count, 0, nb)?;
    let s0 = f.const_f(Elem::F32, 0.0, &[n, nb * kb]);
    let out = loop_at_most(
        f,
        count,
        nb,
        &[s0],
        &[q, w, table, indices, indptr, req],
        |f, b, cr, inv| {
            let scores = cr[0];
            let (q, w, table, indices, indptr, req) =
                (inv[0], inv[1], inv[2], inv[3], inv[4], inv[5]);
            let kbv = ci(f, kb);
            let start = f.mul(b, kbv)?;
            let j = f.iota(Elem::I32, &[n, kb], 1);
            let sb = f.broadcast(start, &[n, kb], &[])?;
            let j = f.add(j, sb)?;
            // Key j at its block's last position, or a compact pool's
            // view position j.
            let p = if compact {
                j
            } else {
                let one = f.like_i(j, 1);
                let sv = f.like_i(j, stride);
                let p = f.add(j, one)?;
                let p = f.mul(p, sv)?;
                f.sub(p, one)?
            };
            let rq = f.broadcast(req, &[n, kb], &[0])?;
            let cell = cell_of(f, indices, indptr, rq, p, ps)?;
            let cell = f.reshape(cell, &[n * kb])?;
            let k = entry_rows(f, table, cell, div)?;
            let k = f.slice_axis(k, 1, 0, dd)?;
            let k = f.reshape(k, &[n, kb, dd])?;
            let dot = f.dot_general(q, k, &[0], &[0], &[2], &[2], Elem::F32)?;
            let zero = f.like_f(dot, 0.0);
            let dot = f.max(dot, zero)?;
            let wb = f.broadcast(w, &[n, hh, kb], &[0, 1])?;
            let dot = f.mul(dot, wb)?;
            let s = f.reduce(dot, &[1], Fold::Sum)?;
            let z = ci(f, 0);
            let scores = f.dynamic_update_slice(scores, s, &[z, start])?;
            Ok(vec![scores])
        },
    )?;
    f.slice_axis(out[0], 1, 0, nk)
}

/// The top-k of `[n, nk]` scores with `nkeys` live per row, as every engine
/// picks them: the k-th largest score found exactly, then every key above
/// it and the earliest of those equal to it until `k` are taken (a tie at
/// the cut broken by index); an unordered score (NaN) is never taken. A row
/// of no more than `k` keys takes every one.
fn ranked_select(f: &mut Func, s: Val, nkeys: Val, k: i64) -> Built<Val> {
    let d = f.dims(s).to_vec();
    let (n, nk) = (d[0], d[1]);
    let j = f.iota(Elem::I32, &[n, nk], 1);
    let nkb = f.broadcast(nkeys, &[n, nk], &[0])?;
    let valid = f.compare(Cmp::Lt, j, nkb)?;
    let ordered = f.compare(Cmp::Eq, s, s)?;
    let live = f.and(valid, ordered)?;
    let floor = f.const_f(Elem::F32, f64::NEG_INFINITY, &[n, nk]);
    let ranked = f.select(live, s, floor)?;
    // (the k-th largest: `chlo.top_k`'s last, equal elements in index order)
    let kth = if k <= nk {
        let (top, _) = f.top_k(ranked, k)?;
        let kth = f.slice_axis(top, 1, k - 1, k)?;
        f.reshape(kth, &[n])?
    } else {
        f.const_f(Elem::F32, f64::NEG_INFINITY, &[n])
    };
    let kb = f.broadcast(kth, &[n, nk], &[0])?;
    let above = f.compare(Cmp::Gt, s, kb)?;
    let above = f.and(above, live)?;
    let tied = f.compare(Cmp::Eq, s, kb)?;
    let tied = f.and(tied, live)?;
    let above_i = f.convert(above, Elem::I32);
    let held = f.reduce(above_i, &[1], Fold::Sum)?;
    let budget = f.like_i(held, k);
    let room = f.sub(budget, held)?;
    let room = f.broadcast(room, &[n, nk], &[0])?;
    let tied_i = f.convert(tied, Elem::I32);
    let tie_rank = f.scan(tied_i, 1, Fold::Sum)?;
    let tie_rank = f.sub(tie_rank, tied_i)?;
    let fits = f.compare(Cmp::Lt, tie_rank, room)?;
    let tied = f.and(tied, fits)?;
    let ge = f.or(above, tied)?;
    let few = cmp_i(f, Cmp::Le, nkeys, k)?;
    let few = f.broadcast(few, &[n, nk], &[0])?;
    let take = f.or(few, ge)?;
    let take = f.and(take, valid)?;
    let ti = f.convert(take, Elem::I32);
    let rank = f.scan(ti, 1, Fold::Sum)?;
    let one = f.like_i(rank, 1);
    let rank = f.sub(rank, one)?;
    let fits = cmp_i(f, Cmp::Lt, rank, k)?;
    let keep = f.and(take, fits)?;
    let drop = f.like_i(rank, DROP);
    let slot = f.select(keep, rank, drop)?;
    let r = f.iota(Elem::I32, &[n, nk, 1], 0);
    let slot = f.reshape(slot, &[n, nk, 1])?;
    let idx = f.concat(&[r, slot], 2)?;
    let init = f.const_i(Elem::I32, -1, &[n, k]);
    f.scatter(
        init,
        idx,
        j,
        &ScatterDims {
            update_window_dims: vec![],
            inserted_window_dims: vec![0, 1],
            scatter_dims_to_operand_dims: vec![0, 1],
            index_vector_dim: 2,
            ..ScatterDims::default()
        },
        Combine::Set,
    )
}
