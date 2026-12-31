//! Paged attention (kernels-slang's `attn::sdpa`), and the flash core every
//! attention family here shares.
//!
//! The core reads keys through a *flat key index*: for a paged pool, key
//! position `kp` of lane `l` is flat index `l · span + kp` (`span` =
//! `max_pages · page_size`), resolved through a dense `[lanes, max_pages]`
//! page table built in-graph from the fire's CSR; for a plain key rectangle
//! the flat index is the key row. Two drivers walk it with an online softmax
//! in f32:
//!
//! - `per_row`: every query row gathers its own lane's keys, chunk by chunk
//!   (the decode shape, and any per-row key list such as a selection);
//! - `blocked`: query rows in blocks, each block walking only the key
//!   chunks its rows' `[lo, hi)` ranges span (a data-dependent trip count), as
//!   one dense `dot_general` per chunk (the prefill shape).
//!
//! Scores are `q · k` with bf16 operands and f32 accumulation (every product
//! exact), then scaled; probabilities meet values in bf16, one MXU pass, as
//! FlashAttention's do. A row with no admitted key answers zeros (and a `-inf`
//! log-sum-exp), never NaN.

#![allow(clippy::too_many_arguments)]

use dtype::Dtype;

use super::{DecodePlan, PrefillPlan};
use crate::lower::stablehlo::check::expect;
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Built, Cmp, Elem, Fold, Func, GatherDims, Malformed, Val};
use crate::lower::stablehlo::tensor::{KvPool, Landing, Operand, PageMap, RaggedTensor, Stored};
use crate::lower::stablehlo::tuning::Chunks;
use crate::lower::stablehlo::tuning::Tuning;

// ------------------------------------------------------------------ helpers

pub(crate) fn bad<T>(detail: &str) -> Built<T> {
    Err(Malformed {
        op: "attention",
        detail: detail.to_string(),
    })
}

/// `v op x` for an int (or float) scalar `x` splat to `v`'s shape.
pub(crate) fn with_i(
    f: &mut Func,
    v: Val,
    x: i64,
    op: fn(&mut Func, Val, Val) -> Built<Val>,
) -> Built<Val> {
    let c = if f.elem(v).is_float() {
        f.like_f(v, x as f64)
    } else {
        f.like_i(v, x)
    };
    op(f, v, c)
}

pub(crate) fn cmp_i(f: &mut Func, dir: Cmp, v: Val, x: i64) -> Built<Val> {
    let c = f.like_i(v, x);
    f.compare(dir, v, c)
}

pub(crate) fn clamp_i(f: &mut Func, v: Val, lo: i64, hi: i64) -> Built<Val> {
    let elem = f.elem(v);
    let lo = f.const_i(elem, lo, &[]);
    let hi = f.const_i(elem, hi, &[]);
    f.clamp(lo, v, hi)
}

pub(crate) fn scalar_i(f: &mut Func, x: i64) -> Val {
    f.const_i(Elem::I32, x, &[])
}

/// Any int table as a flat i32 vector.
pub(crate) fn flat_i32(f: &mut Func, v: Val) -> Built<Val> {
    let n = f.ty(v).elements();
    let v = f.convert(v, Elem::I32);
    f.reshape(v, &[n])
}

/// The first `n` entries of a flat vector (the table may be longer).
pub(crate) fn head(f: &mut Func, v: Val, n: i64) -> Built<Val> {
    f.slice(v, &[0], &[n], &[1])
}

/// A table this short is read by a one-hot select and sum, not a gather:
/// XLA lowers a gather from it to a chain of selects, one a table entry
/// (v6e, Gemma-4-26B-A4B at 64 decode lanes: a 64-entry lane table read at
/// 4096 indices took 225 us in each of its 25 sliding layers).
const SHORT_TABLE: i64 = 256;

/// `table[idx]` elementwise for a flat `table`; `idx` any shape (clamped).
pub(crate) fn take(f: &mut Func, table: Val, idx: Val) -> Built<Val> {
    let dims = f.dims(idx).to_vec();
    let n = f.dims(table)[0];
    let m: i64 = dims.iter().product();
    let i = f.reshape(idx, &[m])?;
    if n <= SHORT_TABLE && f.elem(table) != Elem::Pred {
        let lo = f.like_i(i, 0);
        let i = f.max(i, lo)?;
        let hi = f.like_i(i, n - 1);
        let i = f.min(i, hi)?;
        let is = f.broadcast(i, &[m, n], &[0])?;
        let es = f.iota(Elem::I32, &[m, n], 1);
        let hit = f.compare(Cmp::Eq, is, es)?;
        let ts = f.broadcast(table, &[m, n], &[1])?;
        let zero = if f.elem(ts).is_float() {
            f.like_f(ts, 0.0)
        } else {
            f.like_i(ts, 0)
        };
        let g = f.select(hit, ts, zero)?;
        let g = f.reduce(g, &[1], Fold::Sum)?;
        return f.reshape(g, &dims);
    }
    let t = f.reshape(table, &[n, 1])?;
    let g = f.take_rows(t, i)?;
    f.reshape(g, &dims)
}

/// Rows `[start, start + n)` of `v` along axis 0 (`start` an i32 scalar).
pub(crate) fn rows_at(f: &mut Func, v: Val, start: Val, n: i64) -> Built<Val> {
    let dims = f.dims(v).to_vec();
    let zero = scalar_i(f, 0);
    let mut starts = vec![start];
    starts.extend(std::iter::repeat_n(zero, dims.len() - 1));
    let mut sizes = dims;
    sizes[0] = n;
    f.dynamic_slice(v, &starts, &sizes)
}

/// `v` grown along axis 0 by `extra` rows of zero.
fn pad_rows(f: &mut Func, v: Val, extra: i64) -> Built<Val> {
    if extra == 0 {
        return Ok(v);
    }
    let r = f.ty(v).rank();
    let elem = f.elem(v);
    let z = if elem.is_float() {
        f.const_f(elem, 0.0, &[])
    } else {
        f.const_i(elem, 0, &[])
    };
    let mut hi = vec![0; r];
    hi[0] = extra;
    f.pad(v, z, &vec![0; r], &hi, &vec![0; r])
}

/// `⌈x / m⌉` for positive `m`.
pub(crate) const fn cdiv(x: i64, m: i64) -> i64 {
    (x + m - 1) / m
}

pub(crate) const fn round_up(x: i64, m: i64) -> i64 {
    cdiv(x, m) * m
}

fn pow2_floor(x: i64) -> i64 {
    if x <= 1 {
        1
    } else {
        1 << (63 - x.leading_zeros())
    }
}

// ----------------------------------------------------------------- geometry

/// A fire's paging, laid dense: `pt[l · pages + p]` is lane `l`'s `p`-th
/// page (clamped garbage past its count), `count[l]` its page count.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geom {
    pub lanes: i64,
    pub pages: i64,
    pub ps: i64,
    pub span: i64,
    pub pt: Val,
    pub count: Val,
}

pub(crate) fn geometry(
    f: &mut Func,
    indptr: Val,
    indices: Val,
    ps: i64,
    pages: i64,
) -> Built<Geom> {
    let lanes = f.dims(indptr)[0] - 1;
    // A key's place over the fire is `lane · span + position`, an i32.
    if lanes * pages * ps > i64::from(i32::MAX) {
        return Err(Malformed {
            op: "paged attention",
            detail: format!(
                "{lanes} lanes of {} key positions each pass the 2^31 key places a fire indexes",
                pages * ps
            ),
        });
    }
    let start = f.slice(indptr, &[0], &[lanes], &[1])?;
    let end = f.slice(indptr, &[1], &[lanes + 1], &[1])?;
    let count = f.sub(end, start)?;
    let p = f.iota(Elem::I32, &[lanes, pages], 1);
    let s = f.broadcast(start, &[lanes, pages], &[0])?;
    let at = f.add(s, p)?;
    let pt = take(f, indices, at)?;
    let pt = f.reshape(pt, &[lanes * pages])?;
    Ok(Geom {
        lanes,
        pages,
        ps,
        span: pages * ps,
        pt,
        count,
    })
}

impl Geom {
    /// Lane `lane`'s kv capacity (`pages · page_size`), clamped to `span`.
    pub(crate) fn capacity(&self, f: &mut Func, lane: Val) -> Built<Val> {
        let c = take(f, self.count, lane)?;
        let c = with_i(f, c, self.ps, Func::mul)?;
        clamp_i(f, c, 0, self.span)
    }

    /// The owning lane of each row, clamped into the fire's lanes.
    pub(crate) fn lane_of(&self, f: &mut Func, req: Val) -> Built<Val> {
        clamp_i(f, req, 0, self.lanes - 1)
    }
}

// ------------------------------------------------------------------- planes

/// Where keys and values come from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Planes {
    /// A paged pool. `latent`: the MLA layout (keys plane = the compressed
    /// latent, which is also the value; values plane = the rope tail, joined
    /// to the key).
    Paged {
        keys: Val,
        values: Val,
        geom: Geom,
        latent: bool,
        /// Where each plane's pages lie ([`PageMap`]): the table's page
        /// `p` is the keys plane's page `keys_map(p)` and the values
        /// plane's `values_map(p)`.
        keys_map: PageMap,
        values_map: PageMap,
    },
    /// Plain `[n, kv_heads · d]` key and value rectangles.
    Plain { k: Val, v: Val },
}

/// Head geometry of one attention: `g` query heads per kv head.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Heads {
    pub kvh: i64,
    pub g: i64,
    pub d: i64,
    pub dv: i64,
}

impl Heads {
    pub(crate) const fn qh(&self) -> i64 {
        self.kvh * self.g
    }
}

/// `rows` (`[n, w]`, rows read from a kv plane) cut to their content's
/// `width` columns where `w` is the pitch the pool lays a `width`-wide row
/// at (`crate::store::layout::kv_pitch`): a padded row's padding is never
/// read. Rows of any other width are as they are.
pub(crate) fn content(f: &mut Func, rows: Val, width: i64) -> Built<Val> {
    let dims = f.dims(rows).to_vec();
    let elem = u64::from(f.elem(rows).bits() / 8);
    let pitch = u32::try_from(width).map_or(width, |w| {
        i64::from(crate::store::layout::kv_pitch_at(w, elem))
    });
    if dims.len() != 2 || dims[1] == width || dims[1] != pitch {
        return Ok(rows);
    }
    f.slice(rows, &[0, 0], &[dims[0], width], &[1, 1])
}

/// Keys `[n, kvh, d]` and values `[n, kvh, dv]` at flat indices `x` (`[n]`).
pub(crate) fn fetch(f: &mut Func, planes: &Planes, h: &Heads, x: Val) -> Built<(Val, Val)> {
    let n = f.dims(x)[0];
    match *planes {
        Planes::Paged {
            keys,
            values,
            geom,
            latent,
            keys_map,
            values_map,
        } => {
            let x = clamp_i(f, x, 0, geom.lanes * geom.span - 1)?;
            let lane = with_i(f, x, geom.span, Func::div)?;
            let kp = with_i(f, x, geom.span, Func::rem)?;
            let pix = with_i(f, kp, geom.ps, Func::div)?;
            let off = with_i(f, kp, geom.ps, Func::rem)?;
            let at = with_i(f, lane, geom.pages, Func::mul)?;
            let at = f.add(at, pix)?;
            let page = take(f, geom.pt, at)?;
            let cell = |f: &mut Func, map: PageMap| -> Built<Val> {
                let page = map.apply(f, page)?;
                let slot = with_i(f, page, geom.ps, Func::mul)?;
                f.add(slot, off)
            };
            let slot = cell(f, keys_map)?;
            let vslot = if values_map == keys_map {
                slot
            } else {
                cell(f, values_map)?
            };
            let w = f.dims(keys)[1];
            let row = if latent { h.dv } else { h.kvh * h.d };
            let kr = if w < row && row % w == 0 {
                super::pool::entry_rows(f, keys, slot, row / w)?
            } else {
                let kr = f.take_rows(keys, slot)?;
                content(f, kr, row)?
            };
            if latent {
                let v = f.reshape(kr, &[n, 1, h.dv])?;
                let k = if h.d > h.dv {
                    let pe = f.take_rows(values, vslot)?;
                    f.concat(&[kr, pe], 1)?
                } else {
                    kr
                };
                let k = f.reshape(k, &[n, 1, h.d])?;
                Ok((k, v))
            } else {
                let vr = f.take_rows(values, vslot)?;
                let vr = content(f, vr, h.kvh * h.dv)?;
                let k = f.reshape(kr, &[n, h.kvh, h.d])?;
                let v = f.reshape(vr, &[n, h.kvh, h.dv])?;
                Ok((k, v))
            }
        }
        Planes::Plain { k, v } => {
            let nk = f.dims(k)[0];
            let x = clamp_i(f, x, 0, nk - 1)?;
            let kr = f.take_rows(k, x)?;
            let vr = f.take_rows(v, x)?;
            let k = f.reshape(kr, &[n, h.kvh, h.d])?;
            let v = f.reshape(vr, &[n, h.kvh, h.dv])?;
            Ok((k, v))
        }
    }
}

/// Keys `[m · ps, kvh, d]` and values `[m · ps, kvh, dv]` of whole pool
/// pages `page` (`[m]` i32), each read as one `ps`-row slab: the keys
/// [`fetch`] returns for those pages' positions, without a per-key
/// page-table lookup or a per-key row gather. `None` for plain planes.
pub(crate) fn fetch_pages(
    f: &mut Func,
    planes: &Planes,
    h: &Heads,
    page: Val,
) -> Built<Option<(Val, Val)>> {
    let Planes::Paged {
        keys,
        values,
        geom,
        latent,
        keys_map,
        values_map,
    } = *planes
    else {
        return Ok(None);
    };
    let m = f.dims(page)[0];
    let n = m * geom.ps;
    let page = f.reshape(page, &[m, 1])?;
    let blocks = |f: &mut Func, plane: Val, row: i64, map: PageMap| -> Built<Val> {
        let page = map.apply(f, page)?;
        let (slots, w) = (f.dims(plane)[0], f.dims(plane)[1]);
        // A compact plane (an entry `row / w` rows of its `[cells, w]`)
        // pages as it is laid, and only the chunk takes the entry's width:
        // viewing the whole plane at that width relays all of it, every
        // layer, every fire (a CSA pool on a v6e: 0.67 ms a layer).
        let div = if w < row && row % w == 0 { row / w } else { 1 };
        let ps = geom.ps * div;
        // `[slots, w]` as `[pages, ps, w]`: whole pages along the major
        // axis, so the gather moves full `ps · w` slabs.
        let paged = f.reshape(plane, &[slots / ps, ps, w])?;
        let b = f.gather(
            paged,
            page,
            &GatherDims {
                offset_dims: vec![1, 2],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                ..GatherDims::default()
            },
            &[1, ps, w],
        )?;
        let b = f.reshape(b, &[n, w * div])?;
        content(f, b, row)
    };
    let kr = blocks(f, keys, if latent { h.dv } else { h.kvh * h.d }, keys_map)?;
    if latent {
        let v = f.reshape(kr, &[n, 1, h.dv])?;
        let k = if h.d > h.dv {
            let pe = blocks(f, values, h.d - h.dv, values_map)?;
            f.concat(&[kr, pe], 1)?
        } else {
            kr
        };
        let k = f.reshape(k, &[n, 1, h.d])?;
        Ok(Some((k, v)))
    } else {
        let vr = blocks(f, values, h.kvh * h.dv, values_map)?;
        let k = f.reshape(kr, &[n, h.kvh, h.d])?;
        let v = f.reshape(vr, &[n, h.kvh, h.dv])?;
        Ok(Some((k, v)))
    }
}

/// Each kv head's keys and values `[r, c, 128]` (bf16) of whole pool pages
/// `page` (`[m]` i32, `m · ps = r · c`) of planes in the row-pair order
/// (`crate::lower::stablehlo::hlo::PoolOrder`), read straight out of the chunk pool (`u32
/// [R, 128]`) by an XLA block gather: head `h` of a page is its pool rows
/// `(h / 2) · ps ..` (whole tiles), one half of their words. No kernel call
/// sits in the walk (XLA keeps no value across one in fast memory: a wide
/// decode's online-softmax state spilled, v6e MoE c256 at 470 keys 17 us
/// against 3.6 a chunk) and no relayout of the gathered rows follows.
/// `None` where the planes are not both bf16 views of one pool in that
/// order with 128-wide heads.
fn packed_heads(
    f: &mut Func,
    planes: &Planes,
    h: &Heads,
    page: Val,
    r: i64,
    c: i64,
) -> Built<Option<(Vec<Val>, Vec<Val>)>> {
    let Planes::Paged {
        keys,
        values,
        geom,
        latent: false,
        keys_map,
        values_map,
    } = *planes
    else {
        return Ok(None);
    };
    let (Some((pool, Elem::Bf16)), Some((pool_v, Elem::Bf16))) =
        (f.view_parts(keys), f.view_parts(values))
    else {
        return Ok(None);
    };
    let (Some(ok), Some(ov)) = (f.view_order(keys), f.view_order(values)) else {
        return Ok(None);
    };
    let ps = geom.ps;
    let (wk, wv) = (h.kvh * h.d, h.kvh * h.dv);
    if pool != pool_v
        || ok != ov
        || h.d % 128 != 0
        || h.dv != h.d
        || wk % 256 != 0
        || ok.tokens != ps
        || ok.rpt != wk / 256
        || f.dims(keys)[1] != wk
        || f.dims(values)[1] != wv
    {
        return Ok(None);
    }
    // 128-wide pieces a head
    let hp = h.d / 128;
    let nr = ok.block();
    let rows = f.dims(pool)[0];
    let m = f.dims(page)[0];
    if nr % 8 != 0 || ps % 8 != 0 || rows % nr != 0 || m * ps != r * c {
        return Ok(None);
    }
    let blocks = f.reshape(pool, &[rows / nr, nr, 128])?;
    let heads = |f: &mut Func, map: PageMap| -> Built<Vec<Val>> {
        let at = map.apply(f, page)?;
        let at = f.reshape(at, &[m, 1])?;
        let g = f.gather(
            blocks,
            at,
            &GatherDims {
                offset_dims: vec![1, 2],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                ..GatherDims::default()
            },
            &[1, nr, 128],
        )?;
        let mut out = Vec::with_capacity(h.kvh as usize);
        for hh in 0..h.kvh {
            let mut pieces = Vec::with_capacity(hp as usize);
            for piece in hh * hp..(hh + 1) * hp {
                let j = piece / 2;
                let x = f.slice(g, &[0, j * ps, 0], &[m, (j + 1) * ps, 128], &[1, 1, 1])?;
                let x = f.reshape(x, &[r, c, 128])?;
                // the low half of a word is the even element (the packed
                // rows order), as a float's high bits
                let x = if piece % 2 == 0 {
                    let sixteen = f.like_i(x, 16);
                    f.shl(x, sixteen)?
                } else {
                    let mask = f.like_i(x, 0xFFFF_0000);
                    f.and(x, mask)?
                };
                let x = f.bitcast(x, Elem::F32)?;
                pieces.push(f.convert(x, Elem::Bf16));
            }
            out.push(if hp == 1 {
                pieces[0]
            } else {
                f.concat(&pieces, 2)?
            });
        }
        Ok(out)
    };
    let k = heads(f, keys_map)?;
    let v = heads(f, values_map)?;
    Ok(Some((k, v)))
}

/// [`by_head`] over one `[r, c, w]` operand per kv head.
fn by_parts(f: &mut Func, a: Val, parts: &[Val], contract: i64) -> Built<Val> {
    let ad = f.dims(a).to_vec();
    let (r, g, x) = (ad[0], ad[2], ad[3]);
    let mut out = Vec::with_capacity(parts.len());
    for (hh, &bh) in parts.iter().enumerate() {
        let hh = hh as i64;
        let ah = f.slice(a, &[0, hh, 0, 0], &[r, hh + 1, g, x], &[1, 1, 1, 1])?;
        let ah = f.reshape(ah, &[r, g, x])?;
        let o = f.dot_general_at(ah, bh, &[0], &[0], &[2], &[contract], Elem::F32, false)?;
        let od = f.dims(o).to_vec();
        out.push(f.reshape(o, &[r, 1, g, od[2]])?);
    }
    f.concat(&out, 1)
}

/// A walk's page table laid for chunks of whole pages: per row (`[r,
/// pages + np]`, each row its lane's pages) or flat (`[lanes · pages +
/// np]`), padded by one chunk so a chunk's window never clamps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PageWalk {
    table: Val,
    np: i64,
    ps: i64,
}

impl PageWalk {
    /// For a chunk of `c` keys when it covers whole pages of a paged pool:
    /// per row when `lane` (`[r]` i32) is given, else flat.
    pub(crate) fn of(
        f: &mut Func,
        planes: &Planes,
        lane: Option<Val>,
        c: i64,
    ) -> Built<Option<Self>> {
        let Planes::Paged { geom, .. } = *planes else {
            return Ok(None);
        };
        if geom.ps <= 0 || c % geom.ps != 0 {
            return Ok(None);
        }
        let np = c / geom.ps;
        let zero = f.const_i(Elem::I32, 0, &[]);
        let table = match lane {
            Some(lane) => {
                let pt = f.reshape(geom.pt, &[geom.lanes, geom.pages])?;
                let lane = clamp_i(f, lane, 0, geom.lanes - 1)?;
                let rows = f.take_rows(pt, lane)?;
                f.pad(rows, zero, &[0, 0], &[0, np], &[0, 0])?
            }
            None => f.pad(geom.pt, zero, &[0], &[np], &[0])?,
        };
        Ok(Some(Self {
            table,
            np,
            ps: geom.ps,
        }))
    }

    /// The pool pages of the chunk at key `base` (an i32 scalar, a multiple
    /// of the chunk): `[r · np]` or `[np]`, in key order.
    pub(crate) fn chunk(&self, f: &mut Func, base: Val) -> Built<Val> {
        let p0 = with_i(f, base, self.ps, Func::div)?;
        let dims = f.dims(self.table).to_vec();
        if dims.len() == 2 {
            let zero = scalar_i(f, 0);
            let w = f.dynamic_slice(self.table, &[zero, p0], &[dims[0], self.np])?;
            f.reshape(w, &[dims[0] * self.np])
        } else {
            f.dynamic_slice(self.table, &[p0], &[self.np])
        }
    }
}

// --------------------------------------------------------------------- rows

/// Per-query-row operands, each with the rows on axis 0. `lo`/`hi` bound the
/// admitted keys: key positions for [`per_row`], flat key indices for
/// [`blocked`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows {
    /// `[R, kvh, g, d]` bf16.
    pub q: Val,
    pub lo: Val,
    pub hi: Val,
    /// Owning lane, i32 (the per-row driver's key base).
    pub lane: Option<Val>,
    /// Absolute query position, i32 (relative bias).
    pub qpos: Option<Val>,
    /// Custom-mask flag per row (0 off, else on), i32.
    pub enabled: Option<Val>,
    /// `[R, pitch]` u8 custom-mask plane, indexed by key position.
    pub mask: Option<Val>,
    /// `[R, qh · extent]` f32 relative-bias rows.
    pub rel: Option<Val>,
    /// Per row, the custom-mask bit its segment's first key stands at, i32.
    pub bit: Option<Val>,
    /// Row index within its segment, i32 (ragged bias).
    pub qi: Option<Val>,
    /// The segment's first key row, i32 (ragged bias).
    pub begin: Option<Val>,
    /// `[R, qh]` f32: what a row's ragged bias is times, a head each.
    pub gate: Option<Val>,
}

impl Rows {
    pub(crate) fn new(q: Val, lo: Val, hi: Val) -> Self {
        Self {
            q,
            lo,
            hi,
            lane: None,
            qpos: None,
            enabled: None,
            mask: None,
            rel: None,
            bit: None,
            qi: None,
            begin: None,
            gate: None,
        }
    }

    fn map(&self, f: &mut Func, g: &mut dyn FnMut(&mut Func, Val) -> Built<Val>) -> Built<Self> {
        let mut o = |f: &mut Func, v: Option<Val>| v.map(|v| g(f, v)).transpose();
        Ok(Self {
            q: o(f, Some(self.q))?.unwrap_or(self.q),
            lo: o(f, Some(self.lo))?.unwrap_or(self.lo),
            hi: o(f, Some(self.hi))?.unwrap_or(self.hi),
            lane: o(f, self.lane)?,
            qpos: o(f, self.qpos)?,
            enabled: o(f, self.enabled)?,
            mask: o(f, self.mask)?,
            rel: o(f, self.rel)?,
            bit: o(f, self.bit)?,
            qi: o(f, self.qi)?,
            begin: o(f, self.begin)?,
            gate: o(f, self.gate)?,
        })
    }
}

/// What admits a (row, key) pair besides its range, and what it adds to the
/// logit.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rule {
    /// Column bound of the custom mask (keys at or past it are masked out
    /// for an enabled row).
    pub bound: i64,
    /// Blocked paged walk: key position = flat index mod this span.
    pub kp_span: Option<i64>,
    /// Relative bias rows: `(extent, log_floor, log_alpha)`.
    pub rel: Option<(i64, u32, f32)>,
    /// The custom mask's bytes, flat i32: a row's key `x` is kept where bit
    /// `bit + (x − begin)` is set.
    pub bits: Option<Val>,
    /// `(table [qh · (2·max_len − 1)] f32, max_len)`.
    pub rbias: Option<(Val, i64)>,
    /// The most keys one row admits (a sliding window), when bounded: the
    /// per-row walk then reads chunks no wider than it.
    pub window: Option<i64>,
    /// Whether the blocked walk's row blocks may run in line (see
    /// [`blocked`]); a narrow window's blocks always may.
    pub inline: bool,
}

struct Logits {
    valid: Val,
    /// `[rb, qh, c]` f32 added after scaling.
    bias: Option<Val>,
    /// `[rb]` f32 multiplier after the bias.
    mult: Option<Val>,
}

/// The admission and logit terms of `rows` (`rb` of them) against keys at
/// flat index `x` and position `kp`, both `[rb, c]`; `range` is the driver's
/// `[lo, hi)` test.
fn logits(
    f: &mut Func,
    rule: &Rule,
    h: &Heads,
    rows: &Rows,
    x: Val,
    kp: Val,
    kbase: Option<Val>,
    range: Val,
) -> Built<Logits> {
    let dims = f.dims(x).to_vec();
    let (rb, c) = (dims[0], dims[1]);
    let mut valid = range;
    if let (Some(en), Some(plane)) = (rows.enabled, rows.mask) {
        let pitch = f.dims(plane)[1];
        let on = cmp_i(f, Cmp::Ne, en, 0)?;
        let on = f.broadcast(on, &dims, &[0])?;
        let ge = cmp_i(f, Cmp::Ge, kp, 0)?;
        let lt = cmp_i(f, Cmp::Lt, kp, rule.bound.min(pitch))?;
        let inb = f.and(ge, lt)?;
        let cell = match kbase {
            // A one-byte plane (no lane states a mask) reads its row's byte
            // at every key (only key 0 is in bounds): a broadcast, where a
            // gather of a byte a cell took 0.1-0.3 ms a layer at 256 decode
            // lanes (v6e gpt-oss), and the window below, which XLA rewrites
            // to one too (0.1 ms a layer).
            _ if pitch == 1 => {
                let col = f.reshape(plane, &[rb])?;
                f.broadcast(col, &dims, &[0])?
            }
            // Every row reads columns `base .. base + c`: one window of the
            // plane (zero past its pitch) instead of a gather per cell.
            Some(base) => {
                let zero = f.const_i(f.elem(plane), 0, &[]);
                let wide = f.pad(plane, zero, &[0, 0], &[0, c], &[0, 0])?;
                let start = clamp_i(f, base, 0, pitch)?;
                let top = scalar_i(f, 0);
                f.dynamic_slice(wide, &[top, start], &[rb, c])?
            }
            None => {
                let col = clamp_i(f, kp, 0, pitch - 1)?;
                let r = f.iota(Elem::I32, &dims, 0);
                let at = with_i(f, r, pitch, Func::mul)?;
                let at = f.add(at, col)?;
                let flat = f.reshape(plane, &[rb * pitch])?;
                take(f, flat, at)?
            }
        };
        let keep = cmp_i(f, Cmp::Ne, cell, 0)?;
        let keep = f.and(inb, keep)?;
        let off = f.not(on);
        let ok = f.or(off, keep)?;
        valid = f.and(valid, ok)?;
    }
    if let (Some(bits), Some(bit), Some(begin)) = (rule.bits, rows.bit, rows.begin) {
        let bit = f.broadcast(bit, &dims, &[0])?;
        let b = f.broadcast(begin, &dims, &[0])?;
        let at = f.sub(x, b)?;
        let at = f.add(bit, at)?;
        let byte = with_i(f, at, 3, Func::shr)?;
        let n = f.dims(bits)[0];
        let byte = clamp_i(f, byte, 0, n - 1)?;
        let cell = take(f, bits, byte)?;
        let shift = with_i(f, at, 7, Func::and)?;
        let cell = f.shr(cell, shift)?;
        let cell = with_i(f, cell, 1, Func::and)?;
        let kept = cmp_i(f, Cmp::Ne, cell, 0)?;
        valid = f.and(valid, kept)?;
    }
    let qh = h.qh();
    let d3 = [rb, qh, c];
    let mut bias = None;
    let mut mult = None;
    if let (Some((extent, log_floor, log_alpha)), Some(plane), Some(qpos)) =
        (rule.rel, rows.rel, rows.qpos)
    {
        let qp = f.broadcast(qpos, &dims, &[0])?;
        let d = f.sub(qp, kp)?;
        let ge = cmp_i(f, Cmp::Ge, d, 0)?;
        let lt = cmp_i(f, Cmp::Lt, d, extent)?;
        let inr = f.and(ge, lt)?;
        let dc = clamp_i(f, d, 0, extent - 1)?;
        let r = f.iota(Elem::I32, &d3, 0);
        let hh = f.iota(Elem::I32, &d3, 1);
        let at = with_i(f, r, qh, Func::mul)?;
        let at = f.add(at, hh)?;
        let at = with_i(f, at, extent, Func::mul)?;
        let dc = f.broadcast(dc, &d3, &[0, 2])?;
        let at = f.add(at, dc)?;
        let flat = f.reshape(plane, &[rb * qh * extent])?;
        let b = take(f, flat, at)?;
        let b = f.convert(b, Elem::F32);
        let inr = f.broadcast(inr, &d3, &[0, 2])?;
        let z = f.like_f(b, 0.0);
        bias = Some(f.select(inr, b, z)?);
        if log_alpha != 0.0 && log_floor != 0 {
            let n = with_i(f, qpos, 1, Func::add)?;
            let n = f.convert(n, Elem::F32);
            let ratio = f.scale(n, 1.0 / f64::from(log_floor))?;
            let one = f.like_f(ratio, 1.0);
            let above = f.compare(Cmp::Gt, ratio, one)?;
            let lg = f.log(ratio);
            let m = f.scale(lg, f64::from(log_alpha))?;
            let m = f.offset(m, 1.0)?;
            mult = Some(f.select(above, m, one)?);
        }
    }
    if let (Some((table, max_len)), Some(qi), Some(begin)) = (rule.rbias, rows.qi, rows.begin) {
        let span = 2 * max_len - 1;
        let b = f.broadcast(begin, &dims, &[0])?;
        let q = f.broadcast(qi, &dims, &[0])?;
        let at = f.sub(x, b)?;
        let at = f.sub(at, q)?;
        let at = with_i(f, at, max_len - 1, Func::add)?;
        let at = clamp_i(f, at, 0, span - 1)?;
        let at = f.broadcast(at, &d3, &[0, 2])?;
        let hh = f.iota(Elem::I32, &d3, 1);
        let hh = with_i(f, hh, span, Func::mul)?;
        let at = f.add(hh, at)?;
        let b = take(f, table, at)?;
        let mut b = f.convert(b, Elem::F32);
        if let Some(gate) = rows.gate {
            let gate = f.broadcast(gate, &d3, &[0, 1])?;
            b = f.mul(b, gate)?;
        }
        bias = Some(b);
    }
    Ok(Logits { valid, bias, mult })
}

// ------------------------------------------------------------ online softmax

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// Scores `[r, kvh, g, c]`; values `[r, c, kvh, dv]`.
    PerRow,
    /// Scores `[kvh, rb, g, c]`; values `[c, kvh, dv]`.
    Blocked,
}

/// `p · v` in f32 from bf16 values, `p` in bf16: one MXU pass (a prefill's
/// blocks took two, `p` split as `hi + lo`: v5e Qwen3-0.6B pf256-512 44.0k
/// against 48.5k tok/s, Raw prefill 36.5k against 40.2k). Over f16 values `p`
/// is f16, their own element.
fn pv(f: &mut Func, lay: Layout, p: Val, v: Val, parts: Option<&[Val]>) -> Built<Val> {
    let split = f.ty(v).rank() == 3;
    let held = match f.elem(v) {
        Elem::F16 => Elem::F16,
        _ => Elem::Bf16,
    };
    let pb = f.convert(p, held);
    if let Some(parts) = parts {
        return by_parts(f, pb, parts, 1);
    }
    match lay {
        Layout::PerRow if split => by_head(f, pb, v, 1),
        Layout::PerRow => f.dot_general_at(pb, v, &[0, 1], &[0, 2], &[3], &[1], Elem::F32, false),
        Layout::Blocked => f.dot_general_at(pb, v, &[0], &[1], &[3], &[0], Elem::F32, false),
    }
}

/// [`pv`] of a row block, whose rows read keys of several lanes: each row
/// sums the values of the keys it admits (`valid`, `[rb, c]`) alone. A key
/// whose value is not finite is summed as zeros, and a row that admits one
/// answers no finite number: `valid` meets those keys in a product of its
/// own, `[rb, c] · [c, kvh]`, no head's width in it.
fn pv_own(f: &mut Func, p: Val, v: Val, valid: Val) -> Built<Val> {
    let finite = f.is_finite(v);
    let zero = f.like_f(v, 0.0);
    let held = f.select(finite, v, zero)?;
    let o = pv(f, Layout::Blocked, p, held, None)?;
    let not = f.not(finite);
    let not = f.convert(not, Elem::F32);
    let not = f.reduce(not, &[2], Fold::Max)?;
    let reads = f.convert(valid, Elem::F32);
    let met = f.dot_general_at(reads, not, &[], &[], &[1], &[0], Elem::F32, false)?;
    let none = f.like_f(met, 0.0);
    let met = f.compare(Cmp::Gt, met, none)?;
    let od = f.dims(o).to_vec();
    let met = f.broadcast(met, &od, &[1, 0])?;
    let inf = f.like_f(o, f64::INFINITY);
    f.select(met, inf, o)
}

/// Whether the per-row walk reads kv heads as 128-aligned column slices of
/// `[r, c, kvh · d]` (no relayout of the gathered keys) rather than as a
/// `[r, c, kvh, d]` batch axis.
pub(crate) fn heads_by_slice(h: &Heads) -> bool {
    h.kvh > 1 && (h.d % 128 == 0 && h.dv % 128 == 0 || heads_by_pair(h.kvh, h.d, h.dv))
}

/// Whether kv heads 64 wide go through [`by_head`] two at a time, as one
/// 128-wide head (gpt-oss: 8 kv heads of 64): the gathered keys stay
/// `[r, c, kvh · 64]` with their 128-lane tiles whole, where a `[.., kvh,
/// 64]` batch axis relayouts every chunk of them (v6e: ~20 us a layer at
/// 64 rows).
fn heads_by_pair(kvh: i64, d: i64, dv: i64) -> bool {
    kvh > 1 && kvh % 2 == 0 && d == 64 && dv == 64
}

/// A per-row contraction one kv head at a time. `a` is `[r, kvh, g, x]`
/// and `b` `[r, c, kvh · w]`: with `contract` 2 (`x = w = d`, scores) the
/// result is `[r, kvh, g, c]`; with `contract` 1 (`x = c`, `w = dv`, the
/// value reduction) it is `[r, kvh, g, dv]`. f32 out.
pub(crate) fn by_head(f: &mut Func, a: Val, b: Val, contract: i64) -> Built<Val> {
    let ad = f.dims(a).to_vec();
    let bd = f.dims(b).to_vec();
    let (r, kvh, g, x) = (ad[0], ad[1], ad[2], ad[3]);
    let w = bd[2] / kvh;
    if w == 64 && kvh % 2 == 0 && (contract == 1 || x == 64) {
        return by_pair(f, a, b, contract);
    }
    let mut parts = Vec::with_capacity(kvh as usize);
    for hh in 0..kvh {
        let ah = f.slice(a, &[0, hh, 0, 0], &[r, hh + 1, g, x], &[1, 1, 1, 1])?;
        let ah = f.reshape(ah, &[r, g, x])?;
        let bh = f.slice(b, &[0, 0, hh * w], &[r, bd[1], (hh + 1) * w], &[1, 1, 1])?;
        let o = f.dot_general_at(ah, bh, &[0], &[0], &[2], &[contract], Elem::F32, false)?;
        let od = f.dims(o).to_vec();
        parts.push(f.reshape(o, &[r, 1, g, od[2]])?);
    }
    f.concat(&parts, 1)
}

/// [`by_head`] for 64-wide heads, two at a time: heads `2p` and `2p+1` are
/// one 128-wide head `p` of `b` (`[r, c, kvh/2, 128]`, its tiles whole).
/// Scores: head `2p`'s query rows padded with zeros on the right, `2p+1`'s
/// on the left, so each row meets only its own head's key columns (the
/// zeros add exact zeros). Values: every row against both heads' value
/// columns, each keeping its own head's half. f32 out, as [`by_head`].
fn by_pair(f: &mut Func, a: Val, b: Val, contract: i64) -> Built<Val> {
    let ad = f.dims(a).to_vec();
    let bd = f.dims(b).to_vec();
    let (r, kvh, g, x) = (ad[0], ad[1], ad[2], ad[3]);
    let (c, hp) = (bd[1], kvh / 2);
    let bw = f.reshape(b, &[r, c, hp, 128])?;
    // `[.., 2 (j), .., 2 (j'), ..]`: true where the row's head `j` is the
    // column half `j'`.
    let own = |f: &mut Func, dims: &[i64], j: i64, jj: i64| -> Built<Val> {
        let a = f.iota(Elem::I32, dims, j);
        let b = f.iota(Elem::I32, dims, jj);
        f.compare(Cmp::Eq, a, b)
    };
    if contract == 2 {
        let a2 = f.reshape(a, &[r, hp, 2, g, x])?;
        let dims = [r, hp, 2, g, 2, x];
        let wide = f.broadcast(a2, &dims, &[0, 1, 2, 3, 5])?;
        let keep = own(f, &dims, 2, 4)?;
        let zero = f.const_f(f.elem(a), 0.0, &dims);
        let q = f.select(keep, wide, zero)?;
        let q = f.reshape(q, &[r, hp, 2 * g, 128])?;
        let s = f.dot_general_at(q, bw, &[0, 1], &[0, 2], &[3], &[3], Elem::F32, false)?;
        return f.reshape(s, &[r, kvh, g, c]);
    }
    let p = f.reshape(a, &[r, hp, 2 * g, x])?;
    let o = f.dot_general_at(p, bw, &[0, 1], &[0, 2], &[3], &[1], Elem::F32, false)?;
    let dims = [r, hp, 2, g, 2, 64];
    let o = f.reshape(o, &dims)?;
    let keep = own(f, &dims, 2, 4)?;
    let zero = f.const_f(Elem::F32, 0.0, &dims);
    let o = f.select(keep, o, zero)?;
    let o = f.reduce(o, &[4], Fold::Sum)?;
    f.reshape(o, &[r, kvh, g, 64])
}

fn init(f: &mut Func, stat: &[i64], dv: i64) -> [Val; 3] {
    let m = f.const_f(Elem::F32, f64::NEG_INFINITY, stat);
    let l = f.const_f(Elem::F32, 0.0, stat);
    let mut ad = stat.to_vec();
    ad.push(dv);
    let acc = f.const_f(Elem::F32, 0.0, &ad);
    [m, l, acc]
}

/// One chunk of the online softmax: raw scores `s` (4-d, keys last),
/// admission `[rb, c]`, value chunk `v`, state `(m, l, acc)`.
fn step(
    f: &mut Func,
    lay: Layout,
    h: &Heads,
    s: Val,
    lg: &Logits,
    scale: f64,
    v: Val,
    st: &[Val],
) -> Built<Vec<Val>> {
    step_parts(f, lay, h, s, lg, scale, v, None, st)
}

/// [`step`] with the values as one operand per kv head ([`packed_heads`]).
#[allow(clippy::too_many_arguments)]
fn step_parts(
    f: &mut Func,
    lay: Layout,
    h: &Heads,
    s: Val,
    lg: &Logits,
    scale: f64,
    v: Val,
    vparts: Option<&[Val]>,
    st: &[Val],
) -> Built<Vec<Val>> {
    let sd = f.dims(s).to_vec();
    let mut s = f.scale(s, scale)?;
    if let Some(b) = lg.bias {
        let rb = f.dims(b)[0];
        let c = f.dims(b)[2];
        let b = f.reshape(b, &[rb, h.kvh, h.g, c])?;
        let b = if lay == Layout::Blocked {
            f.transpose(b, &[1, 0, 2, 3])?
        } else {
            b
        };
        s = f.add(s, b)?;
    }
    if let Some(m) = lg.mult {
        let at = if lay == Layout::Blocked { 1 } else { 0 };
        let m = f.broadcast(m, &sd, &[at])?;
        s = f.mul(s, m)?;
    }
    let vmap: [i64; 2] = if lay == Layout::Blocked {
        [1, 3]
    } else {
        [0, 3]
    };
    let valid = f.broadcast(lg.valid, &sd, &vmap)?;
    let ninf = f.like_f(s, f64::NEG_INFINITY);
    let sm = f.select(valid, s, ninf)?;
    let cm = f.reduce(sm, &[3], Fold::Max)?;
    let (m0, l0, acc0) = (st[0], st[1], st[2]);
    let m = f.max(m0, cm)?;
    let floor = f.like_f(m, f64::NEG_INFINITY);
    let live = f.compare(Cmp::Gt, m, floor)?;
    let zero = f.like_f(m, 0.0);
    let ms = f.select(live, m, zero)?;
    let mb = f.broadcast(ms, &sd, &[0, 1, 2])?;
    let z = f.sub(s, mb)?;
    let e = f.exp(z);
    let zs = f.like_f(e, 0.0);
    let p = f.select(valid, e, zs)?;
    let dm = f.sub(m0, ms)?;
    let corr = f.exp(dm);
    let l = f.mul(l0, corr)?;
    let ps = f.reduce(p, &[3], Fold::Sum)?;
    let l = f.add(l, ps)?;
    let o = match lay {
        Layout::PerRow => pv(f, lay, p, v, vparts)?,
        Layout::Blocked => pv_own(f, p, v, lg.valid)?,
    };
    let ad = f.dims(acc0).to_vec();
    let cb = f.broadcast(corr, &ad, &[0, 1, 2])?;
    let acc = f.mul(acc0, cb)?;
    let acc = f.add(acc, o)?;
    Ok(vec![m, l, acc])
}

/// A finished reading: `o [R, kvh, g, dv]` f32 (zeros where nothing was
/// admitted), with the running max `m` and sum `l` (`[R, kvh, g]`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Flashed {
    pub o: Val,
    pub m: Val,
    pub l: Val,
}

fn finish(f: &mut Func, lay: Layout, st: &[Val]) -> Built<Flashed> {
    let (m, l, acc) = (st[0], st[1], st[2]);
    let zero = f.like_f(l, 0.0);
    let pos = f.compare(Cmp::Gt, l, zero)?;
    let one = f.like_f(l, 1.0);
    let inv = f.div(one, l)?;
    let inv = f.select(pos, inv, zero)?;
    let ad = f.dims(acc).to_vec();
    let ib = f.broadcast(inv, &ad, &[0, 1, 2])?;
    let o = f.mul(acc, ib)?;
    if lay == Layout::Blocked {
        Ok(Flashed {
            o: f.transpose(o, &[1, 0, 2, 3])?,
            m: f.transpose(m, &[1, 0, 2])?,
            l: f.transpose(l, &[1, 0, 2])?,
        })
    } else {
        Ok(Flashed { o, m, l })
    }
}

impl Flashed {
    /// The base-2 log-sum-exp `[R, kvh·g]` the GPU kernels publish (`-inf`
    /// where nothing was admitted).
    pub(crate) fn lse2(&self, f: &mut Func) -> Built<Val> {
        let zero = f.like_f(self.l, 0.0);
        let pos = f.compare(Cmp::Gt, self.l, zero)?;
        let lm = f.scale(self.m, std::f64::consts::LOG2_E)?;
        let ll = f.log(self.l);
        let ll = f.scale(ll, std::f64::consts::LOG2_E)?;
        let v = f.add(lm, ll)?;
        let ninf = f.like_f(v, f64::NEG_INFINITY);
        let v = f.select(pos, v, ninf)?;
        let d = f.dims(v).to_vec();
        f.reshape(v, &[d[0], d[1] * d[2]])
    }
}

// ------------------------------------------------------------------ drivers

/// The keys a per-row walk visits.
#[derive(Clone, Copy, Debug)]
pub(crate) enum KeyList {
    /// Positions `0..span` of the row's lane, cut short at the largest `hi`.
    Range,
    /// An explicit `[R, n]` i32 position list (negative entries are skipped).
    Table(Val),
}

/// Every row gathers its own lane's keys (paged planes only).
pub(crate) fn per_row(
    f: &mut Func,
    planes: &Planes,
    h: &Heads,
    rule: &Rule,
    rows: &Rows,
    keys: KeyList,
    scale: f64,
    ch: Chunks,
) -> Built<Flashed> {
    let Planes::Paged { geom, .. } = *planes else {
        return bad("the per-row walk reads a paged pool");
    };
    let Some(lane) = rows.lane else {
        return bad("the per-row walk needs each row's lane");
    };
    let r = f.dims(rows.q)[0];
    let total = match keys {
        KeyList::Range => geom.span,
        KeyList::Table(t) => f.dims(t)[1],
    };
    let width = (h.kvh * (h.d + h.dv)).max(h.qh()).max(1);
    let c = pow2_floor((ch.budget / (r * width)).max(8)).min(round_up(total, 8));
    // A windowed row admits at most `window` keys: chunks of about that
    // width (whole pages), walked from the lowest admitted one, read the
    // window and not the whole span.
    let c = match (keys, rule.window, geom.ps) {
        (KeyList::Range, Some(w), ps) if ps > 0 => {
            let cw = round_up((w.max(1) as u64).next_power_of_two() as i64, ps);
            if cw < c && c % cw == 0 { cw } else { c }
        }
        _ => c,
    };
    if let (KeyList::Range, Some(w)) = (keys, rule.window)
        && let Some(walk) = PageWalk::of(f, planes, Some(lane), c)?
    {
        return per_row_window(
            f,
            planes,
            h,
            rule,
            rows,
            lane,
            &walk,
            c,
            w,
            scale,
            ch.window_reach,
        );
    }
    let n = cdiv(total, c);
    let table = match keys {
        KeyList::Range => None,
        KeyList::Table(t) if n * c > total => {
            let neg = f.const_i(Elem::I32, -1, &[]);
            Some(f.pad(t, neg, &[0, 0], &[0, n * c - total], &[0, 0])?)
        }
        KeyList::Table(t) => Some(t),
    };
    let stat = [r, h.kvh, h.g];
    let st0 = init(f, &stat, h.dv);
    let span = geom.span;
    let walk = match table {
        None => PageWalk::of(f, planes, Some(lane), c)?,
        Some(_) => None,
    };
    let body = |f: &mut Func, ci: Val, st: &[Val]| -> Built<Vec<Val>> {
        let base = with_i(f, ci, c, Func::mul)?;
        let kp = match table {
            None => {
                let io = f.iota(Elem::I32, &[r, c], 1);
                let b = f.splat(base, &[r, c])?;
                f.add(io, b)?
            }
            Some(t) => {
                let zero = scalar_i(f, 0);
                f.dynamic_slice(t, &[zero, base], &[r, c])?
            }
        };
        let kc = clamp_i(f, kp, 0, span - 1)?;
        let lb = f.broadcast(lane, &[r, c], &[0])?;
        let x = with_i(f, lb, span, Func::mul)?;
        let x = f.add(x, kc)?;
        let packed = match walk {
            Some(w) => {
                let page = w.chunk(f, base)?;
                packed_heads(f, planes, h, page, r, c)?
            }
            None => None,
        };
        if let Some((kparts, vparts)) = packed {
            let s = by_parts(f, rows.q, &kparts, 2)?;
            let lo = f.broadcast(rows.lo, &[r, c], &[0])?;
            let hi = f.broadcast(rows.hi, &[r, c], &[0])?;
            let ge = f.compare(Cmp::Ge, kp, lo)?;
            let lt = f.compare(Cmp::Lt, kp, hi)?;
            let range = f.and(ge, lt)?;
            let lg = logits(f, rule, h, rows, x, kp, Some(base), range)?;
            return step_parts(
                f,
                Layout::PerRow,
                h,
                s,
                &lg,
                scale,
                vparts[0],
                Some(&vparts),
                st,
            );
        }
        let paged = match walk {
            Some(w) => {
                let page = w.chunk(f, base)?;
                fetch_pages(f, planes, h, page)?
            }
            None => None,
        };
        let (k, v) = match paged {
            Some(kv) => kv,
            None => {
                let xf = f.reshape(x, &[r * c])?;
                fetch(f, planes, h, xf)?
            }
        };
        let (s, v) = if heads_by_slice(h) {
            let k = f.reshape(k, &[r, c, h.kvh * h.d])?;
            let v = f.reshape(v, &[r, c, h.kvh * h.dv])?;
            (by_head(f, rows.q, k, 2)?, v)
        } else {
            let k = f.reshape(k, &[r, c, h.kvh, h.d])?;
            let v = f.reshape(v, &[r, c, h.kvh, h.dv])?;
            let s = f.dot_general_at(rows.q, k, &[0, 1], &[0, 2], &[3], &[3], Elem::F32, false)?;
            (s, v)
        };
        let lo = f.broadcast(rows.lo, &[r, c], &[0])?;
        let hi = f.broadcast(rows.hi, &[r, c], &[0])?;
        let ge = f.compare(Cmp::Ge, kp, lo)?;
        let lt = f.compare(Cmp::Lt, kp, hi)?;
        let range = f.and(ge, lt)?;
        let kbase = match table {
            None => Some(base),
            Some(_) => None,
        };
        let lg = logits(f, rule, h, rows, x, kp, kbase, range)?;
        step(f, Layout::PerRow, h, s, &lg, scale, v, st)
    };
    let st = if n == 1 {
        let zero = scalar_i(f, 0);
        body(f, zero, &st0)?
    } else if table.is_none() {
        // Visit only the chunks between the lowest and the largest admitted
        // positions.
        let top = f.reduce(rows.hi, &[0], Fold::Max)?;
        let top = with_i(f, top, c - 1, Func::add)?;
        let top = with_i(f, top, c, Func::div)?;
        let bound = clamp_i(f, top, 0, n)?;
        let has = f.compare(Cmp::Lt, rows.lo, rows.hi)?;
        let big = f.like_i(rows.lo, i64::from(i32::MAX));
        let lo = f.select(has, rows.lo, big)?;
        let first = f.reduce(lo, &[0], Fold::Min)?;
        let first = with_i(f, first, c, Func::div)?;
        let first = clamp_i(f, first, 0, n)?;
        let mut carried = vec![first];
        carried.extend_from_slice(&st0);
        let out = f.while_loop(
            &carried,
            |f, a| f.compare(Cmp::Lt, a[0], bound),
            |f, a| {
                let next = with_i(f, a[0], 1, Func::add)?;
                let mut st = body(f, a[0], &a[1..])?;
                st.insert(0, next);
                Ok(st)
            },
        )?;
        out[1..].to_vec()
    } else {
        f.for_loop(n, &st0, body)?
    };
    finish(f, Layout::PerRow, &st)
}

/// The per-row walk of a sliding window: each row walks its own window,
/// from the page its window starts in, at most a fixed number of chunks (the
/// window and a page, in chunks of `c`), so rows at different positions read
/// their windows and not the span between the lowest and the highest of them.
/// The walk stops after the last chunk any row still admits a key in: while
/// the context is shorter than the window, the chunks past every row's `hi`
/// hold no admitted key (each would leave the online softmax as it was), and
/// reading them cost Gemma-4's 1024-key windows about three times the keys a
/// batch of 400-token contexts has (v6e, 64 lanes: 15 of a 38 ms step).
#[allow(clippy::too_many_arguments)]
fn per_row_window(
    f: &mut Func,
    planes: &Planes,
    h: &Heads,
    rule: &Rule,
    rows: &Rows,
    lane: Val,
    walk: &PageWalk,
    c: i64,
    window: i64,
    scale: f64,
    bounded: bool,
) -> Built<Flashed> {
    let Planes::Paged { geom, .. } = *planes else {
        return bad("the per-row walk reads a paged pool");
    };
    let r = f.dims(rows.q)[0];
    let span = geom.span;
    let ps = geom.ps;
    let np = walk.np;
    // Each row's first page of its window.
    let lo = clamp_i(f, rows.lo, 0, span - 1)?;
    let p0 = with_i(f, lo, ps, Func::div)?;
    let base = with_i(f, p0, ps, Func::mul)?;
    let n = cdiv(window + ps, c);
    // Every row's window pages, `[r, n · np]`, read out of the dense table
    // by index (the same expression in every layer over this pool, so the
    // program computes it once).
    let pages = geom.pages;
    let j = f.iota(Elem::I32, &[r, n * np], 1);
    let p0b = f.broadcast(p0, &[r, n * np], &[0])?;
    let at = f.add(j, p0b)?;
    let at = clamp_i(f, at, 0, pages - 1)?;
    let lb = f.broadcast(lane, &[r, n * np], &[0])?;
    let lb = with_i(f, lb, pages, Func::mul)?;
    let at = f.add(lb, at)?;
    let at = f.reshape(at, &[r * n * np])?;
    let table = take(f, geom.pt, at)?;
    let table = f.reshape(table, &[r, n * np])?;
    let st0 = init(f, &[r, h.kvh, h.g], h.dv).to_vec();
    // Chunk `ci` (an i32 scalar) of every row's window.
    let chunk = |f: &mut Func, ci: Val, st: &[Val]| -> Built<Vec<Val>> {
        let off = with_i(f, ci, c, Func::mul)?;
        let ob = f.broadcast(off, &[r], &[])?;
        let start = f.add(base, ob)?;
        let io = f.iota(Elem::I32, &[r, c], 1);
        let sb = f.broadcast(start, &[r, c], &[0])?;
        let kp = f.add(io, sb)?;
        let kc = clamp_i(f, kp, 0, span - 1)?;
        let lbc = f.broadcast(lane, &[r, c], &[0])?;
        let x = with_i(f, lbc, span, Func::mul)?;
        let x = f.add(x, kc)?;
        let zero = scalar_i(f, 0);
        let at = with_i(f, ci, np, Func::mul)?;
        let page = f.dynamic_slice(table, &[zero, at], &[r, np])?;
        let page = f.reshape(page, &[r * np])?;
        let (k, v) = match fetch_pages(f, planes, h, page)? {
            Some(kv) => kv,
            None => return bad("the per-row window walk reads whole pages"),
        };
        let (s, v) = if heads_by_slice(h) {
            let k = f.reshape(k, &[r, c, h.kvh * h.d])?;
            let v = f.reshape(v, &[r, c, h.kvh * h.dv])?;
            (by_head(f, rows.q, k, 2)?, v)
        } else {
            let k = f.reshape(k, &[r, c, h.kvh, h.d])?;
            let v = f.reshape(v, &[r, c, h.kvh, h.dv])?;
            let s = f.dot_general_at(rows.q, k, &[0, 1], &[0, 2], &[3], &[3], Elem::F32, false)?;
            (s, v)
        };
        let lo = f.broadcast(rows.lo, &[r, c], &[0])?;
        let hi = f.broadcast(rows.hi, &[r, c], &[0])?;
        let ge = f.compare(Cmp::Ge, kp, lo)?;
        let lt = f.compare(Cmp::Lt, kp, hi)?;
        let range = f.and(ge, lt)?;
        let lg = logits(f, rule, h, rows, x, kp, None, range)?;
        step(f, Layout::PerRow, h, s, &lg, scale, v, st)
    };
    let st = if n == 1 {
        let zero = scalar_i(f, 0);
        chunk(f, zero, &st0)?
    } else if !bounded {
        // Every chunk of the window, unrolled, as the walk ran before its
        // bound (`Chunks::window_reach` off: the bit-identity check).
        let mut st = st0;
        for ci in 0..n {
            let at = scalar_i(f, ci);
            st = chunk(f, at, &st)?;
        }
        st
    } else {
        // The chunks any row admits a key in: row `i` reads keys up to its
        // `hi`, `cdiv(hi - base, c)` chunks from its window's first page.
        let reach = f.sub(rows.hi, base)?;
        let none = f.like_i(reach, 0);
        let reach = f.max(reach, none)?;
        let reach = with_i(f, reach, c - 1, Func::add)?;
        let reach = with_i(f, reach, c, Func::div)?;
        let bound = f.reduce(reach, &[0], Fold::Max)?;
        let bound = clamp_i(f, bound, 0, n)?;
        let zero = scalar_i(f, 0);
        let mut carried = vec![zero];
        carried.extend_from_slice(&st0);
        let out = f.while_loop(
            &carried,
            |f, a| f.compare(Cmp::Lt, a[0], bound),
            |f, a| {
                let next = with_i(f, a[0], 1, Func::add)?;
                let mut st = chunk(f, a[0], &a[1..])?;
                st.insert(0, next);
                Ok(st)
            },
        )?;
        out[1..].to_vec()
    };
    finish(f, Layout::PerRow, &st)
}

/// Row blocks against the flat key axis `0..keys`, each block walking only
/// the chunks its rows' `[lo, hi)` span.
pub(crate) fn blocked(
    f: &mut Func,
    planes: &Planes,
    h: &Heads,
    rule: &Rule,
    rows: &Rows,
    keys: i64,
    scale: f64,
    ch: Chunks,
) -> Built<Flashed> {
    let r = f.dims(rows.q)[0];
    let qh = h.qh().max(1);
    // A sliding window at most half a block of rows: blocks a window wide,
    // so a block's chunks cover its rows and the window behind them, not a
    // whole block's keys past it (gpt-oss's 128-key layers: 128-row blocks
    // over 256-key chunks, against 512 rows over 1024 keys).
    let narrow = rule
        .window
        .map(|w| round_up(w.max(1), 128))
        .filter(|&w| 2 * w <= ch.block_rows);
    let br = narrow.unwrap_or(ch.block_rows).min(round_up(r, 8));
    let nb = cdiv(r, br);
    let rp = nb * br;
    let rows_p = if rp > r {
        rows.map(f, &mut |f, v| pad_rows(f, v, rp - r))?
    } else {
        *rows
    };
    let width = (h.kvh * (h.d + h.dv)).max(1);
    let fit = pow2_floor((ch.budget / (br * qh)).min(ch.budget / width).max(8));
    let c = ch.block_keys.min(fit).min(round_up(keys.max(1), 8));
    let c = narrow.map_or(c, |w| c.min(2 * w));
    // Lanes narrower than a chunk: walk them a span at a time, so no chunk
    // straddles two lanes (the mask is then read as a window, below).
    let c = match rule.kp_span {
        Some(sp) if sp < c && sp % 8 == 0 => sp,
        _ => c,
    };
    let walk = PageWalk::of(f, planes, None, c)?;
    // The keys and values of the chunk at flat key `base`, `[c, kvh, d]`.
    let fetch_chunk = |f: &mut Func, base: Val| -> Built<(Val, Val)> {
        let paged = match walk {
            Some(w) => {
                let page = w.chunk(f, base)?;
                fetch_pages(f, planes, h, page)?
            }
            None => None,
        };
        match paged {
            Some(kv) => Ok(kv),
            None => {
                let io = f.iota(Elem::I32, &[c], 0);
                let b = f.splat(base, &[c])?;
                let x = f.add(io, b)?;
                fetch(f, planes, h, x)
            }
        }
    };
    // One chunk of the online softmax for the rows `rb` (a block of `br`).
    let attend_chunk = |f: &mut Func, rb: &Rows, base: Val, st: &[Val]| -> Built<Vec<Val>> {
        let (k, v) = fetch_chunk(f, base)?;
        let io = f.iota(Elem::I32, &[c], 0);
        let b = f.splat(base, &[c])?;
        let x = f.add(io, b)?;
        let xb = f.broadcast(x, &[br, c], &[1])?;
        let lo = f.broadcast(rb.lo, &[br, c], &[0])?;
        let hi = f.broadcast(rb.hi, &[br, c], &[0])?;
        let ge = f.compare(Cmp::Ge, xb, lo)?;
        let lt = f.compare(Cmp::Lt, xb, hi)?;
        let range = f.and(ge, lt)?;
        let (kp, kbase) = match rule.kp_span {
            // A chunk that never straddles two lanes' spans reads
            // positions `base mod span ..` of one lane: the mask is then
            // one window of its plane, not a gather per cell (rows of
            // other lanes are out of range anyway).
            Some(sp) if sp % c == 0 => {
                let kb = with_i(f, base, sp, Func::rem)?;
                let io = f.iota(Elem::I32, &[br, c], 1);
                let kbb = f.splat(kb, &[br, c])?;
                (f.add(io, kbb)?, Some(kb))
            }
            Some(sp) => (with_i(f, xb, sp, Func::rem)?, None),
            None => (xb, Some(base)),
        };
        let lg = logits(f, rule, h, rb, xb, kp, kbase, range)?;
        let s = f.dot_general_at(rb.q, k, &[1], &[1], &[3], &[2], Elem::F32, false)?;
        step(f, Layout::Blocked, h, s, &lg, scale, v, st)
    };
    let block = |f: &mut Func, rb: &Rows| -> Built<Flashed> {
        let has = f.compare(Cmp::Lt, rb.lo, rb.hi)?;
        let big = f.like_i(rb.lo, i64::from(i32::MAX));
        let lo = f.select(has, rb.lo, big)?;
        let klo = f.reduce(lo, &[0], Fold::Min)?;
        let none = f.like_i(rb.hi, 0);
        let hi = f.select(has, rb.hi, none)?;
        let khi = f.reduce(hi, &[0], Fold::Max)?;
        let c0 = with_i(f, klo, c, Func::div)?;
        let c1 = with_i(f, khi, c - 1, Func::add)?;
        let c1 = with_i(f, c1, c, Func::div)?;
        // Each row's chunk range `[lo / c, ⌈hi / c⌉)`: the walk steps to the
        // next chunk some row admits, skipping the gaps between the lanes
        // of a block (another lane's unused span, a window's past).
        let row_c0 = with_i(f, lo, c, Func::div)?;
        let row_c1 = with_i(f, hi, c - 1, Func::add)?;
        let row_c1 = with_i(f, row_c1, c, Func::div)?;
        let mut carried = vec![c0];
        carried.extend_from_slice(&init(f, &[h.kvh, br, h.g], h.dv));
        let out = f.while_loop(
            &carried,
            |f, a| f.compare(Cmp::Lt, a[0], c1),
            |f, a| {
                let ci = a[0];
                let base = with_i(f, ci, c, Func::mul)?;
                let mut st = attend_chunk(f, rb, base, &a[1..])?;
                let next = with_i(f, ci, 1, Func::add)?;
                let nb = f.splat(next, &[br])?;
                let cand = f.max(row_c0, nb)?;
                let open = f.compare(Cmp::Lt, cand, row_c1)?;
                let end = f.splat(c1, &[br])?;
                let cand = f.select(open, cand, end)?;
                let next = f.reduce(cand, &[0], Fold::Min)?;
                st.insert(0, next);
                Ok(st)
            },
        )?;
        finish(f, Layout::Blocked, &out[1..])
    };
    let whole = if nb == 1 {
        block(f, &rows_p)?
    } else if nb <= ch.unrolled && (narrow.is_some() || rule.inline) {
        // A few blocks run one after another in line, each on a static cut
        // of the rows, and join at the end: as a loop, each block's result
        // is written into a copy of the whole carried output (DeepSeek-V4's
        // window blocks, 14 of 128 rows a layer: 1.4 of a 56 ms v6e fire).
        let mut parts = Vec::with_capacity(nb as usize);
        for bi in 0..nb {
            let rb = rows_p.map(f, &mut |f, v| f.slice_axis(v, 0, bi * br, (bi + 1) * br))?;
            parts.push(block(f, &rb)?);
        }
        let join = |f: &mut Func, pick: fn(&Flashed) -> Val| -> Built<Val> {
            let vs: Vec<Val> = parts.iter().map(pick).collect();
            f.concat(&vs, 0)
        };
        Flashed {
            o: join(f, |x| x.o)?,
            m: join(f, |x| x.m)?,
            l: join(f, |x| x.l)?,
        }
    } else {
        let st0 = [
            f.const_f(Elem::F32, 0.0, &[rp, h.kvh, h.g, h.dv]),
            f.const_f(Elem::F32, 0.0, &[rp, h.kvh, h.g]),
            f.const_f(Elem::F32, 0.0, &[rp, h.kvh, h.g]),
        ];
        let out = f.for_loop(nb, &st0, |f, bi, st| {
            let start = with_i(f, bi, br, Func::mul)?;
            let rb = rows_p.map(f, &mut |f, v| rows_at(f, v, start, br))?;
            let fl = block(f, &rb)?;
            let zero = scalar_i(f, 0);
            let o = f.dynamic_update_slice(st[0], fl.o, &[start, zero, zero, zero])?;
            let m = f.dynamic_update_slice(st[1], fl.m, &[start, zero, zero])?;
            let l = f.dynamic_update_slice(st[2], fl.l, &[start, zero, zero])?;
            Ok(vec![o, m, l])
        })?;
        Flashed {
            o: out[0],
            m: out[1],
            l: out[2],
        }
    };
    if rp == r {
        return Ok(whole);
    }
    Ok(Flashed {
        o: f.slice_axis(whole.o, 0, 0, r)?,
        m: f.slice_axis(whole.m, 0, 0, r)?,
        l: f.slice_axis(whole.l, 0, 0, r)?,
    })
}

// ------------------------------------------------------------ paged entries

pub(crate) fn nonzero(op: &'static str, what: &str, v: u32) -> Result<u32, Error> {
    if v == 0 {
        return Err(refuse(op, format!("`{what}` is zero")));
    }
    Ok(v)
}

fn tables_agree<T: Stored>(
    op: &'static str,
    positions: T,
    request_of_token: T,
    mask: T,
    mask_enabled: T,
) -> Result<(), Error> {
    if positions.dtype() != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the fire's position table is {:?}; this plan carries i32 positions",
                positions.dtype()
            ),
        ));
    }
    if request_of_token.dtype() != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the fire's owning-request table is {:?}; this plan carries an i32 request per token",
                request_of_token.dtype()
            ),
        ));
    }
    for (what, t) in [("mask plane", mask), ("mask-enabled flags", mask_enabled)] {
        if !matches!(t.dtype(), Dtype::U8 | Dtype::Bool) {
            return Err(refuse(
                op,
                format!(
                    "the fire's {what} are {:?}; this plan carries u8",
                    t.dtype()
                ),
            ));
        }
    }
    if positions.elements() != request_of_token.elements() {
        return Err(refuse(
            op,
            format!(
                "the fire tables disagree: {} positions beside {} owning requests",
                positions.elements(),
                request_of_token.elements()
            ),
        ));
    }
    Ok(())
}

/// Validates the fire tables; the plan carries them into the attention.
pub fn plan_decode<T: Stored>(
    kv_len: T,
    positions: T,
    request_of_token: T,
    mask: T,
    mask_enabled: T,
    mask_stride: u32,
) -> Result<DecodePlan<T>, Error> {
    tables_agree(
        "attn.plan_decode",
        positions,
        request_of_token,
        mask,
        mask_enabled,
    )?;
    Ok(DecodePlan {
        kv_len,
        positions,
        request_of_token,
        mask,
        mask_enabled,
        mask_stride,
    })
}

pub fn plan_prefill<T: Stored>(
    kv_len: T,
    positions: T,
    request_of_token: T,
    mask: T,
    mask_enabled: T,
    mask_stride: u32,
) -> Result<PrefillPlan<T>, Error> {
    tables_agree(
        "attn.plan_prefill",
        positions,
        request_of_token,
        mask,
        mask_enabled,
    )?;
    Ok(PrefillPlan {
        kv_len,
        positions,
        request_of_token,
        mask,
        mask_enabled,
        mask_stride,
    })
}

/// The fire tables an attention reads, whichever plan carried them.
#[derive(Clone, Copy, Debug)]
pub struct Tables<T> {
    /// Each lane's keys once the fire lands: a wide row reads to here.
    pub kv_len: T,
    pub positions: T,
    pub request_of_token: T,
    pub mask: T,
    pub mask_enabled: T,
    pub mask_stride: u32,
}

impl<T: Copy> Tables<T> {
    pub(crate) const fn decode(p: &DecodePlan<T>) -> Self {
        Self {
            kv_len: p.kv_len,
            positions: p.positions,
            request_of_token: p.request_of_token,
            mask: p.mask,
            mask_enabled: p.mask_enabled,
            mask_stride: p.mask_stride,
        }
    }

    pub(crate) const fn prefill(p: &PrefillPlan<T>) -> Self {
        Self {
            kv_len: p.kv_len,
            positions: p.positions,
            request_of_token: p.request_of_token,
            mask: p.mask,
            mask_enabled: p.mask_enabled,
            mask_stride: p.mask_stride,
        }
    }

    pub(crate) fn with_mask(mut self, mask: T) -> Self {
        self.mask = mask;
        self
    }
}

pub(crate) fn window_extent(op: &'static str, window: Option<u32>) -> Result<i64, Error> {
    match window {
        None => Ok(0),
        Some(w) => Ok(i64::from(nonzero(op, "the sliding extent", w)?)),
    }
}

pub(crate) fn row_heads(op: &'static str, width: u32, head_dim: u32) -> Result<u32, Error> {
    nonzero(op, "the head width", head_dim)?;
    if width == 0 || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            op,
            format!("the {width}-wide query row does not divide by the head width {head_dim}"),
        ));
    }
    Ok(width / head_dim)
}

pub(crate) fn pool_heads(
    op: &'static str,
    pool: &KvPool<impl Stored>,
    head_dim: u32,
) -> Result<u32, Error> {
    nonzero(op, "the head width", head_dim)?;
    if pool.head_stride != u64::from(head_dim) {
        return Err(refuse(
            op,
            format!(
                "the head width {head_dim} is not the pool's head stride {}",
                pool.head_stride
            ),
        ));
    }
    if pool.seq_stride == 0 || !pool.seq_stride.is_multiple_of(pool.head_stride) {
        return Err(refuse(
            op,
            format!(
                "the pool's sequence stride {} is not a whole number of {head_dim}-wide kv heads",
                pool.seq_stride
            ),
        ));
    }
    u32::try_from(pool.seq_stride / pool.head_stride)
        .map_err(|_| refuse(op, "the pool's kv head count does not fit a u32"))
}

pub(crate) fn kv_heads_agree(
    op: &'static str,
    pool: &KvPool<impl Stored>,
    head_dim: u32,
    kv_heads: u32,
) -> Result<(), Error> {
    let spelled = pool_heads(op, pool, head_dim)?;
    if kv_heads != spelled {
        return Err(refuse(
            op,
            format!(
                "the stated kv head count {kv_heads} is not the {spelled} the pool's strides spell"
            ),
        ));
    }
    Ok(())
}

/// Refuses a pool this backend cannot page through.
pub(crate) fn pool_paging(op: &'static str, pool: &KvPool<impl Stored>) -> Result<(), Error> {
    if pool.page_size <= 0 {
        return Err(refuse(op, "the kv page size is zero"));
    }
    nonzero(
        op,
        "the pool's per-lane page bound (max_pages)",
        pool.max_pages,
    )?;
    if pool.page_indptr.elements() < 2 {
        return Err(refuse(op, "the page CSR names no lane"));
    }
    if pool.page_indices.elements() == 0 {
        return Err(refuse(op, "the page CSR holds no page"));
    }
    for t in [pool.page_indptr, pool.page_indices] {
        if !matches!(t.dtype(), Dtype::I32 | Dtype::U32) {
            return Err(refuse(
                op,
                format!("a page table is {:?}; it is i32", t.dtype()),
            ));
        }
    }
    Ok(())
}

/// Reads the pool's paging into a dense page table.
pub(crate) fn read_geometry(f: &mut Func, pool: &KvPool<Operand>) -> Result<Geom, Error> {
    let indptr = flat_i32(f, pool.page_indptr.val)?;
    let indices = flat_i32(f, pool.page_indices.val)?;
    Ok(geometry(
        f,
        indptr,
        indices,
        i64::from(pool.page_size),
        i64::from(pool.max_pages),
    )?)
}

/// A per-row i32 table cut to the fire's `r` rows.
pub(crate) fn read_rows_i32(
    f: &mut Func,
    op: &'static str,
    t: Operand,
    r: u32,
) -> Result<Val, Error> {
    if t.elements() < u64::from(r) {
        return Err(refuse(
            op,
            format!(
                "a per-row table holds {} entries for {r} rows",
                t.elements()
            ),
        ));
    }
    let v = flat_i32(f, t.val)?;
    Ok(head(f, v, i64::from(r))?)
}

/// How a paged attention walks its keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Walk {
    /// Each row gathers its own lane's keys.
    PerRow,
    /// Row blocks over the flat key axis.
    Blocked,
    /// Per-row when rows are few per lane (at most two), blocked otherwise.
    Auto,
}

/// One paged attention call, all semantics stated: a description over
/// handles (`T`) and landings (`L`), read by [`Paged::try_map`] into the
/// operands [`attend`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Paged<T, L = T> {
    pub op: &'static str,
    pub q: T,
    pub tables: Tables<T>,
    /// Read the custom mask (rel reads none).
    pub masked: bool,
    pub window: Option<u32>,
    pub causal: bool,
    /// The keys past its own a row that is not causal reads (`None`: every
    /// one its lane holds).
    pub ahead: Option<u32>,
    /// Each row's first key, where that lies past its window's (`[rows]` i32).
    pub floor: Option<T>,
    /// Each row's last key outright, behind its own or past it, -1 its own
    /// (`[rows]` i32), for a causal call.
    pub ceiling: Option<T>,
    pub head_dim: u32,
    pub sm_scale: f32,
    pub o: L,
    pub lse: Option<L>,
    pub(crate) walk: Walk,
    /// `(selection [rows, top_k] i32 block ids, ratio, per_head)`; with
    /// `per_head`, one run of `top_k / kv_heads` ids per kv head.
    pub selection: Option<(T, u32, bool)>,
    /// `(bias [rows, qh · extent] f32, extent, log_floor, log_alpha)`.
    pub rel: Option<(T, u32, u32, f32)>,
}

impl<T, L> Paged<T, L> {
    /// The call, its rows reading past their own keys: `ahead` of them, or
    /// each from its `floor` to its `ceiling` (see the fields).
    pub fn reading(mut self, ahead: Option<u32>, floor: Option<T>, ceiling: Option<T>) -> Self {
        self.ahead = ahead;
        self.floor = floor;
        self.ceiling = ceiling;
        self
    }
}

impl<T: Stored> Paged<T> {
    /// The call and its pool with every plane [`attend`] consumes read by
    /// `read`, in the order it consumes them: the page tables, the row
    /// tables (the mask's only when masked), the query, the key and value
    /// planes, the relative bias, the selection, the lanes' lengths where a
    /// row reads past its own key, the floors, the ceilings. A plane not read keeps its
    /// shape over the query's value, which [`attend`] never reads.
    pub fn try_map<O: Copy, E>(
        self,
        pool: &KvPool<T>,
        mut read: impl FnMut(T) -> Result<O, E>,
    ) -> Result<(Paged<O, Landing>, KvPool<O>), E> {
        let page_indptr = read(pool.page_indptr)?;
        let page_indices = read(pool.page_indices)?;
        let positions = read(self.tables.positions)?;
        let request_of_token = read(self.tables.request_of_token)?;
        let masks = if self.masked {
            let enabled = read(self.tables.mask_enabled)?;
            Some((read(self.tables.mask)?, enabled))
        } else {
            None
        };
        let q = read(self.q)?;
        let keys = read(pool.keys)?;
        let values = read(pool.values)?;
        let rel = match self.rel {
            Some((b, e, fl, a)) => Some((read(b)?, e, fl, a)),
            None => None,
        };
        let selection = match self.selection {
            Some((s, ratio, per_head)) => Some((read(s)?, ratio, per_head)),
            None => None,
        };
        let (mask, mask_enabled) = masks.unwrap_or((positions, positions));
        let kv_len = if !self.causal || self.ceiling.is_some() {
            read(self.tables.kv_len)?
        } else {
            positions
        };
        let floor = self.floor.map(&mut read).transpose()?;
        let ceiling = self.ceiling.map(&mut read).transpose()?;
        Ok((
            Paged {
                op: self.op,
                q,
                tables: Tables {
                    kv_len,
                    positions,
                    request_of_token,
                    mask,
                    mask_enabled,
                    mask_stride: self.tables.mask_stride,
                },
                masked: self.masked,
                window: self.window,
                causal: self.causal,
                ahead: self.ahead,
                floor,
                ceiling,
                head_dim: self.head_dim,
                sm_scale: self.sm_scale,
                o: self.o.shape(),
                lse: self.lse.map(Stored::shape),
                walk: self.walk,
                selection,
                rel,
            },
            KvPool {
                keys,
                values,
                page_indices,
                page_indptr,
                page_size: pool.page_size,
                max_pages: pool.max_pages,
                seq_stride: pool.seq_stride,
                head_stride: pool.head_stride,
                keys_map: pool.keys_map,
                values_map: pool.values_map,
            },
        ))
    }
}

/// The attention a [`Paged`] call states, its operands read: `(o, lse)`, the
/// log-sum-exp when the call lands one.
pub fn attend(
    f: &mut Func,
    call: Paged<Operand, Landing>,
    pool: KvPool<Operand>,
    tuning: Tuning,
) -> Result<(Val, Option<Val>), Error> {
    attend_fresh(f, call, pool, tuning, None)
}

/// [`attend`], given what this fire appended to the pool: a blocked prefill
/// then reads its own keys through the flash kernel where it can
/// (`super::flash`).
pub fn attend_fresh(
    f: &mut Func,
    call: Paged<Operand, Landing>,
    pool: KvPool<Operand>,
    tuning: Tuning,
    fresh: Option<super::flash::Appended>,
) -> Result<(Val, Option<Val>), Error> {
    let pool = &pool;
    let op = call.op;
    expect(op, call.q, &[Dtype::Bf16])?;
    expect(op, pool.keys, &[Dtype::Bf16])?;
    expect(op, pool.values, &[Dtype::Bf16])?;
    pool_paging(op, pool)?;
    let kv_heads = pool_heads(op, pool, call.head_dim)?;
    let q_heads = row_heads(op, call.q.width, call.head_dim)?;
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(refuse(
            op,
            format!(
                "{q_heads} query heads are not a whole number of the pool's {kv_heads} kv heads"
            ),
        ));
    }
    let width = kv_heads * call.head_dim;
    let pitch = crate::store::layout::kv_pitch(width, pool.keys.dtype);
    let laid = |w: u32| w == width || w == pitch;
    if !laid(pool.keys.width) || !laid(pool.values.width) {
        return Err(refuse(
            op,
            format!(
                "the pool planes are {} and {} wide; {kv_heads} kv heads of {} want {width} \
                 (laid at {pitch})",
                pool.keys.width, pool.values.width, call.head_dim
            ),
        ));
    }
    let rows = nonzero(op, "rows", call.q.rows)?;
    if call.o.rows != rows || call.o.width != call.q.width {
        return Err(refuse(
            op,
            "the answer is not one row per query row, as wide as the query",
        ));
    }
    if let Some(lse) = call.lse
        && (lse.dtype != Dtype::F32 || lse.rows != rows || lse.width != q_heads)
    {
        return Err(refuse(
            op,
            "the log-sum-exp plane is one f32 per head per row",
        ));
    }
    let window = window_extent(op, call.window)?;
    let t = call.tables;
    if call.masked {
        if !matches!(t.mask.dtype, Dtype::U8 | Dtype::Bool) {
            return Err(refuse(
                op,
                format!("the mask is {:?}; a mask plane is u8", t.mask.dtype),
            ));
        }
        if t.mask.rows < rows || t.mask_stride > t.mask.width {
            return Err(refuse(
                op,
                format!(
                    "the mask plane is {}x{}; this fire reads {rows} rows of {} columns",
                    t.mask.rows, t.mask.width, t.mask_stride
                ),
            ));
        }
    }
    if call.ahead.is_some() && call.causal || call.ceiling.is_some() && !call.causal {
        return Err(refuse(
            op,
            "a causal row states its last key by a ceiling, any other by the keys ahead of it",
        ));
    }
    if (call.ahead.is_some() || call.floor.is_some() || call.ceiling.is_some())
        && (call.selection.is_some() || call.rel.is_some())
    {
        return Err(refuse(
            op,
            "a row of a first or last key of its own reads a selection of keys, or a relative bias",
        ));
    }
    if let Some((sel, ratio, per_head)) = call.selection {
        if call.window.is_some() {
            return Err(refuse(
                op,
                "a selection and a sliding window both answer which keys a row reads",
            ));
        }
        nonzero(op, "the block width this reader expands", ratio)?;
        nonzero(op, "the selection budget", sel.width)?;
        if sel.dtype != Dtype::I32 || sel.rows < rows {
            return Err(refuse(
                op,
                "the selection is one i32 block-id row per query row",
            ));
        }
        if per_head && (!sel.width.is_multiple_of(kv_heads) || call.rel.is_some()) {
            return Err(refuse(
                op,
                format!(
                    "a {}-wide selection is not one run per each of {kv_heads} kv heads, \
                     or a relative bias rides it",
                    sel.width
                ),
            ));
        }
    }
    if let Some((bias, extent, _, _)) = call.rel {
        nonzero(op, "the relative extent", extent)?;
        // A bias's place is `(row · q_heads + head) · extent + distance`, an i32.
        if u64::from(rows) * u64::from(q_heads) * u64::from(extent) > i32::MAX as u64 {
            return Err(refuse(
                op,
                format!(
                    "{rows} rows of {q_heads} heads x {extent} relative biases pass the 2^31 \
                     a fire indexes"
                ),
            ));
        }
        if bias.dtype != Dtype::F32
            || bias.rows < rows
            || u64::from(bias.width) != u64::from(q_heads) * u64::from(extent)
        {
            return Err(refuse(
                op,
                format!(
                    "the relative-bias table is [{}, {}]; this fire wants [{rows}, {q_heads} x {extent}]",
                    bias.rows, bias.width
                ),
            ));
        }
    }
    let heads = Heads {
        kvh: i64::from(kv_heads),
        g: i64::from(q_heads / kv_heads),
        d: i64::from(call.head_dim),
        dv: i64::from(call.head_dim),
    };
    let r = i64::from(rows);
    let geom = read_geometry(f, pool)?;
    let walk = match call.walk {
        _ if call.selection.is_some() => Walk::PerRow,
        Walk::Auto if r <= tuning.attn_per_row_max * geom.lanes => Walk::PerRow,
        Walk::Auto => Walk::Blocked,
        w => w,
    };
    let qpos = read_rows_i32(f, op, t.positions, rows)?;
    let req = read_rows_i32(f, op, t.request_of_token, rows)?;
    let enabled = if call.masked {
        Some(read_rows_i32(f, op, t.mask_enabled, rows)?)
    } else {
        None
    };
    let mask = if call.masked {
        // A cell's place is `row · pitch + key`, an i32.
        let pitch = f.dims(t.mask.val)[1];
        if r * pitch > i64::from(i32::MAX) {
            return Err(refuse(
                op,
                format!("{r} rows of a {pitch}-key mask plane pass the 2^31 cells a fire indexes"),
            ));
        }
        Some(f.slice_axis(t.mask.val, 0, 0, r)?)
    } else {
        None
    };
    let q = call.q.val;
    let keys = pool.keys.val;
    let values = pool.values.val;
    let q4 = f.reshape(q, &[r, heads.kvh, heads.g, heads.d])?;
    let lane = geom.lane_of(f, req)?;
    let cap = geom.capacity(f, lane)?;
    // Window start.
    let lo = if window > 0 {
        let past = cmp_i(f, Cmp::Ge, qpos, window)?;
        let s = with_i(f, qpos, window - 1, Func::sub)?;
        let z = f.like_i(qpos, 0);
        f.select(past, s, z)?
    } else {
        f.like_i(qpos, 0)
    };
    let lo = match call.floor {
        Some(first) => {
            let first = read_rows_i32(f, op, first, rows)?;
            f.max(lo, first)?
        }
        None => lo,
    };
    // Causal end (exclusive); a non-causal row reads every key its lane
    // holds once the fire lands (the plan's `kv_len`), or `ahead` of them
    // past its own, and a causal one with a ceiling to that, neither past
    // what its lane holds: the rows behind those are another's. A causal row whose
    // mask flag is 2 (a wide lane's stated mask) reads to the lane's
    // capacity, its plane bounding it at the lane's keys.
    let upto = with_i(f, qpos, 1, Func::add)?;
    let causal_hi = f.min(upto, cap)?;
    let held = if !call.causal || call.ceiling.is_some() {
        let kv = flat_i32(f, t.kv_len.val)?;
        let kv = take(f, kv, lane)?;
        Some(f.min(kv, cap)?)
    } else {
        None
    };
    let own_hi = match (held, call.ceiling, call.ahead) {
        (Some(held), Some(last), _) => {
            let last = read_rows_i32(f, op, last, rows)?;
            let stated = cmp_i(f, Cmp::Ge, last, 0)?;
            let last = f.select(stated, last, qpos)?;
            let end = with_i(f, last, 1, Func::add)?;
            f.min(end, held)?
        }
        (Some(held), None, Some(ahead)) => {
            // (no lane is longer than its pages: a longer reach is theirs)
            let end = with_i(f, upto, i64::from(ahead).min(geom.span), Func::add)?;
            f.min(end, held)?
        }
        (Some(held), None, None) => held,
        (None, ..) => causal_hi,
    };
    let hi = match enabled.filter(|_| call.causal) {
        Some(en) => {
            let wide = cmp_i(f, Cmp::Eq, en, 2)?;
            f.select(wide, cap, own_hi)?
        }
        None => own_hi,
    };
    let hi = f.max(hi, lo)?;
    let mut rule = Rule {
        bound: i64::from(t.mask_stride),
        // the keys one row admits, where its call bounds them on both sides
        window: match (call.causal, call.ahead) {
            _ if window == 0 || call.ceiling.is_some() => None,
            (true, _) => Some(window),
            (false, Some(ahead)) => Some(window + i64::from(ahead)),
            (false, None) => None,
        },
        ..Rule::default()
    };
    let planes = Planes::Paged {
        keys,
        values,
        geom,
        latent: false,
        keys_map: pool.keys_map,
        values_map: pool.values_map,
    };
    let (lo_w, hi_w) = if walk == Walk::Blocked {
        let base = with_i(f, lane, geom.span, Func::mul)?;
        rule.kp_span = Some(geom.span);
        (f.add(base, lo)?, f.add(base, hi)?)
    } else {
        (lo, hi)
    };
    let mut rs = Rows::new(q4, lo_w, hi_w);
    rs.lane = Some(lane);
    if call.masked {
        rs.enabled = enabled;
        rs.mask = mask;
    }
    let rel_plane = match call.rel {
        Some((bias, extent, floor, alpha)) => {
            rule.rel = Some((i64::from(extent), floor, alpha));
            rs.qpos = Some(qpos);
            Some(bias)
        }
        None => None,
    };
    let selection = call.selection;
    if let Some(bias) = rel_plane {
        rs.rel = Some(f.slice_axis(bias.val, 0, 0, r)?);
    }
    let sel = match selection {
        Some((sel, ratio, per_head)) => {
            let s = f.slice_axis(sel.val, 0, 0, r)?;
            Some((f.convert(s, Elem::I32), i64::from(ratio), per_head))
        }
        None => None,
    };
    let ch = tuning.chunks;
    let scale = f64::from(call.sm_scale);
    let flashed = match (walk, sel) {
        (_, Some((sel, ratio, true))) => {
            // Each kv head walks its own run over its own key and value
            // columns, its query heads beside it.
            let run = f.dims(sel)[1] / heads.kvh;
            let one = Heads { kvh: 1, ..heads };
            let mut parts = Vec::new();
            for j in 0..heads.kvh {
                let s = f.slice_axis(sel, 1, j * run, (j + 1) * run)?;
                let table = selected_positions(f, s, qpos, ratio)?;
                let head = Planes::Paged {
                    keys: f.slice_axis(keys, 1, j * heads.d, (j + 1) * heads.d)?,
                    values: f.slice_axis(values, 1, j * heads.dv, (j + 1) * heads.dv)?,
                    geom,
                    latent: false,
                    keys_map: pool.keys_map,
                    values_map: pool.values_map,
                };
                let mut rj = rs;
                rj.q = f.slice_axis(q4, 1, j, j + 1)?;
                parts.push(per_row(
                    f,
                    &head,
                    &one,
                    &rule,
                    &rj,
                    KeyList::Table(table),
                    scale,
                    ch,
                )?);
            }
            let cat = |f: &mut Func, v: Vec<Val>| f.concat(&v, 1);
            Flashed {
                o: cat(f, parts.iter().map(|p| p.o).collect())?,
                m: cat(f, parts.iter().map(|p| p.m).collect())?,
                l: cat(f, parts.iter().map(|p| p.l).collect())?,
            }
        }
        (_, Some((sel, ratio, false))) => {
            let table = selected_positions(f, sel, qpos, ratio)?;
            per_row(
                f,
                &planes,
                &heads,
                &rule,
                &rs,
                KeyList::Table(table),
                scale,
                ch,
            )?
        }
        (Walk::Blocked, None) => {
            let walk = |f: &mut Func| {
                blocked(
                    f,
                    &planes,
                    &heads,
                    &rule,
                    &rs,
                    geom.lanes * geom.span,
                    scale,
                    ch,
                )
            };
            let cap_v = tuning.vmem_cap();
            // Rows with no relative bias read their [lo, hi) and nothing but
            // their scaled scores (causal, or wide to the lane's keys); a
            // fire of decodes beside a prompt (a few rows a lane) walks as
            // it did.
            let plain = rule.rel.is_none()
                && call.o.dtype == Dtype::Bf16
                && r >= 4 * geom.lanes;
            // The flash read keeps the table's pages (the fresh rows are
            // told by them) and reads each plane's older pages by its map.
            let narrow = tuning.chunks.flash_narrow_rows;
            match fresh.filter(|a| {
                plain && super::flash::fits(f, a, r, &heads, cap_v, narrow, (keys, values), geom.ps)
            }) {
                Some(a) => super::flash::attend(
                    f,
                    &a,
                    &heads,
                    &geom,
                    i64::from(pool.keys.rows),
                    (keys, values),
                    q4,
                    lane,
                    qpos,
                    lo,
                    hi,
                    cap,
                    enabled.zip(mask).map(|(en, m)| (en, m, rule.bound)),
                    scale,
                    cap_v,
                    narrow,
                    [pool.keys_map, pool.values_map],
                )?,
                None => walk(f)?,
            }
        }
        (Walk::PerRow, None)
            // A decode reads its rows' pages through the page-copy kernel
            // wherever it holds them, at any row count (v6e, a 0.6B dense decoder, against
            // the per-row walk: c1 +3.7%, c8 +8.4%, c16 +16.7%, c32 +13.1%,
            // c64 level, a masked beam-4 step 2.353 -> 2.162 ms); the walk
            // reads what it cannot hold.
            // (narrow kv heads read so little a row that the kernel's
            // per-row work costs more than the walk's reads: v6e,
            // c256 over one 256-wide kv head, 13.8k -> 9.2k tok/s)
            if heads.kvh * heads.d >= 1024
                && rule.rel.is_none()
                && rule.rbias.is_none()
                && rule.bits.is_none()
                && !matches!(planes, Planes::Paged { latent: true, .. })
                && f.elem(keys) == Elem::Bf16
                && f.elem(values) == Elem::Bf16
                // planes of their own, or both planes of the pool (read by
                // the kernel straight out of it)
                && (!f.is_view(keys) && !f.is_view(values)
                    || f.view_parts(keys).map(|v| v.0) == f.view_parts(values).map(|v| v.0)
                        // pages in the row-pair order (rows of whole pairs)
                        && f.view_order(keys).is_some()
                        && f.view_order(keys) == f.view_order(values))
                && super::pages::fits(geom.span, &heads, tuning.vmem_cap()) =>
        {
            // A decode's rows copy their own pages; a row under a custom
            // mask copies its mask's columns beside them (no run-time
            // choice).
            let vmem = tuning.vmem_cap();
            // each plane's pages by its own map, in the kernel's copies
            let maps = [pool.keys_map, pool.values_map];
            let mask = rs.enabled.zip(rs.mask).map(|(en, m)| (en, m, rule.bound));
            super::pages::attend(
                f, rs.q, keys, values, geom.pt, lane, rs.lo, rs.hi, geom.pages, geom.ps, &heads,
                scale, vmem, maps, mask,
            )?
        }
        _ => per_row(f, &planes, &heads, &rule, &rs, KeyList::Range, scale, ch)?,
    };
    let lse = match call.lse {
        Some(_) => Some(flashed.lse2(f)?),
        None => None,
    };
    Ok((flashed.o, lse))
}

/// A decode over a fire's readout rows (`call.q`'s rows, at the fire rows
/// `rows` names), each attending as the token it reads out, its position
/// and lane in `call.tables`. Its keys from this fire are the rows the fire
/// appended (`fresh`, one a fire row: `cache_rows` and `request_of_token`
/// are the fire's), its lane's run up to itself, read by one blocked walk
/// over that rectangle; its lane's older keys each row copies page by page
/// (`flash::readouts`), not a gather of every row's pages (a prompt's 32
/// padded lanes read 1024 pages a layer). A fire without `fresh` walks.
#[allow(clippy::too_many_arguments)]
pub fn attend_readouts(
    f: &mut Func,
    call: Paged<Operand, Landing>,
    pool: KvPool<Operand>,
    tuning: Tuning,
    fresh: Option<super::flash::Appended>,
    rows: Operand,
    cache_rows: Operand,
    request_of_token: Operand,
) -> Result<Val, Error> {
    const OP: &str = "attn.decode";
    let walk = move |f: &mut Func| attend_fresh(f, call, pool, tuning, None).map(|(o, _)| o);
    // A fire of a row a lane (decodes) holds no prompt: its lanes' keys are
    // older than it.
    let Some(ap) = fresh.filter(|_| {
        call.rel.is_none()
            && call.selection.is_none()
            && call.lse.is_none()
            && call.causal
            && cache_rows.rows > call.q.rows
    }) else {
        return walk(f);
    };
    let kv_heads = pool_heads(OP, &pool, call.head_dim)?;
    let q_heads = row_heads(OP, call.q.width, call.head_dim)?;
    let n = i64::from(cache_rows.rows);
    let width = i64::from(kv_heads * call.head_dim);
    if f.dims(ap.k) != [n, width]
        || f.dims(ap.v) != [n, width]
        || request_of_token.rows != cache_rows.rows
    {
        return walk(f);
    }
    let r = call.q.rows;
    let heads = Heads {
        kvh: i64::from(kv_heads),
        g: i64::from(q_heads / kv_heads),
        d: i64::from(call.head_dim),
        dv: i64::from(call.head_dim),
    };
    let window = window_extent(OP, call.window)?;
    let geom = read_geometry(f, &pool)?;
    let at = read_rows_i32(f, OP, rows, r)?;
    let at = clamp_i(f, at, 0, n - 1)?;
    let qpos = read_rows_i32(f, OP, cache_rows, cache_rows.rows)?;
    let req = read_rows_i32(f, OP, request_of_token, request_of_token.rows)?;
    let lane = geom.lane_of(f, req)?;
    let q4 = f.reshape(call.q.val, &[i64::from(r), heads.kvh, heads.g, heads.d])?;
    // each readout row's custom mask, where the call carries one
    let mask = if call.masked {
        let t = call.tables;
        if !matches!(t.mask.dtype, Dtype::U8 | Dtype::Bool)
            || t.mask.rows < r
            || t.mask_stride > t.mask.width
        {
            // the walk refuses it by name
            return walk(f);
        }
        let en = read_rows_i32(f, OP, t.mask_enabled, r)?;
        let plane = f.slice_axis(t.mask.val, 0, 0, i64::from(r))?;
        Some((en, plane, i64::from(t.mask_stride)))
    } else {
        None
    };
    Ok(super::flash::readouts(
        f,
        &ap,
        &heads,
        &geom,
        i64::from(pool.keys.rows),
        (pool.keys.val, pool.values.val),
        q4,
        at,
        lane,
        qpos,
        window,
        f64::from(call.sm_scale),
        tuning.chunks,
        tuning.vmem_cap(),
        [pool.keys_map, pool.values_map],
        mask,
    )?)
}

/// The key positions a block selection names, per row: the named blocks
/// (`ratio` cells each; ids outside `[0, (q_pos+1)/ratio)` skipped as `-1`),
/// then the open block the selection cannot name.
fn selected_positions(f: &mut Func, sel: Val, qpos: Val, ratio: i64) -> Built<Val> {
    let d = f.dims(sel).to_vec();
    let (r, top_k) = (d[0], d[1]);
    let n = top_k * ratio + ratio - 1;
    let sel = f.broadcast(sel, &[r, top_k, ratio], &[0, 1])?;
    let sel = f.reshape(sel, &[r, top_k * ratio])?;
    let neg = f.const_i(Elem::I32, -1, &[]);
    let sel = f.pad(sel, neg, &[0, 0], &[0, ratio - 1], &[0, 0])?;
    let upto = with_i(f, qpos, 1, Func::add)?;
    let nblocks = with_i(f, upto, ratio, Func::div)?;
    let tk = f.like_i(nblocks, top_k);
    let blocks = f.min(tk, nblocks)?;
    let sel_end = with_i(f, blocks, ratio, Func::mul)?;
    let dims = [r, n];
    let nb = f.broadcast(nblocks, &dims, &[0])?;
    let se = f.broadcast(sel_end, &dims, &[0])?;
    let idx = f.iota(Elem::I32, &dims, 1);
    let within = with_i(f, idx, ratio, Func::rem)?;
    let ge = cmp_i(f, Cmp::Ge, sel, 0)?;
    let lt = f.compare(Cmp::Lt, sel, nb)?;
    let named = f.and(ge, lt)?;
    let kp = with_i(f, sel, ratio, Func::mul)?;
    let kp = f.add(kp, within)?;
    let skip = f.like_i(kp, -1);
    let kp_sel = f.select(named, kp, skip)?;
    let tail = with_i(f, nb, ratio, Func::mul)?;
    let past = f.sub(idx, se)?;
    let tail = f.add(tail, past)?;
    let in_sel = f.compare(Cmp::Lt, idx, se)?;
    f.select(in_sel, kp_sel, tail)
}

fn plain<T>(
    op: &'static str,
    q: T,
    tables: Tables<T>,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: T,
    lse: Option<T>,
    walk: Walk,
) -> Paged<T> {
    Paged {
        op,
        q,
        tables,
        masked: true,
        window,
        causal: true,
        ahead: None,
        floor: None,
        ceiling: None,
        head_dim,
        sm_scale,
        o,
        lse,
        walk,
        selection: None,
        rel: None,
    }
}

pub fn decode<T: Stored>(
    q: T,
    plan: &DecodePlan<T>,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: T,
) -> Result<Paged<T>, Error> {
    let call = plain(
        "attn.decode",
        q,
        Tables::decode(plan),
        window,
        head_dim,
        sm_scale,
        o,
        None,
        Walk::PerRow,
    );
    Ok(call)
}

pub fn decode_lse<T: Stored>(
    q: T,
    plan: &DecodePlan<T>,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: T,
    lse: T,
) -> Result<Paged<T>, Error> {
    let call = plain(
        "attn.decode",
        q,
        Tables::decode(plan),
        window,
        head_dim,
        sm_scale,
        o,
        Some(lse),
        Walk::PerRow,
    );
    Ok(call)
}

/// DeepSeek's window over a shared key/value plane (`attn.window_sink`,
/// before its sinks fold in): each row reads the `window` positions of its
/// request's keys that end at `positions` (not necessarily its own row's),
/// its `lse` landed for the sinks.
pub fn window_sink<T: Stored>(
    q: T,
    positions: T,
    request_of_token: T,
    window: u32,
    head_dim: u32,
    sm_scale: f32,
    o: T,
    lse: T,
) -> Result<Paged<T>, Error> {
    let tables = Tables {
        kv_len: positions,
        positions,
        request_of_token,
        mask: positions,
        mask_enabled: positions,
        mask_stride: 0,
    };
    let mut call = plain(
        "attn.window_sink",
        q,
        tables,
        Some(window),
        head_dim,
        sm_scale,
        o,
        Some(lse),
        Walk::PerRow,
    );
    call.masked = false;
    Ok(call)
}

pub fn prefill<T: Stored>(
    q: RaggedTensor<T>,
    plan: &PrefillPlan<T>,
    pool: &KvPool<T>,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: T,
) -> Result<Paged<T>, Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    let call = plain(
        OP,
        q.data,
        Tables::prefill(plan),
        window,
        head_dim,
        sm_scale,
        o,
        None,
        Walk::Auto,
    );
    Ok(call)
}

pub fn prefill_lse<T: Stored>(
    q: RaggedTensor<T>,
    plan: &PrefillPlan<T>,
    pool: &KvPool<T>,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    o: T,
    lse: T,
) -> Result<Paged<T>, Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    let call = plain(
        OP,
        q.data,
        Tables::prefill(plan),
        window,
        head_dim,
        sm_scale,
        o,
        Some(lse),
        Walk::Auto,
    );
    Ok(call)
}

/// A prefill whose custom mask is `mask` rather than the plan's (the plan's
/// per-row enable flags still gate it). Causal; see
/// [`super::arbiter::masked`] for the non-causal form.
pub fn masked<T: Stored>(
    q: RaggedTensor<T>,
    plan: &PrefillPlan<T>,
    mask: T,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    o: T,
) -> Result<Paged<T>, Error> {
    let tables = Tables::prefill(plan).with_mask(mask);
    let call = plain(
        "attn.prefill",
        q.data,
        tables,
        window,
        head_dim,
        sm_scale,
        o,
        None,
        Walk::Auto,
    );
    Ok(call)
}

/// Selected-block decode (DeepSeek sparse attention): `selection` names
/// `ratio`-wide key blocks per row (with `per_head`, a run per kv head).
pub fn decode_selected<T: Stored>(
    q: T,
    plan: &DecodePlan<T>,
    selection: T,
    window: Option<u32>,
    head_dim: u32,
    sm_scale: f32,
    ratio: u32,
    per_head: bool,
    o: T,
) -> Result<Paged<T>, Error> {
    let mut call = plain(
        "attn.decode",
        q,
        Tables::decode(plan),
        window,
        head_dim,
        sm_scale,
        o,
        None,
        Walk::PerRow,
    );
    call.selection = Some((selection, ratio, per_head));
    Ok(call)
}

pub fn prefill_selected<T: Stored>(
    q: RaggedTensor<T>,
    plan: &PrefillPlan<T>,
    selection: T,
    pool: &KvPool<T>,
    window: Option<u32>,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    ratio: u32,
    per_head: bool,
    o: T,
) -> Result<Paged<T>, Error> {
    const OP: &str = "attn.prefill";
    kv_heads_agree(OP, pool, head_dim, kv_heads)?;
    let mut call = plain(
        OP,
        q.data,
        Tables::prefill(plan),
        window,
        head_dim,
        sm_scale,
        o,
        None,
        Walk::PerRow,
    );
    call.selection = Some((selection, ratio, per_head));
    Ok(call)
}

/// Folds a per-head attention sink into an lse-carrying reading: the new
/// `o = o · σ(lse · ln 2 − sink[h])` where the lse is finite.
pub fn sink(
    f: &mut Func,
    o: Operand,
    lse: Operand,
    sink: Operand,
    head_dim: u32,
) -> Result<Val, Error> {
    const OP: &str = "attn.sink";
    expect(OP, o, &[Dtype::Bf16])?;
    let heads = row_heads(OP, o.width, head_dim)?;
    if lse.dtype != Dtype::F32 || lse.rows != o.rows || lse.width != heads {
        return Err(refuse(
            OP,
            "the log-sum-exp plane is one f32 per head per row",
        ));
    }
    if sink.elements() < u64::from(heads) {
        return Err(refuse(OP, "the sink bank is not one value per head"));
    }
    let (r, h, d) = (i64::from(o.rows), i64::from(heads), i64::from(head_dim));
    let ov = o.f32(f);
    let lv = lse.f32(f);
    let sv = sink.f32(f);
    let n = f.ty(sv).elements();
    let sv = f.reshape(sv, &[n])?;
    let sv = f.slice(sv, &[0], &[h], &[1])?;
    let sv = f.broadcast(sv, &[r, h], &[1])?;
    let x = f.scale(lv, std::f64::consts::LN_2)?;
    let x = f.sub(x, sv)?;
    let s = f.sigmoid(x);
    let fin = f.is_finite(lv);
    let one = f.like_f(s, 1.0);
    let s = f.select(fin, s, one)?;
    let s = f.broadcast(s, &[r, h, d], &[0, 1])?;
    let ov = f.reshape(ov, &[r, h, d])?;
    let y = f.mul(ov, s)?;
    Ok(y)
}

/// `cap · tanh(x / cap)`, the new `x`.
pub fn logit_softcap(f: &mut Func, x: Operand, cap: f32) -> Result<Val, Error> {
    const OP: &str = "elemwise.softcap";
    expect(OP, x, &[Dtype::Bf16, Dtype::F32])?;
    if cap == 0.0 {
        return Err(refuse(OP, "the cap is zero"));
    }
    let v = x.f32(f);
    let v = f.scale(v, 1.0 / f64::from(cap))?;
    let v = f.tanh(v);
    Ok(f.scale(v, f64::from(cap))?)
}

/// Scatters `src` rows into `plane` at `maps[i](write_page) · page_size +
/// write_offset`, for each `(src, plane)` `i` (a plane's pages where its
/// [`PageMap`] puts them); a row whose page or offset is out of range (a
/// padded row) is dropped. The new planes, in order; a plane that is the one
/// before it (one value) takes the scatter on top of it. Pairs whose maps
/// differ scatter one at a time.
pub(crate) fn scatter_slots_mapped(
    f: &mut Func,
    op: &'static str,
    pairs: &[(Operand, Operand)],
    maps: &[PageMap],
    page_size: i32,
    write_page: Operand,
    write_offset: Operand,
    vmem_cap: Option<i64>,
    lanes: i64,
) -> Result<Vec<Val>, Error> {
    if maps.len() != pairs.len() {
        return Err(refuse(op, "one page map a written plane"));
    }
    if maps.windows(2).all(|w| w[0] == w[1]) {
        let map = maps.first().copied().unwrap_or(PageMap::IDENTITY);
        return scatter_slots_one_map(
            f,
            op,
            pairs,
            map,
            page_size,
            write_page,
            write_offset,
            vmem_cap,
            lanes,
        );
    }
    if let Some(out) = append_pool_planes(
        f,
        op,
        pairs,
        maps,
        page_size,
        write_page,
        write_offset,
        vmem_cap,
        lanes,
    )? {
        return Ok(out);
    }
    let mut out: Vec<Val> = Vec::with_capacity(pairs.len());
    for (at, (&(src, plane), &map)) in pairs.iter().zip(maps).enumerate() {
        let table = match at.checked_sub(1) {
            Some(prev) if pairs[prev].1.val == plane.val => out[prev],
            // planes of one pool: onto what the plane before left
            Some(prev) if f.is_view(plane.val) && f.is_view(out[prev]) => {
                rebase(f, plane.val, out[prev])?
            }
            _ => plane.val,
        };
        let plane = Operand {
            val: table,
            ..plane
        };
        let one = scatter_slots_one_map(
            f,
            op,
            &[(src, plane)],
            map,
            page_size,
            write_page,
            write_offset,
            vmem_cap,
            lanes,
        )?;
        out.push(one[0]);
    }
    // Every plane of one pool rides on the last pool written.
    if let Some(&done) = out.last()
        && f.is_view(done)
    {
        for v in &mut out {
            if f.is_view(*v) {
                *v = rebase(f, *v, done)?;
            }
        }
    }
    Ok(out)
}

/// A tall fire's rows into the keys and values planes of the chunk pool
/// (both views of one pool, each by its map), on a TPU: the runs made once,
/// and every way of landing them (rows, pages, the Mosaic kernel) one write
/// to the pool, both planes in it, so XLA lands the case in place (a case
/// arm writing the pool twice makes XLA copy the pool). `None` where that
/// does not hold (rows narrower than a pool row, a short fire).
#[allow(clippy::too_many_arguments)]
fn append_pool_planes(
    f: &mut Func,
    op: &'static str,
    pairs: &[(Operand, Operand)],
    maps: &[PageMap],
    page_size: i32,
    write_page: Operand,
    write_offset: Operand,
    vmem_cap: Option<i64>,
    lanes: i64,
) -> Result<Option<Vec<Val>>, Error> {
    let [(k, keys), (v, values)] = pairs else {
        return Ok(None);
    };
    let (Some((pool, Elem::Bf16)), Some((pool_v, Elem::Bf16))) =
        (f.view_parts(keys.val), f.view_parts(values.val))
    else {
        return Ok(None);
    };
    let n = k.rows;
    let ps = i64::from(page_size);
    let w = i64::from(keys.width);
    let slots = i64::from(keys.rows);
    if pool != pool_v
        || f.view_order(keys.val) != f.view_order(values.val)
        || values.width != keys.width
        || k.width != keys.width
        || v.width != values.width
        || keys.rows != values.rows
        || w % 256 != 0
        || f.elem(k.val) != Elem::Bf16
        || f.elem(v.val) != Elem::Bf16
        || ps < 8
        || slots % ps != 0
        || maps.iter().any(|m| m.stride <= 0 || m.offset < 0)
    {
        return Ok(None);
    }
    let (n64, all) = (i64::from(n), slots / ps);
    let page = read_rows_i32(f, op, write_page, n)?;
    let off = read_rows_i32(f, op, write_offset, n)?;
    let dims_owned = f.dims(keys.val).to_vec();
    let dims: &[i64] = &dims_owned;
    let srcs = [k.val, v.val];
    let token_rows = w * 2 / 512;
    // the planes' order (rows of one pool row lie as its identity)
    let order = f.view_order(keys.val);
    let o = match order {
        Some(o) => o,
        None if token_rows == 1 => crate::lower::stablehlo::hlo::PoolOrder { tokens: ps, rpt: 1 },
        None => return Ok(None),
    };
    if o.tokens != ps || o.rpt != token_rows {
        return Ok(None);
    }
    let rows_into = move |f: &mut Func| -> Built<Vec<Val>> {
        pool_rows(
            f,
            pool,
            o,
            order,
            [maps[0], maps[1]],
            srcs,
            page,
            off,
            ps,
            all,
            slots,
            dims,
        )
    };
    // A short fire (a decode's): every row by itself, both planes' rows in
    // one block scatter (no runs, no case).
    if n64 < PAGE_WRITE_ROWS || n64 % ps != 0 {
        let done = rows_into(f)?[0];
        return Ok(Some(vec![
            rebase(f, keys.val, done)?,
            rebase(f, values.val, done)?,
        ]));
    }
    // slot pages every plane holds whole
    let bound = maps
        .iter()
        .map(|m| (all - m.offset) / m.stride)
        .min()
        .unwrap_or(0);
    let m = run_capacity(n64, ps, lanes);
    let runs = page_runs(f, n64, ps, bound, page, off, m)?;
    let (mk, mv) = (maps[0], maps[1]);
    let page_rows = ps * token_rows;
    // a plane's runs at its own pages
    let mapped = |f: &mut Func, m: PageMap| -> Built<Runs> {
        Ok(Runs {
            page: m.apply(f, runs.page)?,
            ..runs
        })
    };
    let by_pages_owned = move |f: &mut Func, cap: Option<i64>| -> Built<Vec<Val>> {
        // whole pages: both planes' pages in one block scatter
        let mut ids = Vec::with_capacity(2);
        let mut ups = Vec::with_capacity(2);
        for (x, m) in [mk, mv].into_iter().enumerate() {
            let r = mapped(f, m)?;
            let mut blocks = Vec::new();
            page_writes_into(f, &pairs[x..=x], ps, all, &r, cap, Some(&mut blocks))?;
            let (at, merged) = blocks[0];
            let cnt = f.dims(at)[0];
            ids.push(f.reshape(at, &[cnt])?);
            ups.push(merged);
        }
        let ids = f.concat(&ids, 0)?;
        let ups = f.concat(&ups, 0)?;
        let cnt = f.dims(ups)[0];
        // a page's pool rows pair-major (`crate::lower::stablehlo::hlo::PoolOrder`)
        let ups = f.reshape(ups, &[cnt, ps, token_rows, 256])?;
        let ups = f.transpose(ups, &[0, 2, 1, 3])?;
        let ups = f.reshape(ups, &[cnt * ps * w / 128, 128])?;
        let laid = crate::lower::stablehlo::blocks::scatter(f, pool, ids, ups, page_rows)?;
        Ok(vec![f.pool_view_ordered(laid, Elem::Bf16, dims, order)?])
    };
    // One way a program lands a tall fire's rows, chosen by its shape: the
    // Mosaic kernel where its runs' pages fit VMEM (`append::fits` at the
    // fire's run capacity), else every page whole by the XLA form. The host
    // refuses a fire whose runs pass the capacity or break a run
    // (`append_run_capacity`), so neither reads past what it was laid for.
    let done = match vmem_cap {
        Some(cap) if super::append::fits(n64, w, slots, ps, m, cap) => {
            let total = f.reshape(runs.total, &[1])?;
            let page = clamp_i(f, runs.page, 0, bound - 1)?;
            let laid = super::append::write(
                f,
                &srcs,
                super::append::Planes::Pool {
                    pool,
                    maps: vec![mk, mv],
                    slots,
                },
                [runs.start, runs.first, runs.len, page],
                total,
                cap,
            )?;
            f.pool_view_ordered(laid[0], Elem::Bf16, dims, order)?
        }
        _ => by_pages_owned(f, None)?[0],
    };
    Ok(Some(vec![
        rebase(f, keys.val, done)?,
        rebase(f, values.val, done)?,
    ]))
}

/// The most rows a plane of a fire writes in place, one by one, rather than
/// by a DMA kernel call.
const ROWS_IN_PLACE: i64 = 2;

/// Both pool planes' rows, each by itself: row `i` of plane `x` to page
/// `maps[x](page[i])` at offset `off[i]` (a row whose page or offset is out
/// of range dropped), its pool rows where the order `o` lays them; the
/// pool's new view (in the planes' `order`).
#[allow(clippy::too_many_arguments)]
fn pool_rows(
    f: &mut Func,
    pool: Val,
    o: crate::lower::stablehlo::hlo::PoolOrder,
    order: Option<crate::lower::stablehlo::hlo::PoolOrder>,
    maps: [PageMap; 2],
    srcs: [Val; 2],
    page: Val,
    off: Val,
    ps: i64,
    all: i64,
    slots: i64,
    dims: &[i64],
) -> Built<Vec<Val>> {
    let n64 = f.dims(page)[0];
    let token_rows = o.rpt;
    let mut ids = Vec::with_capacity(2);
    for (x, m) in maps.into_iter().enumerate() {
        let p = m.apply(f, page)?;
        let a = cmp_i(f, Cmp::Ge, p, 0)?;
        let b = cmp_i(f, Cmp::Lt, p, all)?;
        let c = cmp_i(f, Cmp::Ge, off, 0)?;
        let d = cmp_i(f, Cmp::Lt, off, ps)?;
        let ok = f.and(a, b)?;
        let ok = f.and(ok, c)?;
        let ok = f.and(ok, d)?;
        let r = with_i(f, p, ps, Func::mul)?;
        let r = f.add(r, off)?;
        // a dropped row past every block
        let far = f.like_i(r, slots + n64 * x as i64);
        let io = f.iota(Elem::I32, &[n64], 0);
        let far = f.add(far, io)?;
        ids.push(f.select(ok, r, far)?);
    }
    let ids = f.concat(&ids, 0)?;
    let ups = f.concat(&srcs, 0)?;
    // A token's pool rows lie a block's tokens apart: row j at
    // page · B + j · T + t.
    let nt = 2 * n64;
    let packed = f.pack_rows(ups, nt * token_rows)?;
    if n64 <= ROWS_IN_PLACE {
        // A lane or two (a decode's): no kernel call, whose launch costs
        // the host and the device more than these few rows (v6e MoE decode
        // of one lane: a 2 KiB scatter call a layer). A token of one pool
        // row lands by a DUS of it; a wider one's page block is read, its
        // rows put in place by a select and the block written back (a row
        // a DUS would be `rpt` of them).
        let packed = f.reshape(packed, &[nt, token_rows, 128])?;
        let total = f.dims(pool)[0];
        let b = if token_rows == 1 { 1 } else { o.block() };
        let mut pool = pool;
        for i in 0..nt {
            let id = f.slice(ids, &[i], &[i + 1], &[1])?;
            let id = f.reshape(id, &[])?;
            let tv = f.like_i(id, o.tokens);
            let pg = f.div(id, tv)?;
            let t = f.rem(id, tv)?;
            let bv = f.like_i(id, o.block());
            let start = f.mul(pg, bv)?;
            let start = if token_rows == 1 {
                f.add(start, t)?
            } else {
                start
            };
            let lo = f.like_i(id, 0);
            let hi = f.like_i(id, total);
            let a = f.compare(Cmp::Ge, start, lo)?;
            let c = f.compare(Cmp::Lt, start, hi)?;
            let ok = f.and(a, c)?;
            let z = f.like_i(id, 0);
            let cur = f.dynamic_slice(pool, &[start, z], &[b, 128])?;
            let tok = f.slice(packed, &[i, 0, 0], &[i + 1, token_rows, 128], &[1, 1, 1])?;
            let put = if token_rows == 1 {
                let tok = f.reshape(tok, &[1, 128])?;
                let okb = f.broadcast(ok, &[1, 128], &[])?;
                f.select(okb, tok, cur)?
            } else {
                // block row j · T + t takes the token's row j
                let tok = f.reshape(tok, &[token_rows, 1, 128])?;
                let tok = f.broadcast(tok, &[token_rows, o.tokens, 128], &[0, 1, 2])?;
                let tok = f.reshape(tok, &[b, 128])?;
                let row = f.iota(Elem::I32, &[o.rpt, o.tokens, 128], 1);
                let row = f.reshape(row, &[b, 128])?;
                let tb = f.broadcast(t, &[b, 128], &[])?;
                let here = f.compare(Cmp::Eq, row, tb)?;
                let okb = f.broadcast(ok, &[b, 128], &[])?;
                let here = f.and(here, okb)?;
                f.select(here, tok, cur)?
            };
            pool = f.dynamic_update_slice(pool, put, &[start, z])?;
        }
        return Ok(vec![f.pool_view_ordered(pool, Elem::Bf16, dims, order)?]);
    }
    // one DMA a token, its rows a block's tokens apart
    let tv = f.like_i(ids, o.tokens);
    let pg = f.div(ids, tv)?;
    let t = f.rem(ids, tv)?;
    let bv = f.like_i(ids, o.block());
    let starts = f.mul(pg, bv)?;
    let starts = f.add(starts, t)?;
    let packed = f.reshape(packed, &[nt * token_rows, 1, 128])?;
    let laid = crate::lower::stablehlo::blocks::scatter_tokens(f, pool, starts, packed, o)?;
    Ok(vec![f.pool_view_ordered(laid, Elem::Bf16, dims, order)?])
}

/// `plane` (a view of the chunk pool) as a view of the pool `onto` (a view)
/// rides on: what a write to another plane of the pool left.
fn rebase(f: &mut Func, plane: Val, onto: Val) -> Built<Val> {
    match (f.view_parts(plane), f.view_parts(onto)) {
        (Some((_, elem)), Some((pool, _))) => {
            let dims = f.dims(plane).to_vec();
            let order = f.view_order(plane);
            f.pool_view_ordered(pool, elem, &dims, order)
        }
        _ => Ok(plane),
    }
}

fn scatter_slots_one_map(
    f: &mut Func,
    op: &'static str,
    pairs: &[(Operand, Operand)],
    map: PageMap,
    page_size: i32,
    write_page: Operand,
    write_offset: Operand,
    vmem_cap: Option<i64>,
    lanes: i64,
) -> Result<Vec<Val>, Error> {
    let Some(&(first, _)) = pairs.first() else {
        return Ok(Vec::new());
    };
    let n = first.rows;
    let page = read_rows_i32(f, op, write_page, n)?;
    let page = map.apply(f, page)?;
    let off = read_rows_i32(f, op, write_offset, n)?;
    let ps = i64::from(page_size);
    let slots = i64::from(pairs[0].1.rows);
    let paged = i64::from(n) >= PAGE_WRITE_ROWS
        && ps >= 8
        && slots % ps == 0
        && i64::from(n) % ps == 0
        && pairs.iter().all(|(src, plane)| {
            plane.rows == pairs[0].1.rows && src.rows == n && f.elem(src.val) == Elem::Bf16
        });
    if !paged {
        return Ok(slot_rows(f, pairs, ps, page, off)?);
    }
    let m = run_capacity(i64::from(n), ps, lanes);
    let runs = page_runs(f, i64::from(n), ps, slots / ps, page, off, m)?;
    // Two bf16 planes of 16-row pages: a prompt's runs (few of them
    // partial) are laid by one Mosaic kernel. Not on mapped planes: there
    // they are views of one pool buffer, which two aliased outputs of the
    // kernel cannot both update.
    let w = i64::from(pairs[0].1.width);
    if let [(k, keys), (v, values)] = pairs
        && map.is_identity()
        && keys.val != values.val
        && f.view_order(keys.val).is_none()
        && f.view_order(values.val).is_none()
        && keys.width == values.width
        && k.width == keys.width
        && v.width == values.width
        && f.elem(keys.val) == Elem::Bf16
        && f.elem(values.val) == Elem::Bf16
        && let Some(vmem_cap) = vmem_cap
        && let Some(parts) = [1, 2, 4].into_iter().find(|&p| {
            let rows = i64::from(n) / p;
            i64::from(n) % (p * ps) == 0
                && super::append::fits(rows, w, slots, ps, run_capacity(rows, ps, lanes), vmem_cap)
        })
    {
        let (k, v, keys, values) = (*k, *v, *keys, *values);
        // A fire too tall for the kernel's VMEM (a 1792-row prefill of 16
        // kv heads of 256) lays its rows in equal parts, one kernel a part,
        // each over the planes the one before it wrote: a page two parts
        // share takes the first's rows before the second's.
        let kernel = move |f: &mut Func| -> Built<Vec<Val>> {
            if parts == 1 {
                let total = f.reshape(runs.total, &[1])?;
                let page = clamp_i(f, runs.page, 0, slots / ps - 1)?;
                return super::append::write(
                    f,
                    &[k.val, v.val],
                    super::append::Planes::Two {
                        keys: keys.val,
                        values: values.val,
                    },
                    [runs.start, runs.first, runs.len, page],
                    total,
                    vmem_cap,
                );
            }
            let rows = i64::from(n) / parts;
            let mut planes = vec![keys.val, values.val];
            for at in 0..parts {
                let (lo, hi) = (at * rows, (at + 1) * rows);
                let (pp, po) = (
                    f.slice_axis(page, 0, lo, hi)?,
                    f.slice_axis(off, 0, lo, hi)?,
                );
                let part = page_runs(
                    f,
                    rows,
                    ps,
                    slots / ps,
                    pp,
                    po,
                    run_capacity(rows, ps, lanes),
                )?;
                let total = f.reshape(part.total, &[1])?;
                let pg = clamp_i(f, part.page, 0, slots / ps - 1)?;
                let (kp, vp) = (
                    f.slice_axis(k.val, 0, lo, hi)?,
                    f.slice_axis(v.val, 0, lo, hi)?,
                );
                planes = super::append::write(
                    f,
                    &[kp, vp],
                    super::append::Planes::Two {
                        keys: planes[0],
                        values: planes[1],
                    },
                    [part.start, part.first, part.len, pg],
                    total,
                    vmem_cap,
                )?;
            }
            Ok(planes)
        };
        return Ok(kernel(f)?);
    }
    // One plane of the chunk pool (a view): a prompt's runs laid by the
    // Mosaic kernel straight into the pool, at the plane's pages (already
    // mapped), a page `[16, w]` as the pool lays it.
    if let [(src, plane)] = pairs
        && let Some((pool, Elem::Bf16)) = f.view_parts(plane.val)
        // the kernel lays a page in the row-pair order (rows of one pool
        // row or less as they lie)
        && (f.view_order(plane.val).is_some_and(|o| o.tokens == ps) || w <= 256)
        && src.width == plane.width
        && f.elem(src.val) == Elem::Bf16
        && let Some(vmem_cap) = vmem_cap
        && super::append::fits(i64::from(n), w, slots, ps, f.dims(runs.page)[0], vmem_cap)
    {
        let (src, plane) = (*src, *plane);
        let kernel = move |f: &mut Func| -> Built<Vec<Val>> {
            let total = f.reshape(runs.total, &[1])?;
            let page = clamp_i(f, runs.page, 0, slots / ps - 1)?;
            let laid = super::append::write(
                f,
                &[src.val],
                super::append::Planes::Pool {
                    pool,
                    maps: vec![PageMap::IDENTITY],
                    slots,
                },
                [runs.start, runs.first, runs.len, page],
                total,
                vmem_cap,
            )?;
            let dims = f.dims(plane.val).to_vec();
            let order = f.view_order(plane.val);
            Ok(vec![f.pool_view_ordered(
                laid[0],
                Elem::Bf16,
                &dims,
                order,
            )?])
        };
        return Ok(kernel(f)?);
    }
    // No kernel fits this fire's runs in VMEM: every page whole, by the XLA
    // form, the one way this program lands them.
    Ok(page_writes(f, pairs, ps, slots / ps, &runs, None)?)
}

/// The most page runs a tall fire of `n` rows over `lanes` lanes lays: each
/// lane's rows are consecutive positions, so its runs are its whole pages
/// and at most two partial ones (its first and its last), and no run is
/// shorter than a row. The kernel stages every run's page in VMEM, so this
/// is the capacity its scratch is laid for; the host refuses a fire past it
/// ([`append_run_capacity`]) before it is dispatched.
fn run_capacity(n: i64, ps: i64, lanes: i64) -> i64 {
    (n / ps.max(1) + 2 * lanes.max(1)).min(n).max(1)
}

/// The page runs a fire of `n` rows over `lanes` lanes, pages of `ps` rows,
/// may lay, where its rows are landed by runs (a tall fire: at least
/// [`PAGE_WRITE_ROWS`] rows, whole pages of them); `None` where they land
/// row by row and any layout is taken. A fire whose live rows break into
/// more runs, lay a page in two runs, or skip an offset inside a run is
/// refused before dispatch: the device takes none of those.
#[must_use]
pub fn append_run_capacity(n: i64, ps: i64, lanes: i64) -> Option<i64> {
    (n >= PAGE_WRITE_ROWS && ps >= 8 && n % ps == 0).then(|| run_capacity(n, ps, lanes))
}

/// Rows from which `scatter_slots` writes whole pages: a fire this tall is a
/// prefill's, whose rows fill a lane's pages in runs, and a TPU row scatter
/// pays for every row it is handed, landing or not (v6e: ~0.12 us a row, a
/// 1792-row prefill's plane 0.22 ms; its pages written whole, 0.02 ms).
const PAGE_WRITE_ROWS: i64 = 128;

/// Each row of `src` written to its own slot, one row scatter a plane.
fn slot_rows(
    f: &mut Func,
    pairs: &[(Operand, Operand)],
    ps: i64,
    page: Val,
    off: Val,
) -> Built<Vec<Val>> {
    let mut out: Vec<Val> = Vec::with_capacity(pairs.len());
    for (at, &(src, plane)) in pairs.iter().enumerate() {
        let n = i64::from(src.rows);
        let slots = i64::from(plane.rows);
        let pages = slots / ps;
        let a = cmp_i(f, Cmp::Ge, page, 0)?;
        let b = cmp_i(f, Cmp::Lt, page, pages)?;
        let c = cmp_i(f, Cmp::Ge, off, 0)?;
        let d = cmp_i(f, Cmp::Lt, off, ps)?;
        let ok = f.and(a, b)?;
        let ok = f.and(ok, c)?;
        let ok = f.and(ok, d)?;
        let s = with_i(f, page, ps, Func::mul)?;
        let s = f.add(s, off)?;
        let f0 = f.like_i(s, slots);
        let io = f.iota(Elem::I32, &[n], 0);
        let far = f.add(f0, io)?;
        let slot = f.select(ok, s, far)?;
        let rows = src.val;
        let table = match at.checked_sub(1) {
            Some(prev) if pairs[prev].1.val == plane.val => out[prev],
            _ => plane.val,
        };
        let elem = f.elem(table);
        let rows = f.convert(rows, elem);
        out.push(f.put_rows_hinted(
            table,
            slot,
            rows,
            crate::lower::stablehlo::hlo::Combine::Set,
            true,
        )?);
    }
    Ok(out)
}

/// A fire's rows read as runs of one page each: run `j` starts at row
/// `start[j]`, lands at offset `first[j]` of page `page[j]` and is `len[j]`
/// rows long, at most `m` of them (the fire's run capacity). The host has
/// refused a fire whose live rows break a run or lay a page in two
/// ([`append_run_capacity`]), so the pages can be written whole. Rows bound
/// for the sink page (the plane's last, which
/// padding lanes write and nothing reads back) are left out.
#[derive(Clone, Copy)]
struct Runs {
    start: Val,
    first: Val,
    len: Val,
    page: Val,
    /// How many runs are live (i32 scalar).
    total: Val,
}

fn page_runs(
    f: &mut Func,
    n: i64,
    ps: i64,
    pages: i64,
    page: Val,
    off: Val,
    m: i64,
) -> Built<Runs> {
    let a = cmp_i(f, Cmp::Ge, page, 0)?;
    let b = cmp_i(f, Cmp::Lt, page, pages - 1)?;
    let c = cmp_i(f, Cmp::Ge, off, 0)?;
    let d = cmp_i(f, Cmp::Lt, off, ps)?;
    let live = f.and(a, b)?;
    let live = f.and(live, c)?;
    let live = f.and(live, d)?;
    let none = f.like_i(page, -1);
    let key = f.select(live, page, none)?;
    let before = f.slice_axis(key, 0, 0, n - 1)?;
    let lead = f.const_i(Elem::I32, -1, &[]);
    let before = f.pad(before, lead, &[1], &[0], &[0])?;
    let new = f.compare(Cmp::Ne, key, before)?;
    let opens = f.and(live, new)?;
    let opens = f.convert(opens, Elem::I32);
    let count = f.scan_steps(opens, 0, Fold::Sum)?;
    let total = f.reduce(opens, &[0], Fold::Sum)?;
    // run j starts where the running count passes j; it holds the live rows
    // whose count is j + 1
    let grid = [m, n];
    let cg = f.broadcast(count, &grid, &[1])?;
    let jg = f.iota(Elem::I32, &grid, 0);
    let before_j = f.compare(Cmp::Le, cg, jg)?;
    let before_j = f.convert(before_j, Elem::I32);
    let start = f.reduce(before_j, &[1], Fold::Sum)?;
    let j1 = with_i(f, jg, 1, Func::add)?;
    let mine = f.compare(Cmp::Eq, cg, j1)?;
    let lg = f.broadcast(live, &grid, &[1])?;
    let mine = f.and(mine, lg)?;
    let mine = f.convert(mine, Elem::I32);
    let len = f.reduce(mine, &[1], Fold::Sum)?;
    let at = clamp_i(f, start, 0, n - 1)?;
    let first = pick(f, off, at)?;
    let page_j = pick(f, page, at)?;
    // the run table's capacity, never passed on the device: the host
    // refuses a fire with more runs (`append_run_capacity`), and the clamp
    // keeps a kernel's loop inside the pages its scratch is laid for
    let total = with_i(f, total, m, Func::min)?;
    let jm = f.iota(Elem::I32, &[m], 0);
    let tb = f.broadcast(total, &[m], &[])?;
    let used = f.compare(Cmp::Lt, jm, tb)?;
    let spare = with_i(f, jm, pages, Func::add)?;
    let keyed = f.select(used, page_j, spare)?;
    Ok(Runs {
        start,
        first,
        len,
        page: keyed,
        total,
    })
}

/// `v[at]` for an i32 vector `v` and an i32 index vector `at`.
fn pick(f: &mut Func, v: Val, at: Val) -> Built<Val> {
    let k = f.dims(at)[0];
    let at = f.reshape(at, &[k, 1])?;
    f.gather(
        v,
        at,
        &GatherDims {
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            index_vector_dim: 1,
            ..GatherDims::default()
        },
        &[1],
    )
}

/// The runs' pages written whole: each page's old rows read back, its run's
/// rows laid over them, the page scattered as one block. A run's rows lie in
/// two whole source tiles, read as blocks and picked by a one-hot product
/// (`[ps, 2·ps] · [2·ps, w]` a run, exact: one term a row), as a gather of
/// rows at an offset lowers to a loop of row slices on a TPU.
fn page_writes(
    f: &mut Func,
    pairs: &[(Operand, Operand)],
    ps: i64,
    pages: i64,
    runs: &Runs,
    partial_cap: Option<i64>,
) -> Built<Vec<Val>> {
    page_writes_into(f, pairs, ps, pages, runs, partial_cap, None)
}

/// [`page_writes`]' pages as `(pages [m, 1], rows [m, ps, w])` a plane,
/// not written (`blocks_out`), when the caller lands them itself.
#[allow(clippy::too_many_arguments)]
fn page_writes_into(
    f: &mut Func,
    pairs: &[(Operand, Operand)],
    ps: i64,
    pages: i64,
    runs: &Runs,
    partial_cap: Option<i64>,
    mut blocks_out: Option<&mut Vec<(Val, Val)>>,
) -> Built<Vec<Val>> {
    let m = f.dims(runs.page)[0];
    let n = i64::from(pairs[0].0.rows);
    let (start, first, len, page) = match partial_cap {
        // the runs laying less than a whole page sorted first: those are
        // the pages read before they are written
        Some(_) => {
            let used = cmp_i(f, Cmp::Lt, runs.page, pages)?;
            let at_zero = cmp_i(f, Cmp::Eq, runs.first, 0)?;
            let full = cmp_i(f, Cmp::Eq, runs.len, ps)?;
            let whole = f.and(at_zero, full)?;
            let unused = f.not(used);
            let whole = f.or(whole, unused)?;
            let key = f.convert(whole, Elem::I32);
            let sorted = f.sort(
                &[key, runs.start, runs.first, runs.len, runs.page],
                0,
                true,
                |f, a, b| f.compare(Cmp::Lt, a[0], b[0]),
            )?;
            (sorted[1], sorted[2], sorted[3], sorted[4])
        }
        None => (runs.start, runs.first, runs.len, runs.page),
    };
    let few = partial_cap.unwrap_or(m).min(m);
    let at = f.reshape(page, &[m, 1])?;
    let read = clamp_i(f, page, 0, pages - 1)?;
    let read = f.slice_axis(read, 0, 0, few)?;
    let read = f.reshape(read, &[few, 1])?;
    let r = f.iota(Elem::I32, &[m, ps], 1);
    let lo = f.broadcast(first, &[m, ps], &[0])?;
    let end = f.add(first, len)?;
    let hi = f.broadcast(end, &[m, ps], &[0])?;
    let ge = f.compare(Cmp::Ge, r, lo)?;
    let lt = f.compare(Cmp::Lt, r, hi)?;
    let laid = f.and(ge, lt)?;
    // a run's rows start `first` rows before its source row `start`; the
    // source padded by a tile in front, they lie in tiles `tile` and `tile + 1`
    let from = f.sub(start, first)?;
    let from = with_i(f, from, ps, Func::add)?;
    let tile = with_i(f, from, ps, Func::div)?;
    let lead = with_i(f, from, ps, Func::rem)?;
    let tile = f.reshape(tile, &[m, 1])?;
    let lead = f.broadcast(lead, &[m, ps], &[0])?;
    let want = f.add(lead, r)?;
    let none = f.like_i(want, -1);
    let want = f.select(laid, want, none)?;
    let want = f.broadcast(want, &[m, ps, 2 * ps], &[0, 1])?;
    let k = f.iota(Elem::I32, &[m, ps, 2 * ps], 2);
    let pick = f.compare(Cmp::Eq, want, k)?;
    let pick = f.convert(pick, Elem::Bf16);
    let tiles = (n + 3 * ps) / ps;
    let whole = GatherDims {
        offset_dims: vec![1, 2],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        ..GatherDims::default()
    };
    // both tiles a run's rows lie in, as one window
    let pair = GatherDims {
        offset_dims: vec![1, 2, 3],
        start_index_map: vec![0],
        index_vector_dim: 1,
        ..GatherDims::default()
    };
    let mut out: Vec<Val> = Vec::with_capacity(pairs.len());
    for (at_pair, &(src, plane)) in pairs.iter().enumerate() {
        let table = match at_pair.checked_sub(1) {
            Some(prev) if pairs[prev].1.val == plane.val => out[prev],
            _ => plane.val,
        };
        let w = i64::from(plane.width);
        let elem = f.elem(table);
        let p3 = f.reshape(table, &[pages, ps, w])?;
        let old = f.gather(p3, read, &whole, &[1, ps, w])?;
        let rows = f.convert(src.val, Elem::Bf16);
        let zero = f.const_f(Elem::Bf16, 0.0, &[]);
        let rows = f.pad(rows, zero, &[ps, 0], &[2 * ps, 0], &[0, 0])?;
        let rows = f.reshape(rows, &[tiles, ps, w])?;
        let both = f.gather(rows, tile, &pair, &[2, ps, w])?;
        let both = f.reshape(both, &[m, 2 * ps, w])?;
        let new = f.dot_general(pick, both, &[0], &[0], &[2], &[1], Elem::F32)?;
        let new = f.convert(new, elem);
        let head = f.slice_axis(laid, 0, 0, few)?;
        let mask = f.broadcast(head, &[few, ps, w], &[0, 1])?;
        let merged = if few == m {
            f.select(mask, new, old)?
        } else {
            let top = f.slice_axis(new, 0, 0, few)?;
            let top = f.select(mask, top, old)?;
            let rest = f.slice_axis(new, 0, few, m)?;
            f.concat(&[top, rest], 0)?
        };
        if let Some(blocks) = &mut blocks_out {
            blocks.push((at, merged));
            out.push(table);
            continue;
        }
        let written = f.scatter_hinted(
            p3,
            at,
            merged,
            &crate::lower::stablehlo::hlo::ScatterDims {
                update_window_dims: vec![1, 2],
                inserted_window_dims: vec![0],
                scatter_dims_to_operand_dims: vec![0],
                index_vector_dim: 1,
                ..crate::lower::stablehlo::hlo::ScatterDims::default()
            },
            crate::lower::stablehlo::hlo::Combine::Set,
            true,
        )?;
        out.push(f.reshape(written, &[pages * ps, w])?);
    }
    Ok(out)
}

fn head_split(op: &'static str, seq_stride: u64, head_stride: u64, row: u32) -> Result<(), Error> {
    let hd = u32::try_from(head_stride)
        .ok()
        .filter(|&d| d > 0)
        .ok_or_else(|| {
            refuse(
                op,
                format!(
                    "the pool's head stride {} spells no head width",
                    head_stride
                ),
            )
        })?;
    if row == 0 || !row.is_multiple_of(hd) {
        return Err(refuse(
            op,
            format!("the {row}-wide appended row does not divide by the head stride {hd}"),
        ));
    }
    if seq_stride != u64::from(row) {
        return Err(refuse(
            op,
            format!(
                "the pool's sequence stride {} is not the {row}-wide row this appender writes",
                seq_stride
            ),
        ));
    }
    Ok(())
}

/// `rows` (a kv row's content, `[n, w]`) at the pool plane's `pitch`: its
/// own where the plane is as wide, else padded with zero columns to the
/// pitch the pool lays a `w`-wide row at (`crate::store::layout::kv_pitch`),
/// so the padding is written as zeros. A plane of any other width keeps the
/// rows as they are (the caller refuses it).
pub(crate) fn to_pitch(
    f: &mut Func,
    op: &'static str,
    rows: Operand,
    pitch: u32,
) -> Result<Operand, Error> {
    if pitch == rows.width || pitch != crate::store::layout::kv_pitch(rows.width, rows.dtype) {
        return Ok(rows);
    }
    let elem = crate::lower::stablehlo::check::elem_of(op, rows.dtype)?;
    let zero = f.const_f(elem, 0.0, &[]);
    let val = f.pad(
        rows.val,
        zero,
        &[0, 0],
        &[0, i64::from(pitch - rows.width)],
        &[0, 0],
    )?;
    Ok(Operand {
        val,
        width: pitch,
        ..rows
    })
}

/// `(keys, values)`, the pool planes with the rows appended.
fn append(
    f: &mut Func,
    op: &'static str,
    k: Operand,
    v: Operand,
    keys: Operand,
    values: Operand,
    page_size: i32,
    seq_stride: u64,
    head_stride: u64,
    write_page: Operand,
    write_offset: Operand,
    vmem_cap: Option<i64>,
    maps: [PageMap; 2],
    lanes: i64,
) -> Result<(Val, Val), Error> {
    expect(op, k, &[Dtype::Bf16])?;
    if page_size <= 0 {
        return Err(refuse(op, "the kv page size is zero"));
    }
    if v.rows != k.rows || v.width != k.width {
        return Err(refuse(
            op,
            "the value plane is appended beside the key plane, one rectangle",
        ));
    }
    head_split(op, seq_stride, head_stride, k.width)?;
    let k = to_pitch(f, op, k, keys.width)?;
    let v = to_pitch(f, op, v, values.width)?;
    if keys.width != k.width || values.width != v.width {
        return Err(refuse(
            op,
            "the appended rows are not as wide as the pool planes",
        ));
    }
    let planes = scatter_slots_mapped(
        f,
        op,
        &[(k, keys), (v, values)],
        &maps,
        page_size,
        write_page,
        write_offset,
        vmem_cap,
        lanes,
    )?;
    Ok((planes[0], planes[1]))
}

/// The lanes a fire's tables lay: its page indptr's rows, less one.
pub(crate) fn fire_lanes(pool: &KvPool<impl Stored>) -> i64 {
    i64::from(pool.page_indptr.rows()).saturating_sub(1).max(1)
}

/// Appends `k` and `v` into the pool's planes `keys` and `values` (`pool`
/// gives the paging; its page tables are not read): the new `(keys,
/// values)`.
pub fn kv_append(
    f: &mut Func,
    k: Operand,
    v: Operand,
    keys: Operand,
    values: Operand,
    pool: &KvPool<impl Stored>,
    write_page: Operand,
    write_offset: Operand,
    tuning: Tuning,
) -> Result<(Val, Val), Error> {
    append(
        f,
        "attn.kv_append",
        k,
        v,
        keys,
        values,
        pool.page_size,
        pool.seq_stride,
        pool.head_stride,
        write_page,
        write_offset,
        Some(tuning.vmem_cap()),
        [pool.keys_map, pool.values_map],
        fire_lanes(pool),
    )
}

/// One plane appended into both of the pool's planes: the new `(keys,
/// values)`.
pub fn kv_append_shared(
    f: &mut Func,
    plane: Operand,
    keys: Operand,
    values: Operand,
    pool: &KvPool<impl Stored>,
    write_page: Operand,
    write_offset: Operand,
) -> Result<(Val, Val), Error> {
    append(
        f,
        "attn.kv_append",
        plane,
        plane,
        keys,
        values,
        pool.page_size,
        pool.seq_stride,
        pool.head_stride,
        write_page,
        write_offset,
        None,
        [pool.keys_map, pool.values_map],
        fire_lanes(pool),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fire whose lanes × key span passes 2^31 is refused by name, never
    /// traced with a key place that wraps.
    #[test]
    fn a_fire_past_two_to_the_31_key_places_is_refused() {
        let mut f = Func::new("geometry");
        let indptr = f.param(
            crate::lower::stablehlo::hlo::Ty::new(Elem::I32, &[257]),
            None,
        );
        let indices = f.param(
            crate::lower::stablehlo::hlo::Ty::new(Elem::I32, &[1 << 20]),
            None,
        );
        let fits = geometry(&mut f, indptr, indices, 16, (1 << 19) / 16);
        assert!(fits.is_ok(), "256 lanes of 512K keys fit: {fits:?}");
        let wide = geometry(&mut f, indptr, indices, 16, (8 << 20) / 16);
        let why = wide
            .expect_err("256 lanes of 8M keys pass 2^31")
            .to_string();
        assert!(why.contains("2^31 key places"), "{why}");
    }
}
