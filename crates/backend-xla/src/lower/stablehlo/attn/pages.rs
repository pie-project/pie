//! A batched decode's rows reading their own lanes' keys as one Mosaic
//! kernel. The per-row walk (`paged::per_row`) gathers every row's chunk up
//! to the batch's longest context into a slab in HBM and reads the slab back:
//! at 256 lanes three times the keys' own bytes, all rows paying for the
//! longest. Here each row copies only the pool pages its `[lo, hi)` range
//! covers into VMEM (a DMA a page), the next row's copies in flight while
//! this row computes, and walks them in chunks with an online softmax (a
//! sliding window's row reads only the pages its window covers).
//!
//! A row's scores come as `[keys, q heads]`: the key chunk (all kv heads,
//! `[c, kvh·d]`) times a block-diagonal query (`[qh, kvh·d]`, each query
//! head's row zero outside its kv head's columns), so the small operand is
//! the one the MXU holds and the keys stream through it; the values meet the
//! probabilities as `[kvh·dv, qh]` (transposed values times probabilities),
//! each query head's column read off its own kv head's rows at the end.

#![allow(clippy::too_many_arguments)]

use crate::lower::stablehlo::hlo::{Built, Elem, Func, Malformed, Val};
use crate::lower::stablehlo::mosaic::{
    Body, Compiled, Grid, ICmp, Kernel, MTy, Operand, Sem, Space, V, Window,
};
use crate::lower::stablehlo::tensor::PageMap;

use super::paged::{Flashed, Heads};

fn bad<T>(detail: impl Into<String>) -> Built<T> {
    Err(Malformed {
        op: "attn.pages",
        detail: detail.into(),
    })
}

/// Rows a grid step takes.
const G: i64 = 8;

/// Keys a chunk of a row's walk.
const CHUNK: i64 = 128;

/// The query heads' lanes: a row's heads padded to a whole vreg row (heads
/// past `qh` score nothing and are cut off after).
const QP: i64 = 128;

/// One kernel's static shape.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// Rows, padded to whole steps.
    rp: i64,
    /// Keys a row's buffer holds (the lane span).
    span: i64,
    ps: i64,
    /// Entries of the dense page table (`lanes · pages`).
    table: i64,
    pages: i64,
    slots: i64,
    h: Heads,
    scale: f64,
    /// The chunk pool's rows where both planes are views of it (`u32 [R,
    /// 128]`), their pages in the row-pair order (`crate::lower::stablehlo::hlo::PoolOrder`):
    /// a page's bf16 rows run pair by pair, a pair's 16 rows of two 128-lane
    /// blocks each, read by the kernel as the pool's own u32 rows.
    pooled: Option<i64>,
    /// Where the keys and values planes' pages lie (`PageMap`): table page
    /// `p` is plane page `p · stride + offset` of each.
    maps: [PageMap; 2],
    /// The custom mask, where the fire carries one: its plane's columns
    /// (`i32 [rp, w]`, key position `k` at column `k`, zero past the mask's
    /// bound), prefetched 4 each row's flag.
    mask: Option<i64>,
}

/// Pages a row's buffer is shifted by so its key `j` is position
/// `align(k0, 128) + j`: a masked row's columns then come in one aligned
/// copy.
fn shift_pages(ps: i64) -> Option<i64> {
    if ps % 128 == 0 {
        Some(1)
    } else if 128 % ps == 0 {
        Some(128 / ps)
    } else {
        None
    }
}

impl Shape {
    fn vmem(span: i64, h: &Heads) -> i64 {
        // a row's buffer is a 128-key block longer (`shift_pages`), and a
        // masked row's columns ride beside it
        let span = span + 128;
        let (qh, w, wv) = (h.qh(), h.kvh * h.d, h.kvh * h.dv);
        // both slots of keys and values, the state, the blocks, room for
        // a chunk's temporaries
        2 * span * (w + wv) * 2
            + span * 4
            + h.dv * QP * 4
            + 2 * G * (qh * h.d * 4 + h.dv * QP * 4 + 2 * QP * 4)
            + 8 * CHUNK * (w + wv) * 4
    }
}

/// Whether the kernel takes rows of these heads reading `span` keys.
pub(crate) fn fits(span: i64, h: &Heads, vmem_cap: i64) -> bool {
    h.d % 128 == 0
        && h.dv % 128 == 0
        && h.qh() <= QP
        && h.qh() % 8 == 0
        && span % CHUNK == 0
        && Shape::vmem(span, h) <= vmem_cap
}

fn kernel(s: &Shape, vmem_cap: i64) -> Built<Compiled> {
    let Shape {
        rp,
        span,
        ps,
        table,
        pages,
        slots,
        h,
        scale,
        pooled,
        maps,
        mask,
    } = *s;
    let ordered = pooled.is_some();
    let Some(a) = shift_pages(ps) else {
        return bad(format!("pages of {ps} keys"));
    };
    // a row's buffer: its span and the shift's room, whole 128-key blocks
    let held = span + 128;
    let slots_b = held / ps;
    let (qh, gq, d, dv, kvh) = (h.qh(), h.g, h.d, h.dv, h.kvh);
    let (w, wv) = (kvh * d, kvh * dv);
    // a buffer's row: a key row, or (pooled) a bf16 row of 128 of it (two
    // to a pool row)
    let (kk, kv_) = if pooled.is_some() {
        (w / 128, wv / 128)
    } else {
        (1, 1)
    };
    let (lw, lwv) = if pooled.is_some() {
        (128, 128)
    } else {
        (w, wv)
    };
    let steps = rp / G;
    let rows = |b: &mut Body, gr: &Grid| -> Built<Vec<V>> {
        let zero = b.i32(0);
        Ok(vec![gr.ids[0], zero])
    };
    let block = |array: Vec<i64>, elem: Elem, block: Vec<i64>| Operand {
        array,
        elem,
        block,
        window: Window::Blocked,
        index: Box::new(rows),
    };
    let whole = |array: Vec<i64>| Operand {
        block: array.clone(),
        array,
        elem: Elem::Bf16,
        window: Window::Any,
        index: Box::new(|_: &mut Body, _: &Grid| Ok(vec![])),
    };
    let k = Kernel {
        name: "decode_pages".into(),
        grid: vec![steps],
        semantics: vec![Sem::Arbitrary],
        prefetch: {
            let mut p = vec![vec![table], vec![rp], vec![rp], vec![rp]];
            if mask.is_some() {
                p.push(vec![rp]);
            }
            p
        },
        ins: match pooled {
            None => vec![
                block(vec![rp * qh, d], Elem::F32, vec![G * qh, d]),
                whole(vec![slots, w]),
                whole(vec![slots, wv]),
            ],
            Some(r) => vec![
                block(vec![rp * qh, d], Elem::F32, vec![G * qh, d]),
                Operand {
                    array: vec![r, 128],
                    elem: Elem::U32,
                    block: vec![],
                    window: Window::Any,
                    index: Box::new(|_: &mut Body, _: &Grid| Ok(vec![])),
                },
            ],
        }
        .into_iter()
        .chain(mask.map(|w| Operand {
            array: vec![rp, w],
            elem: Elem::I32,
            block: vec![],
            window: Window::Any,
            index: Box::new(|_: &mut Body, _: &Grid| Ok(vec![])),
        }))
        .collect(),
        outs: vec![
            block(vec![rp * dv, QP], Elem::F32, vec![G * dv, QP]),
            block(vec![rp, QP], Elem::F32, vec![G, QP]),
            block(vec![rp, QP], Elem::F32, vec![G, QP]),
        ],
        vmem_limit: Some(u64::try_from(vmem_cap).unwrap_or(0)),
        scratch: vec![
            // ordered: a page apiece, its rows as they lie
            if ordered {
                MTy::Ref(vec![2, slots_b, ps * kk / 2, lw], Elem::U32, Space::Vmem)
            } else {
                MTy::Ref(vec![2, held * kk, lw], Elem::Bf16, Space::Vmem)
            },
            if ordered {
                MTy::Ref(vec![2, slots_b, ps * kv_ / 2, lwv], Elem::U32, Space::Vmem)
            } else {
                MTy::Ref(vec![2, held * kv_, lwv], Elem::Bf16, Space::Vmem)
            },
            MTy::Sem(vec![2, 2]),
            MTy::Ref(vec![1, QP], Elem::F32, Space::Vmem),
            MTy::Ref(vec![1, QP], Elem::F32, Space::Vmem),
            MTy::Ref(vec![dv, QP], Elem::F32, Space::Vmem),
        ]
        .into_iter()
        // a masked row's columns over its buffer, and their copy's semaphore
        .chain(mask.iter().flat_map(|_| {
            [
                MTy::Ref(vec![1, held], Elem::I32, Space::Vmem),
                MTy::Sem(vec![1]),
            ]
        }))
        .collect(),
    };
    k.build(|b, blk| {
        let i = blk.grid.ids[0];
        let (pt, lane, lo, hi) = (
            blk.grid.prefetch[0],
            blk.grid.prefetch[1],
            blk.grid.prefetch[2],
            blk.grid.prefetch[3],
        );
        let q_ref = blk.ins[0];
        let (kp, vp) = if ordered {
            (blk.ins[1], blk.ins[1])
        } else {
            (blk.ins[1], blk.ins[2])
        };
        let (o_ref, m_ref, l_ref) = (blk.outs[0], blk.outs[1], blk.outs[2]);
        let (kbuf, vbuf, sems) = (blk.scratch[0], blk.scratch[1], blk.scratch[2]);
        let (m_sc, l_sc, a_sc) = (blk.scratch[3], blk.scratch[4], blk.scratch[5]);
        let masked = mask.map(|_| {
            (
                blk.grid.prefetch[4],
                blk.ins[blk.ins.len() - 1],
                blk.scratch[6],
                blk.scratch[7],
            )
        });
        // Every page of row `row`'s range, from its first page on, into
        // `slot` (`wait`: waited for).
        let copies = |b: &mut Body, row: V, slot: V, wait: bool| -> Built<()> {
            let ln = b.load(lane, &[row])?;
            let l0 = b.load(lo, &[row])?;
            let l1 = b.load(hi, &[row])?;
            let psv = b.i32(ps);
            let p0 = b.divsi(l0, psv)?;
            let top = b.i32(ps - 1);
            let p1 = b.addi(l1, top)?;
            let p1 = b.divsi(p1, psv)?;
            let p1 = b.maxsi(p1, p0)?;
            let one = b.i32(1);
            b.for_range(p0, p1, one, |b, p| {
                let pv = b.i32(pages);
                let at = b.muli(ln, pv)?;
                let at = b.addi(at, p)?;
                let page = b.load(pt, &[at])?;
                let psv = b.i32(ps);
                let src_row = b.muli(page, psv)?;
                // each plane's own row of the page (its map; the identity
                // reads `page · ps` for both)
                let mut src_rows = [src_row; 2];
                if pooled.is_some() || maps.iter().any(|m| !m.is_identity()) {
                    for (at, m) in maps.iter().enumerate() {
                        // a plane's page in its buffer rows (pooled: bf16
                        // rows of 128, `ps · w / 128` a page)
                        let per = ps * [kk, kv_][at];
                        let by = b.i32(m.stride * per);
                        let from = b.i32(m.offset * per);
                        let row = b.muli(page, by)?;
                        src_rows[at] = b.addi(row, from)?;
                    }
                }
                // shifted so buffer key `j` is position `align(k0, 128) + j`
                let dp = b.subi(p, p0)?;
                let av = b.i32(a);
                let lead = b.remsi(p0, av)?;
                let dp = b.addi(dp, lead)?;
                let z = b.i32(0);
                for (plane, buf, width, which, per) in
                    [(kp, kbuf, lw, 0, ps * kk), (vp, vbuf, lwv, 1, ps * kv_)]
                {
                    let (src_row, per) = if ordered {
                        // the pool's own u32 rows: two bf16 rows apiece
                        let two = b.i32(2);
                        (b.divsi(src_rows[which as usize], two)?, per / 2)
                    } else {
                        (src_rows[which as usize], per)
                    };
                    let src = b.ref_slice(plane, &[src_row, z], &[per, width])?;
                    let dst = if ordered {
                        let dst = b.ref_slice(buf, &[slot, dp, z, z], &[1, 1, per, width])?;
                        let dst = b.ref_squeeze(dst)?;
                        b.ref_squeeze(dst)?
                    } else {
                        let pv = b.i32(per);
                        let dst_row = b.muli(dp, pv)?;
                        let dst = b.ref_slice(buf, &[slot, dst_row, z], &[1, per, width])?;
                        b.ref_squeeze(dst)?
                    };
                    let wh = b.i32(which);
                    let sem = b.ref_slice(sems, &[wh, slot], &[1, 1])?;
                    let sem = b.ref_squeeze(sem)?;
                    let sem = b.ref_squeeze(sem)?;
                    if wait {
                        b.dma_wait(sem, src, dst)?;
                    } else {
                        b.dma_start(src, dst, sem)?;
                    }
                }
                Ok(())
            })
        };
        let gv = b.i32(G);
        let base = b.muli(i, gv)?;
        let zero = b.i32(0);
        let first = b.cmpi(ICmp::Eq, i, zero)?;
        b.when(first, |b| {
            let z = b.i32(0);
            copies(b, z, z, false)
        })?;

        // the block-diagonal query's column heads and row heads (a row
        // past `qh` falls in no kv head)
        let dvec = b.splat_i(&[QP, w], d)?;
        let io = b.iota(&[QP, w], 1);
        let colh = b.divsi(io, dvec)?;
        let gvec = b.splat_i(&[QP, w], gq)?;
        let io = b.iota(&[QP, w], 0);
        let rowh = b.divsi(io, gvec)?;
        let diag = b.cmpi(ICmp::Eq, colh, rowh)?;
        let zq = b.splat_f(&[QP, w], Elem::Bf16, 0.0)?;
        let qpad = if QP > qh {
            Some(b.splat_f(&[QP - qh, d], Elem::Bf16, 0.0)?)
        } else {
            None
        };
        // a query head's kv head, along the lanes of `[dv, QP]`
        let gvo = b.splat_i(&[dv, QP], gq)?;
        let io = b.iota(&[dv, QP], 1);
        let head_o = b.divsi(io, gvo)?;
        let key_s = b.iota(&[CHUNK, QP], 0);
        let key_v = b.iota(&[CHUNK, wv], 0);
        let ninf_s = b.splat_f(&[CHUNK, QP], Elem::F32, f64::NEG_INFINITY)?;
        let ninf1 = b.splat_f(&[1, QP], Elem::F32, f64::NEG_INFINITY)?;
        let z1 = b.splat_f(&[1, QP], Elem::F32, 0.0)?;
        let o1 = b.splat_f(&[1, QP], Elem::F32, 1.0)?;
        let zs = b.splat_f(&[CHUNK, QP], Elem::F32, 0.0)?;
        let za = b.splat_f(&[dv, QP], Elem::F32, 0.0)?;
        let zo = b.splat_f(&[dv, QP], Elem::F32, 0.0)?;
        let zv = b.splat_f(&[CHUNK, wv], Elem::Bf16, 0.0)?;
        let sc = b.splat_f(&[CHUNK, QP], Elem::F32, scale)?;
        let sixteen_v = b.splat_i(&[CHUNK, 128], 16)?;
        let high_v = b.splat_i(&[CHUNK, 128], i64::from(0xFFFF_0000u32 as i32))?;

        let (z, gn, step1) = (b.i32(0), b.i32(G), b.i32(1));
        b.for_range(z, gn, step1, |b, r| {
            let row = b.addi(base, r)?;
            let two = b.i32(2);
            let slot = b.remsi(row, two)?;
            // the next row's pages fly while this row computes
            let one = b.i32(1);
            let next = b.addi(row, one)?;
            let rpv = b.i32(rp);
            let more = b.cmpi(ICmp::Slt, next, rpv)?;
            b.when(more, |b| {
                let one = b.i32(1);
                let other = b.subi(one, slot)?;
                copies(b, next, other, false)
            })?;
            copies(b, row, slot, true)?;

            let l0 = b.load(lo, &[row])?;
            let l1 = b.load(hi, &[row])?;
            let psv = b.i32(ps);
            let p0 = b.divsi(l0, psv)?;
            let av = b.i32(a);
            let lead = b.remsi(p0, av)?;
            let p0 = b.subi(p0, lead)?;
            let k0 = b.muli(p0, psv)?;
            // buffer key `j` is position `k0 + j` (`k0` a whole 128 keys)
            let lo_k = b.subi(l0, k0)?;
            let hi_k = b.subi(l1, k0)?;
            let hi_k = b.maxsi(hi_k, lo_k)?;
            let qhv = b.i32(qh);
            let at = b.muli(r, qhv)?;
            let at = b.as_index(at)?;
            let i0 = b.index(0);
            // f32 in the block: a row's `qh` heads start on an f32 tile
            // row for any `qh` a multiple of 8
            let q = b.vload(q_ref, &[at, i0], &[qh, d])?;
            let q = b.convert_f(q, Elem::Bf16)?;
            let q = match qpad {
                Some(z) => b.concat(&[q, z], 0)?,
                None => q,
            };
            let reps: Vec<V> = (0..kvh).map(|_| q).collect();
            let qt = if kvh == 1 { q } else { b.concat(&reps, 1)? };
            let qbd = b.select(diag, qt, zq)?;
            let sidx = b.as_index(slot)?;
            b.vstore(ninf1, m_sc, &[i0, i0])?;
            b.vstore(z1, l_sc, &[i0, i0])?;
            b.vstore(za, a_sc, &[i0, i0])?;
            // the chunks of keys the row's range covers
            let cv = b.i32(CHUNK);
            let c0 = b.divsi(lo_k, cv)?;
            let top = b.i32(CHUNK - 1);
            let c1 = b.addi(hi_k, top)?;
            let c1 = b.divsi(c1, cv)?;
            let one = b.i32(1);
            // The chunk walk; with `mrow` (the row's custom-mask columns over
            // its buffer) they gate its keys too.
            let walk = |b: &mut Body, mrow: Option<V>| -> Built<()> {
                b.for_range(c0, c1, one, |b, c| {
                    let cv = b.i32(CHUNK);
                    let kb = b.muli(c, cv)?;
                    let kb = b.assume_multiple(kb, CHUNK)?;
                    let i0 = b.index(0);
                    // a chunk's rows `[CHUNK, width]` of a buffer: ordered, a
                    // pair at a time (its pages' 16 rows of two lane blocks
                    // each), the pairs side by side
                    let chunk =
                        |b: &mut Body, buf: V, per: i64, width: i64, lanes: i64| -> Built<V> {
                            if ordered {
                                let psv = b.i32(ps);
                                let cp = b.divsi(kb, psv)?;
                                let cidx = b.as_index(cp)?;
                                let mut pieces = Vec::new();
                                for j in 0..per / 2 {
                                    let jr = b.index(j * ps);
                                    let x = b.vload(
                                        buf,
                                        &[sidx, cidx, jr, i0],
                                        &[1, CHUNK / ps, ps, 128],
                                    )?;
                                    let x = b.shape_cast(x, &[CHUNK, 128])?;
                                    let x = b.bitcast_v(x, Elem::I32)?;
                                    // a word's low half is the even 128-lane block,
                                    // as a float's high bits; its high half the odd
                                    let lo = b.shli(x, sixteen_v)?;
                                    let hi = b.andi(x, high_v)?;
                                    for half in [lo, hi] {
                                        let f = b.bitcast_v(half, Elem::F32)?;
                                        pieces.push(b.convert_f(f, Elem::Bf16)?);
                                    }
                                }
                                return b.concat(&pieces, 1);
                            }
                            let kkv = b.i32(per);
                            let kbr = b.muli(kb, kkv)?;
                            let bidx = b.as_index(kbr)?;
                            let x = b.vload(buf, &[sidx, bidx, i0], &[1, CHUNK * per, lanes])?;
                            b.shape_cast(x, &[CHUNK, width])
                        };
                    let kc = chunk(b, kbuf, kk, w, lw)?;
                    let s = b.matmul(kc, qbd, zs, true)?;
                    let s = b.mulf(s, sc)?;
                    // keys in `[lo_k, hi_k)` only
                    let off = b.broadcast_i(kb, &[CHUNK, QP])?;
                    let kj = b.addi(key_s, off)?;
                    let lb = b.broadcast_i(lo_k, &[CHUNK, QP])?;
                    let hb = b.broadcast_i(hi_k, &[CHUNK, QP])?;
                    let ge = b.cmpi(ICmp::Sge, kj, lb)?;
                    let lt = b.cmpi(ICmp::Slt, kj, hb)?;
                    let valid = b.andi(ge, lt)?;
                    let valid = if let Some(mrow) = mrow {
                        // the chunk's columns, keys turned onto the sublanes
                        let kbi = b.as_index(kb)?;
                        let cols = b.vload(mrow, &[i0, kbi], &[1, CHUNK])?;
                        let cols = b.broadcast(cols, &[CHUNK, CHUNK])?;
                        let cols = b.transpose(cols)?;
                        let zc = b.splat_i(&[CHUNK, QP], 0)?;
                        let keep = b.cmpi(ICmp::Ne, cols, zc)?;
                        b.andi(valid, keep)?
                    } else {
                        valid
                    };
                    let s = b.select(valid, s, ninf_s)?;
                    let m0 = b.vload(m_sc, &[i0, i0], &[1, QP])?;
                    let mx = b.max_rows(s)?;
                    let mn = b.maxf(m0, mx)?;
                    let alive = b.cmpf(true, mn, ninf1)?;
                    let ms = b.select(alive, mn, z1)?;
                    let msb = b.broadcast(ms, &[CHUNK, QP])?;
                    let zz = b.subf(s, msb)?;
                    let p = b.exp(zz)?;
                    let dm = b.subf(m0, ms)?;
                    let corr = b.exp(dm)?;
                    let l0 = b.vload(l_sc, &[i0, i0], &[1, QP])?;
                    let l = b.mulf(l0, corr)?;
                    let ps_ = b.sum_rows(p)?;
                    let l = b.addf(l, ps_)?;
                    b.vstore(l, l_sc, &[i0, i0])?;
                    b.vstore(mn, m_sc, &[i0, i0])?;
                    let vc = chunk(b, vbuf, kv_, wv, lwv)?;
                    // a buffer row past the range may hold anything
                    let offv = b.broadcast_i(kb, &[CHUNK, wv])?;
                    let vj = b.addi(key_v, offv)?;
                    let lbv = b.broadcast_i(lo_k, &[CHUNK, wv])?;
                    let hbv = b.broadcast_i(hi_k, &[CHUNK, wv])?;
                    let ge = b.cmpi(ICmp::Sge, vj, lbv)?;
                    let lt = b.cmpi(ICmp::Slt, vj, hbv)?;
                    let held = b.andi(ge, lt)?;
                    let vc = b.select(held, vc, zv)?;
                    let pb = b.convert_f(p, Elem::Bf16)?;
                    // each kv head's values against every query head's
                    // probabilities, its own query heads' columns kept
                    let mut ov = zo;
                    for kh in 0..kvh {
                        let vh = b.slice(vc, &[0, kh * dv], &[CHUNK, dv])?;
                        let oh = b.matmul_tl(vh, pb, zo)?;
                        let khv = b.splat_i(&[dv, QP], kh)?;
                        let mine = b.cmpi(ICmp::Eq, head_o, khv)?;
                        ov = b.select(mine, oh, ov)?;
                    }
                    let a0 = b.vload(a_sc, &[i0, i0], &[dv, QP])?;
                    let cb = b.broadcast(corr, &[dv, QP])?;
                    let a = b.mulf(a0, cb)?;
                    let a = b.addf(a, ov)?;
                    b.vstore(a, a_sc, &[i0, i0])
                })
            };
            match masked {
                Some((fl, plane, mrow, msem)) => {
                    let en = b.load(fl, &[row])?;
                    let z = b.i32(0);
                    let off = b.cmpi(ICmp::Eq, en, z)?;
                    let on = b.cmpi(ICmp::Ne, en, z)?;
                    b.when(off, |b| walk(b, None))?;
                    b.when(on, |b| {
                        // the row's columns from `k0`, one aligned copy
                        let z = b.i32(0);
                        let from = b.assume_multiple(k0, 128)?;
                        let src = b.ref_slice(plane, &[row, from], &[1, held])?;
                        let sem = b.ref_slice(msem, &[z], &[1])?;
                        let sem = b.ref_squeeze(sem)?;
                        b.dma_start(src, mrow, sem)?;
                        b.dma_wait(sem, src, mrow)?;
                        walk(b, Some(mrow))
                    })?;
                }
                None => walk(b, None)?,
            }
            // each query head's column off its own kv head's rows
            let o = b.vload(a_sc, &[i0, i0], &[dv, QP])?;
            let m = b.vload(m_sc, &[i0, i0], &[1, QP])?;
            let l = b.vload(l_sc, &[i0, i0], &[1, QP])?;
            let pos = b.cmpf(true, l, z1)?;
            let inv = b.divf(o1, l)?;
            let inv = b.select(pos, inv, z1)?;
            let ib = b.broadcast(inv, &[dv, QP])?;
            let o = b.mulf(o, ib)?;
            let dvv = b.i32(dv);
            let ot = b.muli(r, dvv)?;
            let ot = b.as_index(ot)?;
            b.vstore(o, o_ref, &[ot, i0])?;
            let ri = b.as_index(r)?;
            b.vstore(m, m_ref, &[ri, i0])?;
            b.vstore(l, l_ref, &[ri, i0])
        })
    })
}

/// The rows' reading: `q` `[r, kvh, g, d]` bf16, row `i` reading positions
/// `[lo[i], hi[i])` of lane `lane[i]` (whose pages `pt[lane · pages + p]`
/// name) from the `keys`/`values` planes (`[slots, kvh·d]`, pages of `ps`).
/// `mask`: each row's custom-mask flag (`[r]` i32, 0 off), the mask plane
/// (`[r, pitch]` u8, a row's byte at key position `k`) and its bound (keys
/// at or past it are masked out): a flagged row admits only the keys its
/// plane row keeps, as the walk does.
pub(crate) fn attend(
    f: &mut Func,
    q: Val,
    keys: Val,
    values: Val,
    pt: Val,
    lane: Val,
    lo: Val,
    hi: Val,
    pages: i64,
    ps: i64,
    h: &Heads,
    scale: f64,
    vmem_cap: i64,
    maps: [PageMap; 2],
    mask: Option<(Val, Val, i64)>,
) -> Built<Flashed> {
    let r = f.dims(q)[0];
    let span = pages * ps;
    if !fits(span, h, vmem_cap) {
        return bad(format!("{span} keys of {h:?} do not fit"));
    }
    let rp = (r + G - 1) / G * G;
    let s = Shape {
        rp,
        span,
        ps,
        table: f.dims(pt)[0],
        pages,
        slots: f.dims(keys)[0],
        h: *h,
        scale,
        pooled: match (f.view_parts(keys), f.view_parts(values)) {
            (Some((pk, Elem::Bf16)), Some((pv, Elem::Bf16)))
                if pk == pv
                    && f.view_order(keys).is_some_and(|o| o.tokens == ps)
                    && f.view_order(keys) == f.view_order(values) =>
            {
                Some(f.dims(pk)[0])
            }
            (None, None) => None,
            _ => return bad("pool planes not both in the pool's row-pair order"),
        },
        maps,
        // a row's columns copy from `k0 < span`, a buffer's worth
        mask: mask.map(|_| 2 * span + 128),
    };
    let qh = h.qh();
    let pad_i = |f: &mut Func, x: Val| -> Built<Val> {
        let x = f.convert(x, Elem::I32);
        let x = f.reshape(x, &[r])?;
        if rp == r {
            return Ok(x);
        }
        let z = f.const_i(Elem::I32, 0, &[]);
        f.pad(x, z, &[0], &[rp - r], &[0])
    };
    let lane = pad_i(f, lane)?;
    let lo = pad_i(f, lo)?;
    let hi = pad_i(f, hi)?;
    let q = f.convert(q, Elem::F32);
    let q = f.reshape(q, &[r * qh, h.d])?;
    let q = if rp == r {
        q
    } else {
        let z = f.const_f(Elem::F32, 0.0, &[]);
        f.pad(q, z, &[0, 0], &[(rp - r) * qh, 0], &[0, 0])?
    };
    let kern = kernel(&s, vmem_cap)?;
    let mut operands = vec![pt, lane, lo, hi];
    let mut cols = None;
    if let (Some((en, plane, bound)), Some(w)) = (mask, s.mask) {
        operands.push(pad_i(f, en)?);
        cols = Some(mask_columns(f, plane, bound, rp, w)?);
    }
    operands.push(q);
    match (s.pooled, f.view_parts(keys)) {
        // both planes out of the pool itself
        (Some(_), Some((pool, _))) => operands.push(pool),
        _ => {
            operands.push(f.convert(keys, Elem::Bf16));
            operands.push(f.convert(values, Elem::Bf16));
        }
    }
    operands.extend(cols);
    let out = kern.call(f, &operands)?;
    // `[rp·dv, QP]` as `[r, kvh, g, dv]`
    let o = f.reshape(out[0], &[rp, h.dv, QP])?;
    let o = f.slice_axis(o, 2, 0, qh)?;
    let o = f.transpose(o, &[0, 2, 1])?;
    let o = f.slice_axis(o, 0, 0, r)?;
    let o = f.reshape(o, &[r, h.kvh, h.g, h.dv])?;
    let stat = |f: &mut Func, x: Val| -> Built<Val> {
        let x = f.slice_axis(x, 1, 0, qh)?;
        let x = f.slice_axis(x, 0, 0, r)?;
        f.reshape(x, &[r, h.kvh, h.g])
    };
    Ok(Flashed {
        o,
        m: stat(f, out[1])?,
        l: stat(f, out[2])?,
    })
}

/// A mask plane (`[r, pitch]` u8) as the kernel copies it: `i32 [rp, w]`,
/// key position `k` at column `k`, zero at and past `min(bound, pitch)`
/// (masked out, as the walk masks them) and on padded rows.
pub(crate) fn mask_columns(f: &mut Func, plane: Val, bound: i64, rp: i64, w: i64) -> Built<Val> {
    let r = f.dims(plane)[0];
    let pitch = f.dims(plane)[1];
    let x = f.convert(plane, Elem::I32);
    let x = if pitch > w {
        f.slice_axis(x, 1, 0, w)?
    } else {
        x
    };
    let cols = f.dims(x)[1];
    let io = f.iota(Elem::I32, &[r, cols], 1);
    let edge = f.like_i(io, bound.min(pitch));
    let inb = f.compare(crate::lower::stablehlo::hlo::Cmp::Lt, io, edge)?;
    let z = f.like_i(x, 0);
    let x = f.select(inb, x, z)?;
    let zero = f.const_i(Elem::I32, 0, &[]);
    f.pad(x, zero, &[0, 0], &[rp - r, w - cols], &[0, 0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_copies_each_rows_pages() {
        let h = Heads {
            kvh: 8,
            g: 2,
            d: 128,
            dv: 128,
        };
        let s = Shape {
            rp: 256,
            span: 512,
            ps: 16,
            table: 256 * 32,
            pages: 32,
            slots: 20000 * 16,
            h,
            scale: 0.1,
            maps: [PageMap::IDENTITY; 2],
            pooled: None,
            mask: None,
        };
        let c = kernel(&s, 100 << 20).unwrap();
        assert!(c.module.contains("tpu.enqueue_dma"));
        assert!(c.module.contains("scratch_operands = 6 : i64"));
        assert_eq!(c.operands.len(), 7);
        if let Some(p) = std::env::var_os("PAGES_DUMP") {
            std::fs::write(p, &c.module).unwrap();
        }
    }

    /// A fire carrying a custom mask: each row's flag prefetched, the
    /// column plane an operand, a flagged row's columns copied beside its
    /// pages and turned onto the sublanes; one chunk walk without them, one
    /// with.
    #[test]
    fn a_masked_row_copies_its_columns() {
        let h = Heads {
            kvh: 8,
            g: 2,
            d: 128,
            dv: 128,
        };
        let s = Shape {
            rp: 256,
            span: 512,
            ps: 16,
            table: 256 * 32,
            pages: 32,
            slots: 20000 * 16,
            h,
            scale: 0.1,
            maps: [PageMap::IDENTITY; 2],
            pooled: None,
            mask: Some(2 * 512 + 128),
        };
        let c = kernel(&s, 100 << 20).unwrap();
        assert!(c.module.contains("scratch_operands = 8 : i64"));
        assert_eq!(c.operands.len(), 9);
        assert!(c.module.contains("memref<1x640xi32"));
        assert_eq!(c.module.matches("tpu.transpose").count(), 1);
    }

    /// The keys and values planes' pages by maps of their own: the copies
    /// read each plane at `page · stride + offset` pages, and the identity
    /// emits the kernel it always did. (Module text only: the kernel runs on
    /// a TPU, where `kernels_attn::a_mapped_pool_reads_what_the_identity_
    /// pool_reads` exercises it; unverified off a TPU.)
    #[test]
    fn the_kernel_copies_each_planes_pages_by_its_map() {
        let h = Heads {
            kvh: 8,
            g: 2,
            d: 128,
            dv: 128,
        };
        let shape = |maps| Shape {
            rp: 256,
            span: 512,
            ps: 16,
            table: 256 * 32,
            pages: 32,
            slots: 20000 * 16,
            h,
            scale: 0.1,
            maps,
            pooled: None,
            mask: None,
        };
        let plain = kernel(&shape([PageMap::IDENTITY; 2]), 100 << 20).unwrap();
        let mapped = [
            PageMap {
                stride: 3,
                offset: 1,
            },
            PageMap {
                stride: 3,
                offset: 2,
            },
        ];
        let laid = kernel(&shape(mapped), 100 << 20).unwrap();
        assert_ne!(plain.module, laid.module);
        // `3 · 16` rows a table page, then `16` and `32` rows past it
        for c in ["48 : i32", "16 : i32", "32 : i32"] {
            assert!(laid.module.contains(c), "{c}");
        }
        assert_eq!(laid.operands.len(), plain.operands.len());
    }
}
