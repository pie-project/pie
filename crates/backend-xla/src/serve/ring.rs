//! A windowed lane's pages as grain indices of the window buffer's grain, and
//! its copies as whole pages: which page each of its rows lies on, and what is
//! copied around its fire, is [`poem_exec::fire::rings`]'s.
//!
//! A whole page may be copied where some of its rows are: the rows a ring page
//! holds below a fold are the page's own already, those past it lie where no
//! read reaches before a later fold writes them, and an own page's or a slot's
//! that is filled are the fire's to write.

use poem_exec::fire::rings::{self, Composed, Lane, Page, Window};

use crate::error::{Fault, Result};

/// A lane's composed table and the page copies around its fire.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Laid {
    /// The page ids, one a page of `[0, have + rows)`.
    pub table: Vec<u32>,
    /// Before the fire: `(to, from)`.
    pub fills: Vec<(u32, u32)>,
    /// After it, each into its ring page: `(to, from)`.
    pub folds: Vec<(u32, u32)>,
    pub made: Composed,
}

/// What the engine's windowed layers read: pages of `page` rows, `rows` the
/// widest window's.
#[must_use]
pub fn window((page, rows): (u32, u32)) -> Window {
    Window {
        page,
        rows,
        // (an attention reads each row of a page)
        whole_pages: true,
    }
}

/// Lays `lane` over its `ring` pages and its buffer's `slots`; `own` hands out
/// own-row pages. Page 0 is the null page.
pub fn lay(
    lane: &Lane<'_>,
    read: (u32, u32),
    [ring, slots]: [&[u32]; 2],
    own: &mut dyn FnMut() -> Result<u32>,
) -> Result<Laid> {
    let refuse = |why: String| Fault::Program {
        at: "serve::ring",
        why,
    };
    let made = rings::compose(lane, window(read)).map_err(refuse)?;
    let own = (0..made.own).map(|_| own()).collect::<Result<Vec<u32>>>()?;
    let at = |page: Page| -> Result<u32> {
        let (held, at) = match page {
            Page::Null => return Ok(0),
            Page::Ring(at) => (ring, at),
            Page::Slot(at) => (slots, at),
            Page::Own(at) => (&own[..], at),
        };
        (held.get(at as usize).copied()).ok_or_else(|| refuse(format!("a lane holds no {page:?}")))
    };
    let table = (made.table.iter())
        .map(|&page| at(page))
        .collect::<Result<_>>()?;
    // A slot that holds rows not yet folded had its folded ones from the fire
    // that first wrote it: filled whole again it would lose them.
    let carries = lane.have > lane.folded;
    let fills = (made.fills.iter())
        .filter(|run| !(carries && matches!(run.to, Page::Slot(_))))
        .map(|run| Ok((at(run.to)?, at(run.from)?)))
        .collect::<Result<_>>()?;
    let folds = (made.folds.iter())
        .map(|run| Ok((at(run.to)?, at(run.from)?)))
        .collect::<Result<_>>()?;
    Ok(Laid {
        table,
        fills,
        folds,
        made,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A latent read through a window, its rows fed a fire at a time over the
    /// ring, the buffer and the own-row pages each fire's table is composed
    /// of, answers what the host does of every row at once.
    #[test]
    fn a_latent_window_reads_its_rows_wherever_a_fire_finds_them() {
        use crate::bench::{Bench, assert_close, round_bf16};
        use crate::handle::{KvPool, RaggedTensor};
        use crate::lower::attn::mla;
        use crate::lower::stablehlo::attn::mla as call;
        use crate::lower::stablehlo::tensor::PageMap;
        use dtype::Dtype;

        const PAGE: u32 = 8;
        const WINDOW: u32 = 11;
        const TOTAL: usize = 41;
        // (the ring's pages, then the buffer's by page, then own-row ones;
        // page 0 the null one)
        const RING: [u32; 3] = [1, 2, 3];
        const BUFFER: u32 = 4;
        const OWN: u32 = 12;
        const PAGES: u32 = 20;
        let (heads, rank, rope, scale) = (2usize, 16usize, 8usize, 0.2f32);
        let mut seed = 7u64;
        let mut random = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    round_bf16((seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
                })
                .collect()
        };
        let (ckv, kpe) = (random(TOTAL * rank), random(TOTAL * rope));
        let (q, qpe) = (random(TOTAL * heads * rank), random(TOTAL * heads * rope));
        let mut want = Vec::new();
        for row in 0..TOTAL {
            for h in 0..heads {
                let first = (row + 1).saturating_sub(WINDOW as usize);
                let of = |x: &[f32], y: &[f32], w: usize, key: usize| -> f64 {
                    (0..w)
                        .map(|i| {
                            f64::from(x[(row * heads + h) * w + i]) * f64::from(y[key * w + i])
                        })
                        .sum()
                };
                let e: Vec<f64> = (first..=row)
                    .map(|k| {
                        ((of(&q, &ckv, rank, k) + of(&qpe, &kpe, rope, k)) * f64::from(scale)).exp()
                    })
                    .collect();
                let sum: f64 = e.iter().sum();
                want.extend((0..rank).map(|i| {
                    let mixed: f64 = (first..=row)
                        .zip(&e)
                        .map(|(k, e)| e * f64::from(ckv[k * rank + i]))
                        .sum();
                    round_bf16((mixed / sum) as f32)
                }));
            }
        }
        // The rows of each fire, and how many a lane lags its fold by: a
        // window over the ring and own-row pages, then the ring and the
        // buffer.
        let lagged: Vec<u32> = std::iter::repeat_n(3, 13).chain([2]).collect();
        for (fires, lag) in [(vec![14, 3, 20, 1, 3], 0u32), (lagged, 5)] {
            let pool = (PAGES * PAGE) as usize;
            // Whatever no fire wrote is far from any value.
            let (mut keys, mut values) = (vec![64.0f32; pool * rank], vec![64.0f32; pool * rope]);
            let (mut have, mut folded) = (0u32, 0u32);
            let mut got: Vec<f32> = Vec::new();
            let mut read = [false; 3];
            for rows in fires {
                let end = have + rows;
                let fold = end.saturating_sub(lag).max(folded) - folded;
                let base = if lag == 0 {
                    end / PAGE * PAGE
                } else {
                    folded / PAGE * PAGE
                };
                let buffer: Vec<u32> = if lag == 0 {
                    Vec::new()
                } else {
                    (base / PAGE..end.div_ceil(PAGE))
                        .map(|n| BUFFER + n)
                        .collect()
                };
                let mut next = OWN;
                let mut own = || {
                    next += 1;
                    Ok(next - 1)
                };
                let lane = Lane {
                    ring: RING.len() as u32,
                    slots: buffer.len() as u32,
                    base,
                    have,
                    rows,
                    folded,
                    fold,
                    alone: true,
                    snapshots: &[],
                };
                let made = lay(&lane, (PAGE, WINDOW), [&RING, &buffer], &mut own).unwrap();
                for &at in &made.table[(end.saturating_sub(WINDOW) / PAGE) as usize..] {
                    read[usize::from(at >= BUFFER) + usize::from(at >= OWN)] = true;
                }
                let copy = |plane: &mut Vec<f32>, w: usize, copies: &[(u32, u32)]| {
                    let n = PAGE as usize * w;
                    for &(to, from) in copies {
                        plane.copy_within(
                            from as usize * n..(from as usize + 1) * n,
                            to as usize * n,
                        );
                    }
                };
                copy(&mut keys, rank, &made.fills);
                copy(&mut values, rope, &made.fills);
                let at = have as usize..end as usize;
                let cut = |x: &[f32], w: usize| x[at.start * w..at.end * w].to_vec();
                let mut b = Bench::new();
                let (pool, r) = (pool as u32, rows);
                let table: Vec<i32> = made.table.iter().map(|&p| p as i32).collect();
                let kv = KvPool {
                    keys: b.bf16(pool, rank as u32, &keys),
                    values: b.bf16(pool, rope as u32, &values),
                    page_indices: b.i32(table.len() as u32, 1, &table),
                    page_indptr: b.i32(2, 1, &[0, table.len() as i32]),
                    page_size: PAGE as i32,
                    max_pages: table.len() as u32,
                    seq_stride: rank as u64,
                    head_stride: rank as u64,
                    keys_map: PageMap::IDENTITY,
                    values_map: PageMap::IDENTITY,
                };
                let positions: Vec<i32> = (have as i32..end as i32).collect();
                let page: Vec<i32> = positions
                    .iter()
                    .map(|p| table[(*p as u32 / PAGE) as usize])
                    .collect();
                let offset: Vec<i32> = positions.iter().map(|p| p % PAGE as i32).collect();
                let (pt, rt) = (
                    b.i32(r, 1, &positions),
                    b.i32(r, 1, &vec![0; rows as usize]),
                );
                let (wp, wo) = (b.i32(r, 1, &page), b.i32(r, 1, &offset));
                let (kc, kp) = (
                    b.bf16(r, rank as u32, &cut(&ckv, rank)),
                    b.bf16(r, rope as u32, &cut(&kpe, rope)),
                );
                let (hr, hp) = (heads * rank, heads * rope);
                let (qt, qp) = (
                    b.bf16(r, hr as u32, &cut(&q, hr)),
                    b.bf16(r, hp as u32, &cut(&qpe, hp)),
                );
                let ragged = RaggedTensor {
                    data: qt,
                    indptr: b.i32(2, 1, &[0, rows as i32]),
                };
                let o = b.zeros(Dtype::Bf16, r, hr as u32);
                let (h, k) = (heads as u32, rank as u32);
                if !b
                    .run(|ctx| {
                        mla::kv_append(ctx, kc, kp, &kv, wp, wo)?;
                        let read = if rows == 1 {
                            call::attention_decode(qt, qp, pt, rt, h, k, scale, o)
                        } else {
                            call::attention_prefill(ragged, qp, pt, rt, h, k, scale, o)
                        };
                        mla::flash(ctx, read.within(Some(WINDOW)), kv)
                    })
                    .unwrap()
                {
                    return;
                }
                got.extend(b.read_f32(o));
                (keys, values) = (b.read_f32(kv.keys), b.read_f32(kv.values));
                copy(&mut keys, rank, &made.folds);
                copy(&mut values, rope, &made.folds);
                (have, folded) = (end, folded + fold);
            }
            assert_eq!(read, [true, lag > 0, lag == 0], "ring, buffer, own rows");
            assert_close(&got, &want, 1e-3, 8e-3);
        }
    }
}
