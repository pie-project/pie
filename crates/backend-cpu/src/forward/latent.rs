//! Latent attention, the indexers that pick its keys, and the pools they rank, on the host. A
//! lane keeps, a cache: its plain rows (`k`, and `v` or an MLA's rotated part), the rows a pool is
//! gathered from (`raw`), and the pool's closed entries (`pool`), each by position.

use poem_ir::{Attn, Blocks, Def, IndexScore, Operands, ValueId};

use super::{Held, Row, Run, dot};

/// The softmax of `scores` and the base-2 log of the sum of their exponentials; no score at all
/// is a mass of zero.
fn softmax(scores: &[f32]) -> (Vec<f32>, f32) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return (vec![0.0; scores.len()], max);
    }
    let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
    let shares = scores.iter().map(|s| (s - max).exp() / sum).collect();
    (shares, (max + sum.ln()) * std::f32::consts::LOG2_E)
}

/// The columns of `scores`, best first, the lower before its equal (both zeros equal); never
/// an unordered one (NaN).
pub(super) fn ranked(scores: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).filter(|&i| !scores[i].is_nan()).collect();
    order.sort_by(|&a, &b| {
        (scores[b].partial_cmp(&scores[a]))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order
}

/// The `top` best of `scores` as [`ranked`] orders them; none past the finite ones.
fn best(scores: &[f32], top: usize) -> Vec<i32> {
    (ranked(scores).into_iter())
        .take_while(|&i| scores[i] != f32::NEG_INFINITY)
        .take(top)
        .map(|i| i as i32)
        .collect()
}

fn at<T>(rows: &[Option<T>], i: usize) -> Result<&T, String> {
    rows.get(i)
        .and_then(Option::as_ref)
        .ok_or_else(|| format!("no row kept at {i}"))
}

fn keep<T>(rows: &mut Vec<Option<T>>, i: usize, row: T) {
    if rows.len() <= i {
        rows.resize_with(i + 1, || None);
    }
    rows[i] = Some(row);
}

impl Run<'_> {
    fn cache_at(&self, id: ValueId) -> Result<usize, String> {
        match self.trace.values[id.0 as usize].def {
            Def::Cache(c) => Ok(c as usize),
            _ => Err(format!("value {} is no cache", id.0)),
        }
    }

    /// Runs `row(t, seat, position)` over `rows` rows and collects what each makes: `width`
    /// numbers of its output and `heads` log-sum-exps, NaN where the op keeps from the row.
    fn attended(
        &mut self,
        [rows, width, heads]: [usize; 3],
        o: ValueId,
        lse: Option<ValueId>,
        row: impl Fn(&Self, usize, usize, usize) -> Result<(Vec<f32>, Vec<f32>), String>,
    ) -> Result<(), String> {
        let (mut out, mut lses) = (Vec::new(), Vec::new());
        for t in 0..rows {
            let (o, l) = match self.seat(t) {
                Some(seat) => row(self, t, seat, self.positions[t] as usize)?,
                None => (vec![f32::NAN; width], vec![f32::NAN; heads]),
            };
            out.extend(o);
            lses.extend(l);
        }
        self.put(o, rows, out)?;
        lse.map_or(Ok(()), |lse| self.put(lse, rows, lses))
    }

    pub(super) fn latent(&mut self, op: &Attn) -> Result<(), String> {
        match *op {
            Attn::MlaPlan { plan, .. } => {
                self.vals[plan.0 as usize] = Some(Held::Opaque);
                Ok(())
            }
            // A head's query against the latent its keys are made from: `W_k^T q`.
            Attn::MlaAbsorbQ {
                q_nope,
                kv_b,
                heads,
                kv_lora_rank,
                nope_dim,
                v_head_dim,
                q_latent,
            } => {
                let (q, w) = (self.floats(q_nope)?, self.floats(kv_b)?);
                let (nope, rank) = (nope_dim as usize, kv_lora_rank as usize);
                let of_head = nope + v_head_dim as usize;
                let mut out = vec![0.0f32; q.rows * heads as usize * rank];
                for (at, o) in out.chunks_mut(rank).enumerate() {
                    let (t, h) = (at / heads as usize, at % heads as usize);
                    for i in 0..nope {
                        let share = q.row(t)[h * nope + i];
                        for (o, w) in o.iter_mut().zip(w.row(h * of_head + i)) {
                            *o += share * w;
                        }
                    }
                }
                let rows = q.rows;
                self.put(q_latent, rows, out)
            }
            // A head's value from the latent it attended: `W_v c`.
            Attn::MlaAbsorbOut {
                latent,
                kv_b,
                heads,
                kv_lora_rank,
                v_head_dim,
                nope_dim,
                o,
            } => {
                let (c, w) = (self.floats(latent)?, self.floats(kv_b)?);
                let (nope, v, rank) = (
                    nope_dim as usize,
                    v_head_dim as usize,
                    kv_lora_rank as usize,
                );
                let mut out = Vec::with_capacity(c.rows * heads as usize * v);
                for t in 0..c.rows {
                    for h in 0..heads as usize {
                        let held = &c.row(t)[h * rank..][..rank];
                        out.extend((0..v).map(|i| dot(held, w.row(h * (nope + v) + nope + i))));
                    }
                }
                let rows = c.rows;
                self.put(o, rows, out)
            }
            Attn::MlaKvAppend {
                kv_c, k_pe, cache, ..
            } => {
                let c = self.cache_at(cache)?;
                for t in 0..self.floats(kv_c)?.rows {
                    let Some(seat) = self.seat(t) else { continue };
                    let latent = Row::from(self.floats(kv_c)?.row(t));
                    let turned = self.opt_floats(k_pe)?;
                    let turned = turned.map_or_else(|| Row::from([]), |k| Row::from(k.row(t)));
                    let p = self.positions[t] as usize;
                    let lane = &mut self.seats[seat][c];
                    keep(&mut lane.k, p, latent);
                    keep(&mut lane.v, p, turned);
                }
                Ok(())
            }
            Attn::MlaPaged {
                q,
                q_pe,
                selection,
                cache,
                window,
                heads,
                kv_lora_rank,
                sm_scale,
                o,
                lse,
                ..
            } => {
                let c = self.cache_at(cache)?;
                let (heads, rank) = (heads as usize, kv_lora_rank as usize);
                let rows = self.floats(q)?.rows;
                self.attended([rows, heads * rank, heads], o, lse, |run, t, seat, p| {
                    let lane = &run.seats[seat][c];
                    let keys: Vec<usize> = match selection {
                        Some(picked) => (run.ints(picked)?.row(t).iter())
                            .filter_map(|&k| usize::try_from(k).ok())
                            .collect(),
                        None => {
                            let first = window.map_or(0, |w| (p + 1).saturating_sub(w as usize));
                            (first..=p).collect()
                        }
                    };
                    let (q, turned) = (run.floats(q)?, run.floats(q_pe)?);
                    let turn = turned.width / heads;
                    let (mut out, mut lses) = (vec![0.0; heads * rank], vec![0.0; heads]);
                    for h in 0..heads {
                        let (q, turned) = (
                            &q.row(t)[h * rank..][..rank],
                            &turned.row(t)[h * turn..][..turn],
                        );
                        let scores = (keys.iter())
                            .map(|&k| {
                                let near = dot(q, at(&lane.k, k)?) + dot(turned, at(&lane.v, k)?);
                                Ok(near * sm_scale)
                            })
                            .collect::<Result<Vec<f32>, String>>()?;
                        let (shares, mass) = softmax(&scores);
                        lses[h] = mass;
                        for (&k, share) in keys.iter().zip(shares) {
                            for (o, c) in out[h * rank..][..rank].iter_mut().zip(&**at(&lane.k, k)?)
                            {
                                *o += share * c;
                            }
                        }
                    }
                    Ok((out, lses))
                })
            }
            // The keys of the blocks a row's selection names, up to its own, and of the block it
            // has not closed.
            Attn::Paged {
                q,
                cache,
                selection: Some(picked),
                selected: Some(Blocks { ratio, per_head }),
                bias: None,
                floor: None,
                ceiling: None,
                window: None,
                head_dim,
                kv_heads,
                causal: true,
                sm_scale,
                o,
                lse,
                ..
            } => {
                let c = self.cache_at(cache)?;
                let (hd, ratio) = (head_dim as usize, ratio as usize);
                let (rows, width) = (self.floats(q)?.rows, self.floats(q)?.width);
                let heads = width / hd;
                self.attended([rows, width, heads], o, lse, |run, t, seat, p| {
                    let lane = &run.seats[seat][c];
                    let row = run.ints(picked)?.row(t);
                    let own = if per_head {
                        row.len() / kv_heads as usize
                    } else {
                        row.len()
                    };
                    let (mut out, mut lses) = (vec![0.0; width], vec![0.0; heads]);
                    for h in 0..heads {
                        let kh = h * kv_heads as usize / heads;
                        let blocks = &row[if per_head { kh * own } else { 0 }..][..own];
                        let keys: Vec<usize> = (0..=p)
                            .filter(|k| {
                                *k >= (p + 1) / ratio * ratio
                                    || blocks.contains(&((k / ratio) as i32))
                            })
                            .collect();
                        let q = &run.floats(q)?.row(t)[h * hd..][..hd];
                        let scores = (keys.iter())
                            .map(|&k| Ok(dot(q, &at(&lane.k, k)?[kh * hd..][..hd]) * sm_scale))
                            .collect::<Result<Vec<f32>, String>>()?;
                        let (shares, mass) = softmax(&scores);
                        lses[h] = mass;
                        for (&k, share) in keys.iter().zip(shares) {
                            let v = &at(&lane.v, k)?[kh * hd..][..hd];
                            for (o, v) in out[h * hd..][..hd].iter_mut().zip(v) {
                                *o += share * v;
                            }
                        }
                    }
                    Ok((out, lses))
                })
            }
            Attn::IndexTopk {
                q,
                keys,
                weights,
                heads,
                head_dim,
                top_k,
                ratio,
                score,
                selection,
            } => {
                let c = self.cache_at(keys)?;
                let (heads, hd) = (heads as usize, head_dim as usize);
                let (top, ratio) = (top_k as usize, ratio.max(1) as usize);
                let width = match score {
                    IndexScore::Pooled => top,
                    IndexScore::BlockMax => heads * top,
                    IndexScore::PooledTokens => top * ratio + ratio - 1,
                };
                let rows = self.floats(q)?.rows;
                let mut out = vec![-1; rows * width];
                for (t, out) in out.chunks_mut(width).enumerate() {
                    let Some(seat) = self.seat(t) else { continue };
                    let (lane, p) = (&self.seats[seat][c], self.positions[t] as usize);
                    let q = self.floats(q)?.row(t);
                    let q = |h: usize| &q[h * hd..][..hd];
                    if score == IndexScore::BlockMax {
                        for (h, run) in out.chunks_mut(top).enumerate() {
                            let mut blocks = vec![f32::NEG_INFINITY; p / ratio + 1];
                            for k in 0..=p {
                                let near = dot(q(h), at(&lane.k, k)?);
                                blocks[k / ratio] = blocks[k / ratio].max(near);
                            }
                            blocks[p / ratio] = f32::INFINITY;
                            let mut picked = best(&blocks, top);
                            picked.sort_unstable();
                            run[..picked.len()].copy_from_slice(&picked);
                        }
                        continue;
                    }
                    let weigh = self.opt_floats(weights)?;
                    // (an entry a key is a cache's plain rows, where no pool keeps it)
                    let plain = ratio == 1 && lane.pool.is_empty();
                    let entries = if plain { &lane.k } else { &lane.pool };
                    let closed = (p + 1) / ratio;
                    let scores = (0..closed)
                        .map(|e| {
                            let entry = at(entries, e)?;
                            let near = (0..heads).map(|h| {
                                let weight = weigh.as_ref().map_or(1.0, |w| w.row(t)[h]);
                                weight * dot(q(h), entry).max(0.0)
                            });
                            Ok(near.sum())
                        })
                        .collect::<Result<Vec<f32>, String>>()?;
                    let picked = best(&scores, top);
                    if score == IndexScore::Pooled {
                        out[..picked.len()].copy_from_slice(&picked);
                        continue;
                    }
                    for (slot, block) in picked.iter().enumerate() {
                        for i in 0..ratio {
                            out[slot * ratio + i] = block * ratio as i32 + i as i32;
                        }
                    }
                    for (slot, k) in (closed * ratio..=p).enumerate() {
                        out[top * ratio + slot] = k as i32;
                    }
                }
                self.put_ints(selection, rows, width, out);
                Ok(())
            }
            Attn::PoolBoundary {
                positions,
                ratio,
                boundary_pos,
                boundary_req,
                boundary_rope,
                ..
            } => {
                let at = self.ints(positions)?;
                let (rows, ratio) = (at.rows, ratio as i32);
                let at = at.v.to_vec();
                let closes: Vec<bool> = (0..rows)
                    .map(|t| self.seat(t).is_some() && (at[t] + 1) % ratio == 0)
                    .collect();
                let of = |f: &dyn Fn(usize) -> i32| -> Vec<i32> {
                    (0..rows)
                        .map(|t| if closes[t] { f(t) } else { -1 })
                        .collect()
                };
                let lanes = |t: usize| self.rows.map_or(0, |rows| rows.token[t] as i32);
                let (pos, req, rope) = (of(&|t| at[t]), of(&lanes), of(&|t| at[t] + 1 - ratio));
                self.put_ints(boundary_pos, rows, 1, pos);
                self.put_ints(boundary_req, rows, 1, req);
                self.put_ints(boundary_rope, rows, 1, rope);
                Ok(())
            }
            Attn::PoolStateWrite {
                kv, score, pages, ..
            } => {
                let c = self.cache_at(pages)?;
                for t in 0..self.floats(kv)?.rows {
                    let Some(seat) = self.seat(t) else { continue };
                    let row = (
                        Row::from(self.floats(kv)?.row(t)),
                        Row::from(self.floats(score)?.row(t)),
                    );
                    let p = self.positions[t] as usize;
                    keep(&mut self.seats[seat][c].raw, p, row);
                }
                Ok(())
            }
            Attn::PoolGather {
                boundary_pos,
                pages,
                ape,
                head_dim,
                ratio,
                entries,
                ..
            } => {
                let c = self.cache_at(pages)?;
                let (hd, ratio) = (head_dim as usize, ratio as usize);
                let ape = self.opt_floats(ape)?.map(|ape| ape.v.to_vec());
                self.pooled(boundary_pos, entries, hd, |run, seat, last| {
                    let raw = &run.seats[seat][c].raw;
                    // Rows of two series: the block before through the first, its own through
                    // the second.
                    let series = at(raw, last)?.0.len() / hd;
                    let first = (last + 1).saturating_sub(series * ratio);
                    (0..hd)
                        .map(|i| {
                            let col = |k: usize| {
                                let back = (last - k) / ratio;
                                i + (series - 1 - back) * hd
                            };
                            let scores = (first..=last)
                                .map(|k| {
                                    let place = (ape.as_ref())
                                        .map_or(0.0, |ape| ape[k % ratio * series * hd + col(k)]);
                                    Ok(at(raw, k)?.1[col(k)] + place)
                                })
                                .collect::<Result<Vec<f32>, String>>()?;
                            let (shares, _) = softmax(&scores);
                            (first..=last)
                                .zip(shares)
                                .map(|(k, share)| Ok(share * at(raw, k)?.0[col(k)]))
                                .sum()
                        })
                        .collect()
                })
            }
            Attn::IndexBlockMean {
                boundary_pos,
                keys,
                head_dim,
                ratio,
                entries,
                ..
            } => {
                let (c, hd) = (self.cache_at(keys)?, head_dim as usize);
                self.pooled(boundary_pos, entries, hd, |run, seat, last| {
                    let kept = &run.seats[seat][c].k;
                    (0..hd)
                        .map(|i| {
                            let sum = (last + 1 - ratio as usize..=last)
                                .map(|k| Ok(at(kept, k)?[i]))
                                .sum::<Result<f32, String>>()?;
                            Ok(sum / ratio as f32)
                        })
                        .collect()
                })
            }
            Attn::PoolKvAppend {
                entries,
                boundary_pos,
                pool,
                ratio,
                ..
            } => {
                let (c, ratio) = (self.cache_at(pool)?, ratio as usize);
                for t in 0..self.floats(entries)?.rows {
                    let last = self.ints(boundary_pos)?.v[t];
                    let (Some(seat), Ok(last)) = (self.seat(t), usize::try_from(last)) else {
                        continue;
                    };
                    let entry = Row::from(self.floats(entries)?.row(t));
                    keep(&mut self.seats[seat][c].pool, last / ratio, entry);
                }
                Ok(())
            }
            Attn::PoolLse {
                q,
                selection,
                entries,
                ratio,
                heads,
                head_dim,
                sm_scale,
                o,
                lse,
                ..
            } => {
                let c = self.cache_at(entries)?;
                let (heads, hd) = (heads as usize, head_dim as usize);
                let rows = self.floats(q)?.rows;
                self.attended(
                    [rows, heads * hd, heads],
                    o,
                    Some(lse),
                    |run, t, seat, p| {
                        let pool = &run.seats[seat][c].pool;
                        let picked: Vec<usize> = match selection {
                            Some(picked) => (run.ints(picked)?.row(t).iter())
                                .filter_map(|&e| usize::try_from(e).ok())
                                .collect(),
                            None => (0..(p + 1) / ratio as usize).collect(),
                        };
                        let (mut out, mut lses) = (vec![0.0; heads * hd], vec![0.0; heads]);
                        for h in 0..heads {
                            let q = &run.floats(q)?.row(t)[h * hd..][..hd];
                            let scores = (picked.iter())
                                .map(|&e| Ok(dot(q, at(pool, e)?) * sm_scale))
                                .collect::<Result<Vec<f32>, String>>()?;
                            let (shares, mass) = softmax(&scores);
                            lses[h] = mass;
                            for (&e, share) in picked.iter().zip(shares) {
                                for (o, v) in out[h * hd..][..hd].iter_mut().zip(&**at(pool, e)?) {
                                    *o += share * v;
                                }
                            }
                        }
                        Ok((out, lses))
                    },
                )
            }
            // Where a lane's skipped rows end, kept as its state; a row that reads them starts there.
            Attn::ReplayFloor {
                positions,
                state,
                mark,
                floor,
            } => {
                let c = self.cache_at(state)?;
                let rows = self.ints(positions)?.rows;
                let mut out = vec![-1; rows];
                for (t, out) in out.iter_mut().enumerate() {
                    let Some(seat) = self.seat(t) else { continue };
                    let p = self.positions[t];
                    let kept = &mut self.seats[seat][c].hist;
                    if p == 0 || kept.is_empty() {
                        *kept = vec![0.0];
                    }
                    if mark {
                        *kept = vec![(p + 1) as f32];
                    }
                    *out = kept[0] as i32;
                }
                self.put_ints(floor, rows, 1, out);
                Ok(())
            }
            Attn::KvEnds {
                request_of_token,
                ends,
                ..
            } => {
                let rows = self.ints(request_of_token)?.rows;
                let lanes: Vec<_> = (0..rows).map(|t| self.lane_of(ends, t)).collect();
                let out = (0..rows)
                    .map(|t| {
                        let of_lane = (0..rows).filter(|&r| lanes[r] == lanes[t]);
                        of_lane.map(|r| self.positions[r]).max().unwrap_or(-1)
                    })
                    .collect();
                self.put_ints(ends, rows, 1, out);
                Ok(())
            }
            // A sink is one more key a head, its score stated and its value nothing.
            Attn::WindowSink {
                q,
                positions,
                cache,
                sink,
                window,
                head_dim,
                sm_scale,
                o,
                ..
            } => {
                let (c, hd) = (self.cache_at(cache)?, head_dim as usize);
                let (rows, width) = (self.floats(q)?.rows, self.floats(q)?.width);
                self.attended([rows, width, width / hd], o, None, |run, t, seat, _| {
                    let lane = &run.seats[seat][c];
                    let last = run.ints(positions)?.v[t] as usize;
                    let keys = (last + 1).saturating_sub(window as usize)..=last;
                    let mut out = vec![0.0; width];
                    for (h, out) in out.chunks_mut(hd).enumerate() {
                        let q = &run.floats(q)?.row(t)[h * hd..][..hd];
                        let kv_heads = at(&lane.k, last)?.len() / hd;
                        let kh = h * kv_heads / (width / hd);
                        let mut scores = (keys.clone())
                            .map(|k| Ok(dot(q, &at(&lane.k, k)?[kh * hd..][..hd]) * sm_scale))
                            .collect::<Result<Vec<f32>, String>>()?;
                        scores.push(run.floats(sink)?.v[h]);
                        let (shares, _) = softmax(&scores);
                        for (k, share) in keys.clone().zip(shares) {
                            for (o, v) in out.iter_mut().zip(&at(&lane.v, k)?[kh * hd..][..hd]) {
                                *o += share * v;
                            }
                        }
                    }
                    Ok((out, Vec::new()))
                })
            }
            _ => Err(format!("`{}` has no host forward", Operands::name(op))),
        }
    }

    /// The pool entry each row of `boundary_pos` closes, `entry(seat, its last position)`; a row
    /// that closes none makes nothing a reader may look at.
    fn pooled(
        &mut self,
        boundary_pos: ValueId,
        entries: ValueId,
        width: usize,
        entry: impl Fn(&Self, usize, usize) -> Result<Vec<f32>, String>,
    ) -> Result<(), String> {
        let rows = self.ints(boundary_pos)?.rows;
        let mut out = Vec::with_capacity(rows * width);
        for t in 0..rows {
            let last = usize::try_from(self.ints(boundary_pos)?.v[t]);
            match (self.seat(t), last) {
                (Some(seat), Ok(last)) => out.extend(entry(self, seat, last)?),
                _ => out.extend(std::iter::repeat_n(f32::NAN, width)),
            }
        }
        self.put(entries, rows, out)
    }
}
