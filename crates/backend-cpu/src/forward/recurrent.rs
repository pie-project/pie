//! The recurrent mixers on the host, a row at a time as their rules are written: each takes its
//! lane's state on by one row. A row at position 0 starts from a cleared state.

use poem_ir::{CacheRow, ConvOut, Def, Dtype, Ssm, ValueId};

use super::{Run, bf16, round_f16, sigmoid};

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `x` over its L2 norm, `eps` added to its square.
fn l2normed(x: &[f32], eps: f32) -> Vec<f32> {
    let square: f32 = x.iter().map(|v| v * v).sum();
    x.iter().map(|v| v / (square + eps).sqrt()).collect()
}

/// What a number that rests in a state is rounded to.
pub(super) type Rests = fn(f32) -> f32;

impl Run<'_> {
    /// The cache a recurrence's `state` is, and what a number resting in it rounds to.
    pub(super) fn state_of(&self, state: ValueId) -> Result<(usize, Rests), String> {
        let Def::Cache(c) = self.trace.values[state.0 as usize].def else {
            return Err("a recurrence over no state".into());
        };
        let CacheRow::State { dtype, .. } = self.trace.caches[c as usize] else {
            return Err("a recurrence over a cache of keys".into());
        };
        let rests: Rests = match dtype {
            Dtype::Bf16 if !self.exact => bf16,
            Dtype::F16 if !self.exact => round_f16,
            _ => |v| v,
        };
        Ok((c as usize, rests))
    }

    /// Runs `row(r, state)` over `rows` rows, `state` the `size` numbers row `r`'s lane holds,
    /// and lands what each makes as `y`. A state rests at its cache's dtype.
    fn recur(
        &mut self,
        y: ValueId,
        state: ValueId,
        [rows, size, width]: [usize; 3],
        mut row: impl FnMut(usize, &mut Vec<f32>) -> Vec<f32>,
    ) -> Result<(), String> {
        let (c, rests) = self.state_of(state)?;
        let mut out = Vec::with_capacity(rows * width);
        let mut ran = Vec::new();
        for r in 0..rows {
            let Some(seat) = self.seat(r) else {
                out.extend(std::iter::repeat_n(f32::NAN, width));
                continue;
            };
            let held = &mut self.seats[seat][c].hist;
            if self.positions[r] == 0 || held.len() != size {
                *held = vec![0.0; size];
            }
            out.extend(row(r, held));
            if !ran.contains(&seat) {
                ran.push(seat);
            }
        }
        for seat in ran {
            for v in &mut self.seats[seat][c].hist {
                *v = rests(*v);
            }
        }
        self.put(y, rows, out)
    }

    pub(super) fn ssm(&mut self, op: &Ssm) -> Result<(), String> {
        match *op {
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                coeff,
                conv_width,
                dilation,
                epilogue,
                y,
            } => {
                let (xs, w) = (self.floats(x)?, self.floats(weight)?);
                let bias = self.opt_floats(bias)?.map(|b| b.v.to_vec());
                let (taps, apart) = (conv_width as usize, dilation as usize);
                let (rows, ch) = (xs.rows, xs.width);
                if w.v.len() != ch * taps || bias.as_ref().is_some_and(|b| b.len() != ch) {
                    return Err(format!(
                        "a causal conv's taps: {} values for {ch} x {taps}",
                        w.v.len()
                    ));
                }
                // A row's own taps, a run of `taps` for each equal run of
                // channels, added to the weight's.
                let own = match self.opt_floats(coeff)? {
                    Some(k) => {
                        let groups = k.width / taps;
                        if k.rows != rows
                            || groups == 0
                            || !k.width.is_multiple_of(taps)
                            || !ch.is_multiple_of(groups)
                        {
                            return Err(format!(
                                "a causal conv's own taps: {} wide for {ch} channels of {taps} taps",
                                k.width
                            ));
                        }
                        Some((k.v.to_vec(), groups))
                    }
                    None => None,
                };
                let (x, w) = (xs.v.to_vec(), w.v.to_vec());
                let held = (taps - 1) * apart;
                self.recur(y, state, [rows, held * ch, ch], |r, state| {
                    state.extend_from_slice(&x[r * ch..][..ch]);
                    let out = (0..ch)
                        .map(|i| {
                            let mut sum = 0.0;
                            for j in 0..taps {
                                let tap = match &own {
                                    Some((k, groups)) => {
                                        let group = i / (ch / groups);
                                        w[i * taps + j] + k[(r * groups + group) * taps + j]
                                    }
                                    None => w[i * taps + j],
                                };
                                sum += tap * state[j * apart * ch + i];
                            }
                            let sum = sum + bias.as_ref().map_or(0.0, |b| b[i]);
                            match epilogue {
                                ConvOut::Silu => silu(sum),
                                ConvOut::Residual => sum + x[r * ch + i],
                                ConvOut::Plain => sum,
                            }
                        })
                        .collect();
                    state.drain(..ch);
                    out
                })
            }
            Ssm::GatedDelta {
                qkv,
                gates,
                state,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                householder,
                y,
                ..
            } => {
                let (qkv, gates) = (self.floats(qkv)?, self.floats(gates)?);
                let [kh, vh, kd, vd, updates] =
                    [k_heads, v_heads, k_dim, v_dim, householder].map(|n| n as usize);
                let wide = kh * kd * (1 + updates) + vh * vd * updates;
                if qkv.width != wide || gates.width != vh * (1 + updates) || !vh.is_multiple_of(kh)
                {
                    return Err(format!(
                        "a gated delta rule of {vh} heads over rows {} and {} wide",
                        qkv.width, gates.width
                    ));
                }
                let rows = qkv.rows;
                let (qkv, gates) = (qkv.v.to_vec(), gates.v.to_vec());
                self.recur(y, state, [rows, vh * kd * vd, vh * vd], |r, state| {
                    let row = &qkv[r * wide..][..wide];
                    let (q, row) = row.split_at(kh * kd);
                    let (k, v) = row.split_at(kh * updates * kd);
                    let (decay, beta) =
                        gates[r * vh * (1 + updates)..][..vh * (1 + updates)].split_at(vh);
                    let mut out = Vec::with_capacity(vh * vd);
                    for (head, s) in state.chunks_exact_mut(kd * vd).enumerate() {
                        // (a key head serves its run of value heads)
                        let of = head / (vh / kh);
                        s.iter_mut().for_each(|s| *s *= decay[head].exp());
                        // `S k`, `S` a row of values a key's column
                        let read = |s: &[f32], k: &[f32]| -> Vec<f32> {
                            (0..vd)
                                .map(|c| k.iter().enumerate().map(|(i, k)| k * s[i * vd + c]).sum())
                                .collect()
                        };
                        for u in 0..updates {
                            let k = l2normed(&k[(of * updates + u) * kd..][..kd], 1e-6);
                            let v = &v[(head * updates + u) * vd..][..vd];
                            let was = read(s, &k);
                            for (i, k) in k.iter().enumerate() {
                                for c in 0..vd {
                                    let delta = beta[head * updates + u] * (v[c] - was[c]);
                                    s[i * vd + c] += k * delta;
                                }
                            }
                        }
                        let q = l2normed(&q[of * kd..][..kd], 1e-6);
                        out.extend(read(s, &q).iter().map(|o| o / (kd as f32).sqrt()));
                    }
                    out
                })
            }
            Ssm::Kda {
                mixed,
                f,
                b,
                dt_bias,
                a_log,
                state,
                heads,
                head_dim,
                norm_eps,
                gate_floor,
                y,
            } => {
                let (heads, d) = (heads as usize, head_dim as usize);
                let plane = heads * d;
                let [mixed, f, b, dt_bias, a_log] = [mixed, f, b, dt_bias, a_log]
                    .map(|id| self.floats(id).map(|v| (v.rows, v.v.to_vec())));
                let ((rows, mixed), f, b) = (mixed?, f?.1, b?.1);
                let (dt_bias, a_log) = (dt_bias?.1, a_log?.1);
                self.recur(y, state, [rows, plane * d, plane], |r, state| {
                    let row = &mixed[r * 3 * plane..][..3 * plane];
                    let mut out = Vec::with_capacity(plane);
                    for h in 0..heads {
                        let part = |i: usize| &row[i * plane + h * d..][..d];
                        let (q, k) = (l2normed(part(0), norm_eps), l2normed(part(1), norm_eps));
                        let beta = sigmoid(b[r * heads + h]);
                        let rate = a_log[h].exp();
                        let kept: Vec<f32> = (0..d)
                            .map(|i| {
                                let at = h * d + i;
                                let gate = f[r * plane + at] + dt_bias[at];
                                if gate_floor == 0.0 {
                                    (-rate * softplus(gate)).exp()
                                } else {
                                    (gate_floor * sigmoid(rate * gate)).exp()
                                }
                            })
                            .collect();
                        for (cells, v) in
                            state[h * d * d..][..d * d].chunks_exact_mut(d).zip(part(2))
                        {
                            for (cell, kept) in cells.iter_mut().zip(&kept) {
                                *cell *= kept;
                            }
                            let read: f32 = cells.iter().zip(&k).map(|(s, k)| s * k).sum();
                            for (cell, k) in cells.iter_mut().zip(&k) {
                                *cell += k * beta * (v - read);
                            }
                            let read: f32 = cells.iter().zip(&q).map(|(s, q)| s * q).sum();
                            out.push(read / (d as f32).sqrt());
                        }
                    }
                    out
                })
            }
            Ssm::Mamba2 {
                xbc,
                dt,
                z,
                a_log,
                dt_bias,
                d,
                norm,
                eps,
                state,
                heads,
                groups,
                state_dim,
                y,
            } => {
                let [xbc, dt, z] = [self.floats(xbc)?, self.floats(dt)?, self.floats(z)?];
                let [heads, groups, n] = [heads, groups, state_dim].map(|n| n as usize);
                let (rows, inner, wide) = (xbc.rows, z.width, xbc.width);
                let hd = inner / heads;
                if wide != inner + 2 * groups * n || dt.width != heads || inner != hd * heads {
                    return Err(format!(
                        "a selective scan of {heads} heads over rows {wide}, {} and {inner} wide",
                        dt.width
                    ));
                }
                let [xbc, dt, z] = [xbc, dt, z].map(|of| of.v.to_vec());
                let mut stated = Vec::new();
                for (id, len) in [(a_log, heads), (dt_bias, heads), (d, heads), (norm, inner)] {
                    let of = self.floats(id)?.v;
                    if of.len() != len {
                        return Err(format!("a selective scan's {} for {len}", of.len()));
                    }
                    stated.push(of.to_vec());
                }
                let [a_log, dt_bias, d, norm] = [0, 1, 2, 3].map(|i| &stated[i]);
                self.recur(y, state, [rows, heads * hd * n, inner], |r, state| {
                    let (x, bc) = xbc[r * wide..][..wide].split_at(inner);
                    let (b, c) = bc.split_at(groups * n);
                    let z = &z[r * inner..][..inner];
                    let mut out = Vec::with_capacity(inner);
                    for (head, s) in state.chunks_exact_mut(hd * n).enumerate() {
                        let group = head / (heads / groups);
                        let (b, c) = (&b[group * n..][..n], &c[group * n..][..n]);
                        let dt = softplus(dt[r * heads + head] + dt_bias[head]);
                        let keep = (-a_log[head].exp() * dt).exp();
                        for (i, s) in s.chunks_exact_mut(n).enumerate() {
                            let (x, z) = (x[head * hd + i], z[head * hd + i]);
                            let mut read = 0.0;
                            for ((s, b), c) in s.iter_mut().zip(b).zip(c) {
                                *s = keep * *s + dt * x * b;
                                read += c * *s;
                            }
                            out.push((read + d[head] * x) * silu(z));
                        }
                    }
                    for (run, norm) in (out.chunks_exact_mut(inner / groups))
                        .zip(norm.chunks_exact(inner / groups))
                    {
                        let mean = run.iter().map(|v| v * v).sum::<f32>() / run.len() as f32;
                        for (v, norm) in run.iter_mut().zip(norm) {
                            *v *= norm / (mean + eps).sqrt();
                        }
                    }
                    out
                })
            }
            // A block's rows are its lane's in the fire; no row comes before its first.
            Ssm::DynConv {
                x,
                coeff,
                base,
                side,
                taps,
                group,
                y,
            } => {
                let (x, coeff, base) = (self.floats(x)?, self.floats(coeff)?, self.floats(base)?);
                let (side, taps) = (side as usize, taps as usize);
                let groups = x.width / group as usize;
                let lanes: Vec<_> = (0..x.rows).map(|t| self.lane_of(y, t)).collect();
                let mut out = vec![0.0; x.rows * x.width];
                for (t, out) in out.chunks_mut(x.width).enumerate() {
                    for back in 0..taps.min(t + 1) {
                        if lanes[t - back] != lanes[t] {
                            break;
                        }
                        let tap = side * taps + back;
                        for (i, o) in out.iter_mut().enumerate() {
                            let own = coeff.row(t)[tap * groups + i / group as usize];
                            *o += (base.row(tap)[i] + own) * x.row(t - back)[i];
                        }
                    }
                }
                let rows = x.rows;
                self.put(y, rows, out)
            }
        }
    }

    /// Each row's n-gram hashes over its lane's ids, the lane's last ones its state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ngram_ids(
        &mut self,
        ids: ValueId,
        state: ValueId,
        eos: i32,
        [mults, primes, offsets]: [&[u64]; 3],
        heads: usize,
        map: Option<ValueId>,
        y: ValueId,
    ) -> Result<(), String> {
        let Def::Cache(c) = self.trace.values[state.0 as usize].def else {
            return Err("an n-gram over no state".into());
        };
        let map = self.opt_floats(map)?.map(|m| m.v.to_vec());
        let of = |id: i32| -> Result<u64, String> {
            let id = usize::try_from(id).map_err(|_| "a negative token id")?;
            match &map {
                None => Ok(id as u64),
                Some(map) => (map.get(id).map(|&to| to as u64))
                    .ok_or_else(|| format!("token {id} past its map")),
            }
        };
        let ids = self.ints(ids)?.v.to_vec();
        let back = mults.len() - 1;
        let mut out = Vec::with_capacity(ids.len() * primes.len());
        for (r, &id) in ids.iter().enumerate() {
            let Some(seat) = self.seat(r) else {
                out.extend(std::iter::repeat_n(-1, primes.len()));
                continue;
            };
            let held = &mut self.seats[seat][c as usize].hist;
            if self.positions[r] == 0 || held.len() != back {
                *held = vec![eos as f32; back];
            }
            // The ids behind the row's own, newest first; past an end, ends.
            let mut gram = vec![id];
            for &before in held.iter().rev() {
                let ended = gram.len() > 1 && gram[gram.len() - 1] == eos;
                gram.push(if ended { eos } else { before as i32 });
            }
            held.push(id as f32);
            held.remove(0);
            for (head, (prime, offset)) in primes.iter().zip(offsets).enumerate() {
                let mut mixed = 0;
                for (&id, mult) in gram.iter().zip(mults).take(head / heads + 2) {
                    mixed ^= of(id)?.wrapping_mul(*mult);
                }
                out.push((mixed % prime + offset) as i32);
            }
        }
        self.put_ints(y, ids.len(), primes.len(), out);
        Ok(())
    }
}
