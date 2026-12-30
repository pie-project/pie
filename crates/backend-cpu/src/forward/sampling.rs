//! What a drafter picks on the host.

use poem_ir::Sampling;

use super::{Run, dot, latent::ranked};

/// The column of a row's largest value, the first of equals.
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as i32
}

impl Run<'_> {
    pub(super) fn sampling(&mut self, op: &Sampling) -> Result<(), String> {
        match op {
            Sampling::Argmax { xs, y } => {
                let of = xs
                    .iter()
                    .map(|&x| self.floats(x))
                    .collect::<Result<Vec<_>, _>>()?;
                let rows = of.first().ok_or("an argmax over nothing")?.rows;
                let picks = (0..rows)
                    .flat_map(|r| of.iter().map(move |x| argmax(x.row(r))))
                    .collect();
                self.put_ints(*y, rows, xs.len(), picks);
                Ok(())
            }
            Sampling::TopK {
                x,
                k,
                values,
                indices,
            } => {
                let of = self.floats(*x)?;
                let (rows, k) = (of.rows, *k as usize);
                let (mut best, mut at) = (Vec::new(), Vec::new());
                for r in 0..rows {
                    let row = of.row(r);
                    // a row no lane reads out holds no number to rank
                    let order = ranked(row);
                    let picked = |i: usize| order.get(i).copied();
                    best.extend((0..k).map(|i| picked(i).map_or(f32::NAN, |c| row[c])));
                    at.extend((0..k).map(|i| picked(i).map_or(-1, |c| c as i32)));
                }
                self.put_ints(*indices, rows, k, at);
                self.put(*values, rows, best)
            }
            Sampling::MarkovWalk {
                logits,
                tokens,
                positions,
                ends,
                embed,
                head,
                block,
                biased,
                picks,
            } => {
                let of = self.floats(*logits)?;
                let (embed, head) = (self.floats(*embed)?, self.floats(*head)?);
                let (tokens, positions, ends) = (
                    self.ints(*tokens)?.v,
                    self.ints(*positions)?.v,
                    self.ints(*ends)?.v,
                );
                let (rows, mut out, mut picked) = (of.rows, Vec::new(), Vec::new());
                for r in 0..rows {
                    if self.dead(*picks, r) {
                        out.extend(std::iter::repeat_n(f32::NAN, of.width));
                        picked.push(-1);
                        continue;
                    }
                    let first = positions[r] == ends[r] + 1 - *block as i32;
                    let before = if first { tokens[r] } else { picked[r - 1] };
                    let of_token = embed.row(before as usize);
                    let row: Vec<f32> = (of.row(r).iter().enumerate())
                        .map(|(t, l)| l + dot(head.row(t), of_token))
                        .collect();
                    picked.push(argmax(&row));
                    out.extend(row);
                }
                self.put_ints(*picks, rows, 1, picked);
                self.put(*biased, rows, out)
            }
            Sampling::SelectorWalk {
                cand,
                unary,
                hp,
                tokens,
                pred,
                succ,
                first,
                picks,
            } => {
                let (cand, unary, tokens) =
                    (self.ints(*cand)?, self.floats(*unary)?, self.ints(*tokens)?);
                let (hp, pred, succ) = (
                    self.opt_floats(*hp)?,
                    self.floats(*pred)?,
                    self.floats(*succ)?,
                );
                let rows = unary.rows;
                let mut picked: Vec<i32> = Vec::with_capacity(rows);
                // The row's lane, its place in the lane's block, and the token before its own.
                let (mut lane, mut depth, mut before) = (None, 0, -1);
                for (r, &own_token) in tokens.v.iter().enumerate() {
                    let own = self.lane_of(*picks, r);
                    if r == 0 || own != lane {
                        (lane, depth, before) = (own, 0, own_token);
                    }
                    let place = depth;
                    depth += 1;
                    if self.dead(*picks, r) || place < *first {
                        picked.push(-1);
                        continue;
                    }
                    let of_token = pred.row(before as usize);
                    let mixed: Vec<f32> = match &hp {
                        Some(hp) => of_token.iter().zip(hp.row(r)).map(|(p, h)| p * h).collect(),
                        None => of_token.to_vec(),
                    };
                    let cands = cand.row(r);
                    let scores: Vec<f32> = (cands.iter().zip(unary.row(r)))
                        .map(|(&c, u)| u + dot(&mixed, succ.row(c as usize)))
                        .collect();
                    before = cands[argmax(&scores) as usize];
                    picked.push(before);
                }
                self.put_ints(*picks, rows, 1, picked);
                Ok(())
            }
        }
    }
}
