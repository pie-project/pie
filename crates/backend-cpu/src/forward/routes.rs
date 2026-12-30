//! The experts a token goes to, on the host.

use poem_ir::{Linear, Operands, RouteGroups, RouteScore};

use super::{Run, latent::ranked, sigmoid};

/// Every expert outside the `g.kept` best of `g.count` equal groups, a group
/// scored by its two best keys, set below any pick.
fn keep_best_groups(keyed: &mut [f32], g: RouteGroups) {
    let size = keyed.len() / g.count as usize;
    let score = |group: &[f32]| {
        let mut best = group.to_vec();
        best.sort_by(|a, b| b.total_cmp(a));
        best.iter().take(2).sum::<f32>()
    };
    let scores: Vec<f32> = keyed.chunks(size).map(score).collect();
    for (at, group) in keyed.chunks_mut(size).enumerate() {
        let ahead = (scores.iter().enumerate())
            .filter(|&(i, &s)| s > scores[at] || (s == scores[at] && i < at))
            .count();
        if ahead >= g.kept as usize {
            group.fill(f32::NEG_INFINITY);
        }
    }
}

impl Run<'_> {
    /// A row's experts and their weights: the `top_k` best by score plus bias, the first of two
    /// alike before the second (a hashed route's stand in its table instead), then a sink's own.
    pub(super) fn moe_route(&mut self, op: &Linear) -> Result<(), String> {
        let &Linear::MoeRoute {
            ids,
            table,
            logits,
            bias,
            scale,
            experts,
            top_k,
            score,
            groups,
            routes,
            weights,
        } = op
        else {
            return Err(format!("`{}` has no host forward", Operands::name(op)));
        };
        let l = self.floats(logits)?;
        let bias = self.opt_floats(bias)?.map(|b| b.v.to_vec());
        // A sink's gain is one number, any other's a number an expert.
        let gain = self.opt_floats(scale)?.map(|g| g.v.to_vec());
        let (e, k) = (experts as usize, top_k as usize);
        let sink = match score {
            RouteScore::SigmoidSink { sink, .. } => sink as usize,
            _ => 0,
        };
        if l.width < e + sink {
            return Err(format!(
                "a router's row of {} is short of {e} routed and {sink} sink experts",
                l.width
            ));
        }
        let (mut picks, mut ws) = (Vec::new(), Vec::new());
        for t in 0..l.rows {
            if self.dead(routes, t) {
                picks.extend(std::iter::repeat_n(-1, k + sink));
                ws.extend(std::iter::repeat_n(f32::NAN, k + sink));
                continue;
            }
            let scores: Vec<f32> = (l.row(t)[..e + sink].iter())
                .map(|&x| match score {
                    // (the picks' softmax is taken once they are known)
                    RouteScore::Softmax => x,
                    RouteScore::Sigmoid { .. } | RouteScore::SigmoidSink { .. } => sigmoid(x),
                    RouteScore::SqrtSoftplus { .. } | RouteScore::Hash { .. } => {
                        (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt()
                    }
                })
                .collect();
            let mut taken: Vec<usize> = if let RouteScore::Hash { vocab, .. } = score {
                let (Some(ids), Some(table)) = (ids, table) else {
                    return Err("a hashed route without its ids and table".into());
                };
                let id = usize::try_from(self.ints(ids)?.v[t]).unwrap_or(usize::MAX);
                if id >= vocab as usize {
                    return Err("a token past its route's table".into());
                }
                let table = self.floats(table)?;
                table.v[id * k..][..k].iter().map(|&e| e as usize).collect()
            } else {
                let mut keyed: Vec<f32> = (0..e)
                    .map(|i| scores[i] + bias.as_ref().map_or(0.0, |b| b[i]))
                    .collect();
                if let Some(g) = groups {
                    keep_best_groups(&mut keyed, g);
                }
                let mut order = ranked(&keyed);
                if order.len() < k {
                    return Err(format!(
                        "{} experts scored of the {k} a row takes",
                        order.len()
                    ));
                }
                order.truncate(k);
                order
            };
            taken.extend(e..e + sink);
            let sum = || taken.iter().map(|&at| scores[at]).sum::<f32>();
            let weigh: Box<dyn Fn(f32) -> f32> = match score {
                RouteScore::Softmax => {
                    let max = taken.iter().map(|&at| scores[at]).fold(f32::MIN, f32::max);
                    let sum: f32 = taken.iter().map(|&at| (scores[at] - max).exp()).sum();
                    Box::new(move |s| (s - max).exp() / sum)
                }
                RouteScore::SigmoidSink { scaling, .. } => {
                    let gain = gain.as_ref().map_or(1.0, |g| g[0]);
                    let factor = scaling * gain / (sum() + 1e-20);
                    Box::new(move |s| s * factor)
                }
                RouteScore::Sigmoid {
                    renormalize,
                    scaling,
                }
                | RouteScore::SqrtSoftplus {
                    renormalize,
                    scaling,
                }
                | RouteScore::Hash {
                    renormalize,
                    scaling,
                    ..
                } => {
                    let sum = if renormalize { sum() + 1e-20 } else { 1.0 };
                    Box::new(move |s| s / sum * scaling)
                }
            };
            let own = |at: usize| match (score, &gain) {
                (RouteScore::SigmoidSink { .. }, _) | (_, None) => 1.0,
                (_, Some(gain)) => gain[at],
            };
            ws.extend(taken.iter().map(|&at| weigh(scores[at]) * own(at)));
            picks.extend(taken.iter().map(|&at| at as i32));
        }
        let rows = l.rows;
        self.put_ints(routes, rows, k + sink, picks);
        self.put(weights, rows, ws)
    }
}
