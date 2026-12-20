//! The host's draws the speech programs share: a seeded stream of draws,
//! log-probabilities, classifier-free guidance in logit or log-probability
//! space, and a code drawn among the likeliest at a temperature.

/// A deterministic stream of draws.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// The next 64 bits of the stream.
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A draw in (0, 1).
    pub fn unit(&mut self) -> f64 {
        ((self.bits() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// A standard normal draw.
    pub fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }

    /// A standard Gumbel draw, as torch's samplers make one off a uniform
    /// draw `u`: `-ln(-ln(u + 1e-10) + 1e-10)`.
    pub fn gumbel(&mut self) -> f32 {
        let u = self.unit() as f32;
        -(-(u + 1e-10).ln() + 1e-10).ln()
    }
}

/// The index of `x`'s largest value, the first among equals.
pub fn argmax(x: &[f32]) -> u32 {
    x.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0 as u32
}

/// `x` as log-probabilities, in place.
pub fn log_softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = x.iter().map(|v| (v - max).exp()).sum();
    let log = max + sum.ln();
    for v in x.iter_mut() {
        *v -= log;
    }
}

/// `cond`'s logits guided away from `uncond`'s by `weight`:
/// `cond + weight * (cond - uncond)`.
pub fn guide_logits(cond: &[f32], uncond: &[f32], weight: f32) -> Vec<f32> {
    cond.iter()
        .zip(uncond)
        .map(|(&c, &u)| c + weight * (c - u))
        .collect()
}

/// `cond` guided away from `uncond` by `weight` in log-probability space,
/// in place: each made log-probabilities, then `cond + weight * (cond -
/// uncond)` made log-probabilities again. `uncond` is left as its
/// log-probabilities.
pub fn guide_log_probs(cond: &mut [f32], uncond: &mut [f32], weight: f32) {
    log_softmax(cond);
    if weight == 0.0 {
        return;
    }
    log_softmax(uncond);
    for (c, &u) in cond.iter_mut().zip(uncond.iter()) {
        *c += weight * (*c - u);
    }
    log_softmax(cond);
}

/// How a code is drawn off its logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    /// The temperature of a draw; 0 takes the argmax.
    pub temperature: f32,
    /// The likeliest share of the codes a draw is among (1: every code).
    pub top_share: f32,
    /// The likeliest codes holding this share of the mass are kept (1:
    /// every code).
    pub top_p: f32,
    /// Codes less likely than this share of the likeliest are dropped (0:
    /// none).
    pub min_p: f32,
}

impl Draw {
    /// A draw at `temperature` among every code.
    pub fn at(temperature: f32) -> Draw {
        Draw {
            temperature,
            top_share: 1.0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

/// A code drawn off `logits` as `by` says, `unit` a draw in [0, 1): their
/// argmax at temperature 0; else, at the temperature, among the likeliest
/// `top_share` of the codes, then those at least `min_p` of the likeliest,
/// then the likeliest holding `top_p` of the mass, each kept code by its
/// probability.
pub fn draw(logits: &[f32], by: Draw, unit: f64) -> u32 {
    if by.temperature == 0.0 || logits.is_empty() {
        return argmax(logits);
    }
    let scaled: Vec<f32> = logits.iter().map(|&l| l / by.temperature).collect();
    let top = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = scaled.iter().map(|&l| f64::from(l - top).exp()).collect();
    // top-share: only the likeliest `top_share` of the codes.
    if by.top_share < 1.0 {
        let keep = ((by.top_share * probs.len() as f32).ceil() as usize).clamp(1, probs.len());
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        for &i in &order[keep..] {
            probs[i] = 0.0;
        }
    }
    // min-p: codes less likely than `min_p` of the likeliest are dropped.
    let floor = f64::from(by.min_p) * probs.iter().copied().fold(0.0, f64::max);
    for p in probs.iter_mut() {
        if *p < floor {
            *p = 0.0;
        }
    }
    // top-p: the likeliest codes holding `top_p` of the mass are kept.
    if by.top_p < 1.0 {
        let total: f64 = probs.iter().sum();
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[a].total_cmp(&probs[b]));
        let mut below = 0.0;
        for &i in &order {
            below += probs[i] / total;
            if below <= 1.0 - f64::from(by.top_p) {
                probs[i] = 0.0;
            } else {
                break;
            }
        }
    }
    let total: f64 = probs.iter().sum();
    let mut at = unit * total;
    for (i, &p) in probs.iter().enumerate() {
        if at < p {
            return i as u32;
        }
        at -= p;
    }
    argmax(&scaled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_probabilities_sum_to_one_and_guidance_leans_from_the_unguided() {
        let mut x = vec![1.0, 2.0, 3.0];
        log_softmax(&mut x);
        let sum: f32 = x.iter().map(|v| v.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        let (mut c, mut u) = (vec![0.0, 1.0, 0.0], vec![0.0, 2.0, 0.0]);
        guide_log_probs(&mut c, &mut u, 2.0);
        let sum: f32 = c.iter().map(|v| v.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-5, "{sum}");
        // The unguided likes code 1 more than the guided: guidance lowers it.
        let mut plain = vec![0.0, 1.0, 0.0];
        log_softmax(&mut plain);
        assert!(c[1] < plain[1]);
        assert_eq!(guide_logits(&[1.0, 2.0], &[1.0, 0.0], 0.5), vec![1.0, 3.0]);
    }

    #[test]
    fn a_draw_is_among_the_likeliest_share_and_greedy_at_temperature_zero() {
        let logits = [0.0, 3.0, 2.9, 1.0, -1.0];
        assert_eq!(draw(&logits, Draw::at(0.0), 0.7), 1);
        // A share of 0.4 keeps two of the five codes: 1 and 2, whatever
        // the draw.
        let by = Draw {
            top_share: 0.4,
            ..Draw::at(1.0)
        };
        let mut rng = Rng::new(7);
        for _ in 0..200 {
            let code = draw(&logits, by, rng.unit());
            assert!(code == 1 || code == 2, "{code}");
        }
        // Every code is reached with all of them kept.
        let mut seen = [false; 5];
        for _ in 0..4000 {
            seen[draw(&logits, Draw::at(1.0), rng.unit()) as usize] = true;
        }
        assert!(seen.iter().all(|&s| s), "{seen:?}");
    }
}
