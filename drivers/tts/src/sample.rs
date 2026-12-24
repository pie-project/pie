//! The host's draws the speech programs share: a seeded stream of draws,
//! log-probabilities, classifier-free guidance in the form each release
//! writes it ([`Form`]), over logits, log-probabilities or a flow's
//! velocities, and a code drawn among the likeliest at a temperature.

use serde::Deserialize;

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

/// How guided (`c`) and unguided (`u`) values (logits, log-probabilities,
/// a flow's velocities) combine under a weight
/// `w`, in the float expression the release computes, so the sum rounds as
/// its does: `push`, `c + (c - u) w`; `blend`, `(1 + w) c - w u`;
/// `from_uncond`, `u + w (c - u)` (its weight on the release's own scale,
/// where 1 is the guided velocity alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Form {
    Push,
    Blend,
    FromUncond,
}

impl Form {
    /// `c` and `u` combined under `w`.
    #[must_use]
    pub fn guide(self, c: f32, u: f32, w: f32) -> f32 {
        self.guide_held(c, u, w, Held::F32)
    }

    /// `c` and `u` combined under `w`, each operation landing `held`.
    #[must_use]
    pub fn guide_held(self, c: f32, u: f32, w: f32, held: Held) -> f32 {
        let r = |x: f32| held.round(x);
        match self {
            Form::Push => r(c + r(r(c - u) * w)),
            Form::Blend => r(r((1.0 + w) * c) - r(w * u)),
            Form::FromUncond => r(u + r(w * r(c - u))),
        }
    }
}

/// The float a release holds its flow in, as torch's tensors of that dtype
/// hold it: the noise drawn, the time the velocity reads, and each step's
/// sums, each operation computed in f32 and landing rounded to nearest, ties
/// to even. Each model states its release's (F5-TTS's `load_checkpoint`
/// casts the CFM to fp16 on CUDA, and torchdiffeq hands the model its time
/// at the state's dtype; Chatterbox's S3Gen steps at its estimator's f32;
/// VoxCPM2 at its config's bf16).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Held {
    F32,
    F16,
    Bf16,
}

impl Held {
    /// `x` as the dtype holds it.
    #[must_use]
    pub fn round(self, x: f32) -> f32 {
        match self {
            Held::F32 => x,
            Held::F16 => to_f16(x),
            Held::Bf16 => to_bf16(x),
        }
    }
}

/// `x` rounded to the nearest bf16, ties to even, widened back.
fn to_bf16(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    f32::from_bits((bits.wrapping_add(0x7fff + lsb)) & 0xffff_0000)
}

/// `x` rounded to the nearest f16, ties to even (overflow to infinity,
/// subnormals on their 2^-24 grid), widened back.
fn to_f16(x: f32) -> f32 {
    let a = x.abs();
    if !x.is_finite() {
        x
    } else if a >= 65520.0 {
        f32::INFINITY.copysign(x)
    } else if a < 6.103_515_6e-5 {
        // below f16's least normal: its subnormals, 2^-24 apart
        let q = 5.960_464_5e-8_f32;
        ((x / q).round_ties_even() * q).copysign(x)
    } else {
        let bits = x.to_bits();
        let lsb = (bits >> 13) & 1;
        f32::from_bits((bits + 0x0fff + lsb) & !0x1fff)
    }
}

/// `cond` guided from `uncond` by `weight` in `form`, each value its own.
pub fn guide(form: Form, cond: &[f32], uncond: &[f32], weight: f32) -> Vec<f32> {
    cond.iter()
        .zip(uncond)
        .map(|(&c, &u)| form.guide(c, u, weight))
        .collect()
}

/// `cond` guided from `uncond` by `weight` in `form` in log-probability
/// space, in place: each made log-probabilities, then combined and made
/// log-probabilities again. `uncond` is left as its log-probabilities.
/// Weight 0 is no guidance: `cond`'s log-probabilities alone.
pub fn guide_log_probs(form: Form, cond: &mut [f32], uncond: &mut [f32], weight: f32) {
    log_softmax(cond);
    if weight == 0.0 {
        return;
    }
    log_softmax(uncond);
    for (c, &u) in cond.iter_mut().zip(uncond.iter()) {
        *c = form.guide(*c, u, weight);
    }
    log_softmax(cond);
}

/// How a codec's codes are drawn on the host, as a model's meta states it:
/// a penalty on the codes said, the temperature, then the likeliest codes
/// kept. What a model leaves unstated keeps every code.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct CodeSampling {
    pub temperature: f32,
    /// The likeliest codes a draw is among (0: every code).
    #[serde(default)]
    pub top_k: usize,
    #[serde(default)]
    pub min_p: f32,
    #[serde(default = "whole")]
    pub top_p: f32,
    /// What a code said before is made less likely by (1: nothing).
    #[serde(default = "whole")]
    pub repetition_penalty: f32,
    /// The last frames whose codes are penalized (0: every one).
    #[serde(default)]
    pub repetition_window: usize,
    /// The first books of a frame whose codes are penalized (0: every one).
    #[serde(default)]
    pub repetition_books: usize,
}

const fn whole() -> f32 {
    1.0
}

impl CodeSampling {
    /// The code drawn off `logits`, `said` the codes that are penalized,
    /// `unit` a draw in [0, 1). The penalty is ahead of the temperature, as
    /// every release served here draws (Transformers' processors ahead of
    /// its warpers for Qwen3-TTS and Chatterbox; ZONOS3-Mini-hf@e39d30df
    /// `modeling_zonos3.py` `_sample_row`), and counts a code once however
    /// often it was said.
    pub fn draw(self, logits: &mut [f32], said: &[u32], unit: f64) -> u32 {
        let penalty = self.repetition_penalty;
        let mut seen = vec![false; logits.len()];
        for &code in said {
            if let Some(s) = seen.get_mut(code as usize) {
                *s = true;
            }
        }
        for (l, _) in logits.iter_mut().zip(&seen).filter(|(_, s)| **s) {
            *l = if *l < 0.0 { *l * penalty } else { *l / penalty };
        }
        let by = Draw {
            top_k: self.top_k,
            min_p: self.min_p,
            top_p: self.top_p,
            ..Draw::at(self.temperature)
        };
        draw(logits, by, unit)
    }
}

/// How a code is drawn off its logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    /// The temperature of a draw; 0 takes the argmax.
    pub temperature: f32,
    /// The likeliest codes a draw is among, and those as likely as the last
    /// of them (0: every code).
    pub top_k: usize,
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
            top_k: 0,
            top_share: 1.0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

/// A code drawn off `logits` as `by` says, `unit` a draw in [0, 1): their
/// argmax at temperature 0; else, at the temperature, among the likeliest
/// `top_k`, then `top_share` of the codes, then those at least `min_p` of the likeliest,
/// then the likeliest holding `top_p` of the mass, each kept code by its
/// probability.
pub fn draw(logits: &[f32], by: Draw, unit: f64) -> u32 {
    if by.temperature == 0.0 || logits.is_empty() {
        return argmax(logits);
    }
    let scaled: Vec<f32> = logits.iter().map(|&l| l / by.temperature).collect();
    let top = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = scaled.iter().map(|&l| f64::from(l - top).exp()).collect();
    if (1..probs.len()).contains(&by.top_k) {
        let mut order = probs.clone();
        let (_, &mut least, _) = order.select_nth_unstable_by(by.top_k - 1, |a, b| b.total_cmp(a));
        for p in probs.iter_mut().filter(|p| **p < least) {
            *p = 0.0;
        }
    }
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

/// A draw among a distribution's likeliest codes: at most `top_k` of them,
/// and of those the ones whose own mass and all likelier codes' is within
/// `top_p` of the whole distribution's (so the code that crosses it is
/// dropped); always the likeliest.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Within {
    /// The temperature of a draw; 0 takes the argmax.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Within {
    /// The code drawn off `logits`, `unit` a draw in [0, 1).
    pub fn draw(self, logits: &[f32], unit: f64) -> u32 {
        if self.temperature == 0.0 || logits.is_empty() {
            return argmax(logits);
        }
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mass = |l: f32| (f64::from(l - top) / f64::from(self.temperature)).exp();
        let total: f64 = logits.iter().map(|&l| mass(l)).sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let mut kept = 0.0;
        let mut among = Vec::new();
        for (rank, &code) in order.iter().take(self.top_k.max(1)).enumerate() {
            let p = mass(logits[code]);
            if rank > 0 && (kept + p) / total > f64::from(self.top_p) {
                break;
            }
            kept += p;
            among.push((code, p));
        }
        let mut at = unit * kept;
        for &(code, p) in &among {
            if at < p {
                return code as u32;
            }
            at -= p;
        }
        order[0] as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Awkward velocities and weights, the same each run.
    fn draws() -> impl Iterator<Item = (f32, f32, f32)> {
        let mut z = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            ((z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 7.3
        };
        (0..4096).map(move |_| (next(), next(), next().abs() / 3.0))
    }

    #[test]
    fn each_form_rounds_as_its_release_writes_it() {
        let bits = |a: f32, b: f32| a.to_bits() == b.to_bits();
        let mut apart = false;
        for (c, u, w) in draws() {
            // F5-TTS: `pred + (pred - null_pred) * cfg_strength`.
            assert!(bits(Form::Push.guide(c, u, w), c + (c - u) * w));
            // Chatterbox's T3 codes: `cond + cfg * (cond - uncond)`.
            assert!(bits(Form::Push.guide(c, u, w), c + w * (c - u)));
            // OmniVoice, on log-probabilities: `c_log_probs + guidance_scale
            // * (c_log_probs - u_log_probs)`.
            assert!(bits(Form::Push.guide(c, u, w), c + w * (c - u)));
            // Chatterbox's flow: `(1.0 + cfg_rate) * dxdt - cfg_rate * cfg_dxdt`.
            assert!(bits(Form::Blend.guide(c, u, w), (1.0 + w) * c - w * u));
            // VoxCPM2 (`st_star` 1): `cfg_dphi_dt * st_star + cfg_value *
            // (dphi_dt - cfg_dphi_dt * st_star)`.
            let st = 1.0f32;
            assert!(bits(
                Form::FromUncond.guide(c, u * st, w),
                u * st + w * (c - u * st)
            ));
            apart |= !bits(Form::Push.guide(c, u, w), Form::Blend.guide(c, u, w));
        }
        // The forms are one sum, rounded apart: which one is stated matters.
        assert!(apart);
    }

    #[test]
    fn a_said_code_is_penalized_once_and_a_draw_is_among_the_top_k() {
        let by: CodeSampling =
            serde_json::from_str(r#"{"temperature": 0.0, "repetition_penalty": 2.0}"#).unwrap();
        // Said twice, code 0 is halved once: 2 stays above 1.5.
        assert_eq!(by.draw(&mut [4.0, 1.5, 0.0], &[0, 0], 0.0), 0);
        // Below zero it is doubled.
        assert_eq!(by.draw(&mut [-1.0, -1.5, -9.0], &[0], 0.0), 1);
        let top = Draw {
            top_k: 2,
            ..Draw::at(1.0)
        };
        let drawn: std::collections::BTreeSet<u32> = (0..100)
            .map(|i| draw(&[1.0, 3.0, 2.0, 0.5], top, f64::from(i) / 100.0))
            .collect();
        assert_eq!(drawn.into_iter().collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn a_draw_within_a_share_drops_the_code_that_crosses_it() {
        // Of the whole: 0.5, 0.3, 0.15, 0.05.
        let logits = [0.3f32, 0.5, 0.05, 0.15].map(f32::ln);
        let among = |top_k, top_p| {
            let by = Within {
                temperature: 1.0,
                top_k,
                top_p,
            };
            let drawn: std::collections::BTreeSet<u32> = (0..200)
                .map(|i| by.draw(&logits, f64::from(i) / 200.0))
                .collect();
            drawn.into_iter().collect::<Vec<_>>()
        };
        assert_eq!(among(4, 0.9), [0, 1]);
        assert_eq!(among(4, 0.96), [0, 1, 3]);
        assert_eq!(among(1, 1.0), [1]);
        // The likeliest is kept though it crosses alone.
        assert_eq!(among(4, 0.4), [1]);
    }

    #[test]
    fn the_stream_draws_standard_normals() {
        let mut rng = Rng::new(7);
        let v: Vec<f32> = (0..20_000).map(|_| rng.normal()).collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32;
        assert!(
            mean.abs() < 0.03 && (var - 1.0).abs() < 0.05,
            "{mean} {var}"
        );
    }

    #[test]
    fn log_probabilities_sum_to_one_and_guidance_leans_from_the_unguided() {
        let mut x = vec![1.0, 2.0, 3.0];
        log_softmax(&mut x);
        let sum: f32 = x.iter().map(|v| v.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        let (mut c, mut u) = (vec![0.0, 1.0, 0.0], vec![0.0, 2.0, 0.0]);
        guide_log_probs(Form::Push, &mut c, &mut u, 2.0);
        let sum: f32 = c.iter().map(|v| v.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-5, "{sum}");
        // The unguided likes code 1 more than the guided: guidance lowers it.
        let mut plain = vec![0.0, 1.0, 0.0];
        log_softmax(&mut plain);
        assert!(c[1] < plain[1]);
        assert_eq!(
            guide(Form::Push, &[1.0, 2.0], &[1.0, 0.0], 0.5),
            vec![1.0, 3.0]
        );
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
