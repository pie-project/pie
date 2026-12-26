//! The host's draws: a seeded stream of uniforms and normals, a text
//! token off a frame's logits, and the text said so far.

use crate::meta::{Dry, Precision, Sampling};
use std::collections::BTreeMap;

/// A seeded stream (splitmix64): uniforms in `[0, 1)`, and normals by
/// Box–Muller, each from two uniforms.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        let u1 = 1.0 - self.uniform();
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    /// `n` normals, each held at bf16 (a bf16 draw's precision).
    pub fn normals_bf16(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| bf16(self.normal())).collect()
    }
}

/// `x` rounded to bf16 (to nearest, ties to even).
pub fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    if x.is_nan() {
        return x;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(round) & 0xffff_0000)
}

/// The text stream's repetition penalties (DRY), as the tokens said move
/// on: none for a token in `exempt`.
pub struct DryState {
    by: Dry,
    exempt: Vec<u32>,
    history: Vec<u32>,
    penalties: BTreeMap<u32, f32>,
}

impl DryState {
    pub fn new(by: Dry, exempt: Vec<u32>) -> DryState {
        DryState {
            by,
            exempt,
            history: Vec::new(),
            penalties: BTreeMap::new(),
        }
    }

    pub fn update(&mut self, token: u32) {
        if self.exempt.contains(&token) {
            return;
        }
        self.history.push(token);
        let size = self.by.lookback + self.by.max_match + 1;
        if self.history.len() > size {
            self.history.drain(..self.history.len() - size);
        }
        self.penalties = penalties(&self.history, self.by);
        self.penalties.retain(|t, _| !self.exempt.contains(t));
    }

    pub fn apply(&self, logits: &mut [f32]) {
        for (&t, &p) in &self.penalties {
            if let Some(l) = logits.get_mut(t as usize) {
                *l -= p;
            }
        }
    }
}

/// `{token: penalty}` for the tokens that would extend a run `history`
/// already holds.
fn penalties(history: &[u32], by: Dry) -> BTreeMap<u32, f32> {
    let n = history.len();
    let mut longest: BTreeMap<u32, usize> = BTreeMap::new();
    if n < by.allowed_length.max(1) {
        return BTreeMap::new();
    }
    let last = history[n - 1];
    let stop = (n - 1).saturating_sub(by.lookback);
    for j in (stop..n - 1).rev() {
        if history[j] != last {
            continue;
        }
        let mut len = 1;
        while len < by.max_match && j >= len && history[j - len] == history[n - 1 - len] {
            len += 1;
        }
        if len >= by.allowed_length {
            let next = history[j + 1];
            let best = longest.entry(next).or_insert(0);
            *best = (*best).max(len);
        }
    }
    longest
        .into_iter()
        .map(|(t, len)| {
            let p = by.multiplier * by.base.powi((len - by.allowed_length) as i32);
            (t, p.min(by.max_penalty))
        })
        .collect()
}

/// What a frame's text draw reads beside its logits.
pub struct TextDraw<'a> {
    pub by: Sampling,
    /// Tokens whose logits are kept exact under a rounded precision.
    pub exact: &'a [u32],
    /// The turn token, `eop_bias` added to its logit.
    pub eop: u32,
    /// Tokens banned from this draw.
    pub banned: &'a [u32],
}

/// The frame's text token off `logits`: rounded to the sampling's
/// precision (the `exact` ones kept), penalized, biased, banned, then the
/// argmax at temperature 0, else a draw among the `top_k` likeliest within
/// `top_p` at the temperature.
pub fn text(logits: &mut [f32], draw: &TextDraw<'_>, dry: Option<&DryState>, rng: &mut Rng) -> u32 {
    let by = draw.by;
    if by.logits == Precision::Bf16 {
        for (t, l) in logits.iter_mut().enumerate() {
            if !draw.exact.contains(&(t as u32)) {
                *l = bf16(*l);
            }
        }
    }
    if let Some(dry) = dry {
        dry.apply(logits);
    }
    if let Some(l) = logits.get_mut(draw.eop as usize) {
        *l += by.eop_bias;
    }
    for &t in draw.banned {
        if let Some(l) = logits.get_mut(t as usize) {
            *l = f32::NEG_INFINITY;
        }
    }
    if by.temperature <= 0.0 {
        return argmax(logits);
    }
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let k = (by.top_k as usize).min(logits.len()).max(1);
    let key = |t: &u32| std::cmp::Reverse(OrdF32(logits[*t as usize]));
    order.select_nth_unstable_by_key(k - 1, key);
    order.truncate(k);
    order.sort_by_key(key);
    let top = logits[order[0] as usize] / by.temperature;
    let mut probs: Vec<f64> = order
        .iter()
        .map(|&t| f64::from(logits[t as usize] / by.temperature - top).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= sum);
    if by.top_p > 0.0 && by.top_p < 1.0 {
        let mut before = 0.0;
        for p in &mut probs {
            let keep = before < f64::from(by.top_p);
            before += *p;
            if !keep {
                *p = 0.0;
            }
        }
    }
    let total: f64 = probs.iter().sum();
    let mut u = rng.uniform() * total;
    for (&t, &p) in order.iter().zip(&probs) {
        if u < p {
            return t;
        }
        u -= p;
    }
    order[0]
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (t, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = t;
        }
    }
    best as u32
}

#[derive(Clone, Copy, PartialEq)]
struct OrdF32(f32);

impl Eq for OrdF32 {}

impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The text a stream says as its tokens come: a run of silent tokens as
/// one space, a character held back until its every byte is in.
pub struct Detokenizer<F> {
    decode: F,
    silent: Vec<u32>,
    pending: Vec<u32>,
    in_gap: bool,
}

impl<F: Fn(&[u32]) -> String> Detokenizer<F> {
    pub fn new(decode: F, silent: Vec<u32>) -> Detokenizer<F> {
        Detokenizer {
            decode,
            silent,
            pending: Vec::new(),
            in_gap: false,
        }
    }

    pub fn push(&mut self, token: u32) -> String {
        if self.silent.contains(&token) {
            if self.in_gap {
                return String::new();
            }
            self.in_gap = true;
            return " ".into();
        }
        self.in_gap = false;
        self.pending.push(token);
        let text = (self.decode)(&self.pending);
        if text.ends_with('\u{fffd}') {
            return String::new();
        }
        self.pending.clear();
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dry() -> Dry {
        Dry {
            multiplier: 0.8,
            base: 1.75,
            allowed_length: 1,
            lookback: 1024,
            max_match: 32,
            max_penalty: 32.0,
        }
    }

    /// `haru/sampling.py`'s `dry_penalties` of `[1, 2, 3, 1, 2]`: extending
    /// `1, 2` by `3` repeats a run of two, `0.8 · 1.75`.
    #[test]
    fn dry_penalizes_the_token_that_extends_a_run_said_before() {
        let p = penalties(&[1, 2, 3, 1, 2], dry());
        assert_eq!(p.len(), 1);
        assert!((p[&3] - 0.8 * 1.75).abs() < 1e-6, "{p:?}");
    }

    #[test]
    fn a_run_of_silence_is_one_space_and_a_split_character_waits() {
        let mut d = Detokenizer::new(
            |t: &[u32]| {
                if t == [7] {
                    "\u{fffd}".into()
                } else {
                    "é".into()
                }
            },
            vec![0, 1],
        );
        assert_eq!(
            [0, 1, 7, 8].map(|t| d.push(t)),
            [" ".to_string(), String::new(), String::new(), "é".into()]
        );
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);
    }
}
