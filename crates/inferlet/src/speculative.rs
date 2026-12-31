//! Speculative sampling's acceptance rule (Leviathan et al. 2023, Chen et al.
//! 2023): what a verify keeps of a draft when the target samples rather than
//! takes its argmax, so the text is distributed as the target's own.
//!
//! A round verifies proposals `x_0 .. x_{k-1}` against `k + 1` target rows:
//! row `j` is the target's distribution `p_j` for the position proposal `j`
//! claims, and row `k` the one past the last proposal. Walking the proposals
//! in order, proposal `j`, drawn from the draft's `q_j`, is kept with
//! probability `min(1, p_j(x_j) / q_j(x_j))`; the first one refused ends the
//! round with a draw from the residual `max(0, p_j - q_j)`, normalized, and a
//! round that keeps every proposal ends with a draw from row `k`. Either way
//! the round emits `kept + 1` tokens, each distributed as the target would
//! have sampled it after the ones before it.
//!
//! A drafter that only names its tokens (a block head's argmax, a prompt
//! lookup) drafted from a point mass: `q_j` is all on `x_j`. Then the rule
//! keeps `x_j` with probability `p_j(x_j)` and on a refusal draws from `p_j`
//! with `x_j` struck out — not the argmax rule, which is right only at
//! temperature zero, and not the full rule fed a guessed `q`, which is wrong
//! for any guess but the point mass. The point mass is exact for any drafter
//! that is deterministic given its context; one that samples must hand over
//! the distribution it sampled from.
//!
//! The distributions are the ones the target *samples* from — after
//! temperature, penalties, masks and truncation — not raw logits: the rule
//! preserves whichever distribution it is given. Over a point mass it is also
//! what drawing every row and keeping the proposals that equal their row's
//! draw does, which a device lands as one token a row
//! ([`crate::sampler::says`]).

/// A source of uniform draws in `[0, 1)`.
pub trait Uniform {
    fn uniform(&mut self) -> f64;
}

/// SplitMix64 (Steele, Lea and Flood 2014): a small, seedable generator, so a
/// loop's acceptance draws are reproducible from its request's seed.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl Uniform for SplitMix64 {
    fn uniform(&mut self) -> f64 {
        // The top 53 bits: every double in [0, 1) a multiple of 2^-53.
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// What a verify kept: the first `kept` proposals, then `next`, the
/// target's token where the round stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub kept: usize,
    pub next: u32,
}

/// The round's verdict for proposals drawn from `draft` (row `j` is the
/// distribution proposal `j` was drawn from), under `target`'s `k + 1` rows.
///
/// # Panics
/// If `target` has no row past the proposals, or `draft` fewer rows than
/// there are proposals.
pub fn verify_sampled<D: AsRef<[f32]>, T: AsRef<[f32]>>(
    proposals: &[u32],
    draft: &[D],
    target: &[T],
    uniform: &mut impl Uniform,
) -> Verdict {
    assert!(
        target.len() > proposals.len(),
        "a verify needs a row past its proposals"
    );
    assert!(
        draft.len() >= proposals.len(),
        "every proposal needs its draft row"
    );
    for (j, &x) in proposals.iter().enumerate() {
        let (p, q) = (target[j].as_ref(), draft[j].as_ref());
        let (px, qx) = (chance(p, x), chance(q, x));
        // A proposal its own draft gave no mass was not drawn from it; treat
        // it as the point mass it must have been.
        let keep = if qx > 0.0 { (px / qx).min(1.0) } else { px };
        if uniform.uniform() < keep {
            continue;
        }
        let residual = |v: usize| {
            let qv = if qx > 0.0 {
                q.get(v).copied().map_or(0.0, f64::from)
            } else {
                f64::from(u8::from(v == x as usize))
            };
            (f64::from(p[v]) - qv).max(0.0)
        };
        return Verdict {
            kept: j,
            next: draw(p.len(), residual, p, uniform),
        };
    }
    let last = target[proposals.len()].as_ref();
    Verdict {
        kept: proposals.len(),
        next: draw(last.len(), |v| f64::from(last[v]), last, uniform),
    }
}

/// The round's verdict for proposals a drafter named without a distribution
/// (a point mass on each), under `target`'s `k + 1` rows.
///
/// # Panics
/// If `target` has no row past the proposals.
pub fn verify_point<T: AsRef<[f32]>>(
    proposals: &[u32],
    target: &[T],
    uniform: &mut impl Uniform,
) -> Verdict {
    assert!(
        target.len() > proposals.len(),
        "a verify needs a row past its proposals"
    );
    for (j, &x) in proposals.iter().enumerate() {
        let p = target[j].as_ref();
        if uniform.uniform() < chance(p, x) {
            continue;
        }
        let struck = |v: usize| {
            if v == x as usize {
                0.0
            } else {
                f64::from(p[v])
            }
        };
        return Verdict {
            kept: j,
            next: draw(p.len(), struck, p, uniform),
        };
    }
    let last = target[proposals.len()].as_ref();
    Verdict {
        kept: proposals.len(),
        next: draw(last.len(), |v| f64::from(last[v]), last, uniform),
    }
}

/// `row[token]`, or nothing for a token past the row.
fn chance(row: &[f32], token: u32) -> f64 {
    row.get(token as usize).copied().map_or(0.0, f64::from)
}

/// One draw from the unnormalized weights `weight(0..len)`; if they hold no
/// mass (a refusal floating-point rounding let through where `p` and `q`
/// agree), from `fallback`, which then is the target row itself.
fn draw(
    len: usize,
    weight: impl Fn(usize) -> f64,
    fallback: &[f32],
    uniform: &mut impl Uniform,
) -> u32 {
    let total: f64 = (0..len).map(&weight).sum();
    if total.is_nan() || total <= 0.0 {
        let total: f64 = fallback.iter().map(|&v| f64::from(v.max(0.0))).sum();
        return inverse(
            fallback.len(),
            |v| f64::from(fallback[v].max(0.0)),
            total,
            uniform,
        );
    }
    inverse(len, weight, total, uniform)
}

/// The inverse of the weights' running sum at one uniform draw; rounding
/// past the end lands on the last token with any mass.
fn inverse(
    len: usize,
    weight: impl Fn(usize) -> f64,
    total: f64,
    uniform: &mut impl Uniform,
) -> u32 {
    let target = uniform.uniform() * total;
    let mut sum = 0.0;
    let mut last = 0;
    for v in 0..len {
        let w = weight(v);
        if w <= 0.0 {
            continue;
        }
        sum += w;
        last = v;
        if target < sum {
            return v as u32;
        }
    }
    last as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trials per statistical check: a frequency's standard error is at most
    /// 0.0011, so the tolerance below is about five of them.
    const TRIALS: usize = 200_000;
    const TOLERANCE: f64 = 0.006;
    const VOCAB: usize = 5;

    fn normalized(weights: [f64; VOCAB]) -> Vec<f32> {
        let total: f64 = weights.iter().sum();
        weights.iter().map(|w| (w / total) as f32).collect()
    }

    /// A target and a draft that disagree, each conditioned on the token
    /// before: row `prev` of each is the distribution of what follows `prev`.
    fn target(prev: u32) -> Vec<f32> {
        let p = prev as f64;
        normalized([1.0 + p, 3.0, 0.5 + 0.5 * p, 2.0, 0.25])
    }

    fn draft(prev: u32) -> Vec<f32> {
        let p = prev as f64;
        normalized([2.0, 1.0 + 0.5 * p, 3.0, 0.1, 1.0 + p])
    }

    fn argmax(row: &[f32]) -> u32 {
        (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap() as u32
    }

    fn sample(row: &[f32], uniform: &mut impl Uniform) -> u32 {
        draw(row.len(), |v| f64::from(row[v]), row, uniform)
    }

    /// The first `n` tokens after `start` a round loop emits, drafting `k`
    /// proposals a round, each drawn from the draft (`sampled`) or its
    /// argmax, and verifying them by the matching rule.
    fn generate(
        n: usize,
        k: usize,
        start: u32,
        uniform: &mut SplitMix64,
        sampled: bool,
    ) -> Vec<u32> {
        let mut text = vec![start];
        while text.len() <= n {
            let mut proposals = Vec::new();
            let mut drafts = Vec::new();
            let mut prev = *text.last().unwrap();
            for _ in 0..k {
                let q = draft(prev);
                let x = if sampled {
                    sample(&q, uniform)
                } else {
                    argmax(&q)
                };
                proposals.push(x);
                drafts.push(q);
                prev = x;
            }
            let mut rows = vec![target(*text.last().unwrap())];
            rows.extend(proposals.iter().map(|&x| target(x)));
            let verdict = if sampled {
                verify_sampled(&proposals, &drafts, &rows, uniform)
            } else {
                verify_point(&proposals, &rows, uniform)
            };
            text.extend_from_slice(&proposals[..verdict.kept]);
            text.push(verdict.next);
        }
        text[1..=n].to_vec()
    }

    /// The largest gap between the joint frequency of the first two tokens
    /// and the target's own `p(a) p(b | a)`.
    fn worst_gap_from_the_target(texts: impl Iterator<Item = Vec<u32>>) -> f64 {
        let mut counts = [0usize; VOCAB * VOCAB];
        let mut total = 0;
        for text in texts {
            counts[text[0] as usize * VOCAB + text[1] as usize] += 1;
            total += 1;
        }
        let first = target(0);
        let mut worst: f64 = 0.0;
        for a in 0..VOCAB {
            let second = target(a as u32);
            for b in 0..VOCAB {
                let want = f64::from(first[a]) * f64::from(second[b]);
                let got = counts[a * VOCAB + b] as f64 / total as f64;
                worst = worst.max((want - got).abs());
            }
        }
        worst
    }

    #[test]
    fn a_sampled_draft_emits_text_distributed_as_the_target() {
        let mut uniform = SplitMix64::new(0x5eed);
        let gap =
            worst_gap_from_the_target((0..TRIALS).map(|_| generate(2, 3, 0, &mut uniform, true)));
        assert!(gap < TOLERANCE, "{gap}");
    }

    /// The interpreter, a fire a call: `rows` rows of logits in, the token
    /// `draw` says of each out, under noise no two fires share.
    fn device(
        rows: u32,
        vocab: u32,
        draw: impl Fn(&eta_dsl::Tensor) -> eta_dsl::Tensor + 'static,
    ) -> impl FnMut(Vec<f32>) -> Vec<i32> {
        use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};
        use eta_dsl::eta::registry::{Axis, EngineCaps, OutputDecl};
        use eta_dsl::eta::validate::bind;
        use eta_dsl::prelude::*;
        let leak = |c: Channel| -> &'static Channel { Box::leak(Box::new(c)) };
        let at: Vec<u32> = (0..rows).collect();
        let ids = vec![0i32; rows as usize];
        let tok = leak(Channel::new([rows], dtype::i32));
        let indptr = leak(Channel::from([0u32, rows]));
        let kv_len = leak(Channel::from([rows]));
        let positions = leak(Channel::from(at.clone()));
        let readout = leak(Channel::from(at.clone()));
        let rng = leak(Channel::from([9u32, 0]));
        let out = leak(Channel::new([rows], dtype::i32));
        tok.put(ids.clone());
        let decl = OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: vocab,
            dtype: dtype::f32,
            layers: 0,
            readout: true,
        };
        let mut b = Builder::new(vocab, 4);
        b.outputs(vec![vec![decl.clone()]]);
        b.bind_port(Port::EmbedTokens, tok);
        b.bind_port(Port::EmbedIndptr, indptr);
        b.bind_port(Port::KvLen, kv_len);
        b.bind_port(Port::Positions, positions);
        b.bind_port(Port::Readout, readout);
        b.stage(Stage::Epilogue, move || {
            tok.put(tok.take());
            positions.put(positions.take());
            let r = rng.take();
            out.put(draw(&r));
            rng.put(&r + Tensor::constant([0u32, rows]));
        });
        out.note_host_take();
        let traced = b.build().expect("the epilogue traces");
        let bound = bind(
            traced.container().clone(),
            vec![vec![decl]],
            EngineCaps::default(),
        )
        .expect("the trace binds");
        let order = traced.channel_order();
        let place = |ch: &Channel| order.iter().position(|&gid| gid == ch.gid()).unwrap() as u32;
        let seeds = [
            (place(tok), Value::I32(ids)),
            (place(indptr), Value::U32(vec![0, rows])),
            (place(kv_len), Value::U32(vec![rows])),
            (place(positions), Value::U32(at.clone())),
            (place(readout), Value::U32(at)),
            (place(rng), Value::U32(vec![9, 0])),
        ];
        let out = place(out);
        let mut instance = Instance::new(&bound, &seeds).expect("the trace instantiates");
        move |logits| {
            let inputs = PassInputs {
                outputs: vec![("logits".into(), 0, Value::F32(logits))],
            };
            (instance.step(&bound, &inputs, &mut NoKernels)).expect("a step runs");
            let Value::I32(said) = instance.host_take(&bound, out).unwrap() else {
                panic!("tokens are i32");
            };
            said
        }
    }

    /// Two tokens a text, at a temperature cut by top-k and top-p: drafted,
    /// each fire's tokens those of its rows and a draft kept where it is its
    /// row's, against the plain sampler's a fire. The two counts of every pair
    /// are one distribution's by a chi-square, and a pair one never writes the
    /// other does not.
    #[test]
    fn a_drafted_text_is_distributed_as_the_plain_sampler_s() {
        use crate::sampler::{Knobs, LogprobsMode, sample, says};
        use eta_dsl::Tensor;
        const TEXTS: usize = 20_000;
        const V: usize = VOCAB;
        let logits = |prev: usize| -> Vec<f32> {
            target(prev as u32)
                .iter()
                .map(|p| p.ln() * 1.5 + 2.0)
                .collect()
        };
        let drafts = |prev: usize| if prev.is_multiple_of(2) { 3 } else { 1 };
        let knobs = || Knobs {
            temperature: Some(Tensor::constant(1.25f32)),
            top_p: Some(Tensor::constant(0.92f32)),
            top_k: Some(Tensor::constant(4u32)),
            min_p: None,
            repetition: None,
            frequency: None,
            presence: None,
            logprobs: None,
        };
        let read = |rows: u32| {
            use eta_dsl::prelude::*;
            reshape(intrinsics::output(0, "logits"), [rows, V as u32])
        };
        let mut plain = device(1, V as u32, move |r| {
            let (token, ..) = sample(V as u32, &knobs(), LogprobsMode::RawLogprobs, r, None, None);
            eta_dsl::prelude::reshape(token, [1])
        });
        let mut verify = device(2, V as u32, move |r| {
            says(&read(2), 2, V as u32, &knobs(), Some(r))
        });
        let (mut wrote, mut drew) = ([0f64; V * V], [0f64; V * V]);
        let mut kept = 0;
        for _ in 0..TEXTS {
            let a = plain(logits(0))[0] as usize;
            let b = plain(logits(a))[0] as usize;
            drew[a * V + b] += 1.0;

            let mut text = vec![0];
            while text.len() < 3 {
                let last = text[text.len() - 1];
                let proposed = drafts(last);
                let said = verify([logits(last), logits(proposed)].concat());
                text.push(said[0] as usize);
                if said[0] as usize == proposed {
                    text.push(said[1] as usize);
                    kept += 1;
                }
            }
            wrote[text[1] * V + text[2]] += 1.0;
        }
        assert!(kept > TEXTS / 20, "the drafts are tried: {kept} kept");
        let cells = (wrote.iter().zip(&drew)).filter(|(a, b)| **a + **b > 0.0);
        let (mut chi, mut free) = (0.0, -1.0);
        for (a, b) in cells {
            chi += (a - b) * (a - b) / (a + b);
            free += 1.0;
        }
        assert!(free > 5.0, "the cut leaves pairs to tell apart: {free}");
        // (past five deviations: one run in some ten thousand by chance)
        let most = free + 5.0 * f64::sqrt(2.0 * free);
        assert!(
            chi < most,
            "chi-square {chi:.1} over {free} degrees, {most:.1} at most"
        );
    }
}
