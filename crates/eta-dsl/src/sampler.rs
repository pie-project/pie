//! The SDK's standard sampler: the stage bodies the built-in inferlets'
//! generation loop runs (`inferlet::sampler`), here so a host can trace the
//! same programs. The presence and frequency penalties over a vocabulary histogram carried
//! on the device, an optional grammar mask, temperature, then min-p, top-k
//! and top-p truncation and a Gumbel-max draw; temperature zero is exact
//! greedy. Asked for logprobs, a step also lands the sampled token's
//! log-probability under the model's raw logits and the likeliest tokens'.
//!
//! A token is picked from an f32 row: the model's own, or, where a penalty
//! or a grammar changes it, that row changed in f32. Rounded to bf16, two
//! tokens a few hundredths apart would tie, and the lower id be said. The
//! draw is one `gumbel_argmax` over it: temperature, the cut and the noise
//! are applied per lane in f32 inside the reduction, so no perturbed row is
//! laid and no noise row. The probabilities a cut reads are bf16
//! (`eta_ir::types`' rules: computed in f32, each rounded once on its store,
//! every reduction over them in f32). Logprobs are scored over the f32 row
//! too, and no row of them is laid: its log-sum-exp is one number, which the
//! sampled token's value and the likeliest are less. Temperature has one
//! form, in the cut and the draw alike: a multiply by `1 / T`, rounded once
//! to f32 on the host ([`inverse_temperature`], `eta_ir::types`).
//!
//! A runtime builds the guest code of [`standard`]'s shapes before ready:
//! every knob's value, the temperature's reciprocal among them, rides in a
//! channel the stage reads, so no value is in a program's text, its hash or
//! its launch package, by which the engines key what they compile, and a
//! request of one of these shapes builds nothing.

use crate::channel::Channel;
use crate::dtype;
use crate::intrinsics;
use crate::value::*;

/// Which knobs a sampler has: the program's shape. Their values are the
/// request's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// A draw at a temperature; `false` samples greedily.
    pub temperature: bool,
    pub top_p: bool,
    pub top_k: bool,
    pub min_p: bool,
    pub repetition: bool,
    pub frequency: bool,
    pub presence: bool,
    /// A program constant: how many alternatives a step lands, if any.
    pub logprobs: Option<u32>,
}

impl Shape {
    pub const GREEDY: Shape = Shape {
        temperature: false,
        top_p: false,
        top_k: false,
        min_p: false,
        repetition: false,
        frequency: false,
        presence: false,
        logprobs: None,
    };
}

/// The draws the SDK's requests take most: greedy, a temperature draw
/// (Gumbel-max), top-p, and top-k with top-p.
pub const DRAWS: [(&str, Shape); 4] = [
    ("greedy", Shape::GREEDY),
    (
        "gumbel-max",
        Shape {
            temperature: true,
            ..Shape::GREEDY
        },
    ),
    (
        "top-p",
        Shape {
            temperature: true,
            top_p: true,
            ..Shape::GREEDY
        },
    ),
    (
        "top-k + top-p",
        Shape {
            temperature: true,
            top_p: true,
            top_k: true,
            ..Shape::GREEDY
        },
    ),
];

/// How many alternatives a standard shape that lands logprobs lands.
pub const STANDARD_TOP_LOGPROBS: u32 = 5;

/// The standard shapes: each of [`DRAWS`] as it is, penalized, landing its
/// top [`STANDARD_TOP_LOGPROBS`] logprobs, and both. A penalized request
/// carries all three penalties, the ones it does not ask for at their
/// neutral values (repetition 1, frequency and presence 0), so which it
/// asks for is data, as their values are. The knobs' values here are any
/// request's.
#[must_use]
pub fn standard() -> Vec<(String, Shape)> {
    let extras: [(&str, &str, bool, Option<u32>); 4] = [
        ("", "", false, None),
        ("penalized ", "", true, None),
        ("", " + top logprobs", false, Some(STANDARD_TOP_LOGPROBS)),
        (
            "penalized ",
            " + top logprobs",
            true,
            Some(STANDARD_TOP_LOGPROBS),
        ),
    ];
    extras
        .iter()
        .flat_map(|&(before, after, penalized, logprobs)| {
            DRAWS.iter().map(move |(name, draw)| {
                (
                    format!("{before}{name}{after}"),
                    Shape {
                        repetition: penalized,
                        frequency: penalized,
                        presence: penalized,
                        logprobs,
                        ..*draw
                    },
                )
            })
        })
        .collect()
}

/// The sampler's knob values as scalars.
pub struct Knobs {
    /// The temperature's reciprocal ([`inverse_temperature`]), an f32 the
    /// cut and the draw multiply by; `None` samples greedily.
    pub temperature: Option<Tensor>,
    pub top_p: Option<Tensor>,
    pub top_k: Option<Tensor>,
    pub min_p: Option<Tensor>,
    pub repetition: Option<Tensor>,
    pub frequency: Option<Tensor>,
    pub presence: Option<Tensor>,
    pub logprobs: Option<u32>,
}

/// What a step's logprobs score (vLLM's `logprobs_mode`): the model's raw
/// logits or the row the draw was made from (penalized, masked, scaled and
/// cut), as log-probabilities or as the values themselves. A program
/// constant: [`standard`]'s shapes land raw logprobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogprobsMode {
    #[default]
    RawLogprobs,
    RawLogits,
    ProcessedLogprobs,
    ProcessedLogits,
}

impl LogprobsMode {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "raw_logprobs" => Self::RawLogprobs,
            "raw_logits" => Self::RawLogits,
            "processed_logprobs" => Self::ProcessedLogprobs,
            "processed_logits" => Self::ProcessedLogits,
            _ => return None,
        })
    }

    /// Scores the row the draw was made from, not the model's.
    #[must_use]
    pub fn processed(self) -> bool {
        matches!(self, Self::ProcessedLogprobs | Self::ProcessedLogits)
    }

    /// Lands the values themselves, not their log-softmax.
    #[must_use]
    pub fn logits(self) -> bool {
        matches!(self, Self::RawLogits | Self::ProcessedLogits)
    }
}

/// The value a request's temperature `t` rides in its channel as: `1 / t`,
/// rounded once to f32 on the host, which the cut and the draw multiply by
/// (a multiply is correctly rounded on every backend, a divide is not).
#[must_use]
pub fn inverse_temperature(t: f32) -> f32 {
    1.0 / t
}

/// What a step lands beside its token when asked for logprobs: the sampled
/// token's logprob then the alternatives' (`[1 + top]` f32), and the
/// alternatives' ids (`[top]` i32, absent for none).
pub struct Landed {
    pub logprobs: Tensor,
    pub ids: Option<Tensor>,
}

/// The channels a step reads beside the logits: its rng, the histogram
/// (`(counts, present)`) where it penalizes, the grammar mask where it is
/// guided (packed u32 words, a bit a token, or a bool a token), and where it
/// lands logprobs (`(values, ids)`).
pub struct Slots {
    pub rng: Channel,
    pub hist: Option<(Channel, Channel)>,
    pub mask: Option<Channel>,
    pub logprobs: Option<(Channel, Option<Channel>)>,
}

/// The prompt's last fire: samples its token into `g0`, and, `carried_on`,
/// into the decode pass's token channel (and histogram), so the decode
/// fires queue behind it with no turn through the host.
pub fn prefill(
    vocab: u32,
    knobs: &Knobs,
    slots: &Slots,
    g0: &Channel,
    carried_on: Option<&(Channel, Option<(Channel, Channel)>)>,
) {
    prefill_with(
        vocab,
        knobs,
        LogprobsMode::RawLogprobs,
        slots,
        g0,
        carried_on,
    );
}

/// [`prefill`], its logprobs scored as `mode` says.
pub fn prefill_with(
    vocab: u32,
    knobs: &Knobs,
    mode: LogprobsMode,
    slots: &Slots,
    g0: &Channel,
    carried_on: Option<&(Channel, Option<(Channel, Channel)>)>,
) {
    let r = slots.rng.take();
    let taken = slots.hist.as_ref().map(|(c, p)| (c.take(), p.take()));
    let m = slots.mask.as_ref().map(Channel::take);
    let (token, counts_next, landed) = sample(
        vocab,
        knobs,
        mode,
        &r,
        taken.as_ref().map(|(c, p)| (c, p)),
        m.as_ref(),
    );
    let token = reshape(token, [1]);
    g0.put(&token);
    land(landed, slots.logprobs.as_ref());
    if let Some((tok_in, hist)) = carried_on {
        tok_in.put(&token);
        if let (Some((c, p)), Some(next), Some((_, present))) = (hist, counts_next, taken) {
            c.put(&next);
            p.put(&present);
        }
    }
}

/// A decode fire: samples the next token into `tok_in` (which the next
/// fire embeds) and `out` (which the host drains), and steps the rng and
/// the histogram.
pub fn decode(vocab: u32, knobs: &Knobs, slots: &Slots, tok_in: &Channel, out: &Channel) {
    decode_with(vocab, knobs, LogprobsMode::RawLogprobs, slots, tok_in, out);
}

/// [`decode`], its logprobs scored as `mode` says.
pub fn decode_with(
    vocab: u32,
    knobs: &Knobs,
    mode: LogprobsMode,
    slots: &Slots,
    tok_in: &Channel,
    out: &Channel,
) {
    let r = slots.rng.take();
    let taken = slots.hist.as_ref().map(|(c, p)| (c.take(), p.take()));
    let m = slots.mask.as_ref().map(Channel::take);
    let (token, counts_next, landed) = sample(
        vocab,
        knobs,
        mode,
        &r,
        taken.as_ref().map(|(c, p)| (c, p)),
        m.as_ref(),
    );
    let token = reshape(token, [1]);
    land(landed, slots.logprobs.as_ref());
    let r_next = &r + iota(2);
    tok_in.put(&token);
    out.put(&token);
    slots.rng.put(&r_next);
    if let (Some((c, p)), Some(next), Some((_, present))) = (&slots.hist, counts_next, taken) {
        c.put(&next);
        p.put(&present);
    }
}

/// A step's landed logprobs put in its channels, where asked.
fn land(landed: Option<Landed>, channels: Option<&(Channel, Option<Channel>)>) {
    if let (Some(landed), Some((values, ids))) = (landed, channels) {
        values.put(&landed.logprobs);
        if let (Some(landed), Some(ids)) = (landed.ids, ids) {
            ids.put(&landed);
        }
    }
}

/// The sampled token as a rank-0 i32, the next output-token histogram, and
/// the step's logprobs where the knobs ask. `histogram` is `(counts,
/// present)`: how often each token was generated, and whether it was in the
/// prompt.
pub fn sample(
    vocab: u32,
    k: &Knobs,
    mode: LogprobsMode,
    r: &Tensor,
    histogram: Option<(&Tensor, &Tensor)>,
    mask: Option<&Tensor>,
) -> (Tensor, Option<Tensor>, Option<Landed>) {
    let model = reshape(intrinsics::output(0, "logits"), [vocab]);
    let logits = changed(model.clone(), k, histogram, mask);
    let (token, keep) = match &k.temperature {
        None => (reduce_argmax(&logits), None),
        Some(inverse) => {
            // The temperature's one form: a multiply by its reciprocal.
            let inverse = knob(inverse);
            let keep = cut(&logits, &inverse, k);
            (drawn(&logits, keep.clone(), &inverse, r), keep)
        }
    };
    let next = histogram.map(|(counts, _)| scatter_add(counts, &token, 1.0f32));
    let landed = k.logprobs.map(|top| {
        if !mode.processed() {
            return scored(&model, &token, top, mode);
        }
        // The row the draw was made from: scaled, and cut where it was.
        let mut row = logits;
        if let Some(inverse) = &k.temperature {
            row *= knob(inverse);
        }
        if let Some(keep) = &keep {
            row = mask_apply(&row, keep);
        }
        scored(&row, &token, top, mode)
    });
    (token, next, landed)
}

/// `logits` penalized by `histogram` as `k` says and masked: the row itself
/// where neither is asked.
fn changed(
    mut logits: Tensor,
    k: &Knobs,
    histogram: Option<(&Tensor, &Tensor)>,
    mask: Option<&Tensor>,
) -> Tensor {
    if let Some((counts, present)) = histogram {
        let seen_out = gt(counts, 0.0f32);
        let seen_prompt = gt(present, 0.5f32);
        let seen = or(&seen_out, &seen_prompt);
        if let Some(rep) = &k.repetition {
            let rp = knob(rep);
            let positive = gt(&logits, 0.0f32);
            let repenalized = select(&positive, &logits / &rp, &logits * &rp);
            logits = select(&seen, &repenalized, &logits);
        }
        if let Some(freq) = &k.frequency {
            logits = &logits - counts * knob(freq);
        }
        if let Some(pres) = &k.presence {
            logits = &logits - cast(&seen_out, dtype::f32) * knob(pres);
        }
    }
    match mask {
        Some(mask) if mask.dtype() == dtype::u32 => mask_apply_packed(&logits, mask),
        Some(mask) => mask_apply(&logits, mask),
        None => logits,
    }
}

/// `token`'s value of the f32 `row` and its `top` largest, as `mode` lands
/// them: as they are, or less the row's log-sum-exp.
fn scored(row: &Tensor, token: &Tensor, top: u32, mode: LogprobsMode) -> Landed {
    let less = (!mode.logits()).then(|| {
        let largest = reduce_max(row);
        let mass = reduce_sum(exp(row - &largest));
        largest + log(mass)
    });
    let landed = |values: Tensor| match &less {
        Some(less) => values - less,
        None => values,
    };
    let chosen = landed(reshape(scalar_gather(row, reshape(token, [1])), [1]));
    if top == 0 {
        return Landed {
            logprobs: chosen,
            ids: None,
        };
    }
    let (values, ids) = top_k(row, top);
    Landed {
        logprobs: concat_f32(&chosen, &landed(values), top),
        ids: Some(cast(&ids, dtype::i32)),
    }
}

/// A knob is one value, an f32 scalar every op mixes in unrounded.
fn knob(t: &Tensor) -> Tensor {
    if t.shape().is_scalar() {
        t.clone()
    } else {
        reshape(t, [])
    }
}

/// The lanes of `logits` a draw at `inverse` is made from, where `k` cuts any.
fn cut(logits: &Tensor, inverse: &Tensor, k: &Knobs) -> Option<Tensor> {
    let mut keep: Option<Tensor> = None;
    if k.top_k.is_some() || k.top_p.is_some() || k.min_p.is_some() {
        // The cuts read bf16 probabilities of the scaled row.
        let probs = cut_probabilities(logits, inverse);
        if let Some(min_p) = &k.min_p {
            let floor = reduce_max(&probs) * knob(min_p);
            keep = Some(ge(&probs, floor));
        }
        if let Some(top_k) = &k.top_k {
            let ranked = pivot_threshold(&probs, rank_le(top_k));
            keep = Some(match keep {
                Some(k) => and(&k, &ranked),
                None => ranked,
            });
        }
        if let Some(top_p) = &k.top_p {
            let nucleus = pivot_threshold(&probs, cummass_le(top_p));
            keep = Some(match keep {
                Some(k) => and(&k, &nucleus),
                None => nucleus,
            });
        }
    }
    keep
}

fn drawn(logits: &Tensor, keep: Option<Tensor>, inverse: &Tensor, r: &Tensor) -> Tensor {
    match keep {
        Some(keep) => gumbel_argmax(logits, keep, inverse, r),
        None => gumbel_argmax(logits, true, inverse, r),
    }
}

/// The token each of `rows` rows of `logits` (`[rows, vocab]`) says next, as
/// `[rows]` i32: its argmax, or, at a temperature, [`sample`]'s own draw from
/// the row cut as `k` says, row `j` under `r` with `j` more fires counted. So
/// a verify that draws every row and keeps the drafts that equal their row's
/// draw writes what a fire a row would have drawn: a draft is kept with the
/// probability the cut row gives it, and one refused is replaced by a draw
/// from the rest of that row. `k`'s penalties and logprobs are not read.
#[must_use]
pub fn says(logits: &Tensor, rows: u32, vocab: u32, k: &Knobs, r: Option<&Tensor>) -> Tensor {
    let logits = reshape(logits, [rows, vocab]);
    let (Some(inverse), Some(r)) = (&k.temperature, r) else {
        return reshape(reduce_argmax(&logits), [rows]);
    };
    let inverse = knob(inverse);
    let at = iota(rows);
    let mut said = broadcast(0i32, [rows]);
    for j in 0..rows {
        let row = reshape(gather(&logits, Tensor::constant([j])), [vocab]);
        let keep = cut(&row, &inverse, k);
        let token = drawn(&row, keep, &inverse, &(r + Tensor::constant([0u32, j])));
        said = select(
            eq(&at, broadcast(j, [rows])),
            broadcast(reshape(token, []), [rows]),
            &said,
        );
    }
    said
}

/// `row` less its max rounded to bf16, as a bf16 row: a softmax does not
/// see the shift, and the row's largest values, which decide it, round near
/// zero, where a bf16 is finest (a logit of 20
/// rounded alone is 1/16 off, its shifted value a few thousandths).
fn shifted(row: &Tensor) -> Tensor {
    row - cast(reduce_max(row), dtype::bf16)
}

/// The probabilities the cuts read, `softmax(logits * inverse)` with
/// `inverse` the temperature's reciprocal, as a bf16 row: the exponent is
/// the row less its max rounded to bf16, times `inverse`, so its largest
/// values round near zero and no lane overflows; the one max the row needs
/// is that shift.
fn cut_probabilities(logits: &Tensor, inverse: &Tensor) -> Tensor {
    let e = exp(shifted(logits) * inverse);
    &e / reduce_sum(&e)
}

/// `[1]` and `[n]` f32 rows as one `[1 + n]` row.
fn concat_f32(head: &Tensor, tail: &Tensor, n: u32) -> Tensor {
    let at = iota(n + 1);
    let first = eq(&at, broadcast(0u32, [n + 1]));
    let shifted = gather(tail, select(&first, broadcast(0u32, [n + 1]), &at - 1u32));
    select(&first, broadcast(reshape(head, []), [n + 1]), &shifted)
}
