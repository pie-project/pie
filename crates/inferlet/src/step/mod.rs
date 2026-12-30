//! Single-round generation helpers: a prompt prefilled, then the decode
//! pass's fires submitted and their tokens taken one at a time. A driver
//! owns the loop around them; nothing here loops over a generation, takes a
//! callback or decides when a turn ends.
//!
//! The sampler is one ETA epilogue: the penalties (presence,
//! frequency, and the multiplicative repetition penalty) over a vocabulary
//! histogram carried on the device, an optional grammar mask, temperature,
//! then min-p, top-k and top-p truncation and a Gumbel-max draw. Temperature
//! zero is exact greedy. Asked for logprobs, the epilogue also lands the
//! sampled token's log-probability and the `top_logprobs` likeliest tokens',
//! scored as vLLM's `logprobs_mode` says (`raw_logprobs` by default).
//!
//! Unconstrained, the prompt's last fire samples its token straight into the
//! decode pass's channels, as each decode fire does for the next, and the
//! decode runs ahead: [`fire`] keeps a window of frames in flight with no
//! turn through the host, and [`take`] reads them in order. Constrained (a
//! mask each fire) or asked for logprobs, the token is read before the next
//! fire: [`fire`] submits one, with its mask, once the one before was taken.
//! So a driver's loop is the same either way:
//!
//! ```ignore
//! let mut run = step::prefill(Pipeline::new(), &prompt, sampling, max_tokens, mask).await?;
//! loop {
//!     while step::wants_fire(&run) {
//!         step::fire(&mut run, mask_for_next.as_deref())?;
//!     }
//!     let Some((token, logprob)) = step::take(&mut run).await? else { break };
//!     // ... decide; on a stop: `step::stop(&run); break;`
//! }
//! ```
//!
//! Asked for prompt logprobs, the prefill reads out every prompt row but the
//! last and scores row `i` against token `i + 1`: its logprob, its rank and
//! the likeliest alternatives, in passes of at most the runtime's readout
//! rows ([`Run::prompt_logprobs`]).
//!
//! Every pass here is final, the SDK's default: a stop only ends the
//! output; what ran past it stays in the request's working set, published
//! keyed by the tokens it holds, and nothing is taken back.

mod ahead;
mod canvas;
mod dflash;
mod mtp;

pub use ahead::{Ahead, ahead};
pub use canvas::{Canvas, Canvases, canvas_prefill, canvas_stop, canvas_take};
pub use dflash::{
    Dflash, dflash_plain, dflash_prefill, dflash_stop, dflash_width, drafter, step_dflash,
};
pub use mtp::{Headed, head_depth, headed_prefill, headed_stop, headed_take};

use crate::eta::prelude::*;
use crate::mask::{fit_mask, mask_words};
use crate::media;
use crate::sampler::{self, Knobs, Slots};

pub use crate::sampler::LogprobsMode;

/// Sampling parameters. The defaults are the HTTP APIs' own: temperature 1,
/// no truncation, no penalties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    /// 0 means off.
    pub top_k: u32,
    pub seed: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// 1.0 means off.
    pub repetition_penalty: f32,
    /// Keep tokens at least this fraction as likely as the likeliest after
    /// temperature; 0 means off.
    pub min_p: f32,
    /// Land each sampled token's logprob and this many likeliest
    /// alternatives' (`Some(0)`: the sampled token's alone).
    pub logprobs: Option<u32>,
    pub logprobs_mode: LogprobsMode,
    /// Score every prompt token after the first under the rows before it,
    /// with its rank and this many likeliest alternatives; a text prompt only.
    pub prompt_logprobs: Option<u32>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: fresh_seed(),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            min_p: 0.0,
            logprobs: None,
            logprobs_mode: LogprobsMode::RawLogprobs,
            prompt_logprobs: None,
        }
    }
}

impl Sampling {
    #[must_use]
    pub fn penalized(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
    }
}

/// A seed for a request that names none: drawn fresh from the host's
/// entropy each time, so unseeded requests sample independently and only an
/// explicit seed reproduces. `RandomState` keys from the OS random source
/// (WASI `random` in a guest); the counter keeps draws within one instance
/// distinct.
#[must_use]
pub fn fresh_seed() -> u32 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static DRAWN: AtomicU64 = AtomicU64::new(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(DRAWN.fetch_add(1, Ordering::Relaxed));
    let x = hasher.finish();
    (x as u32) ^ ((x >> 32) as u32)
}

/// A sampled token's logprob (as [`LogprobsMode`] scores it), and the
/// likeliest tokens' with theirs, most likely first.
#[derive(Clone, Debug, PartialEq)]
pub struct Logprob {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
    /// Where the token ranks among the vocabulary, 1 for the likeliest:
    /// counted for prompt tokens, which were not sampled.
    pub rank: Option<u32>,
}

/// The pictures of a prompt a recurrent state is kept after, the latest: each
/// costs a state slot.
const PICTURE_STATES: usize = 4;

/// What a prompt is: its tokens, the pictures its spans hold (in the order
/// they sit in `tokens`), the row of `tokens` each one's run starts at, and
/// where its messages end (each a checkpoint), the clips it is told
/// ([`Heard`]), and what binds the inputs its lane reads ([`LaneInputs`]).
#[derive(Clone)]
pub struct Prompt<'a> {
    pub tokens: &'a [u32],
    pub images: &'a [media::Picture],
    pub at: &'a [u32],
    pub ends: &'a [u32],
    /// The clips it holds, in the order they sit in `tokens`.
    pub heard: &'a [Heard<'a>],
    /// The set it is read into, where some of it is there already
    /// ([`hold`]).
    pub kept: Option<Kept>,
    pub inputs: Option<LaneInputs>,
}

/// A run of a prompt's rows the model reads off its `text` reading's stream
/// `audio` in place of its tokens' embeddings: the encoder's rows of a clip.
#[derive(Clone)]
pub struct Heard<'a> {
    /// Its first row, and how many they are.
    pub at: u32,
    pub rows: u32,
    pub clip: &'a media::Audio,
    /// All that shaped the rows but the clip ([`ForwardPass::heard`]).
    pub how: &'a [u8],
    /// The rows, `[rows][width]`: none where the set holds them already.
    pub values: Vec<f32>,
}

/// A working set, and how many of a prompt's rows it holds.
#[derive(Clone)]
pub struct Kept {
    pub ws: std::rc::Rc<WorkingSet>,
    pub rows: u32,
}

/// The set a prompt of `tokens`, `heard` among them, is to be read into, with
/// what this tenant's earlier prompts left of it: a clip that ends within its
/// `rows` need not be encoded. The prompt's first picture stands at `picture`,
/// where it has one: no token tells which picture was read, so nothing past
/// it is held.
///
/// # Errors
///
/// The model hears no clip in its text, or a clip lies past the prompt.
pub fn hold(
    pipe: &Pipeline,
    tokens: &[u32],
    heard: &[Heard<'_>],
    picture: Option<u32>,
) -> Result<Kept> {
    let spoken = crate::lane::Lane::on("text", Some("audio"))?;
    let ws = WorkingSet::shared(ShareScope::Tenant)?;
    let (mut prefix, mut from) = (Vec::new(), 0);
    let text = |from: u32, to: usize| -> Result<crate::eta::Run<'static>> {
        let text = tokens.get(from as usize..to);
        let text = text.ok_or("a clip does not lie within the prompt")?;
        Ok(crate::eta::Run::Tokens(text.to_vec()))
    };
    let end = picture.map_or(tokens.len(), |at| at as usize);
    for clip in heard.iter().filter(|clip| (clip.at as usize) < end) {
        prefix.push(text(from, clip.at as usize)?);
        prefix.push(spoken.heard(clip.clip, clip.rows, clip.how));
        from = clip.at + clip.rows;
    }
    prefix.push(text(from, end)?);
    let rows = ws.hold(pipe, &prefix)?;
    let ws = std::rc::Rc::new(ws);
    Ok(Kept { ws, rows })
}

/// What binds a lane's own inputs (those its program reads besides tokens)
/// on each pass a run builds: `(pass, lane, start, rows)`, the lane's rows
/// from row `start` of the sequence. A decode pass is built once and
/// fired again, so it is bound once, for its first row. None binds nothing:
/// a program whose lane reads an input is then refused by the host.
pub type LaneInputs = std::rc::Rc<dyn Fn(&ForwardPass, u32, u32, u32) -> Result<()>>;

/// The channels a pass's knobs are seeded in: the temperature as its
/// reciprocal (`sampler::inverse_temperature`).
struct KnobChannels {
    temperature: Option<Channel>,
    top_p: Option<Channel>,
    top_k: Option<Channel>,
    min_p: Option<Channel>,
    repetition: Option<Channel>,
    frequency: Option<Channel>,
    presence: Option<Channel>,
    logprobs: Option<u32>,
    logprobs_mode: LogprobsMode,
}

/// The noise of a fire `drawn` tokens into a generation, as [`prefill`]'s and
/// the decode fires' own channel holds it by then: a drafted fire draws what
/// they would.
fn noise(seed: u32, drawn: u32) -> Channel {
    Channel::from(noise_state(seed, drawn))
}

fn noise_state(seed: u32, drawn: u32) -> [u32; 2] {
    if drawn == 0 {
        [seed, 0]
    } else {
        [seed ^ 0x9e37, drawn]
    }
}

impl KnobChannels {
    /// Every channel the knobs ride in.
    fn all(&self) -> impl Iterator<Item = Channel> + use<> {
        [
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.repetition,
            self.frequency,
            self.presence,
        ]
        .into_iter()
        .flatten()
    }

    fn new(s: &Sampling) -> Self {
        let f = |on: bool, v: f32| on.then(|| Channel::from([v]));
        let sampled = s.temperature > 0.0;
        let penalized = s.penalized();
        Self {
            temperature: sampled
                .then(|| Channel::from([sampler::inverse_temperature(s.temperature.max(1e-4))])),
            top_p: f(sampled && s.top_p < 1.0, s.top_p),
            top_k: (sampled && s.top_k > 0).then(|| Channel::from([s.top_k])),
            min_p: f(sampled && s.min_p > 0.0, s.min_p),
            // Penalized, all three ride, the unasked at their neutral
            // values: which penalties a request asks for is data, so every
            // penalized request is one program (`sampler::standard`'s).
            repetition: f(penalized, s.repetition_penalty),
            frequency: f(penalized, s.frequency_penalty),
            presence: f(penalized, s.presence_penalty),
            logprobs: s.logprobs.map(landed_top),
            logprobs_mode: s.logprobs_mode,
        }
    }

    /// Read without consuming: the seeded values stay for every fire.
    fn read(&self) -> Knobs {
        let t = |c: &Option<Channel>| c.as_ref().map(|c| reshape(c.read(), []));
        Knobs {
            temperature: t(&self.temperature),
            top_p: t(&self.top_p),
            top_k: t(&self.top_k),
            min_p: t(&self.min_p),
            repetition: t(&self.repetition),
            frequency: t(&self.frequency),
            presence: t(&self.presence),
            logprobs: self.logprobs,
        }
    }
}

/// The channel a fire's mask rides in: its packed words, as the guide makes
/// them, a thirty-second of a flag a token.
fn mask_channel(vocab: u32) -> Channel {
    Channel::new([mask_words(vocab as usize) as u32], dtype::u32)
}

/// A step's channels as the standard sampler's stage bodies take them.
fn slots(
    rng: Channel,
    hist: Option<(Channel, Channel)>,
    mask: Option<Channel>,
    logprobs: Option<(Channel, Option<Channel>)>,
) -> Slots {
    Slots {
        rng: rng.traced(),
        hist: hist.map(|(c, p)| (c.traced(), p.traced())),
        mask: mask.map(|m| m.traced()),
        logprobs: logprobs.map(|(values, ids)| (values.traced(), ids.map(|ids| ids.traced()))),
    }
}

/// The host's read of a step's landed logprobs.
fn logprob_of(values: &[f32], ids: &[i32]) -> Logprob {
    Logprob {
        logprob: values.first().copied().unwrap_or(f32::NEG_INFINITY),
        top: ids
            .iter()
            .zip(values.iter().skip(1))
            .map(|(&id, &lp)| (id as u32, lp))
            .collect(),
        rank: None,
    }
}

/// How many alternatives a step lands for a request of `top`: what the
/// standard samplers land, where that holds them, so that the request is a
/// program whose code a load has built. [`take_logprob`] reads those asked.
fn landed_top(top: u32) -> u32 {
    top.max(sampler::STANDARD_TOP_LOGPROBS)
}

/// The channels a pass lands its logprobs in, where asked.
fn logprob_channels(logprobs: Option<u32>, capacity: u32) -> Option<(Channel, Option<Channel>)> {
    logprobs.map(landed_top).map(|top| {
        (
            Channel::new([1 + top], dtype::f32).capacity(capacity),
            (top > 0).then(|| Channel::new([top], dtype::i32).capacity(capacity)),
        )
    })
}

/// A step's logprobs off the host side of its channels, the `asked`
/// likeliest alternatives of those it landed.
async fn take_logprob(
    channels: Option<&(Channel, Option<Channel>)>,
    asked: Option<u32>,
) -> Result<Option<Logprob>> {
    let Some((values, ids)) = channels else {
        return Ok(None);
    };
    let values = values.take_host::<Vec<f32>>().await?;
    let mut ids = match ids {
        Some(ids) => ids.take_host::<Vec<i32>>().await?,
        None => Vec::new(),
    };
    ids.truncate(asked.unwrap_or(0) as usize);
    Ok(Some(logprob_of(&values, &ids)))
}

/// The prompt's own logprobs: rows `0..prompt.len() - 1` prefilled and read
/// out, row `i` scored against token `i + 1` — its logprob under the raw
/// logits (the logit itself in a logits `mode`: no processor reads a prompt
/// row), its rank, and the `top` likeliest tokens' — in passes of at most
/// the runtime's readout rows, and of half as many each time the device's
/// state room holds none so long: a row takes its vocabulary's logits
/// several times over. The last prompt token is left for the pass that
/// samples after it.
async fn score_prompt(
    ws: &WorkingSet,
    pipe: &Pipeline,
    prompt: &[i32],
    top: u32,
    mode: LogprobsMode,
    ends: &[u32],
    inputs: Option<&LaneInputs>,
) -> Result<Vec<Logprob>> {
    let vocab = model::output_vocab_size();
    let rows = prompt.len().saturating_sub(1) as u32;
    let mut most = model::lane_of(&[])?
        .outputs
        .iter()
        .find(|output| output.name == "logits")
        .map_or(1, |output| output.max_rows);
    let mut scored = Vec::with_capacity(rows as usize);
    while let Some(&(_, len)) = readout_spans(rows - scored.len() as u32, most).first() {
        let base = scored.len();
        let end = base + len as usize;
        let toks = Channel::from(&prompt[base..end]);
        let embed_indptr = Channel::from([0u32, len]);
        let readout = Channel::from_iter(0..len);
        let targets = Channel::from(&prompt[base + 1..end + 1]);
        let chosen_out = Channel::new([len], dtype::f32);
        let rank_out = Channel::new([len], dtype::f32);
        let top_out = (top > 0).then(|| {
            (
                Channel::new([len, top], dtype::f32),
                Channel::new([len, top], dtype::i32),
            )
        });

        let fwd = ForwardPass::new();
        fwd.release_on_drop();
        fwd.embed(&toks, &embed_indptr)?;
        fwd.state(&[ws], StateGeometry::folding())?;
        if let Some(bind) = inputs {
            bind(&fwd, 0, base as u32, len)?;
        }
        fwd.readout(&readout)?;
        fwd.epilogue(move || {
            let logits = reshape(intrinsics::output(0, "logits"), [len, vocab]);
            let lp = if mode.logits() {
                logits
            } else {
                log_softmax(logits)
            };
            let chosen = scalar_gather(&lp, targets.take());
            // Rank 1 is the likeliest: one more than the tokens likelier.
            let likelier = gt(&lp, broadcast(reshape(&chosen, [len, 1]), [len, vocab]));
            rank_out.put(reduce_sum(cast(&likelier, dtype::f32)) + 1.0f32);
            chosen_out.put(&chosen);
            if let Some((values, ids)) = top_out {
                let (top_values, top_ids) = top_k(&lp, top);
                values.put(&top_values);
                ids.put(cast(&top_ids, dtype::i32));
            }
        });
        fwd.checkpoints(ends)?;
        match fwd.bind() {
            Err(refused) if halves(&refused, len) => {
                most = len / 2;
                continue;
            }
            bound => bound.with_context(|| format!("prompt scoring bind @{base}"))?,
        }
        fwd.submit(pipe)
            .with_context(|| format!("prompt scoring submit @{base}"))?;
        let chosen = chosen_out.take_host::<Vec<f32>>().await?;
        let ranks = rank_out.take_host::<Vec<f32>>().await?;
        let (values, ids) = match top_out {
            Some((values, ids)) => (
                values.take_host::<Vec<f32>>().await?,
                ids.take_host::<Vec<i32>>().await?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        scored.extend(prompt_rows(&chosen, &ranks, &values, &ids, top as usize));
    }
    Ok(scored)
}

/// Whether a scoring pass of `len` rows `refused` at its bind is sent again at
/// half of them: its step is past what the device ever holds, by the code the
/// host words anywhere in the refusal.
fn halves(refused: &str, len: u32) -> bool {
    len > 1 && refused.contains(NEVER_FITS)
}

/// The host's read of a scoring pass: each row's chosen logprob and rank,
/// and its `top` alternatives off the flat `[rows, top]` values and ids.
fn prompt_rows(
    chosen: &[f32],
    ranks: &[f32],
    values: &[f32],
    ids: &[i32],
    top: usize,
) -> Vec<Logprob> {
    chosen
        .iter()
        .zip(ranks)
        .enumerate()
        .map(|(row, (&logprob, &rank))| {
            let span = row * top..(row + 1) * top;
            Logprob {
                logprob,
                top: ids
                    .get(span.clone())
                    .unwrap_or_default()
                    .iter()
                    .zip(values.get(span).unwrap_or_default())
                    .map(|(&id, &lp)| (id as u32, lp))
                    .collect(),
                rank: Some(rank as u32),
            }
        })
        .collect()
}

/// Binds on `fwd`, a pass over the prompt's `rows`, the pictures whose runs
/// start there.
fn seen(
    fwd: &ForwardPass,
    images: &[media::Picture],
    at: &[u32],
    rows: std::ops::Range<u32>,
) -> Result<()> {
    let spans: Vec<media::At> = (images.iter().zip(at))
        .filter(|(_, at)| rows.contains(at))
        .map(|(picture, &at)| media::At {
            token_offset: at - rows.start,
            span: picture.span(),
        })
        .collect();
    if spans.is_empty() {
        return Ok(());
    }
    fwd.media(0, &spans)
}

/// The passes of a prompt's clips, or pictures, handed over ahead of the device. Each holds
/// its rows there until it has run: an hour of sound, all of it at once, would
/// take the room its own sequence needs.
const AHEAD: usize = 8;

/// The rows of `prompt` past the `held` ones up to its last clip's end, in
/// fires of their own: a pass reads its tokens, their pictures among them,
/// or a clip's rows, never both.
/// Kept as any prompt's, a clip's rows by what was heard. Answers how many
/// rows are read, those held among them.
async fn lead_in(
    ws: &WorkingSet,
    pipe: &Pipeline,
    prompt: &[i32],
    (images, at): (&[media::Picture], &[u32]),
    heard: &[Heard<'_>],
    ends: &[u32],
    held: u32,
) -> Result<u32> {
    if heard.is_empty() {
        return Ok(held);
    }
    let spoken = crate::lane::Lane::on("text", Some("audio"))?;
    let input = spoken.input_on(model::InputAxis::Row)?;
    let width = input.width as usize;
    let mut ahead = std::collections::VecDeque::with_capacity(AHEAD);
    let mut submit = async |fwd: ForwardPass| -> Result<()> {
        // A fire with nothing to draw still runs a stage.
        let done = Channel::new([1], dtype::u32);
        fwd.epilogue(move || done.put(iota(1)));
        fwd.submit(pipe).context("prefill submit")?;
        // The pass is let go of once it ran, and its rows with it.
        fwd.release_on_drop();
        ahead.push_back((fwd, done));
        if ahead.len() == AHEAD
            && let Some((_ran, done)) = ahead.pop_front()
        {
            done.take_host::<Vec<u32>>().await?;
        }
        Ok(())
    };
    let mut from = held;
    for clip in heard {
        let to = clip.at + clip.rows;
        if to <= held {
            continue;
        }
        if clip.at < from || to as usize >= prompt.len() {
            return Err(format!(
                "a clip of {} rows at row {} does not lie within the prompt",
                clip.rows, clip.at
            ));
        }
        if clip.values.len() != clip.rows as usize * width {
            return Err(format!("a clip at row {} is not encoded", clip.at));
        }
        if from < clip.at {
            let fwd = ForwardPass::new();
            let toks = Channel::from(&prompt[from as usize..clip.at as usize]);
            let indptr = Channel::from([0u32, clip.at - from]);
            fwd.embed(&toks, &indptr)?;
            seen(&fwd, images, at, from..clip.at)?;
            fwd.state(&[ws], StateGeometry::folding())?;
            let here = (ends.iter().copied()).filter(|&e| from < e && e <= clip.at);
            fwd.checkpoints(&here.collect::<Vec<_>>())?;
            submit(fwd).await?;
        }
        for cut in crate::lane::prefill_cuts(clip.rows, model::max_pass_rows()) {
            let values = cut.start as usize * width..cut.end as usize * width;
            let rows = cut.len() as u32;
            let x = Channel::from_shaped([rows, input.width], &clip.values[values]);
            let fwd = spoken.pass()?;
            spoken.stand_in(&fwd, rows)?;
            fwd.input(0, &input.name, &x)?;
            fwd.heard(clip.clip, cut.start, clip.how)?;
            fwd.state(&[ws], StateGeometry::folding())?;
            submit(fwd).await?;
        }
        from = to;
    }
    Ok(from)
}

/// The decode pass and what it reads from: built once the prompt's token
/// is known (or carried on the device).
struct Decode {
    fwd: ForwardPass,
    out: Channel,
    lp: Option<(Channel, Option<Channel>)>,
    mask: Option<Channel>,
}

/// Where the prompt's token is.
enum First {
    /// Sampled into the decode pass's channels on the device; the host reads
    /// it off this channel once the decode fires are on their way.
    Carried {
        g0: Channel,
        tok_in: Channel,
        hist: Option<(Channel, Channel)>,
    },
    /// Not read yet: the next [`take`] reads it (and its logprobs).
    Unread {
        g0: Channel,
        lp: Option<(Channel, Option<Channel>)>,
    },
    /// Read: the decode pass feeds from it.
    Read(i32),
    /// Taken, carried or read, by the driver.
    Taken,
}

/// One generation in progress: the prompt prefilled, its decode pass and
/// the fires submitted and taken. Plain state; every step is a free
/// function over it.
pub struct Run {
    pipe: std::rc::Rc<Pipeline>,
    /// The prefill pass, kept for the run: dropping it releases the channels
    /// it bound, the carried token's among them.
    _prefill: ForwardPass,
    ws: std::rc::Rc<WorkingSet>,
    vocab: u32,
    sampling: Sampling,
    present: Vec<f32>,
    guided: bool,
    inputs: Option<LaneInputs>,
    /// The prompt's rows: where the decode's first row sits.
    prompt_rows: u32,
    /// Tokens this run may still sample past the prompt's, as decode fires.
    budget: usize,
    first: First,
    decode: Option<Decode>,
    /// Decode fires submitted and taken.
    submitted: usize,
    consumed: usize,
    /// The fires a frame holds and the frames that may be in flight.
    frame: usize,
    window_frames: usize,
    closed: bool,
    /// The prompt's own logprobs, where the sampling asked for them: every
    /// prompt token's after the first, scored under the rows before it.
    pub prompt_logprobs: Vec<Logprob>,
}

/// Whether a prompt of `tokens` fits in one sequence. The host refuses the
/// rows that would grow a sequence past what it holds, but it takes a long
/// prompt in pieces and refuses only the piece that crosses: those before it
/// run on the device for nothing, with every other request behind them. Every
/// prefill here asks this first. The tokens generated after the prompt are not
/// counted: [`answer_room`] says how many there may be.
///
/// # Errors
///
/// It does not fit. The refusal leads with the code the host's own refusal
/// leads with (`[context_length_exceeded]`, `runtime::planner::lead_code`),
/// which a chat route answers as a 400 (`compat::ApiError`).
pub fn prompt_fits(tokens: usize) -> Result<()> {
    answer_room(tokens).map(|_| ())
}

/// The most tokens generated after a prompt of `tokens`: each but the last
/// is fed back into the prompt's sequence, so an answer that reaches this
/// many has filled it, and ends there for its length.
///
/// # Errors
///
/// The prompt itself does not fit ([`prompt_fits`]).
pub fn answer_room(tokens: usize) -> Result<usize> {
    room(tokens, model::max_sequence_tokens())
}

/// [`answer_room`] in a sequence of `most` tokens, 0 where no engine bounds
/// one.
fn room(tokens: usize, most: u32) -> Result<usize> {
    if most == 0 {
        return Ok(usize::MAX);
    }
    if let Some(left) = (most as usize).checked_sub(tokens) {
        return Ok(left + 1);
    }
    Err(format!(
        "[context_length_exceeded] the prompt is {tokens} tokens, past the {most} tokens \
         one sequence holds on this engine; send fewer tokens, or raise `[engine] max_context` \
         where the model has positions past it"
    ))
}

/// Prefill `prompt` on `pipe` in one pass with its pictures and sample its
/// token, for a generation of at most `max_tokens` (at least one). Under a guide,
/// `mask` (a packed bitmask, as `grammar::Matcher::mask` gives it) is the
/// first token's; every later token's comes with its [`fire`].
///
/// A pipeline the caller holds too stays open when the generation ends: what
/// it does next to the sets it fired goes on there.
///
/// Each request is a process of its own: a system prompt is reused across
/// requests only within the tenant.
///
/// # Errors
///
/// The prompt is longer than one sequence holds ([`prompt_fits`]): refused
/// before any of it is submitted.
pub async fn prefill(
    pipe: impl Into<std::rc::Rc<Pipeline>>,
    prompt: Prompt<'_>,
    sampling: Sampling,
    max_tokens: usize,
    mask: Option<&[u32]>,
) -> Result<Run> {
    let pipe = pipe.into();
    let inputs = prompt.inputs.clone();
    let (heard, kept) = (prompt.heard, prompt.kept);
    let (images, at, ends, prompt) = (prompt.images, prompt.at, prompt.ends, prompt.tokens);
    if max_tokens == 0 {
        return Err("a generation samples at least one token".into());
    }
    if prompt.is_empty() {
        return Err("a prefill needs at least one token".into());
    }
    prompt_fits(prompt.len())?;
    if sampling.prompt_logprobs.is_some() && !(images.is_empty() && heard.is_empty()) {
        return Err("prompt logprobs score a text prompt; this one carries media".into());
    }
    if at.len() != images.len() {
        return Err(format!(
            "a prompt of {} pictures places {} runs",
            images.len(),
            at.len()
        ));
    }
    let guided = mask.is_some();
    let vocab = model::output_vocab_size();
    let n = prompt.len() as u32;
    let Kept { ws, rows: held } = match kept {
        Some(kept) => kept,
        None => Kept {
            ws: std::rc::Rc::new(WorkingSet::shared(ShareScope::Tenant)?),
            rows: 0,
        },
    };

    let penalized = sampling.penalized();
    let present: Vec<f32> = if penalized {
        let mut v = vec![0.0f32; vocab as usize];
        for &t in prompt {
            if (t as usize) < v.len() {
                v[t as usize] = 1.0;
            }
        }
        v
    } else {
        Vec::new()
    };

    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    // Scored, every prompt row but the last is prefilled by the scoring
    // passes, and only the last token is left to sample after.
    let prompt_logprobs = match sampling.prompt_logprobs {
        Some(top) => {
            score_prompt(
                &ws,
                &pipe,
                &prompt_i32,
                top,
                sampling.logprobs_mode,
                ends,
                inputs.as_ref(),
            )
            .await?
        }
        None => Vec::new(),
    };
    let read = lead_in(&ws, &pipe, &prompt_i32, (images, at), heard, ends, held).await?;
    let base = prompt_logprobs.len() + read as usize;
    // Those a pass before kept its state at are kept.
    // So are those at the end of the latest pictures, for another question
    // over the same ones.
    let pictured = (images.iter().zip(at).rev().take(PICTURE_STATES))
        .map(|(picture, &at)| at + picture.rows());
    let ends: Vec<u32> = (ends.iter().copied().chain(pictured))
        .filter(|&e| e > read)
        .collect();

    // Unconstrained, the prompt's last fire samples its token straight into
    // the decode pass's channels. A grammar advances on the host before the
    // next mask exists, so it waits; so do logprobs, which the host reads
    // beside each token.
    let carried_on = (!guided && sampling.logprobs.is_none()).then(|| {
        (
            Channel::new([1], dtype::i32).queued(),
            penalized.then(|| {
                (
                    Channel::new([vocab], dtype::f32).queued(),
                    Channel::new([vocab], dtype::f32).queued(),
                )
            }),
        )
    });
    let toks = Channel::from(&prompt_i32[base..]);
    let embed_indptr = Channel::from([0u32, n - base as u32]);
    let rng = noise(sampling.seed, 0);
    let hist = penalized.then(|| {
        (
            Channel::from(vec![0.0f32; vocab as usize]),
            Channel::from(present.clone()),
        )
    });
    let mask_ch = guided.then(|| mask_channel(vocab));
    let g0_ch = Channel::new([1], dtype::i32);
    let lp_ch = logprob_channels(sampling.logprobs, 1);
    let knobs = KnobChannels::new(&sampling);

    let fwd = ForwardPass::new();
    fwd.release_on_drop();
    fwd.embed(&toks, &embed_indptr)?;
    seen(&fwd, images, at, base as u32..n)?;
    fwd.state(&[&ws], StateGeometry::folding())?;
    if let Some(bind) = &inputs {
        bind(&fwd, 0, base as u32, n - base as u32)?;
    }
    fwd.epilogue(move || {
        let carried_on = carried_on
            .map(|(tok_in, hist)| (tok_in.traced(), hist.map(|(c, p)| (c.traced(), p.traced()))));
        sampler::prefill_with(
            vocab,
            &knobs.read(),
            knobs.logprobs_mode,
            &slots(rng, hist, mask_ch, lp_ch),
            &g0_ch.traced(),
            carried_on.as_ref(),
        );
    });
    if let (Some(m), Some(mask)) = (mask_ch, mask) {
        m.put(fit_mask(mask, vocab));
    }
    // Checkpoints only where messages and the latest pictures end: each costs
    // a state slot.
    fwd.checkpoints(&ends)?;
    fwd.submit(&pipe).context("prefill submit")?;
    let mut closed = false;
    if max_tokens == 1 {
        // Nothing follows the prompt's token, so the pipeline ends before it is read.
        ended(&pipe);
        closed = true;
    }
    let first = match carried_on {
        Some((tok_in, hist)) => First::Carried {
            g0: g0_ch,
            tok_in,
            hist,
        },
        None => First::Unread {
            g0: g0_ch,
            lp: lp_ch,
        },
    };
    let frame = frame_size();
    let window_frames = (model::run_ahead_window() as usize / frame.max(1)).max(1);
    Ok(Run {
        pipe,
        _prefill: fwd,
        ws,
        vocab,
        sampling,
        present,
        guided,
        inputs,
        prompt_rows: n,
        budget: max_tokens - 1,
        first,
        decode: None,
        submitted: 0,
        consumed: 0,
        frame,
        window_frames,
        closed,
        prompt_logprobs,
    })
}

/// Closes `pipe`, unless its caller holds it to go on.
fn ended(pipe: &std::rc::Rc<Pipeline>) {
    if std::rc::Rc::strong_count(pipe) == 1 {
        pipe.close();
    }
}

/// The decode pass, fed by the prompt's token (carried, or read as `g0`).
fn build_decode(run: &mut Run) -> Result<()> {
    let (tok_in, carried_hist) = match std::mem::replace(&mut run.first, First::Taken) {
        First::Carried { g0, tok_in, hist } => {
            // The driver reads the prompt's token off `g0` with its first take.
            run.first = First::Carried {
                g0,
                tok_in,
                hist: None,
            };
            (tok_in, Some(hist))
        }
        First::Read(g0) => (Channel::from([g0]), None),
        other => {
            run.first = other;
            return Err("the decode pass is built once the prompt's token is known".into());
        }
    };
    let s = run.sampling;
    let vocab = run.vocab;
    let penalized = s.penalized();
    let g0 = match &run.first {
        First::Read(g0) => Some(*g0),
        _ => None,
    };
    let out = Channel::new([1], dtype::i32).capacity(channel_capacity() as u32);
    let rng = noise(s.seed, 1);
    let knobs = KnobChannels::new(&s);
    let lp_ch = logprob_channels(s.logprobs, channel_capacity() as u32);
    let lane1 = Channel::from([0u32, 1u32]);
    let present = &run.present;
    let hist = carried_hist.unwrap_or_else(|| {
        penalized.then(|| {
            let mut counts0 = vec![0.0f32; vocab as usize];
            if let Some(g0) = g0
                && let Ok(g0) = usize::try_from(g0)
                && g0 < counts0.len()
            {
                counts0[g0] = 1.0;
            }
            (Channel::from(counts0), Channel::from(present.clone()))
        })
    });
    let mask = run.guided.then(|| mask_channel(vocab));

    let fwd = ForwardPass::new();
    fwd.release_on_drop();
    fwd.embed(&tok_in, &lane1)?;
    fwd.state(&[&run.ws], StateGeometry::folding())?;
    if let Some(bind) = &run.inputs {
        bind(&fwd, 0, run.prompt_rows, 1)?;
    }
    fwd.epilogue(move || {
        sampler::decode_with(
            vocab,
            &knobs.read(),
            knobs.logprobs_mode,
            &slots(rng, hist, mask, lp_ch),
            &tok_in.traced(),
            &out.traced(),
        );
    });
    run.decode = Some(Decode {
        fwd,
        out,
        lp: lp_ch,
        mask,
    });
    Ok(())
}

/// Whether the run would have another fire submitted before its next
/// [`take`]: unconstrained, while frames fit the window; constrained, when
/// the fire before was taken. Never before the prompt's token is read where
/// it is not carried, and never past the budget.
#[must_use]
pub fn wants_fire(run: &Run) -> bool {
    if run.closed || run.submitted >= run.budget {
        return false;
    }
    match run.first {
        First::Unread { .. } => return false,
        First::Carried { .. } | First::Read(_) | First::Taken => {}
    }
    if run.guided {
        return run.submitted == run.consumed;
    }
    run.submitted == 0 || run.submitted - run.consumed <= (run.window_frames - 1) * run.frame
}

/// Submit the next fire: under a guide one, its logits masked by `mask`
/// (the packed bitmask of what the guide allows next); otherwise a frame of
/// fires ahead of what was taken. Ends the pipeline once the budget is
/// submitted.
pub fn fire(run: &mut Run, mask: Option<&[u32]>) -> Result<()> {
    if run.decode.is_none() {
        build_decode(run)?;
    }
    let Some(decode) = &run.decode else {
        unreachable!("built above");
    };
    if run.guided {
        let (Some(channel), Some(mask)) = (decode.mask, mask) else {
            return Err("a guided run's every fire carries its mask".into());
        };
        channel.put(fit_mask(mask, run.vocab));
        decode
            .fwd
            .submit(&run.pipe)
            .context("constrained decode submit")?;
        run.submitted += 1;
    } else {
        // The first window is the run-ahead's: every frame of it at once.
        let frames = if run.submitted == 0 {
            run.window_frames
        } else {
            1
        };
        for _ in 0..frames {
            let live = run.frame.min(run.budget.saturating_sub(run.submitted));
            if live == 0 {
                break;
            }
            let slots: Vec<Option<&ForwardPass>> = vec![Some(&decode.fwd); live];
            submit_frame(&run.pipe, &slots)?;
            run.submitted += live;
        }
    }
    if run.submitted >= run.budget && !run.closed {
        ended(&run.pipe);
        run.closed = true;
    }
    Ok(())
}

/// The next sampled token and its logprobs (where asked), in order: the
/// prompt's first, then each decode fire's. `None` once the budget is
/// taken.
pub async fn take(run: &mut Run) -> Result<Option<(u32, Option<Logprob>)>> {
    match std::mem::replace(&mut run.first, First::Taken) {
        First::Unread { g0, lp } => {
            let token = g0.take_host::<i32>().await.context("prefill drain")?;
            let logprob = take_logprob(lp.as_ref(), run.sampling.logprobs).await?;
            run.first = First::Read(token);
            return Ok(Some((token as u32, logprob)));
        }
        First::Carried { g0, .. } => {
            if run.decode.is_none() && run.budget > 0 {
                return Err("a carried prompt token is read once the decode fires".into());
            }
            let t = g0.take_host::<Vec<i32>>().await?;
            return Ok(Some((*t.first().unwrap_or(&0) as u32, None)));
        }
        other => run.first = other,
    }
    if run.consumed >= run.submitted {
        if !run.closed {
            ended(&run.pipe);
            run.closed = true;
        }
        return Ok(None);
    }
    let Some(decode) = &run.decode else {
        return Ok(None);
    };
    let t = decode.out.take_host::<Vec<i32>>().await?;
    let token = *t.first().unwrap_or(&0) as u32;
    let logprob = take_logprob(decode.lp.as_ref(), run.sampling.logprobs).await?;
    run.consumed += 1;
    Ok(Some((token, logprob)))
}

/// End the run where it is: its pipeline closes, and the fires submitted
/// past the last token taken stay in the working set (every pass here is
/// final).
pub fn stop(run: &mut Run) {
    if !run.closed {
        ended(&run.pipe);
        run.closed = true;
    }
}

/// A choice's generation: plain fires, a block drafter's rounds, or fires that
/// each verify what the model's own head drafted in the one before, or a
/// block diffusion's canvases.
pub enum Generation {
    Plain(Box<Run>),
    Drafted {
        m: Box<Dflash>,
        /// The last token: the next round drafts after it.
        anchor: u32,
        /// The prefill's token is not yet handed out.
        first: bool,
    },
    Headed(Box<Headed>),
    Canvas(Box<Canvases>),
}

/// How a fire refused because the host stopped the process reads: this,
/// then the reason. The runtime's `policy::STOPPED`.
const STOPPED: &str = "stopped by policy: ";

/// What the host leads the refusal of a pass with that no wait makes room
/// for (`runtime::planner::NEVER_FITS`).
const NEVER_FITS: &str = "[never_fits] ";

/// The host's reason for stopping the process, where that is what `error`
/// says.
#[must_use]
pub fn stopped(error: &str) -> Option<String> {
    let (_, reason) = error.split_once(STOPPED)?;
    Some(reason.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_fills_the_sequence_and_takes_one_token_more() {
        assert_eq!(room(900, 1000), Ok(101));
        assert_eq!(room(1000, 1000), Ok(1));
        assert_eq!(room(1001, 0), Ok(usize::MAX));
        let past = room(1001, 1000).unwrap_err();
        assert!(past.starts_with("[context_length_exceeded] ") && past.contains("1000"));
    }

    /// A step past the device is scored in halves, whatever the host words its
    /// refusal under; one row is no half, and another refusal is no size.
    #[test]
    fn a_scoring_pass_past_the_device_is_halved() {
        let past = "[never_fits] a step of this program takes 9 bytes of the device in one piece";
        assert!(halves(past, 2048));
        assert!(halves(&format!("pipeline: register+bind: {past}"), 2048));
        assert!(!halves(past, 1));
        assert!(!halves("pipeline: register+bind: no such port", 2048));
    }

    #[test]
    fn a_scored_row_reads_its_own_slice_of_the_flat_alternatives() {
        let rows = prompt_rows(
            &[-0.5, -2.0],
            &[1.0, 7.0],
            &[-0.5, -1.0, -0.1, -0.3],
            &[4, 9, 2, 3],
            2,
        );
        assert_eq!(
            rows,
            vec![
                Logprob {
                    logprob: -0.5,
                    top: vec![(4, -0.5), (9, -1.0)],
                    rank: Some(1),
                },
                Logprob {
                    logprob: -2.0,
                    top: vec![(2, -0.1), (3, -0.3)],
                    rank: Some(7),
                },
            ]
        );
    }
}
