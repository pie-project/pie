//! A block drafter's rounds (DFlash, DSpark: a model whose text declares
//! `block_drafter`), where drafting pays: one draft fire and one verify
//! fire a round, the driver looping over them. A model's own draft head
//! (`mtp.drafts`, `draft_depth`) is not a block drafter, and a model with
//! only that has no [`drafter`] ([`super::mtp`] drafts by it).
//!
//! The verify draws a token a row as a plain fire would there, and keeps the
//! proposals that are their row's ([`crate::sampler::says`]), greedy or
//! sampled: the text is plain sampling's own.
//!
//! Whether a round drafts, and how wide, is priced as it goes ([`Dflash`]
//! keeps the fires' prices and the proposals' yield): [`dflash_width`] says
//! the next round's width, or a plain fire. A driver's loop:
//!
//! ```ignore
//! let pipe = Pipeline::new();
//! let draft = step::drafter(&pipe)?.expect("the model drafts");
//! let (mut m, mut anchor) = step::dflash_prefill(pipe, &prompt, &ends, draft, sampled).await?;
//! loop {
//!     let tokens = match step::dflash_width(&mut m) {
//!         None => vec![step::dflash_plain(&mut m, anchor).await?],
//!         Some(width) => step::step_dflash(&mut m, anchor, width).await?,
//!     };
//!     anchor = *tokens.last().unwrap();
//!     // ... each token; on a stop: `step::dflash_stop(&mut m); break;`
//! }
//! ```

use super::{KnobChannels, Sampling, noise};
use crate::eta::prelude::*;
use crate::model::BlockDrafter;
use crate::sampler;

enum Round<'a> {
    Prompt(&'a [u32]),
    Draft,
    Verify(u32),
    /// One token, folding every buffered row.
    Plain,
}

struct Released(Vec<Channel>);

impl Drop for Released {
    fn drop(&mut self) {
        self.0.drain(..).for_each(Channel::release);
    }
}

/// A pass's token a row: what the target says there, or the draft's picks,
/// with how sure of each the draft is where it says so (`sure`). `drawn` is
/// how many tokens were drawn before its first row's.
#[expect(clippy::too_many_arguments, reason = "one fire's shape")]
async fn pass(
    pipe: &Pipeline,
    ws: &WorkingSet,
    tokens: &[i32],
    base: u32,
    round: Round<'_>,
    sampling: &Sampling,
    drawn: u32,
    sure: bool,
) -> Result<(Vec<i32>, Option<Vec<f32>>)> {
    let count = tokens.len() as u32;
    let end = base + count;
    let drafting = matches!(round, Round::Draft);
    let toks = Channel::from(tokens);
    let indptr = Channel::from([0u32, count]);
    let slots = Channel::from_iter(base..end);
    let readouts = match round {
        Round::Prompt(_) => vec![count - 1],
        Round::Draft | Round::Verify(_) | Round::Plain => (0..count).collect(),
    };
    let shown = readouts.len() as u32;
    let readout = Channel::from(readouts);
    let fold = match round {
        Round::Prompt(_) | Round::Plain => None,
        Round::Draft => Some(0),
        Round::Verify(survivors) => Some(survivors),
    };
    let fold_count = fold.map(|n| Channel::from([n]));
    let fold = match &fold_count {
        Some(count) => Fold::Count(count),
        None => Fold::All,
    };
    let out = Channel::new([shown], dtype::i32);
    let surety = (drafting && sure).then(|| Channel::new([shown], dtype::f32));
    let vocab = model::output_vocab_size();
    let sampled = (sampling.temperature > 0.0 && !drafting).then(|| noise(sampling.seed, drawn));
    let knobs = KnobChannels::new(sampling);
    let _released = Released(
        [toks, indptr, slots, readout, out]
            .into_iter()
            .chain(fold_count)
            .chain(surety)
            .chain(sampled)
            .chain(knobs.all())
            .collect(),
    );
    let fwd = ForwardPass::new();
    // A verify's rejected draft rows are written again by the next round:
    // the rows are taken back, so the pass is not final.
    fwd.retractable()?;
    if drafting {
        fwd.switch(0, "reading", "draft").context("draft block")?;
    }
    fwd.embed(&toks, &indptr)?;
    fwd.readout(&readout)?;
    fwd.state(
        &[ws],
        StateGeometry {
            slots: Some(&slots),
            fold,
            ..StateGeometry::default()
        },
    )?;
    if let Round::Prompt(ends) = round {
        fwd.checkpoints(ends)?;
    }
    fwd.epilogue(move || {
        if drafting {
            out.put(reshape(intrinsics::output(0, "mtp.drafts"), [shown]));
            if let Some(surety) = surety {
                surety.put(reshape(intrinsics::output(0, SURETY), [shown]));
            }
            return;
        }
        let r = sampled.map(|noise| noise.read());
        out.put(sampler::says(
            &intrinsics::output(0, "logits"),
            shown,
            vocab,
            &knobs.read(),
            r.as_ref(),
        ));
    });
    fwd.submit(pipe).context("speculative submit")?;
    let said = out
        .take_host::<Vec<i32>>()
        .await
        .context("speculative readback")?;
    let sure = match surety {
        Some(surety) => Some(surety.take_host::<Vec<f32>>().await?),
        None => None,
    };
    Ok((said, sure))
}

/// The output a block drafter with a confidence head states: how likely the
/// target keeps each row's proposal where it kept the ones before.
const SURETY: &str = "mtp.confidence";

/// Fire prices, the median of the last few of each shape, so the loop drafts
/// only while a round returns more tokens a second than a plain fire.
struct Prices {
    draft: Vec<u64>,
    /// Indexed by verify width; `[1]` is the plain fire.
    verify: Vec<Vec<u64>>,
}

impl Prices {
    /// An odd count, so the median is a fire's own price past one stall.
    const KEEP: usize = 5;

    fn keep(bucket: &mut Vec<u64>, ns: u64) {
        bucket.push(ns);
        if bucket.len() > Self::KEEP {
            bucket.remove(0);
        }
    }

    fn median(bucket: &[u64]) -> Option<f64> {
        if bucket.is_empty() {
            return None;
        }
        let mut sorted = bucket.to_vec();
        sorted.sort_unstable();
        Some(sorted[sorted.len() / 2] as f64)
    }

    /// An unfired width prices on the line between the fired widths around
    /// it (the plain fire is width 1), so a narrower rung gets tried.
    fn round(&self, width: u32) -> Option<f64> {
        let draft = Self::median(&self.draft)?;
        let w = width as usize;
        let below = (1..=w)
            .rev()
            .find_map(|v| Self::median(&self.verify[v]).map(|p| (v, p)))?;
        let verify = match (w + 1..self.verify.len())
            .find_map(|v| Self::median(&self.verify[v]).map(|p| (v, p)))
        {
            _ if below.0 == w => below.1,
            Some(above) => {
                below.1 + (above.1 - below.1) * (w - below.0) as f64 / (above.0 - below.0) as f64
            }
            None => below.1,
        };
        Some(draft + verify)
    }
}

/// Per-position acceptance, decayed so a changed text shows within a few rounds.
struct Yield {
    hits: Vec<f64>,
    tries: Vec<f64>,
}

impl Yield {
    /// A round's weight halves in about seven rounds (0.9^7 = 0.48).
    const DECAY: f64 = 0.9;

    /// A round verified `width - 1` proposals and kept the first `kept`.
    fn record(&mut self, kept: usize, width: u32) {
        for (h, t) in self.hits.iter_mut().zip(self.tries.iter_mut()) {
            *h *= Self::DECAY;
            *t *= Self::DECAY;
        }
        for i in 0..kept {
            self.hits[i] += 1.0;
            self.tries[i] += 1.0;
        }
        if kept + 1 < width as usize {
            self.tries[kept] += 1.0;
        }
    }

    /// Each position's rate; an untried one takes that of the one before it.
    fn rates(&self) -> Vec<f64> {
        let mut rate = 1.0f64;
        (self.hits.iter().zip(&self.tries))
            .map(|(hits, tries)| {
                if *tries > 0.0 {
                    rate = hits / tries;
                }
                rate
            })
            .collect()
    }
}

/// Tokens a round at `width` is expected to emit, the target's own included,
/// its proposals kept at `rates`.
fn expect(rates: &[f64], width: u32) -> f64 {
    let mut chain = 1.0f64;
    1.0 + (rates.iter().take(width.saturating_sub(1) as usize))
        .map(|rate| {
            chain *= rate;
            chain
        })
        .sum::<f64>()
}

/// Passes a width may go unfired before its price and yield are measured
/// again: one round in this many is spent re-measuring at most.
const STALE_PASSES: u32 = 32;

/// The widths a round may verify at: a fire's price is a staircase in rows.
fn rungs(widest: u32) -> Vec<u32> {
    let mut out: Vec<u32> = [2u32, 4, 8, 16]
        .into_iter()
        .filter(|w| *w < widest)
        .collect();
    out.push(widest);
    out
}

/// The model's block drafter, where a round on `pipe` may use it: a
/// drafter of 2 to 16 rows whose proposals start at row 0 or 1, and no
/// other pipeline beside this one (beside other requests the run-ahead
/// decode batches with theirs, and drafting would cost all of them).
///
/// # Errors
///
/// The model's meta does not read.
pub fn drafter(pipe: &Pipeline) -> Result<Option<BlockDrafter>> {
    if !pipe.speculation_advised() {
        return Ok(None);
    }
    let drafter = model::draft_block()?;
    Ok(drafter.filter(|d| d.proposals_from <= 1 && (2..=16).contains(&d.rows)))
}

/// A drafted generation in progress: the working set, the drafter's
/// shape, where the rows stand, and the pacing's measurements. Plain
/// state; every round is a free function over it.
pub struct Dflash {
    pipe: Pipeline,
    ws: WorkingSet,
    draft: BlockDrafter,
    /// The first block row whose pick is a proposal (1 for DFlash, 0 for
    /// DSpark), and the widest verify a block feeds: the anchor and every
    /// proposal.
    from: usize,
    widest: u32,
    sampling: Sampling,
    prompt_rows: u32,
    held: u32,
    /// The rows one sequence holds, 0 where no engine bounds it.
    most: u32,
    survivors: u32,
    prices: Prices,
    yields: Yield,
    /// Whether the drafter says how sure it is of each proposal ([`SURETY`]):
    /// a round's width is then picked again by them once it has drafted.
    sure: bool,
    rungs: Vec<u32>,
    /// Plain fires left before drafting is tried again, and the gap the
    /// next closure waits: a probe that loses doubles it.
    wait: u32,
    backoff: u32,
    rounds: u32,
    /// The pass each width last fired at (`[1]` the plain fire).
    passes: u32,
    fired_at: Vec<u32>,
    closed: bool,
}

/// Prefill `prompt` and sample its token, for a generation drafted by
/// `draft` on `pipe` and drawn as `sampling` says (which penalizes nothing).
pub async fn dflash_prefill(
    pipe: Pipeline,
    prompt: &[u32],
    ends: &[u32],
    draft: BlockDrafter,
    sampling: Sampling,
) -> Result<(Dflash, u32)> {
    if prompt.is_empty() {
        return Err("a prefill needs at least one token".into());
    }
    super::prompt_fits(prompt.len())?;
    let block = draft.rows;
    let from = draft.proposals_from.min(1) as usize;
    let widest = block + 1 - from as u32;
    // Reused across requests within the tenant, as a plain run's.
    let ws = WorkingSet::shared(ShareScope::Tenant)?;
    let prompt: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let (said, _) = pass(
        &pipe,
        &ws,
        &prompt,
        0,
        Round::Prompt(ends),
        &sampling,
        0,
        false,
    )
    .await?;
    let anchor = said[0];
    let sure = model::lane_of(&[("reading", "draft")])
        .is_ok_and(|lane| lane.outputs.iter().any(|out| out.name == SURETY));
    let m = Dflash {
        pipe,
        ws,
        draft,
        from,
        widest,
        sampling,
        prompt_rows: prompt.len() as u32,
        held: prompt.len() as u32,
        most: model::max_sequence_tokens(),
        survivors: 0,
        prices: Prices {
            draft: Vec::new(),
            verify: vec![Vec::new(); widest as usize + 1],
        },
        yields: Yield {
            hits: vec![0.0; widest as usize],
            tries: vec![0.0; widest as usize],
        },
        sure,
        rungs: rungs(widest),
        wait: 0,
        backoff: 8,
        rounds: 0,
        passes: 0,
        fired_at: vec![0u32; widest as usize + 1],
        closed: false,
    };
    Ok((m, anchor as u32))
}

/// The next round's width, or `None` for a plain fire: price the plain
/// fire first; then draft at the widest rung until the yield is known,
/// then at whichever width (or none) earns the most. A width left unfired
/// for long is fired once to measure it afresh.
pub fn dflash_width(m: &mut Dflash) -> Option<u32> {
    m.passes += 1;
    let passes = m.passes;
    let stale = std::iter::once(1)
        .chain(m.rungs.iter().copied())
        .filter(|&w| passes - m.fired_at[w as usize] > STALE_PASSES)
        .min_by_key(|&w| m.fired_at[w as usize]);
    let best = best(m, &m.yields.rates());
    let width = match (Prices::median(&m.prices.verify[1]), best) {
        (None, _) => None,
        // The sequence's last rows hold no whole round.
        _ if m.most != 0 && m.held + m.widest > m.most => None,
        // Beside other requests a plain fire batches with theirs for
        // nearly nothing, and a round would cost all of them.
        _ if !m.pipe.speculation_advised() => None,
        (Some(_), _) if m.rounds < 2 => Some(m.widest),
        // Its old record is what went stale: the fire starts a new one.
        (Some(_), Some(_)) if stale.is_some_and(|w| w > 1) => {
            let w = stale.unwrap_or(m.widest);
            m.prices.verify[w as usize].clear();
            Some(w)
        }
        (Some(_), _) if stale == Some(1) => None,
        (Some(_), _) if m.wait > 1 => {
            m.wait -= 1;
            None
        }
        // The wait is over: one round probes whether drafting pays again.
        (Some(_), Some((w, _))) if m.wait == 1 => {
            m.wait = 0;
            Some(w)
        }
        (Some(plain), Some((w, rate))) if rate * plain >= 1.0 => {
            m.backoff = 8;
            Some(w)
        }
        _ => {
            m.wait = m.backoff;
            m.backoff = (m.backoff * 2).min(256);
            None
        }
    };
    m.fired_at[width.unwrap_or(1) as usize] = passes;
    width
}

/// The rung whose round earns the most tokens a nanosecond, its proposals kept
/// at `rates`, and what it earns; `None` before any round is priced.
fn best(m: &Dflash, rates: &[f64]) -> Option<(u32, f64)> {
    (m.rungs.iter())
        .filter_map(|&w| m.prices.round(w).map(|p| (w, expect(rates, w) / p)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// One plain fire after `anchor`, folding whatever the last round
/// buffered: the target's next token.
pub async fn dflash_plain(m: &mut Dflash, anchor: u32) -> Result<u32> {
    let fired = crate::monotonic_now_ns();
    let (truth, _) = pass(
        &m.pipe,
        &m.ws,
        &[anchor as i32],
        m.held,
        Round::Plain,
        &m.sampling,
        m.held - m.prompt_rows + 1,
        false,
    )
    .await?;
    if m.survivors == 0 {
        Prices::keep(&mut m.prices.verify[1], crate::monotonic_now_ns() - fired);
    }
    m.survivors = 0;
    m.held += 1;
    Ok(truth[0] as u32)
}

/// One drafted round after `anchor`, `width` rows verified, or as many as pay
/// by what the drafter says of these proposals: those the target kept, then its own next token (the next round's anchor).
/// The draft and its verify write the same slots: the verify replaces the
/// draft, and the next round's slots replace what it rejected.
pub async fn step_dflash(m: &mut Dflash, anchor: u32, width: u32) -> Result<Vec<u32>> {
    let block = m.draft.rows;
    let mut input = vec![m.draft.mask_token as i32; block as usize];
    input[0] = anchor as i32;
    let fired = crate::monotonic_now_ns();
    let drawn = m.held - m.prompt_rows + 1;
    let (picks, sure) = pass(
        &m.pipe,
        &m.ws,
        &input,
        m.held,
        Round::Draft,
        &m.sampling,
        drawn,
        m.sure,
    )
    .await?;
    Prices::keep(&mut m.prices.draft, crate::monotonic_now_ns() - fired);
    // (a width with no price is the one this round measures)
    let measures = m.rounds < 2 || m.prices.verify[width as usize].is_empty();
    let rates = sure.map(|sure| {
        sure[m.from..]
            .iter()
            .map(|&p| f64::from(p))
            .collect::<Vec<_>>()
    });
    let width = match rates
        .filter(|_| !measures)
        .and_then(|rates| best(m, &rates))
    {
        Some((own, _)) => {
            m.fired_at[own as usize] = m.passes;
            own
        }
        None => width,
    };
    let proposals = &picks[m.from..m.from + width as usize - 1];
    let mut verify = vec![anchor as i32];
    verify.extend_from_slice(proposals);
    let fired = crate::monotonic_now_ns();
    let (said, _) = pass(
        &m.pipe,
        &m.ws,
        &verify,
        m.held,
        Round::Verify(m.survivors),
        &m.sampling,
        drawn,
        false,
    )
    .await?;
    Prices::keep(
        &mut m.prices.verify[width as usize],
        crate::monotonic_now_ns() - fired,
    );
    let kept = (proposals.iter().zip(&said))
        .take_while(|(p, t)| p == t)
        .count();
    let next = said[kept];
    m.yields.record(kept, width);
    m.rounds += 1;
    m.survivors = kept as u32 + 1;
    m.held += m.survivors;
    Ok(proposals[..kept]
        .iter()
        .chain(std::iter::once(&next))
        .map(|&t| t as u32)
        .collect())
}

/// End the drafted generation: the pipeline closes.
pub fn dflash_stop(m: &mut Dflash) {
    if !m.closed {
        m.pipe.close();
        m.closed = true;
    }
}
