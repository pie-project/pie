//! Generation drafted by the model's own head (`mtp.drafts`, a chain of
//! `draft_depth` tokens a row): each fire verifies the drafts of the one
//! before it against what the trunk says and drafts the next, all in its
//! epilogue, so the fires run ahead of the host as plain ones do and batch
//! with other requests'. The answer is plain decoding's, greedy or sampled: a
//! verify draws a token a row as a plain fire would there, and keeps the
//! drafts that are their row's ([`crate::sampler::says`]).
//!
//! The head keeps kv of its own, written on the rows it runs over alone. So
//! it runs over every row of the sequence, the prompt's too, whose every row
//! is read out; and what such a sequence holds is shared with drafted ones
//! only ([`SCOPE`]), since a page that a plain pass wrote is keyed alike and
//! holds none of the head's.

use std::collections::VecDeque;

use super::{KnobChannels, Sampling, noise};
use crate::eta::Run as Rows;
use crate::eta::prelude::*;
use crate::sampler;

/// Whom a drafted sequence shares its pages with, within the tenant.
const SCOPE: &str = "pie.drafted-by-its-own-head";

/// A slot of a fire's output that holds no token.
const NONE: i32 = -1;

/// The window a drafting fire carries, and what the next is laid from.
struct Decode {
    fwd: ForwardPass,
    out: Channel,
    /// Rows a fire takes: the last token and the drafts after it.
    rows: u32,
}

/// A generation drafted by the model's head, in progress. Plain state; every
/// step is a free function over it.
pub struct Headed {
    pipe: Pipeline,
    ws: WorkingSet,
    /// Kept for the run: dropping a pass releases the channels it bound.
    _prompt: ForwardPass,
    decode: Option<Decode>,
    /// The prompt's token, until it is taken.
    first: Option<Channel>,
    /// The first window, laid by the prompt's last fire.
    window: Channel,
    /// The drafts the head chains, and the width it writes them at.
    depth: u32,
    width: u32,
    sampling: Sampling,
    prompt_rows: u32,
    /// The rows committed as far as the host knows, the last token's not
    /// among them, and what the last fire taken committed: the rows the next
    /// one folds.
    held: u32,
    fold: u32,
    last: i32,
    /// The rows one sequence holds, 0 where no engine bounds it; those the
    /// set was let write.
    most: u32,
    reserved: u32,
    /// The tokens it may write, and those written.
    budget: usize,
    written: usize,
    /// Fires submitted, each with the rows it takes, and not yet taken.
    flying: VecDeque<u32>,
    frame: usize,
    window_frames: usize,
    closed: bool,
}

/// How many tokens the served head chains a row, 0 where the deployment
/// serves none.
#[must_use]
pub fn head_depth() -> u32 {
    let width = (model::lane_of(&[]).ok())
        .and_then(|lane| {
            lane.outputs
                .iter()
                .find(|out| out.name == "mtp.drafts")
                .map(|out| out.width)
        })
        .unwrap_or(0);
    model::draft_depth().unwrap_or(0).min(width)
}

/// The most rows one fire of the prompt may read out.
fn readout_rows(lane: &model::LaneDecl) -> u32 {
    (lane.outputs.iter())
        .filter(|out| out.name == "logits" || out.name == "mtp.drafts")
        .map(|out| out.max_rows)
        .filter(|&rows| rows > 0)
        .chain(Some(model::max_pass_rows()).filter(|&rows| rows > 0))
        .min()
        .unwrap_or(u32::MAX)
}

/// The rows past the last cut from which a message's end is worth a fire of
/// its own: reading fewer again costs a later prompt less than the fire.
const WORTH_A_FIRE: u32 = 512;

/// The runs `from..to` is read in, each at most `most` rows, with the ends of
/// `ends` in it, on the page of `page` rows a state is kept at. A pass read
/// out whole is never cut, and an engine may keep a recurrent state where a
/// fire ends alone, so a run ends at an end [`WORTH_A_FIRE`].
fn spans(from: u32, to: u32, most: u32, ends: &[u32], page: u32) -> Vec<(u32, u32, Vec<u32>)> {
    let page = page.max(1);
    let most = if most > page {
        most / page * page
    } else {
        most.max(1)
    };
    let mut kept: Vec<u32> = (ends.iter())
        .map(|&end| end / page * page)
        .filter(|&end| from < end && end <= to)
        .collect();
    kept.sort_unstable();
    kept.dedup();
    let mut out = Vec::new();
    let (mut at, mut last) = (from, from);
    while at < to {
        let next = (kept.iter().copied())
            .find(|&end| end > at && end >= last.saturating_add(WORTH_A_FIRE));
        let end = next.unwrap_or(to).min(at.saturating_add(most));
        let here = kept.iter().copied().filter(|&e| at < e && e <= end);
        out.push((at, end, here.collect()));
        if next == Some(end) {
            last = end;
        }
        at = end;
    }
    out
}

/// Prefill `prompt` on `pipe`, the head over every row of it, and draft the
/// first window, for a generation of at most `max_tokens` (at least one)
/// drawn as `sampling` says (which penalizes nothing).
///
/// # Errors
///
/// The deployment serves no head ([`head_depth`]), or the prompt is longer
/// than one sequence holds.
pub fn headed_prefill(
    pipe: Pipeline,
    prompt: &[u32],
    ends: &[u32],
    sampling: Sampling,
    max_tokens: usize,
) -> Result<Headed> {
    if prompt.is_empty() || max_tokens == 0 {
        return Err("a prefill needs at least one token, and a generation samples one".into());
    }
    super::prompt_fits(prompt.len())?;
    let depth = head_depth();
    if depth == 0 {
        return Err("this deployment serves no draft head of the model's own".into());
    }
    let lane = model::lane_of(&[])?;
    let width = (lane.outputs.iter())
        .find(|out| out.name == "mtp.drafts")
        .map_or(depth, |out| out.width);
    let n = prompt.len() as u32;
    let vocab = model::output_vocab_size();
    let ws = WorkingSet::shared(ShareScope::Group(SCOPE.to_string()))?;
    // Read out whole, a pass maps in nothing by itself: what is held is asked.
    let held = ws.hold(&pipe, &[Rows::Tokens(prompt.to_vec())])?;
    let window = Channel::new([depth + 1], dtype::i32).queued();
    let first = Channel::new([1], dtype::i32);
    let mut last_fire = None;
    let spans = spans(held, n, readout_rows(&lane), ends, kv_page_size());
    for (at, (base, end, kept)) in spans.iter().enumerate() {
        let (base, end) = (*base, *end);
        let rows = end - base;
        let ids: Vec<i32> = (prompt[base as usize..end as usize].iter())
            .map(|&t| t as i32)
            .collect();
        let toks = Channel::from(ids);
        let indptr = Channel::from([0u32, rows]);
        let readout = Channel::from_iter(0..rows);
        let ending = at + 1 == spans.len();
        let fwd = ForwardPass::new();
        fwd.embed(&toks, &indptr)?;
        fwd.readout(&readout)?;
        fwd.state(&[&ws], StateGeometry::folding())?;
        let done = Channel::new([width], dtype::i32);
        let rng = (ending && sampling.temperature > 0.0).then(|| noise(sampling.seed, 0));
        let knobs = KnobChannels::new(&sampling);
        fwd.epilogue(move || {
            let drafts = reshape(intrinsics::output(0, "mtp.drafts"), [rows * width]);
            let chain = gather(
                &drafts,
                broadcast(Tensor::constant((rows - 1) * width), [width]) + iota(width),
            );
            if !ending {
                // (it draws nothing; that it reads the drafts runs the head)
                done.put(&chain);
                return;
            }
            let logits = reshape(intrinsics::output(0, "logits"), [rows, vocab]);
            let row = gather(&logits, Tensor::constant([rows - 1]));
            let r = rng.map(|rng| rng.read());
            let token = sampler::says(&row, 1, vocab, &knobs.read(), r.as_ref());
            first.put(&token);
            window.put(laid(&token, &chain, depth));
        });
        fwd.checkpoints(kept)?;
        fwd.submit(&pipe)
            .with_context(|| format!("prefill submit @{base}"))?;
        last_fire = Some(fwd);
    }
    let prompt = last_fire.ok_or("a held prompt keeps its last row to read")?;
    let frame = frame_size();
    Ok(Headed {
        pipe,
        ws,
        _prompt: prompt,
        decode: None,
        first: Some(first),
        window,
        depth,
        width,
        sampling,
        prompt_rows: n,
        held: n,
        fold: 0,
        last: 0,
        most: model::max_sequence_tokens(),
        reserved: n,
        budget: max_tokens,
        written: 0,
        flying: VecDeque::new(),
        frame,
        window_frames: (model::run_ahead_window() as usize / frame.max(1)).max(1),
        closed: false,
    })
}

/// The window after `token` (`[1]`): it, then the first `depth` of `chain`.
fn laid(token: &Tensor, chain: &Tensor, depth: u32) -> Tensor {
    let rows = depth + 1;
    let i = iota(rows);
    let one = Tensor::constant(1u32);
    select(
        eq(&i, Tensor::constant(0u32)),
        broadcast(token, [rows]),
        gather(chain, max_elem(&i, &one) - &one),
    )
}

/// The decode pass over windows of `k` drafts. The first is `window`'s, at
/// the rows from `m.held` on, folding the `m.fold` before it.
fn build(m: &Headed, k: u32, window: Channel) -> Result<Decode> {
    let rows = k + 1;
    let (n, width) = (m.held, m.width);
    let base = Channel::from([n]);
    let indptr = Channel::from([0u32, rows]);
    let readout = Channel::from_iter(0..rows);
    let slots = Channel::from_iter(n..n + rows);
    let kv_len = Channel::from([n + rows]);
    let fold = Channel::from([m.fold]);
    let out = Channel::new([rows], dtype::i32).capacity(channel_capacity() as u32);
    // The first row's token is the one after those drawn; each fire counts on
    // by what the one before it committed.
    let rng = (m.sampling.temperature > 0.0).then(|| noise(m.sampling.seed, n - m.prompt_rows + 1));
    let knobs = KnobChannels::new(&m.sampling);
    let vocab = model::output_vocab_size();
    let fwd = ForwardPass::new();
    fwd.release_on_drop();
    // The next window writes again the rows of the drafts this one refused.
    fwd.retractable()?;
    fwd.embed(&window, &indptr)?;
    fwd.readout(&readout)?;
    fwd.state(
        &[&m.ws],
        StateGeometry {
            slots: Some(&slots),
            kv_len: Some(&kv_len),
            fold: Fold::Count(&fold),
            ..StateGeometry::default()
        },
    )?;
    fwd.epilogue(move || {
        let fed = window.take(); // [rows] i32
        let b = base.take(); // [1] u32
        let r = rng.map(|rng| rng.take());
        let truth = sampler::says(
            &intrinsics::output(0, "logits"),
            rows,
            vocab,
            &knobs.read(),
            r.as_ref(),
        );
        let chains = reshape(intrinsics::output(0, "mtp.drafts"), [rows * width]);
        let one = Tensor::constant(1u32);
        let i = iota(rows);

        // The longest run of drafts the trunk says too.
        let kept = if k > 0 {
            let proposed = gather(&fed, iota(k) + &one);
            let said = gather(&truth, iota(k));
            let hit = cast(eq(&proposed, &said), dtype::u32);
            reshape(reduce_sum(cumprod(&hit)), [1])
        } else {
            Tensor::constant([0u32])
        };
        let at = broadcast(&kept, [rows]);
        let token = gather(&truth, &kept);

        // Those kept, then the trunk's own token.
        let next = gather(&fed, min_elem(&i + &one, Tensor::constant(rows - 1)));
        out.put(select(
            lt(&i, &at),
            &next,
            select(
                eq(&i, &at),
                broadcast(&token, [rows]),
                broadcast(Tensor::constant(NONE), [rows]),
            ),
        ));

        // The next window: that token, then the chain of the row it is from.
        let chain = gather(
            &chains,
            broadcast(&kept, [width]) * Tensor::constant(width) + iota(width),
        );
        window.put(if k > 0 {
            laid(&token, &chain, k)
        } else {
            // (no token is that low: that it reads the drafts runs the head)
            let none = eq(&chain, Tensor::constant(i32::MIN));
            select(gather(&none, iota(1)), gather(&chain, iota(1)), &token)
        });

        let committed = &kept + &one;
        if let (Some(rng), Some(r)) = (rng, &r) {
            rng.put(r + iota(2) * broadcast(&committed, [2]));
        }
        let nb = &b + &committed;
        base.put(&nb);
        slots.put(broadcast(&nb, [rows]) + &i);
        kv_len.put(&nb + Tensor::constant(rows));
        fold.put(&committed);
    });
    Ok(Decode { fwd, out, rows })
}

/// The fires of `rows` rows that may still be submitted behind `flying` ones
/// of as many: each writes at most `rows` past where the one before it ended,
/// within the `most` a sequence holds (0: no bound) and `tokens` still wanted,
/// each of them writing one at least.
fn fires_left(held: u32, flying: usize, rows: u32, most: u32, tokens: usize) -> usize {
    let wanted = tokens.saturating_sub(flying);
    if most == 0 {
        return wanted;
    }
    let fit = most.saturating_sub(held) / rows.max(1);
    wanted.min((fit as usize).saturating_sub(flying))
}

/// Submits what the window has room for. False where nothing is in flight
/// and nothing more can be.
fn fly(m: &mut Headed) -> Result<bool> {
    let wanted = m.budget - m.written;
    let mut rows = m.decode.as_ref().map_or(m.depth + 1, |decode| decode.rows);
    let mut left = fires_left(m.held, m.flying.len(), rows, m.most, wanted);
    if left == 0 && m.flying.is_empty() && wanted > 0 && rows > 1 {
        // The sequence's last rows hold no whole window: a token a fire.
        rows = 1;
        left = fires_left(m.held, 0, rows, m.most, wanted);
        if left > 0 {
            m.decode = Some(build(m, 0, Channel::from([m.last]))?);
        }
    }
    if left > 0 && m.decode.is_none() {
        m.decode = Some(build(m, m.depth, m.window)?);
    }
    let Some(decode) = m.decode.as_ref().filter(|_| left > 0 && !m.closed) else {
        return Ok(!m.flying.is_empty());
    };
    let frames = if m.flying.is_empty() {
        m.window_frames
    } else {
        1
    };
    let most_flying = m.window_frames * m.frame;
    for _ in 0..frames {
        let live = m
            .frame
            .min(left)
            .min(most_flying.saturating_sub(m.flying.len()));
        if live == 0 {
            break;
        }
        // The device lays where the rows go: what they may reach is let
        // written first, a page at a time past it.
        let reach = m.held + (m.flying.len() + live) as u32 * rows;
        if reach > m.reserved {
            let ahead = reach.saturating_add(kv_page_size());
            let end = if m.most == 0 {
                ahead
            } else {
                ahead.min(m.most)
            };
            m.ws.reserve(end.max(reach))
                .context("reserve the decode's rows")?;
            m.reserved = end.max(reach);
        }
        submit_frame(&m.pipe, &vec![Some(&decode.fwd); live])?;
        m.flying.extend(std::iter::repeat_n(rows, live));
        left -= live;
    }
    Ok(true)
}

/// The next tokens, in order: the prompt's first, then each fire's kept
/// drafts and the trunk's own. `None` once the budget is written, or the
/// sequence full.
pub async fn headed_take(m: &mut Headed) -> Result<Option<Vec<u32>>> {
    if m.written >= m.budget {
        headed_stop(m);
        return Ok(None);
    }
    // It goes out before the decode is laid: the first fires are the slowest to
    // submit, and their window waits for them on the device.
    if let Some(first) = m.first.take() {
        let token = first
            .take_host::<Vec<i32>>()
            .await
            .context("prefill drain")?;
        m.last = *token.first().ok_or("the prompt's fire wrote no token")?;
        m.written = 1;
        return Ok(Some(vec![m.last as u32]));
    }
    // While a frame of the window is free.
    if m.flying.len() <= (m.window_frames - 1) * m.frame {
        let going = fly(m)?;
        if !going {
            headed_stop(m);
            return Ok(None);
        }
    }
    let Some(decode) = &m.decode else {
        return Err("a fire is in flight and no pass made it".into());
    };
    let landed = decode.out.take_host::<Vec<i32>>().await?;
    m.flying.pop_front();
    let tokens: Vec<i32> = (landed.into_iter()).take_while(|&t| t != NONE).collect();
    m.last = *tokens.last().ok_or("a fire committed no token")?;
    m.fold = tokens.len() as u32;
    m.held += m.fold;
    m.written += tokens.len();
    Ok(Some(tokens.into_iter().map(|t| t as u32).collect()))
}

/// End the generation where it is: the pipeline closes.
pub fn headed_stop(m: &mut Headed) {
    if !m.closed {
        m.pipe.close();
        m.closed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt is read from what is held of it on, every row in one run, and
    /// a run ends on the page where a message does, far enough on.
    #[test]
    fn a_prompt_s_runs_cover_what_is_not_held_and_end_where_a_state_is_kept() {
        let none: Vec<u32> = Vec::new();
        assert_eq!(
            spans(0, 10, 4, &[], 4),
            [
                (0, 4, none.clone()),
                (4, 8, none.clone()),
                (8, 10, none.clone())
            ]
        );
        assert_eq!(
            spans(16, 100, 1000, &[10, 40, 95], 16),
            [(16, 100, vec![32, 80])]
        );
        assert_eq!(
            spans(0, 1000, 2000, &[40, 990], 16),
            [(0, 976, vec![32, 976]), (976, 1000, none.clone())]
        );
        assert_eq!(
            spans(0, 1000, 640, &[990], 16),
            [
                (0, 640, none.clone()),
                (640, 976, vec![976]),
                (976, 1000, none)
            ]
        );
    }

    /// No fire may reach past the sequence, however many drafts the ones
    /// before it keep, nor is one submitted no token is left for.
    #[test]
    fn a_fire_is_submitted_where_its_rows_and_a_token_are_left() {
        assert_eq!(fires_left(10, 0, 2, 0, 5), 5);
        assert_eq!(fires_left(10, 2, 2, 17, 50), 1);
        assert_eq!(fires_left(16, 0, 2, 17, 50), 0);
        assert_eq!(fires_left(16, 0, 1, 17, 50), 1);
        assert_eq!(fires_left(10, 3, 2, 0, 3), 0);
    }
}
