//! The composing stage of a song (`song` in a model's meta): the caption and
//! the lyrics in, a plan of the song and then its music tokens out, a token
//! a frame of the latent, and what the denoiser reads of the song's words.
//!
//! The meta states the release's own way of asking: the texts of its
//! prompts, the plan's fields and tokens, each stage's draw, and the bounds
//! of a song's length. The `compose` reading writes both stages over one
//! prompt. A plan that does not read (it is a short YAML mapping) is drawn
//! again; one that states another length than the request's is cut at that
//! field, given the request's, and gone on from. A run of one music token
//! as long as `stall` is dropped and the stage goes on from before it.

use std::collections::BTreeMap;

use compat::ApiError;
use inferlet::lane;
use inferlet::latent::prelude::*;
use inferlet::tokenizer::{Mark, Piece, Tokenizer, get};
use serde::Deserialize;

use crate::Failed;

/// How a model's release composes a song: its meta's `song`.
#[derive(Clone, Debug, Deserialize)]
pub struct Song {
    /// The composer's tokenizer, by name.
    tokenizer: String,
    pub seconds: Seconds,
    /// What a song of no words has for its lyrics.
    wordless: String,
    /// The request as the composer reads it (`{caption}`, `{lyrics}`), of at
    /// most `most_characters`, and the prompt around it (`{words}`).
    words: String,
    most_characters: usize,
    prompt: String,
    plan: Plan,
    music: Music,
    /// The tokens that end a stage.
    stops: Vec<String>,
    conditions: Conditions,
}

/// The length of a song: what a request may ask at most, and the least the
/// composer's own plan is given.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Seconds {
    pub least: f32,
    pub most: f32,
}

#[derive(Clone, Debug, Deserialize)]
struct Plan {
    open: String,
    close: String,
    /// Its fields, in the order they are written.
    fields: Vec<String>,
    tokens: u32,
    attempts: u32,
    draw: Draw,
}

#[derive(Clone, Debug, Deserialize)]
struct Music {
    /// What stands between the plan and the first music token.
    after: String,
    /// The first music token's id, and how many there are.
    first: u32,
    count: u32,
    draw: Draw,
    stall: usize,
    restarts: u32,
}

#[derive(Clone, Debug, Deserialize)]
struct Conditions {
    /// The encoders' tokenizer, by name.
    tokenizer: String,
    text: Text,
    lyrics: Text,
    /// What a field the plan leaves out reads as.
    unknown: String,
    wordless_language: String,
    language: String,
}

/// What an encoder reads: a template over the plan's fields, cut at `tokens`.
#[derive(Clone, Debug, Deserialize)]
struct Text {
    template: String,
    tokens: usize,
}

/// How a token is drawn: among the `top_k` likeliest, then the likeliest of
/// those that hold `top_p` of their mass, each of the last `window` tokens
/// made less likely by `penalty` as often as it was drawn.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Draw {
    temperature: f64,
    top_k: usize,
    top_p: f64,
    #[serde(default = "none")]
    penalty: f64,
    #[serde(default)]
    window: usize,
}

const fn none() -> f64 {
    1.0
}

/// A song composed: its music tokens as rows of the denoiser's table, and
/// the tokens its two encoders read.
pub struct Composed {
    pub codes: Vec<i32>,
    text: Vec<u32>,
    lyrics: Vec<u32>,
}

/// The song the model's meta states, where it composes one.
pub fn song() -> Result<Option<Song>> {
    let Some(song) = model::meta_value()?.get("song").cloned() else {
        return Ok(None);
    };
    serde_json::from_value(song)
        .map(Some)
        .map_err(|why| format!("the model's `song`: {why}"))
}

/// A stream of draws in [0, 1).
struct Rng(u64);

impl Rng {
    fn new(seed: u32, stream: u64) -> Rng {
        let key = u64::from(seed).wrapping_add(stream << 32);
        Rng(key.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `template` with each `{name}` as `fields` says, in one pass: the
/// template's own words are the prompt's, a field's are text whatever tokens
/// or names they spell.
fn pieces<'a>(template: &'a str, fields: &[(&str, &'a str)]) -> Vec<(Mark, &'a str)> {
    let mut run = Vec::new();
    let mut push = |mark, text: &'a str| {
        if !text.is_empty() {
            run.push((mark, text));
        }
    };
    let mut rest = template;
    while let Some((at, name, value)) = (fields.iter())
        .filter_map(|&(name, value)| Some((rest.find(&format!("{{{name}}}"))?, name, value)))
        .min_by_key(|&(at, ..)| at)
    {
        push(Mark::Control, &rest[..at]);
        push(Mark::Data, value);
        rest = &rest[at + name.len() + 2..];
    }
    push(Mark::Control, rest);
    run
}

/// The tokens of [`pieces`].
fn filled(tokenizer: &Tokenizer, template: &str, fields: &[(&str, &str)]) -> Vec<u32> {
    let run: Vec<Piece> = (pieces(template, fields).into_iter())
        .map(|(mark, text)| Piece {
            mark,
            text: text.to_string(),
        })
        .collect();
    tokenizer.encode_marked(&run)
}

/// What a song is asked for: `template` with its caption and its lyrics.
fn worded(template: &str, caption: &str, lyrics: &str) -> String {
    pieces(template, &[("caption", caption), ("lyrics", lyrics)])
        .into_iter()
        .map(|(_, text)| text)
        .collect()
}

/// The most tokens a language's line in a plan is read for.
const LANGUAGE_TOKENS: usize = 6;

/// The language a plan's line names first, by its code; `None` where it
/// names none.
fn tongue(line: &str) -> Option<String> {
    let first = line.split(',').next()?.trim().trim_matches(['\'', '"']);
    let code = (2..=3).contains(&first.len()) && first.bytes().all(|b| b.is_ascii_lowercase());
    (code && !matches!(first, "und" | "zxx")).then(|| first.to_string())
}

/// Whether `lyrics` hold no word: empty, or section tags alone.
fn wordless(lyrics: &str) -> bool {
    lyrics.lines().all(|line| {
        let mut rest = line.trim();
        while let Some(tag) = rest.strip_prefix('[') {
            match tag.split_once(']') {
                Some((_, after)) => rest = after.trim_start(),
                None => return false,
            }
        }
        rest.is_empty()
    })
}

/// The top-level fields of a plan, `open` and `close` taken off: the lines
/// of each, from its key to the next. `None` where a line is neither.
fn fields(plan: &str) -> Option<Vec<(&str, &str)>> {
    let mut out: Vec<(&str, usize, usize)> = Vec::new();
    let mut at = 0;
    for line in plan.split_inclusive('\n') {
        let end = at + line.len();
        let key = (line.split_once(':'))
            .filter(|(key, after)| {
                let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
                !key.is_empty() && key.chars().all(word) && after.starts_with([' ', '\n'])
            })
            .map(|(key, _)| key);
        match (key, out.last_mut()) {
            (Some(key), _) => out.push((key, at + key.len() + 1, end)),
            (None, _) if line.trim().is_empty() => {}
            (None, Some((_, _, held))) if line.starts_with(' ') => *held = end,
            (None, _) => return None,
        }
        at = end;
    }
    Some(out.iter().map(|&(k, a, b)| (k, &plan[a..b])).collect())
}

/// A field's value read as YAML writes a string: plain or quoted, folded
/// over its lines. `None` where it is none of these.
fn scalar(text: &str) -> Option<String> {
    let mut folded = String::new();
    for line in text.trim().lines() {
        let line = line.trim();
        if let Some(joined) = folded.strip_suffix('\\') {
            folded = joined.to_string();
        } else if !folded.is_empty() {
            folded.push(' ');
        }
        folded.push_str(line);
    }
    if let Some(inner) = folded.strip_prefix('\'') {
        return Some(inner.strip_suffix('\'')?.replace("''", "'"));
    }
    let Some(inner) = folded.strip_prefix('"') else {
        let plain = !folded.contains(": ") && !folded.starts_with(['|', '>', '&', '*', '{', '%']);
        return plain.then_some(folded);
    };
    let mut out = String::new();
    let mut chars = inner.strip_suffix('"')?.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let digits = match chars.next()? {
            'n' => {
                out.push('\n');
                continue;
            }
            't' => {
                out.push('\t');
                continue;
            }
            'x' => 2,
            'u' => 4,
            'U' => 8,
            other => {
                out.push(other);
                continue;
            }
        };
        let code: String = chars.by_ref().take(digits).collect();
        out.push(char::from_u32(u32::from_str_radix(&code, 16).ok()?)?);
    }
    Some(out)
}

impl Plan {
    /// `text`, a plan as written, up to its close; `None` where it was not
    /// closed.
    fn whole<'a>(&self, text: &'a str) -> Option<&'a str> {
        let end = text.find(&self.close)? + self.close.len();
        Some(&text[..end])
    }

    /// Its fields' values, those that say nothing left out; `None` where it
    /// does not read.
    fn read(&self, plan: &str) -> Option<BTreeMap<String, String>> {
        let body = plan.replace(&self.open, "").replace(&self.close, "");
        let mut read = BTreeMap::new();
        for (key, value) in fields(body.trim_start())? {
            let value = scalar(value)?.trim().to_string();
            let said = !matches!(
                value.to_lowercase().as_str(),
                "" | "-1" | "none" | "null" | "~" | "n/a"
            );
            if said && read.insert(key.to_string(), value).is_some() {
                return None;
            }
        }
        (!read.is_empty()).then_some(read)
    }

    /// `plan` cut where its `key` is not written as `value`, and that field
    /// written so, for the composer to go on from: at the field, or where it
    /// is missing ahead of the first field after it. `None` where it is
    /// written so.
    fn corrected(&self, plan: &str, key: &str, value: &str) -> Option<String> {
        let (ahead, said) = self.parted(plan, key)?;
        (said != Some(value)).then(|| format!("{ahead}{key}: {value}\n"))
    }

    /// What of `plan` stands ahead of its `key`, or of where it would be
    /// written, and what it is written as.
    fn parted<'a>(&self, plan: &'a str, key: &str) -> Option<(&'a str, Option<&'a str>)> {
        let mut at = 0;
        let mut later = None;
        let rank = |name: &str| self.fields.iter().position(|f| f == name);
        for line in plan.split_inclusive('\n') {
            if let Some((name, said)) = line.split_once(':') {
                if name == key {
                    return Some((&plan[..at], Some(said.trim())));
                }
                if later.is_none() && rank(name) > rank(key) {
                    later = Some(at);
                }
            }
            at += line.len();
        }
        let cut = later.or_else(|| plan.find(&self.close))?;
        Some((&plan[..cut], None))
    }

    /// `plan` with its `key`'s line written `value`.
    fn stated(&self, plan: &str, key: &str, value: &str) -> String {
        plan.split_inclusive('\n')
            .map(|line| match line.split_once(':') {
                Some((name, _)) if name == key => format!("{key}: {value}\n"),
                _ => line.to_string(),
            })
            .collect()
    }
}

/// A stage of the composer: what it may draw, and how.
#[derive(Clone)]
struct Stage {
    /// The part of the vocabulary read, and of it the ids that may be drawn
    /// beside the stops.
    span: core::ops::Range<u32>,
    ids: core::ops::Range<u32>,
    stops: Vec<u32>,
    draw: Draw,
    limit: usize,
    /// A run of one token this long ends the stage (0: none does).
    stall: usize,
}

impl Stage {
    /// The token drawn of `logits`, a pass's row, on the device: among the
    /// `top_k` likeliest, then the likeliest of those that hold `top_p` of
    /// their mass, each of the `said` tokens made less likely by `penalty`
    /// as often as it is there; `unit` a draw in [0, 1).
    fn drawn(&self, logits: &Tensor, said: Option<&Tensor>, unit: &Tensor) -> Tensor {
        let draw = &self.draw;
        let (from, width) = (self.span.start as i32, self.span.len() as u32);
        // Enough of the likeliest that `top_k` are left where every token
        // that may not be drawn, and every one said, gives its place up.
        let forbidden = self.span.len() - self.ids.len();
        let among = ((draw.top_k + draw.window + forbidden) as u32).min(width);
        let span = cast(gather(logits, iota(width) + from as u32), dtype::f32);
        let (held, index) = top_k(span, among);
        let ids = cast(index, dtype::i32) + from;
        let within = and(
            ge(&ids, self.ids.start as i32),
            lt(&ids, self.ids.end as i32),
        );
        let allowed = (self.stops.iter()).fold(within, |all, &stop| or(all, eq(&ids, stop as i32)));
        let held = mask_apply(held, allowed);
        let held = match said {
            Some(said) => {
                let window = draw.window as u32;
                let each = [among, window];
                let same = eq(
                    broadcast(reshape(&ids, [among, 1]), each),
                    broadcast(reshape(said, [1, window]), each),
                );
                let times = reduce_sum(select(same, 1.0f32, 0.0f32));
                let by = exp(times * draw.penalty.ln() as f32);
                select(lt(&held, 0.0f32), &held * &by, &held / &by)
            }
            None => held,
        };
        let kept = (draw.top_k as u32).min(among);
        let (held, place) = top_k(held, kept);
        let top = broadcast(reduce_max(&held), [kept]);
        let mass = exp((&held - top) * (1.0 / draw.temperature) as f32);
        let whole = broadcast(reduce_sum(&mass), [kept]) * draw.top_p as f32;
        let open = lt(cumsum(&mass) - &mass, whole);
        let mass = select(open, &mass, 0.0f32);
        let at = broadcast(reduce_sum(&mass), [kept]) * broadcast(unit, [kept]);
        // The first whose mass, and that of those before it, passes `at`.
        let passed = reduce_sum(select(le(cumsum(&mass), at), 1.0f32, 0.0f32));
        let live = reduce_sum(select(gt(&mass, 0.0f32), 1.0f32, 0.0f32));
        let pick = cast(min_elem(passed, live - 1.0f32), dtype::u32);
        gather(&ids, gather(&place, reshape(pick, [1])))
    }
}

/// Why a stage ended: a stop, its limit, or a stall.
#[derive(PartialEq, Eq)]
enum End {
    Stop(u32),
    Limit,
    Stall,
}

/// The composer: its lane, and the most rows one pass of it takes.
struct Composer {
    lane: lane::Lane,
    most: u32,
}

impl Composer {
    /// Draws `stage` on from `prefix` and `said`, onto `said`.
    async fn write(
        &self,
        stage: &Stage,
        prefix: &[u32],
        said: &mut Vec<u32>,
        rng: &mut Rng,
    ) -> Result<End> {
        let pipe = Pipeline::new();
        let ws = WorkingSet::new();
        ws.reserve((prefix.len() + stage.limit.max(said.len()) + 1) as u32)?;
        let read: Vec<u32> = prefix.iter().chain(said.iter()).copied().collect();
        let cuts = lane::prefill_cuts(read.len() as u32, self.most);
        let (last, before) = cuts.split_last().ok_or("a prompt of no tokens")?;
        for cut in before {
            let pass = self.pass(&ws, &read[cut.start as usize..cut.end as usize])?;
            let done = Channel::new([1], dtype::u32);
            pass.epilogue(move || done.put(iota(1)));
            pass.submit(&pipe)?;
        }
        // Each pass draws its token on the device, where the next one reads
        // it: one pass, sent again and again. The host collects the tokens
        // behind them, and drops those sent past the stage's end.
        let vocab = self.lane.width("logits")?;
        let window = stage.draw.window as u32;
        let sent_ahead = model::run_ahead_window().max(1) as usize;
        let held = channel_capacity() as u32;
        let token = Channel::new([1], dtype::i32).queued();
        let recent = (window > 0).then(|| Channel::new([window], dtype::i32).queued());
        let draws = |pass: &ForwardPass, of: Option<Channel>, unit: Channel, drawn: Channel| {
            let by = stage.clone();
            pass.epilogue(move || {
                // (an output a lane is its rows, one here)
                let logits = reshape(intrinsics::output(0, "logits"), [vocab]);
                let said = of.map(|of| of.take());
                let next = by.drawn(&logits, said.as_ref(), &unit.take());
                if let (Some(said), Some(recent)) = (said, recent) {
                    let turned = gather(&said, (iota(window) + 1u32) % window);
                    let last = broadcast(window - 1, [1]);
                    recent.put(scatter_set(turned, last, &next));
                }
                token.put(&next);
                drawn.put(&next);
            });
        };
        let before = recent.map(|_| {
            let past = &said[said.len().saturating_sub(stage.draw.window)..];
            let none = std::iter::repeat_n(-1, stage.draw.window - past.len());
            Channel::from_iter(none.chain(past.iter().map(|&s| s as i32)))
        });
        let first = Channel::new([1], dtype::i32);
        let prefill = self.pass(&ws, &read[last.start as usize..last.end as usize])?;
        draws(&prefill, before, Channel::from([rng.unit() as f32]), first);
        let units = Channel::new([1], dtype::f32).capacity(held);
        let drawn = Channel::new([1], dtype::i32).capacity(held);
        let step = self.lane.pass()?;
        step.embed(&token, &Channel::from([0u32, 1]))?;
        step.state(&[&ws], StateGeometry::folding())?;
        draws(&step, recent, units, drawn);

        let (from, mut sent) = (said.len(), said.len());
        let landing = |at: usize| if at == from { first } else { drawn };
        let mut taken = from;
        let end = loop {
            while sent < stage.limit && sent - said.len() <= sent_ahead {
                let pass = if sent == from {
                    &prefill
                } else {
                    units.put([rng.unit() as f32]);
                    &step
                };
                pass.submit(&pipe).context("the `compose` fire")?;
                sent += 1;
            }
            if said.len() == sent {
                break End::Limit;
            }
            let token = landing(taken).take_host::<Vec<i32>>().await?[0] as u32;
            taken += 1;
            if stage.stops.contains(&token) {
                break End::Stop(token);
            }
            said.push(token);
            let run = said.iter().rev().take_while(|&&s| s == token).count();
            if stage.stall > 0 && run >= stage.stall {
                said.truncate(said.len() - run);
                break End::Stall;
            }
        };
        // Those sent past the end run whatever becomes of them: waited for,
        // they share no fire with what the caller sends next, whose rows
        // would round by how many of them were left.
        for at in taken..sent {
            landing(at).take_host::<Vec<i32>>().await?;
        }
        pipe.close();
        Ok(end)
    }

    /// A pass over `tokens`, the next rows of `ws`, its last row read out.
    fn pass(&self, ws: &WorkingSet, tokens: &[u32]) -> Result<ForwardPass> {
        let pass = self.lane.pass()?;
        pass.embed(
            &Channel::from_iter(tokens.iter().map(|&t| t as i32)),
            &Channel::from([0u32, tokens.len() as u32]),
        )?;
        pass.state(&[ws], StateGeometry::folding())?;
        Ok(pass)
    }
}

/// `caption` sung to `lyrics` (none: an instrumental), `seconds` long where
/// the request says, else as long as its plan does.
pub async fn compose(
    song: &Song,
    caption: &str,
    lyrics: &str,
    seconds: Option<f32>,
    seed: u32,
) -> std::result::Result<Composed, Failed> {
    let tokenizer = get(&song.tokenizer)
        .ok_or_else(|| format!("this model has no tokenizer `{}`", song.tokenizer))?;
    let id = |literal: &String| {
        (tokenizer.token_id(literal))
            .ok_or_else(|| format!("the composer's tokenizer has no `{literal}`"))
    };
    let stops = song.stops.iter().map(id).collect::<Result<Vec<u32>>>()?;
    let close = id(&song.plan.close)?;

    let silent = wordless(lyrics);
    let sung: Vec<&str> = lyrics.trim().lines().map(str::trim).collect();
    let sung = match silent {
        true => song.wordless.clone(),
        false => sung.join("\n"),
    };
    let words = worded(&song.words, caption.trim(), &sung);
    if words.chars().count() > song.most_characters {
        return Err(ApiError::openai(
            format!(
                "the `prompt` and `lyrics` are {} characters with their headings, and this \
                 model reads {}",
                words.chars().count(),
                song.most_characters
            ),
            Some("lyrics"),
        )
        .into());
    }
    let prompt = filled(&tokenizer, &song.prompt, &[("words", &words)]);

    let composer = Composer {
        lane: lane::Lane::of("compose")?,
        most: model::max_pass_rows(),
    };
    // The frames this deployment has room for: a sequence's tokens behind
    // what the composer reads ahead of them, a fire's rows behind what the
    // denoiser does, and the rows a fire reads its velocity out of.
    let rate = f64::from(model::audio()?.map_or(1, |a| a.sample_rate))
        / f64::from(model::latent()?.map_or(1, |l| l.temporal_compression.max(1)));
    let frames = |seconds: f32| (f64::from(seconds) * rate).floor() as usize;
    let words_read = song.conditions.text.tokens + song.conditions.lyrics.tokens + 3;
    let ahead = (prompt.len() + song.plan.tokens as usize + 2).max(words_read);
    let velocity_rows = model::lane_of(&[("reading", "denoise")])?
        .outputs
        .iter()
        .find(|output| output.name == "velocity")
        .map_or(u32::MAX, |output| output.max_rows);
    let seat = match model::max_sequence_tokens() as usize {
        0 => usize::MAX,
        seat => seat.saturating_sub(ahead),
    };
    let room = seat
        .min((model::max_pass_rows() as usize).saturating_sub(words_read))
        .min(velocity_rows as usize);
    if frames(seconds.unwrap_or(song.seconds.least)) > room {
        let holds = match (room as f64 / rate).floor() {
            0.0 => "holds no song: serve it".to_string(),
            most => {
                format!("holds songs of at most {most} `seconds`: ask for no more, or serve it")
            }
        };
        return Err(ApiError::openai(
            format!("this deployment {holds} with a larger `max_context`"),
            Some("seconds"),
        )
        .into());
    }
    let asked = seconds.map(|s| s.to_string());
    let (plan, read, seconds) = song
        .planned(
            &composer,
            &tokenizer,
            &prompt,
            asked.as_deref(),
            &stops,
            close,
            seed,
        )
        .await?;

    // The music, over the prompt and the plan.
    let longest = if asked.is_some() {
        seconds
    } else {
        song.seconds.most
    };
    let mut prefix = prompt.clone();
    prefix.extend(tokenizer.encode(&format!("{plan}{}", song.music.after)));
    let music = &song.music;
    let ids = music.first..music.first + music.count;
    let low = stops.iter().copied().fold(ids.start, u32::min);
    let stage = Stage {
        span: low..ids.end,
        ids,
        stops: stops.clone(),
        draw: music.draw,
        limit: frames(longest).min(room),
        stall: music.stall,
    };
    let mut drawn = Vec::new();
    let mut restarts = 0;
    loop {
        let mut rng = Rng::new(seed, 0x100 + u64::from(restarts));
        match (composer.write(&stage, &prefix, &mut drawn, &mut rng)).await? {
            End::Stall if restarts == music.restarts => {
                return Err(format!(
                    "the composer held one music token {} times, {} times over",
                    music.stall,
                    restarts + 1
                )
                .into());
            }
            End::Stall => restarts += 1,
            _ => break,
        }
    }
    if drawn.is_empty() {
        return Err("the composer wrote no music".into());
    }

    let conditions = &song.conditions;
    let said = |key: &str| {
        read.get(key)
            .map_or(conditions.unknown.as_str(), String::as_str)
    };
    let length = seconds.ceil().to_string();
    let metre = said("timesignature").replace("time signature", "");
    let language = match read.get("language").map(String::as_str).and_then(tongue) {
        _ if silent => conditions.wordless_language.clone(),
        Some(language) => language,
        // (a plan often leaves it out: the composer is asked what it would
        // have written there, the plan it goes on from left as it is)
        None => {
            let ahead = song
                .plan
                .parted(&plan, "language")
                .map_or("", |(ahead, _)| ahead);
            let mut said = tokenizer.encode(&format!("{ahead}language:"));
            let from = said.len();
            let stage = Stage {
                span: 0..music.first,
                ids: 0..music.first,
                stops: stops.clone(),
                draw: Draw {
                    top_k: 1,
                    ..song.plan.draw
                },
                limit: from + LANGUAGE_TOKENS,
                stall: 0,
            };
            let mut rng = Rng::new(seed, 0);
            composer.write(&stage, &prompt, &mut said, &mut rng).await?;
            let bytes = tokenizer.token_bytes(&said[from..]).concat();
            let line = String::from_utf8_lossy(&bytes).into_owned();
            (line.lines().next().and_then(tongue)).unwrap_or_else(|| conditions.language.clone())
        }
    };
    let encoder = get(&conditions.tokenizer)
        .ok_or_else(|| format!("this model has no tokenizer `{}`", conditions.tokenizer))?;
    let text = |text: &Text, fields: &[(&str, &str)]| {
        let mut ids = filled(&encoder, &text.template, fields);
        ids.truncate(text.tokens);
        ids
    };
    Ok(Composed {
        codes: drawn.iter().map(|&t| (t - music.first) as i32).collect(),
        text: text(
            &conditions.text,
            &[
                (
                    "caption",
                    read.get("caption").map_or(caption, String::as_str),
                ),
                ("bpm", said("bpm")),
                ("timesignature", metre.trim()),
                ("keyscale", said("keyscale")),
                ("duration", &length),
            ],
        ),
        lyrics: text(
            &conditions.lyrics,
            &[("language", &language), ("lyrics", lyrics)],
        ),
    })
}

impl Song {
    /// The plan written after `prompt`, its fields, and the song's length:
    /// `asked`, else the plan's within the release's bounds.
    #[expect(clippy::too_many_arguments, reason = "one stage's reads")]
    async fn planned(
        &self,
        composer: &Composer,
        tokenizer: &Tokenizer,
        prompt: &[u32],
        asked: Option<&str>,
        stops: &[u32],
        close: u32,
        seed: u32,
    ) -> Result<(String, BTreeMap<String, String>, f32)> {
        let plan = &self.plan;
        let mut ends = stops.to_vec();
        ends.push(close);
        let stage = Stage {
            span: 0..self.music.first,
            ids: 0..self.music.first,
            stops: ends,
            draw: plan.draw,
            limit: plan.tokens as usize,
            stall: 0,
        };
        for attempt in 0..plan.attempts {
            let mut rng = Rng::new(seed, u64::from(attempt));
            let mut said = Vec::new();
            // Once as it writes it, and once more from the length it is given.
            for _ in 0..=usize::from(asked.is_some()) {
                let end = composer.write(&stage, prompt, &mut said, &mut rng).await?;
                if end == End::Stop(close) {
                    said.push(close);
                }
                let bytes = tokenizer.token_bytes(&said).concat();
                let text = String::from_utf8_lossy(&bytes).into_owned();
                let Some(whole) = plan.whole(&text) else {
                    break;
                };
                if let Some(cut) = asked.and_then(|s| plan.corrected(whole, "duration", s)) {
                    said = tokenizer.encode(&cut);
                    continue;
                }
                let Some(read) = plan.read(whole) else {
                    break;
                };
                let Some(planned) = (read.get("duration"))
                    .and_then(|d| d.parse::<f32>().ok())
                    .filter(|d| d.is_finite())
                else {
                    break;
                };
                if asked.is_some() {
                    return Ok((whole.to_string(), read, planned));
                }
                let seconds = planned.min(self.seconds.most).max(self.seconds.least);
                let whole = if seconds == planned {
                    whole.to_string()
                } else {
                    plan.stated(whole, "duration", &seconds.to_string())
                };
                return Ok((whole, read, seconds));
            }
        }
        Err(format!(
            "the composer wrote no plan that reads in {} attempts",
            plan.attempts
        ))
    }
}

/// The denoiser's lane of a song: the encoders' rows, a row for the voice
/// and one for the timestep, then the frames, whose latents are the rows
/// from `first` on; and what each row reads, an input each.
pub struct Laid {
    pub rows: u32,
    pub first: u32,
    pub given: Vec<(String, Channel)>,
}

impl Composed {
    /// The lane this song is denoised in, its encoders fired on `pipe`.
    pub fn laid(&self, pipe: &Pipeline) -> Result<Laid> {
        let (text, lyrics) = (self.text.len() as u32, self.lyrics.len() as u32);
        let frames = self.codes.len() as u32;
        // (a song of an odd number of frames is read with one more)
        let pad = frames % 2;
        let first = text + lyrics + 2;
        let rows = first + frames + pad;

        // Each encoder's rows, all read out (a pass the most a load reads
        // out), written over what is there.
        let lanes = [lane::Lane::of("text")?, lane::Lane::of("lyrics")?];
        let width = lanes[0].width("hidden")?;
        let context = Channel::new([rows, width], dtype::f32).queued();
        let sets = [WorkingSet::new(), WorkingSet::new()];
        let mut written = false;
        for (at, (lane, words)) in lanes.iter().zip([&self.text, &self.lyrics]).enumerate() {
            let most = lane::most_read(&lane.decl);
            for cut in lane::prefill_cuts(words.len() as u32, most) {
                let (from, n) = ([0, text][at] + cut.start, cut.len() as u32);
                let part = &words[cut.start as usize..cut.end as usize];
                let pass = ForwardPass::new();
                lane.switch(&pass, 0)?;
                pass.embed(
                    &Channel::from_iter(part.iter().map(|&t| t as i32)),
                    &Channel::from([0u32, n]),
                )?;
                pass.state(&[&sets[at]], StateGeometry::folding())?;
                pass.readout(&Channel::from_iter(0..n))?;
                let first = !std::mem::replace(&mut written, true);
                pass.epilogue(move || {
                    let r = iota(rows);
                    let own = and(ge(&r, from), lt(&r, from + n));
                    let row = select(&own, &r - from, broadcast(0u32, [rows]));
                    let read = gather(intrinsics::output_rows(0, "hidden", n), row);
                    let own = reshape(cast(own, dtype::f32), [rows, 1]);
                    let read = &read * &broadcast(own, [rows, width]);
                    if first {
                        context.put(read);
                    } else {
                        context.put(&context.take() + &read);
                    }
                });
                pass.submit(pipe).context("the song's words")?;
            }
        }

        // Each row's kind (the prompt's, the lyrics', the voice's, the
        // timestep's, a frame, the pad), its music token, and its frame.
        let ahead = [
            (0, text),
            (1, lyrics),
            (2, 1),
            (3, 1),
            (4, frames),
            (5, pad),
        ];
        let kind: Vec<i32> = (ahead.iter())
            .flat_map(|&(kind, n)| std::iter::repeat_n(kind, n as usize))
            .collect();
        let last = *self.codes.last().ok_or("a song of no music")?;
        let mut code = vec![0; first as usize];
        code.extend(&self.codes);
        code.resize(rows as usize, last);
        let mut frame = vec![0; first as usize];
        frame.extend(0..(frames + pad) as i32);
        let column = |v: Vec<i32>| Channel::from_shaped([rows, 1], v.as_slice());
        Ok(Laid {
            rows,
            first,
            given: vec![
                ("context".into(), context),
                ("kind".into(), column(kind)),
                ("code".into(), column(code)),
                ("frame".into(), column(frame)),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan is given its length where it says another or none, ahead of
    /// what follows it, and read as YAML folds and quotes it.
    #[test]
    fn a_plan_is_given_its_length_and_read_as_written() {
        let plan = Plan {
            open: "<think>".into(),
            close: "</think>".into(),
            fields: ["bpm", "caption", "duration", "keyscale"]
                .map(String::from)
                .into(),
            tokens: 0,
            attempts: 1,
            draw: Draw {
                temperature: 1.0,
                top_k: 1,
                top_p: 1.0,
                penalty: 1.0,
                window: 0,
            },
        };
        let written =
            "<think>\nbpm: 90\ncaption: 'It''s\n  slow'\nduration: 95\nkeyscale: N/A\n</think>";
        let head = "<think>\nbpm: 90\ncaption: 'It''s\n  slow'\nduration: 30\n";
        assert_eq!(plan.corrected(written, "duration", "95"), None);
        assert_eq!(
            plan.corrected(written, "duration", "30").as_deref(),
            Some(head)
        );
        let missing = written.replace("duration: 95\n", "");
        assert_eq!(
            plan.corrected(&missing, "duration", "30").as_deref(),
            Some(head)
        );
        let read = plan.read(written).unwrap();
        assert_eq!(read["caption"], "It's slow");
        assert_eq!(read["duration"], "95");
        assert!(!read.contains_key("keyscale"));
        assert!(plan.read("<think>\nno plan\n</think>").is_none());
        assert!(wordless("[Intro]\n\n[Verse 1] [Solo]") && !wordless("[Verse]\nla"));
    }

    #[test]
    fn a_caption_that_spells_a_field_is_its_text() {
        let words = worded("{caption}\n# {lyrics}", "say {lyrics}", "{caption} la");
        assert_eq!(words, "say {lyrics}\n# {caption} la");
    }
}
