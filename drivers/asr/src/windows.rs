//! A clip heard a window at a time by a decoder that times its segments, as
//! OpenAI's `whisper/transcribe.py` hears one: the decoder writes a
//! timestamp before and after each segment, a window opens where the last
//! whole segment of the one before it ends, and what was written so far is
//! said to have come before. A window whose transcript repeats itself, or
//! is unlikely, is written again at a higher temperature; one the model
//! says holds no speech is passed over.

use crate::attended::{Attended, Piece, Said};
use crate::ear::Ear;
use crate::format::{Segment, Written};
use crate::transcriber::{Heard, Sampling};
use compat::seq2seq::Readout;
use inferlet::eta::prelude::*;
use inferlet::media::Audio;
use inferlet::model;
use serde::Deserialize;
use std::io::Write;
use std::ops::Range;

/// How a model writes its timestamps: its `meta.transcribe.timestamps`.
#[derive(Clone, Debug, Deserialize)]
pub struct Stamping {
    /// The prompt's marker that asks for none.
    pub off: String,
    /// The marker of the window's start; each id past it is `frames`
    /// log-mel frames later.
    pub begin: String,
    pub frames: u32,
    /// The latest step the first segment may start at.
    pub first: u32,
    /// The token whose likelihood after the prompt's first marker says the
    /// window holds no speech.
    pub silence: u32,
    /// The tokens no transcript is written of.
    pub suppress: Vec<u32>,
}

/// The temperatures a window is written at after `asked`, each where the
/// one before it failed (`transcribe.py`'s `temperature_increment_on_fallback`).
fn temperatures(asked: f32) -> impl Iterator<Item = f32> {
    (0..)
        .map(move |n| asked + 0.2 * n as f32)
        .take_while(|t| *t <= 1.0 + 1e-3)
}

/// `transcribe.py`'s `compression_ratio_threshold`, `logprob_threshold` and
/// `no_speech_threshold`.
const REPEATS: f64 = 2.4;
const UNLIKELY: f64 = -1.0;
const SILENT: f64 = 0.6;

impl Written {
    fn silent(&self) -> bool {
        self.no_speech_prob > SILENT && self.avg_logprob < UNLIKELY
    }

    /// Whether the window is to be written again.
    fn failed(&self) -> bool {
        !self.silent() && (self.compression_ratio > REPEATS || self.avg_logprob < UNLIKELY)
    }
}

/// A model's timestamps, bound.
pub struct Stamps {
    off: u32,
    begin: u32,
    frames: u32,
    first: u32,
    silence: u32,
    suppress: Vec<u32>,
    /// The log-mel frames a window hears, and the samples of a frame.
    window: u32,
    hop: u32,
}

/// The ids the next token may be of: text from `text` up to the first
/// timestamp, and the timestamps `stamps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Allowed {
    text: u32,
    stamps: (u32, u32),
}

/// A segment of a window: its log-mel frames, and its run of the tokens.
type Run = (Range<u32>, Range<usize>);

impl Stamps {
    pub fn bind(
        stamping: &Stamping,
        ear: &Ear,
        one: impl Fn(&str) -> Result<u32>,
    ) -> Result<Stamps> {
        let window = (ear.chunk).ok_or(
            "the model's timestamps are of a window, and its `meta.audio` states none (`chunk`)",
        )?;
        Ok(Stamps {
            off: one(&stamping.off)?,
            begin: one(&stamping.begin)?,
            frames: stamping.frames,
            first: stamping.first,
            silence: stamping.silence,
            suppress: stamping.suppress.clone(),
            window: window as u32,
            hop: ear.hop.unwrap_or(1),
        })
    }

    pub fn window_samples(&self) -> u32 {
        self.window * self.hop
    }

    /// What may follow `out`, as `whisper/decoding.py`'s
    /// `ApplyTimestampRules` has it, `stop` the first id past text's: a
    /// transcript opens with a timestamp, timestamps come in pairs but
    /// before the end, and none is before the last.
    fn allowed(&self, out: &[u32], stop: u32) -> Allowed {
        let stamp = |t: &u32| *t >= self.begin;
        let [.., last] = out else {
            return Allowed {
                text: self.begin,
                stamps: (self.begin, self.begin + self.first + 1),
            };
        };
        let after_text = out.len() >= 2 && !stamp(&out[out.len() - 2]);
        match (stamp(last), after_text) {
            // A segment's end: the next one's start, or the end.
            (true, true) => Allowed {
                text: stop,
                stamps: (*last, u32::MAX),
            },
            // A segment's start: its text.
            (true, false) => Allowed {
                text: 0,
                stamps: (0, 0),
            },
            (false, _) => Allowed {
                text: 0,
                stamps: (
                    (out.iter().rev().copied().find(|t| stamp(t))).map_or(self.begin, |t| t + 1),
                    u32::MAX,
                ),
            },
        }
    }

    /// The segments of a window's `tokens`, of the `heard` log-mel frames
    /// it holds: each one's frames and tokens, and the frames to the next
    /// window. A segment left unfinished is the next window's.
    fn segments(&self, tokens: &[u32], heard: u32) -> (Vec<Run>, u32) {
        let stamp = |t: u32| t >= self.begin;
        let at = |t: u32| (t - self.begin) * self.frames;
        let ends_once = matches!(tokens, [.., before, last] if !stamp(*before) && stamp(*last));
        let mut cuts: Vec<usize> = (1..tokens.len())
            .filter(|&i| stamp(tokens[i - 1]) && stamp(tokens[i]))
            .collect();
        if cuts.is_empty() {
            let end = (tokens
                .iter()
                .rev()
                .copied()
                .find(|&t| stamp(t) && t != self.begin))
            .map_or(heard, at);
            return (vec![(0..end, 0..tokens.len())], heard);
        }
        if ends_once {
            cuts.push(tokens.len());
        }
        let mut from = 0;
        let segments = cuts
            .iter()
            .map(|&to| {
                let run = &tokens[from..to];
                let segment = (at(run[0])..at(run[run.len() - 1]), from..to);
                from = to;
                segment
            })
            .collect();
        // One timestamp at the end: no speech after it.
        let next = if ends_once {
            heard
        } else {
            at(tokens[from - 1])
        };
        (segments, next.clamp(1, heard.max(1)))
    }
}

/// How many times smaller `text` is packed: a transcript that repeats
/// itself packs well.
fn compression(text: &str) -> f64 {
    let mut packed = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let bytes = (packed
        .write_all(text.as_bytes())
        .and_then(|()| packed.finish()))
    .map_or(text.len(), |packed| packed.len());
    text.len() as f64 / bytes.max(1) as f64
}

/// `row[at]`'s share of the row's likelihood.
fn likelihood(row: &[f32], at: usize) -> f64 {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let share = |v: f32| f64::from(v - top).exp();
    row.get(at).map_or(0.0, |&v| share(v)) / row.iter().map(|&v| share(v)).sum::<f64>()
}

impl Attended {
    /// The transcript of `clip` a window at a time, in the language of code
    /// `language` where one is said, `context` what came before it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn windows(
        &self,
        stamps: &Stamps,
        clip: &Audio,
        language: Option<&str>,
        context: Vec<u32>,
        mut said: Said,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Heard> {
        let total = clip.length();
        let frames = (total / stamps.hop).max(1);
        let second = self.meta.audio.frame_seconds();
        let pipe = Pipeline::new();
        let mut heard = Heard {
            language: language.map(str::to_string),
            ..Heard::default()
        };
        if let Some(code) = language {
            said.language = self.languages.get(code).copied().flatten();
        }
        // A window is padded whole, however little of the clip it holds.
        let heard_for = f64::from(stamps.window) * second;
        let mut before = context;
        let mut seek = 0;
        let mut draws = 0;
        while seek < frames {
            let len = (frames - seek).min(stamps.window);
            let from = seek * stamps.hop;
            let whole = from == 0 && total <= stamps.window_samples();
            let piece = (!whole)
                .then(|| clip.piece(from, (len * stamps.hop).min(total - from)))
                .transpose()?;
            let piece = piece.as_ref().unwrap_or(clip);
            let window = piece.frames().min(stamps.window);
            let memory = self.hear(piece, 0, window, false, &pipe).await?.remove(0);
            if said.language.is_none() {
                let (code, marker) = self.detect(&memory, said, &pipe).await?;
                heard.language = Some(code);
                said.language = Some(marker);
            }
            let mut written = None;
            for temperature in temperatures(sampling.temperature) {
                let ahead = self.before(&before, self.rows(&memory), heard_for);
                let how = Sampling {
                    temperature,
                    ..sampling
                };
                let (tokens, w) = self
                    .write(stamps, &memory, ahead, said, how, &mut draws, &pipe)
                    .await?;
                let failed = w.failed();
                written = Some((tokens, w, temperature));
                if !failed {
                    break;
                }
            }
            let (tokens, how, temperature) = written.ok_or("a window written at no temperature")?;
            if how.silent() {
                seek += len;
                continue;
            }
            let (segments, next) = stamps.segments(&tokens, len);
            let mut told = String::new();
            for (span, run) in segments {
                let tokens = tokens[run].to_vec();
                let text = self.text(&tokens)?;
                if span.is_empty() || text.trim().is_empty() {
                    continue;
                }
                told.push_str(&text);
                before.extend(&tokens);
                heard
                    .tokens
                    .extend(tokens.iter().filter(|&&t| t < self.stops[0]));
                heard.segments.push(Segment {
                    start: f64::from(seek + span.start) * second,
                    end: f64::from(seek + span.end) * second,
                    text,
                    tokens,
                    seek: f64::from(seek) * second,
                    temperature,
                    written: Some(how),
                    speaker: None,
                });
            }
            let told = if heard.text.is_empty() {
                told.trim_start()
            } else {
                &told
            };
            if !told.is_empty() {
                on_text(told);
                heard.text.push_str(told);
            }
            // What was drawn too freely is no guide to what follows.
            if temperature > 0.5 {
                before.clear();
            }
            seek += next;
        }
        pipe.close();
        heard.text.truncate(heard.text.trim_end().len());
        Ok(heard)
    }

    /// The text of `tokens`, their timestamps and markers left out.
    fn text(&self, tokens: &[u32]) -> Result<String> {
        let text: Vec<u32> = (tokens.iter().copied())
            .filter(|&t| t < self.stops[0])
            .collect();
        self.tokens
            .decode(&text)
            .map_err(|e| format!("decode: {e:?}"))
    }

    /// The language `memory` is spoken in: its code and marker.
    async fn detect(&self, memory: &[f32], said: Said, pipe: &Pipeline) -> Result<(String, u32)> {
        let first = (self.prompt.iter())
            .position(|p| *p == Piece::Language)
            .ok_or("the model's prompt names no language")?;
        let head = self.spoken(&self.prompt[..first], said);
        let seated = (self.decoder).seat(memory, head.len() as u32 + 1, self.stops[0])?;
        let logits: Vec<f32> = seated
            .fire(&head, Readout::Logits, pipe)?
            .take_host()
            .await?;
        self.likeliest(&logits)
    }

    /// What the decoder writes of the window `memory` after `ahead` and its
    /// prompt, each token among those its timestamps allow.
    #[allow(clippy::too_many_arguments)]
    async fn write(
        &self,
        stamps: &Stamps,
        memory: &[f32],
        ahead: Vec<u32>,
        said: Said,
        sampling: Sampling,
        draws: &mut u32,
        pipe: &Pipeline,
    ) -> Result<(Vec<u32>, Written)> {
        let mut prompt = self.spoken(&self.prompt, said);
        prompt.retain(|&t| t != stamps.off);
        let opening = ahead.len() + prompt.len();
        let seconds = f64::from(stamps.window) * self.meta.audio.frame_seconds();
        let most = self.most(opening, self.rows(memory), seconds, sampling.max_tokens);
        let seated = (self.decoder).seat(memory, (opening + most) as u32 + 1, self.stops[0])?;

        // The row of the prompt's first marker says whether there is speech.
        let mut head = ahead;
        head.push(prompt.remove(0));
        let row: Vec<f32> = seated
            .fire(&head, Readout::Logits, pipe)?
            .take_host()
            .await?;
        let no_speech_prob = likelihood(&row, stamps.silence as usize);

        let stop = self.stops[0];
        let mut out: Vec<u32> = Vec::new();
        let mut fired = prompt;
        let mut sum = 0.0;
        for _ in 0..most {
            *draws += 1;
            let allowed = stamps.allowed(&out, stop);
            let rng = [sampling.seed, *draws];
            let (token, logprob) = seated.fire_with(&fired, pipe, |pass| {
                pick(pass, stamps, allowed, sampling.temperature, rng)
            })?;
            let token = token.take_host::<i32>().await? as u32;
            sum += f64::from(logprob.take_host::<f32>().await?);
            if self.stops.contains(&token) {
                break;
            }
            out.push(token);
            fired = vec![token];
        }
        let written = Written {
            avg_logprob: sum / (out.len() + 1) as f64,
            compression_ratio: compression(self.text(&out)?.trim()),
            no_speech_prob,
        };
        Ok((out, written))
    }
}

/// The next token of `pass`'s row among those `allowed`, and its log
/// likelihood among them: a timestamp where they are together likelier than
/// any one token of text, the likeliest at temperature 0, else a draw.
fn pick(
    pass: &ForwardPass,
    stamps: &Stamps,
    allowed: Allowed,
    temperature: f32,
    rng: [u32; 2],
) -> (Channel, Channel) {
    let vocab = model::output_vocab_size();
    let begin = stamps.begin;
    let barred = stamps.suppress.len() as u32;
    let suppress = Channel::from(stamps.suppress.clone());
    let bounds = Channel::from([allowed.text, allowed.stamps.0, allowed.stamps.1]);
    let rng = (temperature > 0.0).then(|| Channel::from(rng));
    let token = Channel::new([1], dtype::i32);
    let logprob = Channel::new([1], dtype::f32);
    pass.epilogue(move || {
        let never = f32::NEG_INFINITY;
        let logits = reshape(intrinsics::output(0, "logits"), [vocab]);
        let logits = scatter_set(&logits, suppress.take(), broadcast(never, [barred]));
        let bounds = bounds.take();
        let bound = |i: u32| broadcast(gather(&bounds, broadcast(i, [1])), [vocab]);
        let at = iota(vocab);
        let text = lt(&at, begin);
        let open = or(
            and(&text, ge(&at, bound(0))),
            and(ge(&at, bound(1)), and(ge(&at, begin), lt(&at, bound(2)))),
        );
        let likely = log_softmax(mask_apply(&logits, open));
        let stamped = log(reduce_sum(select(&text, 0.0f32, exp(&likely))));
        let texted = reduce_max(select(&text, &likely, never));
        let barred = and(broadcast(gt(stamped, texted), [vocab]), &text);
        let likely = log_softmax(select(barred, never, &likely));
        let next = match &rng {
            Some(rng) => gumbel_max(&likely / temperature, rng.take()),
            None => reduce_argmax(&likely),
        };
        let next = reshape(next, [1]);
        logprob.put(gather(&likely, cast(&next, dtype::u32)));
        token.put(next);
    });
    (token, logprob)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whisper's, its ids small: text below 100, its end 100, a timestamp
    /// each 2 frames from 200.
    fn stamps() -> Stamps {
        Stamps {
            off: 150,
            begin: 200,
            frames: 2,
            first: 50,
            silence: 149,
            suppress: Vec::new(),
            window: 3000,
            hop: 160,
        }
    }

    #[test]
    fn a_timestamp_opens_and_closes_each_segment() {
        let s = stamps();
        let allowed = |out: &[u32]| {
            let a = s.allowed(out, 100);
            (a.text, a.stamps)
        };
        assert_eq!(allowed(&[]), (200, (200, 251)));
        assert_eq!(allowed(&[200]), (0, (0, 0)));
        assert_eq!(allowed(&[200, 7]), (0, (201, u32::MAX)));
        assert_eq!(allowed(&[200, 7, 260]), (100, (260, u32::MAX)));
        assert_eq!(allowed(&[200, 7, 260, 260]), (0, (0, 0)));
    }

    #[test]
    fn a_window_opens_where_the_last_whole_segment_ends() {
        let s = stamps();
        // Two segments and one unfinished, which the next window hears.
        assert_eq!(
            s.segments(&[200, 7, 260, 260, 8, 9, 300, 300, 5], 3000),
            (vec![(0..120, 0..3), (120..200, 3..7)], 200)
        );
        // The last one ends once: nothing is said after it.
        assert_eq!(
            s.segments(&[200, 7, 260, 270, 8, 300], 3000),
            (vec![(0..120, 0..3), (140..200, 3..6)], 3000)
        );
        // One segment, to its end where it is timed, else the window's.
        assert_eq!(s.segments(&[200, 7, 260], 900), (vec![(0..120, 0..3)], 900));
        assert_eq!(s.segments(&[200, 7], 900), (vec![(0..900, 0..2)], 900));
    }
}
