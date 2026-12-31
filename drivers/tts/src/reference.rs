//! A flow decoder prompted by a reference voice, as F5-TTS is: the clip,
//! trimmed as the release's inference trims it, raised to the model's
//! loudness and heard as its log-mel; its transcript, closed, then the text
//! are one run of characters, a frame each, read by the model's text
//! reading. The frames are paced by the transcript: the text spoken at the
//! clip's characters a frame. What the model states of it is its meta's
//! `reference` ([`ReferenceMeta`]).

use crate::mel::{self, MelSpec};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::model;
use serde::Deserialize;

/// One pass of the release's silence split: silences longer than
/// `silence_ms` under `db` dBFS, `keep_ms` of each kept beside its speech.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Split {
    pub silence_ms: u32,
    pub db: f32,
    pub keep_ms: u32,
}

/// How the release trims a reference before it is heard
/// (`preprocess_ref_audio_text`): split on each of `splits`' silences in
/// turn (sought every `seek_ms`), its pieces joined while, once past
/// `least_ms`, they stay within `most_ms`; the next split tried while they
/// run past `most_ms`, then cut there; its edges quieter than `edge_db`
/// dropped (each in 10 ms steps, the tail's stepped back from the end as
/// the release steps over the clip reversed) and `tail_ms` of silence
/// after.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Trim {
    pub splits: Vec<Split>,
    pub seek_ms: u32,
    pub least_ms: u32,
    pub most_ms: u32,
    pub edge_db: f32,
    pub tail_ms: u32,
}

/// A reference voice's part, as the model states it: the reading of the
/// text's rows, the mel the clip is heard by, the loudness a quieter clip
/// is raised to (`rms`; the speech is lowered by as much), how the
/// transcript ends (`close`), whether the text it is spoken beside joins
/// it after a space where it ends in a one-byte character (`spaced`), how
/// the clip is trimmed, how a long text is spoken in chunks, and how a chunk
/// is cleaned (`clean`) once its frames are reckoned, then read in pinyin where
/// it is Chinese (`pinyin`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ReferenceMeta {
    pub text: String,
    pub mel: MelSpec,
    pub rms: f32,
    pub close: String,
    pub spaced: bool,
    pub trim: Trim,
    pub chunks: Chunks,
    #[serde(default)]
    pub clean: Vec<compat::clean::Step>,
    #[serde(default)]
    pub pinyin: bool,
}

/// How a long text is spoken, as the release's `chunk_text` and
/// `infer_batch_process` speak it: split into sentences after each of
/// `ends` and the whitespace past it, or right after each of `wide_ends`;
/// the sentences gathered into chunks of at most the bytes the reference
/// speaks in `seconds` less its own length (at its pace), each spoken
/// beside the reference, one of fewer than `short_bytes` bytes at
/// `short_pace` of the pace; and the chunks' audio joined, each overlap of
/// `crossfade_ms` faded linearly from one into the next.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Chunks {
    pub seconds: f32,
    pub ends: String,
    pub wide_ends: String,
    pub short_bytes: usize,
    pub short_pace: f32,
    pub crossfade_ms: u32,
}

impl Chunks {
    /// `text`'s sentences: each closed by one of `ends` followed by
    /// whitespace (which goes) or by one of `wide_ends`, none empty.
    #[must_use]
    pub fn sentences(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut now = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            now.push(c);
            if self.ends.contains(c) && chars.peek().is_some_and(|n| n.is_whitespace()) {
                while chars.peek().is_some_and(|n| n.is_whitespace()) {
                    chars.next();
                }
                out.push(std::mem::take(&mut now));
            } else if self.wide_ends.contains(c) {
                out.push(std::mem::take(&mut now));
            }
        }
        out.push(now);
        out.retain(|s| !s.is_empty());
        out
    }

    /// `text` in chunks of at most `most` bytes, sentences whole (one past
    /// `most` a chunk alone), a sentence ending in a one-byte character
    /// spaced from the next.
    #[must_use]
    pub fn chunked(&self, text: &str, most: usize) -> Vec<String> {
        let spaced = |s: String| {
            if s.chars().last().is_some_and(|c| c.len_utf8() == 1) {
                s + " "
            } else {
                s
            }
        };
        let mut out = Vec::new();
        let mut now = String::new();
        for sentence in self.sentences(text) {
            if now.len() + sentence.len() <= most {
                now += &spaced(sentence);
            } else {
                if !now.is_empty() {
                    out.push(now.trim().to_string());
                }
                now = spaced(sentence);
            }
        }
        if !now.is_empty() {
            out.push(now.trim().to_string());
        }
        out
    }

    /// The bytes a chunk holds beside a reference of `samples` at `rate`
    /// saying `transcript`: what it speaks in `seconds` less its own length.
    #[must_use]
    pub fn most(&self, transcript: &str, samples: usize, rate: u32) -> usize {
        let secs = samples as f32 / rate as f32;
        (transcript.len() as f32 / secs * (self.seconds - secs)).max(0.0) as usize
    }

    /// The pace `chunk` is spoken at, of the reference's.
    #[must_use]
    pub fn pace(&self, chunk: &str) -> f32 {
        if chunk.len() < self.short_bytes {
            self.short_pace
        } else {
            1.0
        }
    }

    /// The chunks' audio as one, at `rate`: each overlap of the crossfade's
    /// samples (no more than either side holds) faded linearly from the
    /// one into the next.
    #[must_use]
    pub fn joined(&self, waves: Vec<Vec<f32>>, rate: u32) -> Vec<f32> {
        let mut waves = waves.into_iter();
        let mut out = waves.next().unwrap_or_default();
        let fade = (self.crossfade_ms as usize * rate as usize) / 1000;
        for next in waves {
            let n = fade.min(out.len()).min(next.len());
            let at = out.len() - n;
            for (i, (o, x)) in out[at..].iter_mut().zip(&next).enumerate() {
                // numpy's linspace(1, 0, n), and (0, 1, n)
                let k = if n > 1 {
                    i as f32 / (n - 1) as f32
                } else {
                    0.0
                };
                *o = *o * (1.0 - k) + x * k;
            }
            out.extend_from_slice(&next[n..]);
        }
        out
    }
}

/// A reference voice: its samples at the rate it was sent at (`rate`) and
/// its transcript.
#[derive(Clone, Debug, Default)]
pub struct Reference {
    pub samples: Vec<f32>,
    pub rate: u32,
    pub text: String,
}

/// A clip of `rate` Hz in milliseconds, as the release's `AudioSegment`
/// measures one: a slice of milliseconds, a length, a loudness.
struct Ms<'a> {
    x: &'a [f32],
    rate: u32,
}

impl Ms<'_> {
    fn at(&self, ms: u64) -> usize {
        ((ms * u64::from(self.rate)) / 1000).min(self.x.len() as u64) as usize
    }

    fn len(&self) -> u64 {
        (self.x.len() as f64 * 1000.0 / f64::from(self.rate)).round() as u64
    }

    fn slice(&self, from: u64, to: u64) -> &[f32] {
        let (a, b) = (self.at(from), self.at(to));
        &self.x[a..b.max(a)]
    }

    /// Its loudness from `from` to `to` ms, dBFS (−∞ where silent).
    fn db(&self, from: u64, to: u64) -> f32 {
        db(self.slice(from, to))
    }
}

/// The loudness of `s`, dBFS (−∞ where silent).
fn db(s: &[f32]) -> f32 {
    if s.is_empty() {
        return f32::NEG_INFINITY;
    }
    let rms =
        (s.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / s.len() as f64).sqrt();
    (20.0 * rms.log10()) as f32
}

/// Its silences of `split` (pydub's `detect_silence`): `[start, end)` ms.
fn silences(clip: &Ms<'_>, split: Split, seek: u64) -> Vec<(u64, u64)> {
    let (len, least) = (clip.len(), u64::from(split.silence_ms));
    if len < least {
        return Vec::new();
    }
    let last = len - least;
    let mut starts: Vec<u64> = (0..=last).step_by(seek.max(1) as usize).collect();
    if last % seek.max(1) != 0 {
        starts.push(last);
    }
    let quiet: Vec<u64> = starts
        .into_iter()
        .filter(|&i| clip.db(i, i + least) <= split.db)
        .collect();
    let Some((&first, rest)) = quiet.split_first() else {
        return Vec::new();
    };
    let (mut ranges, mut start, mut prev) = (Vec::new(), first, first);
    for &i in rest {
        if i != prev + seek && i > prev + least {
            ranges.push((start, prev + least));
            start = i;
        }
        prev = i;
    }
    ranges.push((start, prev + least));
    ranges
}

/// Its pieces between `split`'s silences, `keep_ms` of each silence kept
/// either side (shared at the middle where two meet): pydub's
/// `split_on_silence`, as `[start, end)` ms.
fn pieces(clip: &Ms<'_>, split: Split, seek: u64) -> Vec<(u64, u64)> {
    let len = clip.len();
    let quiet = silences(clip, split, seek);
    let mut loud = Vec::new();
    if quiet.is_empty() {
        loud.push((0, len));
    } else if quiet[0] != (0, len) {
        let mut prev = 0;
        for &(a, b) in &quiet {
            loud.push((prev, a));
            prev = b;
        }
        if quiet.last().map(|r| r.1) != Some(len) {
            loud.push((prev, len));
        }
        if loud.first() == Some(&(0, 0)) {
            loud.remove(0);
        }
    }
    let keep = i64::from(split.keep_ms);
    let mut out: Vec<(i64, i64)> = loud
        .iter()
        .map(|&(a, b)| (a as i64 - keep, b as i64 + keep))
        .collect();
    for i in 1..out.len() {
        if out[i].0 < out[i - 1].1 {
            let mid = (out[i - 1].1 + out[i].0).div_euclid(2);
            out[i - 1].1 = mid;
            out[i].0 = mid;
        }
    }
    out.into_iter()
        .map(|(a, b)| (a.max(0) as u64, (b.min(len as i64)).max(0) as u64))
        .collect()
}

/// The milliseconds `clip` is quieter than `db` for at its start and, past
/// that, at its end, each in 10 ms steps: the lead from the start; the tail
/// from the end, over the clip reversed (its steps count back from the last
/// sample).
fn edges(clip: &Ms<'_>, db_least: f32) -> (u64, u64) {
    let len = clip.len();
    let mut lead = 0;
    while lead < len && clip.db(lead, lead + 10) < db_least {
        lead += 10;
    }
    let back = Ms {
        x: clip.slice(lead.min(len), len),
        rate: clip.rate,
    };
    let (n, at) = (back.x.len(), |ms: u64| back.at(ms));
    let mut tail = 0;
    while tail < back.len() && db(&back.x[n - at(tail + 10)..n - at(tail)]) < db_least {
        tail += 10;
    }
    (lead, tail)
}

/// `samples` at `rate` Hz, each silence of `split`, sought every `seek_ms`,
/// cut to what it keeps beside its speech, and but `lead_ms` and `tail_ms` of
/// the quiet at the ends.
#[must_use]
pub fn unsilenced(
    samples: &[f32],
    rate: u32,
    split: Split,
    seek_ms: u32,
    [lead_ms, tail_ms]: [u32; 2],
) -> Vec<f32> {
    let clip = Ms { x: samples, rate };
    let kept: Vec<f32> = (pieces(&clip, split, u64::from(seek_ms)).into_iter())
        .flat_map(|(a, b)| clip.slice(a, b))
        .copied()
        .collect();
    let kept = Ms { x: &kept, rate };
    let (lead, tail) = edges(&kept, split.db);
    let from = lead.saturating_sub(u64::from(lead_ms));
    let to = kept.len() - tail.saturating_sub(u64::from(tail_ms));
    kept.slice(from, to).to_vec()
}

/// `samples` at `rate` Hz trimmed as `trim` states.
#[must_use]
pub fn trimmed(samples: &[f32], rate: u32, trim: &Trim) -> Vec<f32> {
    let clip = Ms { x: samples, rate };
    let ms = |n: usize| (n as f64 * 1000.0 / f64::from(rate)).round() as u64;
    let mut kept: Vec<f32> = samples.to_vec();
    for split in &trim.splits {
        let mut joined: Vec<f32> = Vec::new();
        for (a, b) in pieces(&clip, *split, u64::from(trim.seek_ms)) {
            let piece = clip.slice(a, b);
            if ms(joined.len()) > u64::from(trim.least_ms)
                && ms(joined.len() + piece.len()) > u64::from(trim.most_ms)
            {
                break;
            }
            joined.extend_from_slice(piece);
        }
        kept = joined;
        if ms(kept.len()) <= u64::from(trim.most_ms) {
            break;
        }
    }
    let most = (u64::from(trim.most_ms) * u64::from(rate) / 1000) as usize;
    kept.truncate(most);
    let edge = Ms { x: &kept, rate };
    let (lead, tail) = edges(&edge, trim.edge_db);
    let back = Ms {
        x: edge.slice(lead.min(edge.len()), edge.len()),
        rate,
    };
    let mut out = back.slice(0, back.len() - tail.min(back.len())).to_vec();
    out.extend(std::iter::repeat_n(
        0.0,
        (u64::from(trim.tail_ms) * u64::from(rate) / 1000) as usize,
    ));
    out
}

/// A reference's transcript, ending as the model's `close` ends it (". ":
/// a sentence closed and a space after).
#[must_use]
pub fn closed(transcript: &str, close: &str) -> String {
    let trimmed = transcript.trim_end();
    let mark = close.trim_end();
    if !mark.is_empty() && trimmed.ends_with(mark) {
        format!("{trimmed}{}", &close[mark.len()..])
    } else {
        format!("{trimmed}{close}")
    }
}

/// `closed`, then a space where `spaced` and it ends in a one-byte
/// character: the transcript the text joins (F5-TTS's
/// `infer_batch_process` spaces it so, after its preprocess closed it).
#[must_use]
pub fn joined(closed: String, spaced: bool) -> String {
    if spaced && closed.chars().last().is_some_and(|c| c.len_utf8() == 1) {
        closed + " "
    } else {
        closed
    }
}

/// The frames a reference of `held` frames saying `transcript` holds, and
/// the frames it and `text` are spoken in: the text at `pace` of the
/// transcript's, in bytes a frame.
#[must_use]
pub fn paced(held: usize, transcript: &str, text: &str, pace: f32) -> (usize, usize) {
    let per = held as f32 / transcript.len().max(1) as f32;
    (held, held + (per * text.len() as f32 / pace) as usize)
}

/// A reference voice's prompt, made: the frames the reference holds and
/// all the frames, each lane's reference's mel and text rows a frame (the
/// mel zero past it; the guidance's lane neither), the reference's log-mel,
/// and the gain it was raised by.
pub struct Prompted {
    pub held: usize,
    pub frames: usize,
    pub steady: [Steady; 2],
    pub heard: Vec<f32>,
    pub gain: f32,
}

/// What a lane's every step reads of its prompt: the reference's mel and
/// the text's rows, each a row a frame.
#[derive(Clone, Debug)]
pub struct Steady {
    pub mel: Vec<f32>,
    pub text: Vec<f32>,
}

impl ReferenceMeta {
    /// The reference as the model hears it at `rate`: trimmed and raised
    /// to its loudness at the rate it was sent at, then resampled, as the
    /// release hears a file; and the gain.
    #[must_use]
    pub fn heard(&self, reference: &Reference, rate: u32) -> (Vec<f32>, f32) {
        let samples = trimmed(&reference.samples, reference.rate, &self.trim);
        let rms = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len().max(1) as f32).sqrt();
        let gain = if rms > 0.0 && rms < self.rms {
            self.rms / rms
        } else {
            1.0
        };
        let raised: Vec<f32> = samples.iter().map(|x| x * gain).collect();
        (media::clip::resample(&raised, reference.rate, rate), gain)
    }

    /// `reference`'s transcript as the text joins it.
    fn joined(&self, reference: &Reference) -> String {
        joined(closed(&reference.text, &self.close), self.spaced)
    }

    /// `text` in the chunks spoken beside `reference`, heard in `heard`
    /// samples at `rate`.
    #[must_use]
    pub fn chunked(
        &self,
        reference: &Reference,
        heard: usize,
        rate: u32,
        text: &str,
    ) -> Vec<String> {
        let transcript = closed(&reference.text, &self.close);
        self.chunks
            .chunked(text, self.chunks.most(&transcript, heard, rate))
    }

    /// The frames `reference` (heard) and `text` take: those it holds, and
    /// all.
    #[must_use]
    pub fn frames(&self, heard: usize, reference: &Reference, text: &str) -> (usize, usize) {
        paced(
            heard / self.mel.hop,
            &self.joined(reference),
            text,
            self.chunks.pace(text),
        )
    }

    /// `text` prompted by `reference` at `rate` Hz, its text rows read by
    /// `lane` (two lanes: with the text, and with none).
    ///
    /// # Errors
    ///
    /// A reference too short to hear, or a failure of the model's.
    pub async fn prompt(
        &self,
        lane: &Lane,
        reference: &Reference,
        rate: u32,
        text: &str,
        pipe: &Pipeline,
    ) -> Result<Prompted> {
        let bins = self.mel.bins;
        let (samples, gain) = self.heard(reference, rate);
        let (heard, heard_frames) = mel::log_mel(&samples, rate, self.mel)?;
        let said = format!("{}{text}", self.joined(reference));
        let said = compat::clean::clean(&said, &self.clean);
        let ids = match self.pinyin && crate::chinese::holds(&said) {
            true => crate::chinese::encoded(&said).await?,
            false => model::encode(&said),
        };
        let (held, frames) = self.frames(samples.len(), reference, text);
        let frames = frames.max(ids.len().max(heard_frames) + 1);
        let [on, off] = text_rows(lane, &ids, frames, pipe).await?;
        let mut mel = heard[..heard_frames.min(frames) * bins].to_vec();
        mel.resize(frames * bins, 0.0);
        let none = vec![0f32; frames * bins];
        let steady = [
            Steady { mel, text: on },
            Steady {
                mel: none,
                text: off,
            },
        ];
        Ok(Prompted {
            held,
            frames,
            steady,
            heard,
            gain,
        })
    }
}

/// The text rows of `ids` over `frames` frames, a lane with them and one
/// with neither them nor their characters (each `[frames][width]`): each
/// lane embeds a token a frame, its character (0 past the text, and in the
/// lane of none), and its clip of the frames carries (`spans`) whether the
/// text holds one and its index along the clip.
async fn text_rows(
    lane: &Lane,
    ids: &[u32],
    frames: usize,
    pipe: &Pipeline,
) -> Result<[Vec<f32>; 2]> {
    let n = frames as u32;
    let held = ids.len().min(frames);
    if lane.input("spans")?.width != 2 {
        return Err(format!(
            "`{}` reads {} columns a frame, not whether it holds a character and its index",
            lane.reading,
            lane.input("spans")?.width
        ));
    }
    let tokens: Vec<i32> = (0..frames)
        .map(|f| if f < held { ids[f] as i32 } else { 0 })
        .chain(std::iter::repeat_n(0, frames))
        .collect();
    let spans: Vec<f32> = (0..frames)
        .flat_map(|f| [f32::from(u8::from(f < held)), f as f32])
        .collect();
    let spans = Channel::from_shaped([n, 1, 1, 2], spans.as_slice());
    let pass = ForwardPass::new();
    pass.release_on_drop();
    let width = lane.width("text_feat")?;
    let rows: [Channel; 2] = std::array::from_fn(|_| Channel::new([n, width], dtype::f32));
    for at in 0..2u32 {
        lane.switch(&pass, at)?;
        pass.input(at, "spans", &spans)?;
    }
    pass.embed(&Channel::from(tokens), &Channel::from([0u32, n, 2 * n]))?;
    let out = rows;
    pass.epilogue(move || {
        for (at, ch) in out.iter().enumerate() {
            ch.put(intrinsics::output_rows(at as u32, "text_feat", n));
        }
    });
    pass.submit(pipe)
        .with_context(|| format!("the `{}` fire", lane.reading))?;
    let [a, b] = rows;
    Ok([a.take_host().await?, b.take_host().await?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunks() -> Chunks {
        Chunks {
            seconds: 30.0,
            ends: ";:,.!?".into(),
            wide_ends: "；：，。！？".into(),
            short_bytes: 10,
            short_pace: 0.3,
            crossfade_ms: 150,
        }
    }

    #[test]
    fn a_long_text_is_spoken_in_chunks_of_whole_sentences_joined_by_a_crossfade() {
        let c = chunks();
        // what the release's `chunk_text` answers for each
        assert_eq!(
            c.chunked(
                "Hello there, friend. How are you?  I am fine; thanks! A.B is 3.5 now.",
                20
            ),
            [
                "Hello there, friend.",
                "How are you?",
                "I am fine; thanks!",
                "A.B is 3.5 now."
            ]
        );
        assert_eq!(
            c.chunked("你好。我很好！ok, fine.", 12),
            ["你好。", "我很好！", "ok, fine."]
        );
        assert_eq!(c.chunked("One. Two. Three.", 4), ["One.", "Two.", "Three."]);
        assert_eq!(c.chunked("One. Two. Three.", 135), ["One. Two. Three."]);
        // 10 bytes a second of a 5 s reference: 250 bytes a chunk
        assert_eq!(c.most(&"x".repeat(50), 5 * 24_000, 24_000), 250);
        assert_eq!((c.pace("Hi."), c.pace("Hello there.")), (0.3, 1.0));
        // 150 ms at 20 Hz: three samples, faded as numpy's linspace
        let joined = c.joined(vec![vec![1.0; 4], vec![3.0; 5]], 20);
        assert_eq!(joined, [1.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
        assert_eq!(c.joined(vec![vec![1.0; 2], vec![]], 20), [1.0, 1.0]);
    }

    fn trim() -> Trim {
        Trim {
            splits: vec![
                Split {
                    silence_ms: 1000,
                    db: -50.0,
                    keep_ms: 1000,
                },
                Split {
                    silence_ms: 100,
                    db: -40.0,
                    keep_ms: 1000,
                },
            ],
            seek_ms: 10,
            least_ms: 6000,
            most_ms: 12000,
            edge_db: -42.0,
            tail_ms: 50,
        }
    }

    #[test]
    fn a_transcript_ends_its_sentence_and_paces_the_text() {
        assert_eq!(closed("Hello there", ". "), "Hello there. ");
        assert_eq!(closed("Hello there.", ". "), "Hello there. ");
        assert_eq!(closed("Hello there. ", ". "), "Hello there. ");
        // F5-TTS's transcript ends ". " and gains a space before the text;
        // one ending in a wider character does not.
        assert_eq!(joined(closed("Hello there", ". "), true), "Hello there.  ");
        assert_eq!(joined(closed("Hello there", ". "), false), "Hello there. ");
        assert_eq!(joined("你好。".to_string(), true), "你好。");
        assert_eq!(paced(100, "abcd", "ab", 1.0), (100, 150));
        assert_eq!(paced(100, "abcd", "ab", 0.5), (100, 200));
    }

    /// `ms` milliseconds of a 440 Hz tone at 8 kHz, or of silence.
    fn tone(ms: usize) -> Vec<f32> {
        (0..ms * 8)
            .map(|i| (i as f32 * 440.0 / 8000.0 * std::f32::consts::TAU).sin() * 0.5)
            .collect()
    }

    fn quiet(ms: usize) -> Vec<f32> {
        vec![0.0; ms * 8]
    }

    #[test]
    fn a_reference_loses_its_quiet_edges_and_ends_in_a_breath() {
        let x = [quiet(500), tone(2000), quiet(300)].concat();
        let out = trimmed(&x, 8000, &trim());
        assert_eq!(out.len(), (2000 + 50) * 8);
        assert_eq!(&out[..2000 * 8], &tone(2000)[..]);
        assert!(out[2000 * 8..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_reference_is_trimmed_at_the_rate_it_was_sent_at_then_resampled() {
        let meta = ReferenceMeta {
            text: String::new(),
            mel: crate::mel::MelSpec {
                bins: 100,
                n_fft: 1024,
                hop: 256,
                floor: 1e-5,
            },
            rms: 0.5,
            close: ". ".to_string(),
            spaced: true,
            trim: trim(),
            chunks: chunks(),
            clean: Vec::new(),
            pinyin: false,
        };
        // A hiss under the edges' loudness, trimmed away.
        let hiss = |ms: usize| -> Vec<f32> {
            (0..ms * 8)
                .map(|i| if i % 2 == 0 { 1e-3 } else { -1e-3 })
                .collect()
        };
        let x = [hiss(500), tone(2000), hiss(300)].concat();
        let reference = Reference {
            samples: x.clone(),
            rate: 8000,
            text: String::new(),
        };
        let (heard, gain) = meta.heard(&reference, 24_000);
        assert!(gain > 1.0);
        let raised: Vec<f32> = trimmed(&x, 8000, &trim())
            .iter()
            .map(|s| s * gain)
            .collect();
        assert_eq!(heard, media::clip::resample(&raised, 8000, 24_000));
        // Resampled first, the hiss the trim drops would ring into the edges.
        let early = trimmed(&media::clip::resample(&x, 8000, 24_000), 24_000, &trim());
        let early: Vec<f32> = early.iter().map(|s| s * gain).collect();
        assert_ne!(heard, early);
    }

    #[test]
    fn a_reference_s_quiet_tail_is_dropped_in_steps_back_from_its_end() {
        // 305 ms of quiet after the tone: the steps back from the end drop
        // 300 ms and stop at the step that reaches the tone, keeping 5 ms.
        let x = [quiet(500), tone(2000), quiet(305)].concat();
        let out = trimmed(&x, 8000, &trim());
        assert_eq!(out.len(), (2000 + 5 + 50) * 8);
        assert_eq!(&out[..2000 * 8], &tone(2000)[..]);
    }

    #[test]
    fn a_long_reference_drops_its_long_silences_then_is_cut() {
        // 5 s, 4 s of silence, 5 s, 4 s of silence, 5 s: each silence kept a
        // second each side; the pieces joined to 13 s, past 12 s, so the
        // third left out and the rest cut at 12 s.
        let x = [tone(5000), quiet(4000), tone(5000), quiet(4000), tone(5000)].concat();
        let out = trimmed(&x, 8000, &trim());
        assert_eq!(out.len(), (12_000 + 50) * 8);
        assert_eq!(&out[..5000 * 8], &tone(5000)[..]);
        assert!(out[5000 * 8..7000 * 8].iter().all(|&s| s == 0.0));
        assert!(out[7000 * 8..12_000 * 8].iter().any(|s| s.abs() > 0.4));
        // Speech of no long silence is only cut.
        assert_eq!(
            trimmed(&tone(20_000), 8000, &trim()).len(),
            (12_000 + 50) * 8
        );
    }
}
