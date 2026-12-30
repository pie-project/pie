//! The bound model's speech program, chosen by its meta and its readings:
//! a CTC head over the encoder's rows (`meta.ctc`, [`crate::ctc`]), a
//! transducer (`meta.transducer`, [`crate::transducer`]), a decoder that
//! attends the encoder's rows as its memory ([`crate::attended`]), or a
//! language model the encoder's rows are spoken into ([`Spliced`]).
//!
//! The latter is a speech model built on Whisper's encoder, as its program
//! states it: a clip's log-mel (the host's, by `audio.decode`) through `audio.conv`, its
//! frame rows through `audio.encode`, and those rows spoken into the `text`
//! reading in place of the audio tokens' embeddings, which then writes the
//! transcript. Everything of the family — the encoder's chunks and windows,
//! the turn a clip sits in, its markers and languages — is the model's
//! `meta`: `audio` and `transcribe`.
//!
//! The encoder's convolutions read the log-mel in chunks of `chunk` frames
//! and its attention in windows of `window` rows. A voxel port takes one
//! clip a pass, so whole chunks go a few to a clip, a chunk a frame, and a
//! short last chunk as a clip of its own; the windows likewise. A clip a
//! model hears padded (`pad_to`) is heard a chunk at a time, each a clip of
//! its own ([`Spliced::hear_padded`]).

use crate::format::{Segment, unsent};
use crate::request::Task;
use compat::hear::{Marks, Said, placed, stem, windows};
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one, prefill_cuts};
use inferlet::media::Audio;
use inferlet::model;
use serde::Deserialize;
use std::collections::BTreeMap;

/// The bound model's speech program.
pub enum Transcriber {
    Spliced(Box<Spliced>),
    Attended(Box<crate::attended::Attended>),
    Ctc(crate::ctc::Ctc),
    Transducer(crate::transducer::Transducer),
}

impl Transcriber {
    /// The bound model's: a transducer or a CTC head where its meta states
    /// one (`transducer`, `ctc`), else a decoder over memory where its
    /// `decode` reading has a `memory` stream, else the encoder's rows
    /// spoken into its `text` reading. `chunks_a_pass` is the latter's,
    /// where the route says it.
    pub fn bind(chunks_a_pass: Option<usize>) -> Result<Transcriber> {
        let meta = model::meta_value()?;
        if let Some(rules) = meta.get("transducer") {
            return crate::transducer::Transducer::bind(rules.clone()).map(Transcriber::Transducer);
        }
        if let Some(spelling) = meta.get("ctc") {
            return crate::ctc::Ctc::bind(spelling.clone()).map(Transcriber::Ctc);
        }
        if model::lane_of(&[("reading", "decode"), ("stream", "memory")]).is_ok() {
            return crate::attended::Attended::bind()
                .map(|bound| Transcriber::Attended(Box::new(bound)));
        }
        Spliced::bind(chunks_a_pass).map(|s| Transcriber::Spliced(Box::new(s)))
    }

    /// The longest clip, in whole seconds, one pass of this deployment
    /// hears: the audio rows its program reads a lane (`rows = most(n)`),
    /// as this deployment seats them, or, through a stem of its own, the
    /// voxels its stem's input seats of `clip` and the rows a fire holds of
    /// them ([`crate::ear::seated_seconds`]); none where it states no most. A spliced model's stem hears a chunk
    /// at a time, its seat bounding a pass's chunks alone ([`pass_chunks`]).
    pub fn seated_seconds(&self, clip: &Audio) -> Option<usize> {
        match self {
            Transcriber::Spliced(s) => match s.spoken.input("audio").ok()?.rows {
                Some(model::RowCount::Most(most)) => Some(s.meta.audio.seconds_of(most)),
                _ => None,
            },
            _ => crate::ear::seated_seconds(clip),
        }
    }

    /// The longest clip, in whole seconds, one pass hears and still fits
    /// the engine's context (`model::max_sequence_tokens`) with its prompt
    /// and the transcript it may write: a model that splices its audio
    /// into its text's sequence; none for a decoder whose memory is a
    /// stream of its own, or where the engine sets no context.
    ///
    /// # Errors
    ///
    /// `clip` does not fit beside the prompt at all.
    pub fn context_seconds(
        &self,
        clip: &Audio,
        context: &str,
        language: Option<&str>,
        max_tokens: Option<usize>,
    ) -> std::result::Result<Option<usize>, String> {
        match self {
            Transcriber::Spliced(s) => s.context_seconds(clip, context, language, max_tokens),
            _ => Ok(None),
        }
    }

    /// Whether the model is told a language: a CTC head or a transducer
    /// hears what it hears.
    pub fn takes_language(&self) -> bool {
        match self {
            Transcriber::Spliced(s) => !s.meta.transcribe.languages.is_empty(),
            Transcriber::Attended(_) => true,
            Transcriber::Ctc(_) | Transcriber::Transducer(_) => false,
        }
    }

    /// Whether the model says who speaks, numbered as one pass has them: a
    /// clip heard in pieces would number them anew in each.
    pub fn names_speakers(&self) -> bool {
        matches!(self, Transcriber::Spliced(s) if s.meta.transcribe.segments.is_some())
    }

    /// The English name of the language `code` (or name) names, if the
    /// model knows it.
    pub fn language(&self, code: &str) -> Option<String> {
        match self {
            Transcriber::Ctc(_) | Transcriber::Transducer(_) => None,
            Transcriber::Spliced(s) => s.meta.transcribe.language(code).map(str::to_string),
            Transcriber::Attended(a) => {
                let spelling = &a.meta.transcribe;
                let code = spelling.language(code)?;
                spelling.languages.get(code).map(|l| l.name.clone())
            }
        }
    }

    /// The ways the model writes a transcript, by name.
    pub fn modes(&self) -> Vec<&str> {
        match self {
            Transcriber::Attended(a) => {
                let modes = &a.meta.transcribe.modes;
                modes.keys().map(String::as_str).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Whether the model times its transcripts' words.
    pub fn times_words(&self) -> bool {
        match self {
            Transcriber::Attended(a) => a.times_words(),
            Transcriber::Ctc(_) | Transcriber::Transducer(_) => true,
            Transcriber::Spliced(_) => false,
        }
    }

    /// Whether the model writes English of speech in another language.
    pub fn translates(&self) -> bool {
        matches!(self, Transcriber::Attended(a) if a.translates())
    }

    /// Whether one [`transcribe`](Self::transcribe) hears all of a clip,
    /// however long: a model timing its segments moves on by them.
    pub fn follows(&self, wanted: Wanted<'_>) -> bool {
        matches!(self, Transcriber::Attended(a) if a.follows(wanted))
    }

    /// The transcript of `clip`, as [`Spliced::transcribe`] writes it; a
    /// decoder over memory reads `context` where its prompt has a place for
    /// it, and a CTC head or a transducer takes each step's best.
    pub async fn transcribe(
        &self,
        clip: &Audio,
        language: Option<&str>,
        context: &str,
        wanted: Wanted<'_>,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Heard> {
        match self {
            Transcriber::Spliced(s) => {
                s.transcribe(clip, language, context, sampling, on_text)
                    .await
            }
            Transcriber::Attended(a) => {
                a.transcribe(clip, language, context, wanted, sampling, on_text)
                    .await
            }
            Transcriber::Ctc(c) => c.transcribe(clip, on_text).await,
            Transcriber::Transducer(t) => t.transcribe(clip, on_text).await,
        }
    }
}

/// What the model's `meta` states of its hearing and its transcripts.
#[derive(Clone, Debug, Deserialize)]
pub struct Meta {
    pub audio: Hearing,
    pub transcribe: Spelling,
}

/// The encoder's geometry.
#[derive(Clone, Debug, Deserialize)]
pub struct Hearing {
    /// Samples a second, and samples a log-mel frame steps.
    pub rate: usize,
    pub hop: usize,
    /// Log-mel frames a convolution chunk reads.
    pub chunk: usize,
    /// Rows an attention window reads.
    pub window: usize,
    /// The convolutions a chunk passes, each `[kernel, stride, padding]`
    /// over its frames.
    pub convs: Vec<crate::ear::Conv>,
    /// Chunks one convolution pass takes, as the program states its
    /// convolution input; one where unstated.
    #[serde(default)]
    pub chunks_a_pass: Option<usize>,
    /// The samples each chunk is padded with silence to: its log-mel is of
    /// it alone.
    #[serde(default)]
    pub pad_to: Option<usize>,
    /// How a short last chunk is convolved.
    #[serde(default)]
    pub tail: Tail,
    /// The seconds said between the clip's rows.
    #[serde(default)]
    pub marks: Option<Marks>,
}

/// A clip's short last chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tail {
    /// Convolved at its own length.
    #[default]
    Alone,
    /// Padded with zeros to the others.
    Padded,
}

/// How a transcript says its segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Segments {
    /// `[start][S01]text[end]`, in seconds ([`crate::speakers`]).
    Speakers,
}

/// The turn a clip sits in, and how the model answers it.
#[derive(Clone, Debug, Deserialize)]
pub struct Spelling {
    /// Before the clip; `{context}` the request's prompt.
    pub head: Said,
    /// The token each audio row stands in.
    pub pad: String,
    /// After the clip, up to the answer; `{context}` as in the head.
    pub tail: Said,
    /// What the request's prompt is said within, where it has one:
    /// `{context}` it. Alone where unstated.
    #[serde(default)]
    pub context: Option<String>,
    /// What the answer opens with: `{language}` and the marker past it.
    pub answer: String,
    /// The language the model writes for one it did not hear.
    #[serde(default)]
    pub unknown_language: Option<String>,
    /// The tokens that end the answer.
    pub stops: Vec<String>,
    /// The most tokens an answer writes, as the release caps it.
    pub cap: crate::cap::Cap,
    /// The languages it names, by ISO-639-1 code.
    pub languages: BTreeMap<String, String>,
    /// How the transcript says its segments, where it does.
    #[serde(default)]
    pub segments: Option<Segments>,
}

impl Meta {
    /// The bound model's.
    pub fn bound() -> Result<Meta> {
        let meta = model::meta_value()?;
        serde_json::from_value(meta).map_err(|why| {
            format!("the model states no transcription in its meta (`audio`, `transcribe`): {why}")
        })
    }
}

impl Spelling {
    /// The name the model gives the language `code` (or name), if it knows it.
    pub fn language(&self, code: &str) -> Option<&str> {
        let code = code.trim();
        self.languages
            .iter()
            .find(|(c, n)| c.eq_ignore_ascii_case(code) || n.eq_ignore_ascii_case(code))
            .map(|(_, n)| n.as_str())
    }

    /// The answer's opening around `{language}`.
    fn answer(&self) -> (&str, &str) {
        self.answer
            .split_once("{language}")
            .unwrap_or(("", self.answer.as_str()))
    }

    /// The marker between the stated language and the transcript.
    fn mark(&self) -> &str {
        self.answer().1
    }

    /// The language and transcript of what the model wrote, `raw`; `forced`
    /// where the prompt said the language, so `raw` is the transcript alone.
    pub fn split(&self, raw: &str, forced: Option<&str>) -> (Option<String>, String) {
        if let Some(name) = forced {
            return (Some(name.to_string()), raw.trim().to_string());
        }
        let (lead, mark) = self.answer();
        match raw.split_once(mark).filter(|_| !mark.is_empty()) {
            Some((head, body)) => {
                let name = head.trim().trim_start_matches(lead.trim()).trim();
                let unknown = self.unknown_language.as_deref() == Some(name);
                let name = (!name.is_empty() && !unknown).then(|| name.to_string());
                (name, body.trim().to_string())
            }
            None => (None, raw.trim().to_string()),
        }
    }

    /// The transcript so far of what the model wrote, `raw`: none until the
    /// marker where the language was not said.
    fn visible<'r>(&self, raw: &'r str, forced: bool) -> Option<&'r str> {
        let mark = self.mark();
        if forced || mark.is_empty() {
            return Some(raw.trim_start());
        }
        raw.split_once(mark).map(|(_, body)| body.trim_start())
    }
}

impl Hearing {
    /// The frames left of `len` after the convolutions.
    fn after_convs(&self, len: usize) -> usize {
        crate::ear::after_convs(&self.convs, len)
    }

    /// Log-mel frames a second of audio makes.
    fn frames_a_second(&self) -> usize {
        (self.rate / self.hop.max(1)).max(1)
    }

    /// The whole seconds of audio `most` audio rows hold.
    pub fn seconds_of(&self, most: u32) -> usize {
        most as usize / self.audio_tokens(self.frames_a_second()).max(1)
    }

    /// Audio tokens a clip of `frames` log-mel frames is heard as.
    pub fn audio_tokens(&self, frames: usize) -> usize {
        let full = frames / self.chunk;
        let tail = frames % self.chunk;
        full * self.after_convs(self.chunk) + if tail > 0 { self.after_convs(tail) } else { 0 }
    }
}

/// One pass of a voxel reading over the clip `x`, `rows` rows read out.
async fn voxels(
    lane: &Lane,
    output: &str,
    x: Channel,
    rows: u32,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    encoded(lane, model::InputAxis::Voxel, output, x, rows, pipe).await
}

/// One fire of `lane` over `x`, bound to its `axis` input, `rows` rows of
/// `output` read out.
pub(crate) async fn encoded(
    lane: &Lane,
    axis: model::InputAxis,
    output: &str,
    x: Channel,
    rows: u32,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let input = lane.input_on(axis)?.name.clone();
    let mut out = lane.fire(&[(&input, &x)], &[(output, rows)], pipe).await?;
    Ok(out.remove(0))
}

/// A transcriber speaking the encoder's rows into the text reading: its
/// readings, its meta and its markers.
pub struct Spliced {
    pub meta: Meta,
    conv: Lane,
    encode: Lane,
    text: Lane,
    spoken: Lane,
    pad: u32,
    stops: Vec<u32>,
    /// The answer's marker, where it is one token.
    mark: Option<u32>,
    /// Chunks a convolution pass takes, `[count][mels][chunk]`, before
    /// the stem's seat ([`pass_chunks`]).
    chunks_a_pass: usize,
}

/// The chunks of `chunk` voxels each one convolution pass takes: the
/// least of the route's `asked`, the program's `stated` and the whole
/// chunks the stem's input `name` seats a lane (`seat` voxels), one where
/// none says; refused where the seat holds no chunk. The stem hears each
/// chunk alone, so its seat bounds a pass, never the clip.
pub fn pass_chunks(
    asked: Option<usize>,
    stated: Option<usize>,
    seat: Option<(&str, u64)>,
    chunk: u64,
) -> Result<usize> {
    let mut chunks = asked.into_iter().chain(stated).min().unwrap_or(1).max(1);
    if let Some((name, voxels)) = seat {
        let fits = voxels / chunk.max(1);
        if fits == 0 {
            return Err(format!(
                "input `{name}` is seated {voxels} voxels a lane, short of one chunk's {chunk}"
            ));
        }
        chunks = chunks.min(fits as usize);
    }
    Ok(chunks)
}

/// What the model heard: its language and transcript, and their tokens.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    pub language: Option<String>,
    pub text: String,
    pub tokens: Vec<u32>,
    /// When each word is spoken, where it was asked ([`Wanted::words`]).
    pub words: Vec<crate::align::Word>,
    /// Its segments, where the model times them.
    pub segments: Vec<crate::format::Segment>,
    /// Whether a pass stopped for want of room ([`capped`]), not at its
    /// end: its transcript may stop short of its audio.
    pub capped: bool,
}

/// Whether a pass that wrote `written` tokens of the `most` it had room
/// for stopped for want of room: it wrote them all and no stop, where the
/// room is not the request's own `max_tokens` (`asked`, where it says
/// one) but the release's cap, the context or a position table.
#[must_use]
pub fn capped(written: usize, most: usize, asked: Option<usize>) -> bool {
    written >= most && asked.is_none_or(|asked| most < asked)
}

impl Spliced {
    /// The bound model's, `chunks_a_pass` chunks to a convolution pass
    /// where the route says, else as many as its meta states.
    pub fn bind(chunks_a_pass: Option<usize>) -> Result<Spliced> {
        let meta = Meta::bound()?;
        let spelling = &meta.transcribe;
        Ok(Spliced {
            conv: Lane::of("audio.conv")?,
            encode: Lane::of("audio.encode")?,
            text: Lane::on("text", Some("text"))?,
            spoken: Lane::on("text", Some("audio"))?,
            pad: one(&spelling.pad)?,
            stops: spelling
                .stops
                .iter()
                .map(|s| one(s))
                .collect::<Result<_>>()?,
            mark: one(spelling.mark()).ok(),
            chunks_a_pass: pass_chunks(chunks_a_pass, meta.audio.chunks_a_pass, None, 1)?,
            meta,
        })
    }

    /// The encoder's rows for `clip`'s log-mel, `[rows][out]`.
    async fn hear(&self, clip: &Audio, pipe: &Pipeline) -> Result<(Vec<f32>, usize)> {
        let hearing = &self.meta.audio;
        if let Some(pad_to) = hearing.pad_to {
            return self.hear_padded(clip, pad_to, pipe).await;
        }
        let (chunk, mels) = (hearing.chunk, clip.mels() as usize);
        let frames = clip.frames() as usize;
        let width = self.conv.width("features")? as usize;
        if hearing.tail == Tail::Padded {
            let (total, chunks) = (hearing.audio_tokens(frames), (chunk, self.chunks_a_pass));
            let rows = stem(&self.conv, clip, &hearing.convs, chunks, total, pipe).await?;
            let rows: Vec<f32> = placed(&rows, width, hearing.after_convs(chunk)).collect();
            let heard = windows(&self.encode, &rows, width, hearing.window, pipe).await?;
            return Ok((heard, total));
        }
        let full = frames / chunk;
        let tail = frames % chunk;
        let input = self.conv.input_on(model::InputAxis::Voxel)?;
        let seat = input.rows.and_then(model::RowCount::most).map(|most| {
            (
                input.name.as_str(),
                u64::from(most) * u64::from(input.width),
            )
        });
        let a_pass = pass_chunks(Some(self.chunks_a_pass), None, seat, (mels * chunk) as u64)?;
        let mut pieces: Vec<(usize, usize)> = (0..full)
            .step_by(a_pass)
            .map(|c| ((full - c).min(a_pass), chunk))
            .collect();
        if tail > 0 {
            pieces.push((1, tail));
        }
        let mut rows: Vec<f32> = Vec::new();
        let mut start = 0;
        for &(count, len) in &pieces {
            let x = if count > 1 {
                Channel::seeded([count as u32, mels as u32, len as u32, 1], dtype::f32)
            } else {
                Channel::seeded([mels as u32, len as u32, 1], dtype::f32)
            };
            x.set_audio(clip, start as u32, len as u32, count as u32, false)?;
            let steps = hearing.after_convs(len);
            let out = voxels(&self.conv, "features", x, (count * steps) as u32, pipe).await?;
            rows.extend(placed(&out, width, steps));
            start += count * len;
        }
        let total = rows.len() / width;
        let heard = windows(&self.encode, &rows, width, hearing.window, pipe).await?;
        Ok((heard, total))
    }

    /// The encoder's rows the text reads for one of its own.
    fn merged(&self) -> Result<usize> {
        let spoken = self.spoken.input_on(model::InputAxis::Row)?.width;
        Ok((spoken / self.encode.output()?.width.max(1)).max(1) as usize)
    }

    /// The encoder's rows for `clip`, every `pad_to` samples of it heard as
    /// a clip of their own, padded with silence, and of whose rows those its
    /// samples reach are kept; as many of them to one of the text's as its
    /// input is wider.
    async fn hear_padded(
        &self,
        clip: &Audio,
        pad_to: usize,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, usize)> {
        let ear = crate::ear::Ear::bound()?;
        let merged = self.merged()?;
        let input = self.encode.input_on(model::InputAxis::Row)?;
        let written = self.encode.output()?;
        let strides: usize = ear.convs.iter().map(|c| c.stride).product();
        let a_row = self.meta.audio.hop * strides * merged;
        let samples = clip.length() as usize;
        let (mut heard, mut total) = (Vec::new(), 0);
        for start in (0..samples).step_by(pad_to) {
            let len = pad_to.min(samples - start);
            let window = clip.piece(start as u32, len as u32)?;
            ear.fits(&self.encode, window.frames())?;
            let (rows, steps) = ear
                .stem(&self.conv, &window, 0, window.frames(), pipe)
                .await?;
            let x = Channel::from_shaped([steps, input.width], &rows[..]);
            let out = &[(&*written.name, steps)];
            let mut out = self.encode.fire(&[(&input.name, &x)], out, pipe).await?;
            let kept = len.div_ceil(a_row);
            out[0].truncate(kept * merged * written.width as usize);
            heard.append(&mut out[0]);
            total += kept;
        }
        Ok((heard, total))
    }

    /// See [`Transcriber::context_seconds`]. A second's rows are left
    /// spare for a clip's partial last chunk, and a slot past the
    /// transcript, as [`Spliced::transcribe`] reserves it; where no piece
    /// fits beside the whole cap, a clip that fits is heard whole
    /// ([`Cap::seconds_beside`](crate::cap::Cap::seconds_beside)).
    fn context_seconds(
        &self,
        clip: &Audio,
        context: &str,
        language: Option<&str>,
        max_tokens: Option<usize>,
    ) -> std::result::Result<Option<usize>, String> {
        let room = model::max_sequence_tokens() as usize;
        if room == 0 {
            return Ok(None);
        }
        let (head, tail) = self.frame(context, language);
        let audio = &self.meta.audio;
        let merged = self.merged()?;
        let tokens = |frames| audio.audio_tokens(frames).div_ceil(merged);
        let per_second = tokens(audio.frames_a_second());
        let rows = tokens(clip.frames() as usize);
        let (per_second, rows) = match audio.marks {
            None => (per_second, rows),
            // A mark's digits, of as many seconds as the clip's, a row each.
            Some(marks) => {
                let digits = (clip.seconds() as usize).to_string().len();
                let said = |seconds: usize| (seconds * digits).div_ceil(marks.every.max(1));
                (
                    per_second + said(1),
                    rows + said(clip.seconds().ceil() as usize),
                )
            }
        };
        let cap = max_tokens.map_or(self.meta.transcribe.cap, crate::cap::Cap::Most);
        cap.seconds_beside(room, head.len() + tail.len(), per_second, rows)
    }

    /// The prompt's tokens before and after the clip's: the request's
    /// `context` where they say it, and the answer's opening where
    /// `language` is said.
    fn frame(&self, context: &str, language: Option<&str>) -> (Vec<u32>, Vec<u32>) {
        let spelling = &self.meta.transcribe;
        let within = spelling.context.as_ref().filter(|_| !context.is_empty());
        let context = within.map_or(context.to_string(), |c| c.replace("{context}", context));
        let head = spelling.head.tokens(&context);
        let answer = language.map(|name| spelling.answer.replace("{language}", name));
        let tail = match (&spelling.tail, answer) {
            // One text, whose tokens may straddle the two.
            (Said::Text(tail), Some(answer)) => Said::Text(tail.clone() + &answer).tokens(&context),
            (tail, answer) => {
                let mut tokens = tail.tokens(&context);
                tokens.extend(answer.iter().flat_map(|answer| model::encode(answer)));
                tokens
            }
        };
        (head, tail)
    }

    /// The transcript of `clip`. `language` is the name the model gives
    /// it, where the request says it; `context` the request's prompt. Each
    /// piece of the transcript goes to `on_text` as it is written.
    pub async fn transcribe(
        &self,
        clip: &Audio,
        language: Option<&str>,
        context: &str,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Heard> {
        let spelling = &self.meta.transcribe;
        let pipe = Pipeline::new();
        let (heard, audio_tokens) = self.hear(clip, &pipe).await?;

        let (head, tail) = self.frame(context, language);
        // The clip's rows, and the seconds said between them.
        let runs: Vec<(usize, Vec<u32>)> = Marks::runs(self.meta.audio.marks, audio_tokens)
            .into_iter()
            .map(|(rows, second)| {
                let said = second.map(|second| model::encode(&second.to_string()));
                (rows, said.unwrap_or_default())
            })
            .collect();
        let said: usize = runs.iter().map(|(_, said)| said.len()).sum();
        let n = (head.len() + audio_tokens + said + tail.len()) as u32;
        let most = sampling
            .max_tokens
            .unwrap_or_else(|| spelling.cap.tokens(clip.seconds(), n as usize));
        // Within the context: a long prompt leaves a clip what room is left.
        let most = crate::cap::within(most, model::max_sequence_tokens() as usize, n as usize);

        let ws = WorkingSet::new();
        ws.reserve(n + most as u32 + 1)
            .context("reserve KV slots")?;
        let kv = Kv {
            text: &self.text,
            spoken: &self.spoken,
            ws,
            sampling,
        };

        let mut at = 0u32;
        kv.fire(&head, at, None, &pipe, 0)?;
        at += head.len() as u32;
        let width = heard.len() / audio_tokens.max(1);
        let mut from = 0;
        for (rows, said) in &runs {
            // (as many a pass as a fire of this deployment holds)
            for cut in prefill_cuts(*rows as u32, model::max_pass_rows()) {
                let n = cut.len();
                let spoken = &heard[from * width..(from + n) * width];
                kv.fire(&vec![self.pad; n], at, Some(spoken), &pipe, 0)?;
                (from, at) = (from + n, at + n as u32);
            }
            if !said.is_empty() {
                kv.fire(said, at, None, &pipe, 0)?;
                at += said.len() as u32;
            }
        }
        let mut next = kv.fire(&tail, at, None, &pipe, 1)?.ok_or("no readout")?;
        at += tail.len() as u32;

        let mut out: Vec<u32> = Vec::new();
        let mut sent = String::new();
        for step in 0..most {
            let token = next.take_host::<i32>().await? as u32;
            if self.stops.contains(&token) {
                break;
            }
            out.push(token);
            if let Ok(raw) = model::decode(&out)
                && let Some(text) = spelling.visible(&raw, language.is_some())
                && let Some(piece) = unsent(text, &sent)
            {
                on_text(piece);
                sent.push_str(piece);
            }
            if step + 1 == most {
                break;
            }
            next = kv
                .fire(&[token], at, None, &pipe, step as u32 + 2)?
                .ok_or("no readout")?;
            at += 1;
        }
        pipe.close();
        let capped = capped(out.len(), most, sampling.max_tokens);

        let raw = model::decode(&out).map_err(|e| format!("decode: {e:?}"))?;
        let (language, text) = spelling.split(&raw, language);
        let segments: Vec<Segment> = match spelling.segments {
            Some(Segments::Speakers) => crate::speakers::segments(&text),
            None => Vec::new(),
        };
        // The transcript's tokens: those past the marker the model wrote.
        let tokens = match self.mark.and_then(|m| out.iter().position(|&t| t == m)) {
            Some(i) => out[i + 1..].to_vec(),
            None => out,
        };
        Ok(Heard {
            language,
            text,
            tokens,
            segments,
            capped,
            ..Heard::default()
        })
    }
}

/// What a request asks of its transcript past its language.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wanted<'a> {
    /// The way it is written, one of the model's.
    pub mode: Option<&'a str>,
    /// Whether its words are timed.
    pub words: bool,
    /// Whether its segments are.
    pub segments: bool,
    /// What the clip is written as.
    pub task: Task,
}

/// How the transcript's tokens are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 for the argmax.
    pub temperature: f32,
    /// The most tokens a pass writes, where the route states it; else the
    /// model's `meta.transcribe.cap`.
    pub max_tokens: Option<usize>,
    pub seed: u32,
}

struct Kv<'a> {
    text: &'a Lane,
    spoken: &'a Lane,
    ws: WorkingSet,
    sampling: Sampling,
}

impl Kv<'_> {
    /// One fire of the text reading over `tokens` at rows `from..`; with
    /// `audio`, the rows are the encoder's. A `draw` past 0 answers the
    /// last row's next token, that draw's.
    fn fire(
        &self,
        tokens: &[u32],
        from: u32,
        audio: Option<&[f32]>,
        pipe: &Pipeline,
        draw: u32,
    ) -> Result<Option<Channel>> {
        let to = from + tokens.len() as u32;
        let kv_len = Channel::from([to]);
        let slots = Channel::from_iter(from..to);
        let lane = if audio.is_some() {
            self.spoken
        } else {
            self.text
        };
        let pass = lane.pass()?;
        if lane.decl.embeds {
            let toks = Channel::from_iter(tokens.iter().map(|&t| t as i32));
            let indptr = Channel::from([0u32, tokens.len() as u32]);
            pass.embed(&toks, &indptr)?;
        }
        if let Some(rows) = audio {
            let input = lane.input_on(model::InputAxis::Row)?;
            let x = Channel::from_shaped([tokens.len() as u32, input.width], rows);
            pass.input(0, &input.name, &x)?;
        }
        pass.state(
            &[&self.ws],
            StateGeometry {
                positions: Some(&slots),
                slots: Some(&slots),
                kv_len: Some(&kv_len),
                fold: Fold::All,
                ..StateGeometry::default()
            },
        )?;
        if draw == 0 {
            // Its rows go with it: a clip's are hundreds of passes.
            pass.release_on_drop();
            // A fire with nothing to draw still runs a stage.
            let done = Channel::new([1], dtype::u32);
            pass.epilogue(move || done.put(iota(1)));
        }
        let next = (draw > 0).then(|| Channel::new([1], dtype::i32));
        if let Some(out) = next {
            let temperature = self.sampling.temperature;
            if temperature > 0.0 {
                let rng = Channel::from([self.sampling.seed, draw]);
                pass.epilogue(move || {
                    let logits = intrinsics::output(0, "logits");
                    out.put(reshape(gumbel_max(&logits / temperature, rng.take()), [1]))
                });
            } else {
                pass.epilogue(move || {
                    out.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]))
                });
            }
        }
        pass.submit(pipe).context("a fire of the text reading")?;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// qwen3_asr on an L40S served the net's seat: `mel` at 608661 voxels
    /// a lane, 47 chunks of a second at 128 bands, where it states 500. A
    /// pass takes 47 chunks; a seat of 30 chunks, 30; the clip is bound by
    /// its text's rows alone, a 60 s clip one piece.
    #[test]
    fn a_stems_seat_bounds_a_pass_never_the_clip() {
        let chunk = 128 * 100;
        let seat = |voxels| Some(("mel", voxels));
        assert_eq!(
            pass_chunks(None, Some(500), seat(608_661), chunk).unwrap(),
            47
        );
        assert_eq!(
            pass_chunks(None, Some(30), seat(30 * chunk), chunk).unwrap(),
            30
        );
        assert_eq!(
            pass_chunks(Some(900), Some(500), seat(30 * chunk), chunk).unwrap(),
            30
        );
        assert_eq!(pass_chunks(Some(900), Some(500), None, chunk).unwrap(), 500);
        assert_eq!(
            pass_chunks(Some(10), Some(500), seat(608_661), chunk).unwrap(),
            10
        );
        assert_eq!(pass_chunks(None, None, None, chunk).unwrap(), 1);
        let short = pass_chunks(None, Some(500), seat(chunk - 1), chunk).unwrap_err();
        assert!(short.to_string().contains("input `mel`"), "{short}");

        let clip = vec![0.5f32; 60 * 16_000];
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        let span = crate::cut::Span {
            rate: 16_000,
            largest: None,
            seated: Some(1200.0),
            context: None,
        };
        assert_eq!(span.pieces(clip.len(), read).unwrap().len(), 1);
    }

    /// A pass that wrote all the tokens its room held, and no stop, stopped
    /// for want of room, unless the request's own `max_tokens` was it.
    #[test]
    fn a_pass_filling_its_room_without_a_stop_stopped_for_want_of_it() {
        // Qwen3-ASR's release cap, 512 a pass, filled.
        assert!(capped(512, 512, None));
        assert!(!capped(300, 512, None));
        // The request's own 1000: finished as it asked.
        assert!(!capped(1000, 1000, Some(1000)));
        // Whisper's position table leaves 444 of the 1000 asked.
        assert!(capped(444, 444, Some(1000)));
    }

    /// Qwen3-ASR's, as `models/qwen3_asr.poem` states it.
    fn meta() -> Meta {
        serde_json::from_value(serde_json::json!({
            "audio": {"rate": 16000, "mels": 128, "n_fft": 400, "hop": 160,
                      "chunk": 100, "window": 104, "largest": 1200,
                      "convs": [[3, 2, 1], [3, 2, 1], [3, 2, 1]]},
            "transcribe": {
                "head": "<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>",
                "pad": "<|audio_pad|>",
                "tail": "<|audio_end|><|im_end|>\n<|im_start|>assistant\n",
                "answer": "language {language}<asr_text>",
                "unknown_language": "None",
                "stops": ["<|im_end|>", "<|endoftext|>"],
                "cap": {"most": 512},
                "languages": {"en": "English", "zh": "Chinese", "fr": "French",
                              "fil": "Filipino", "tl": "Filipino"},
            },
        }))
        .unwrap()
    }

    #[test]
    fn a_language_is_found_by_code_or_name() {
        let s = meta().transcribe;
        assert_eq!(s.language("en"), Some("English"));
        assert_eq!(s.language("ZH"), Some("Chinese"));
        assert_eq!(s.language("tl"), Some("Filipino"));
        assert_eq!(s.language("french"), Some("French"));
        assert_eq!(s.language("xx"), None);
    }

    #[test]
    fn the_answer_splits_into_language_and_transcript() {
        let s = meta().transcribe;
        assert_eq!(
            s.split("language English<asr_text> Hello.", None),
            (Some("English".into()), "Hello.".into())
        );
        assert_eq!(
            s.split("language None<asr_text>", None),
            (None, String::new())
        );
        assert_eq!(
            s.split(" Bonjour.", Some("French")),
            (Some("French".into()), "Bonjour.".into())
        );
        assert_eq!(s.split("no marker", None), (None, "no marker".into()));
    }

    #[test]
    fn a_stream_shows_the_transcript_past_the_marker() {
        let s = meta().transcribe;
        assert_eq!(s.visible("language Eng", false), None);
        assert_eq!(
            s.visible("language English<asr_text> Hi", false),
            Some("Hi")
        );
        assert_eq!(s.visible(" Hi", true), Some("Hi"));
    }

    #[test]
    fn a_clip_is_heard_as_thirteen_tokens_a_second() {
        let h = meta().audio;
        assert_eq!(h.audio_tokens(100), 13);
        assert_eq!(h.audio_tokens(250), 13 * 2 + h.after_convs(50));
        assert_eq!(h.audio_tokens(0), 0);
    }

    /// 15190 seated rows are 1168 s at 13 a second, of the release's 1200
    /// s (15600 rows): the cutter bounds a piece by the lesser.
    #[test]
    fn seated_rows_are_whole_seconds_of_audio() {
        let h = meta().audio;
        assert_eq!(h.seconds_of(15190), 1168);
        assert_eq!(h.seconds_of(15600), 1200);
        assert!(h.audio_tokens(1168 * 100) <= 15190);
    }
}
