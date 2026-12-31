//! A speech model whose every row is a token of its text beside a frame's
//! codes, a code a book. Its meta states which of two ways a row's codes are
//! drawn ([`Way`]): every book's at once, each book a row behind the one
//! before it, while the tokens drawn beside them say when speech goes on; or
//! one after another by a small transformer over the row's hidden, which, or
//! a code, says when it ends. A request's rows are its prompt, laid as the
//! meta states ([`Run`]), in it the codes of a clip whose voice is spoken in
//! ([`Clip`]); the frames said are decoded as they come ([`crate::codec`]).

use crate::chunk::Chunk;
use crate::clip::whole;
use crate::codec::Stages;
use crate::coming::Coming;
use crate::delayed::{complete, frame, sheared};
use crate::drawn::{Books, Drawing, Handed};
use crate::kv::{Kv, Rows};
use crate::sample::{CodeSampling, Rng};
use crate::speech::Pacing;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::pieces::{Mark, encode_marked};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;

/// A piece of a prompt that is one token by its id, or a text, encoded as
/// one, of literals and of what a request states in the place of these.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Run {
    Token(u32),
    Text(Vec<String>),
}

const TEXT: &str = "{text}";
const INSTRUCTIONS: &str = "{instructions}";
const LANGUAGE: &str = "{language}";
/// The frames the speech is wished to last.
const FRAMES: &str = "{frames}";
/// Where a prompt tells the voice ([`Clip::prompt`], or `unheard`), and in
/// that where the clip's rows stand.
const VOICE: &str = "{voice}";
const CODES: &str = "{codes}";

/// How a clip whose voice is spoken in stands in a prompt: what is told of
/// it, the token beside each of its frames, and the level it is brought to,
/// by no more than `gain_db` either way, where the release brings it to one.
/// A model of `several` voices is told each of them so, in order.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Clip {
    pub prompt: Vec<Run>,
    pub token: u32,
    #[serde(default)]
    pub level: Option<Level>,
    #[serde(default)]
    pub several: Option<Several>,
}

/// The voices of a dialogue, each line led by its speaker's `tag`, their
/// number for `{}` (as in the clip's prompt): so many at `most`, what is told
/// of one given none (`missing`) and `between` two. Speech goes on from the
/// clips, their words ahead of the text, as the release has it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Several {
    pub most: usize,
    pub tag: String,
    pub missing: String,
    pub between: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Level {
    pub dbfs: f32,
    pub gain_db: f32,
}

/// The codec: its rate, channels (a frame's samples by turns) and a frame's
/// samples of each, the readings that make codes audio and those that make
/// audio codes, and the release that holds it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Codec {
    pub rate: u32,
    pub channels: u16,
    pub frame_samples: usize,
    pub stages: Vec<String>,
    pub hears: Vec<String>,
    pub release: String,
}

/// How a row's codes are drawn, and what ends speech.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    Delayed(Delayed),
    Local(Local),
}

/// Every book at once, each a row behind the one before. Beside them a token
/// is drawn: before speech any but `never`; from `start` on `more`, or
/// `last`, whose row holds the last frame's first book and which stands
/// until its last book is said; then `end`. A text that ends at `stop`
/// says nothing.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Delayed {
    pub start: u32,
    pub more: u32,
    pub last: u32,
    pub stop: u32,
    pub never: Vec<u32>,
    pub sampling: CodeSampling,
}

/// One after another by the reading `reading`, a row a code: the first is the
/// body's hidden on the row `seed` of its table, then, where one is stated,
/// the row `start`, then each code but the last. `gate` draws, of the first
/// row, whether a frame is said at all; `end` is the code of a first book
/// that ends speech. `ahead` states a text read beside the frames.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Local {
    pub reading: String,
    pub seed: u32,
    #[serde(default)]
    pub start: Option<u32>,
    #[serde(default)]
    pub gate: Option<CodeSampling>,
    #[serde(default)]
    pub hold: Option<Hold>,
    #[serde(default)]
    pub end: Option<u32>,
    #[serde(default)]
    pub ahead: Option<Ahead>,
}

/// How a gate is held from ending speech too short to have said its text:
/// for the first `pace` frames a token of it, an end less likely than `floor`
/// of going on isn't drawn.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Hold {
    pub floor: f32,
    pub pace: f32,
}

/// A text read a token a frame: its first `rows` tokens stand ahead of
/// speech, the last of them beside the code `first` of the first book, and
/// `pad` is the token of a frame past the text's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Ahead {
    pub rows: usize,
    pub first: u32,
    pub pad: u32,
}

/// How a model that answers a user reads the turns before its reply: what
/// opens the `user`'s and a `reply` after one. A user's words stand the
/// first `ahead` rows before their sound, which runs from beside the code
/// `first` of the first book to `last`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Turns {
    pub user: String,
    pub reply: String,
    pub ahead: usize,
    pub first: u32,
    pub last: u32,
}

/// A turn before the request's: the user's or the model's own, what it says
/// and its frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub user: bool,
    pub text: String,
    pub codes: Vec<u32>,
}

/// What the model's meta states of its speech, under `framed`: the body's
/// reading, a frame's books, a book's rows of the code table, its codes the
/// first `codes` of them and `pad` the one of a row with no frame; the token
/// beside a frame, the prompt and what it tells where no voice is given, how
/// a code is drawn, and the most frames a request speaks. `frames` is the
/// length told where the request wishes none, `chunk` how a long text is
/// spoken in a clip's voice, `cleans` whether a text is cleaned first
/// ([`crate::clean`]), and `goes_on` whether speech goes on from what
/// was said before.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Meta {
    pub reading: String,
    pub books: usize,
    pub stride: u32,
    pub codes: u32,
    pub pad: u32,
    pub token: u32,
    pub prompt: Vec<Run>,
    pub unheard: String,
    #[serde(default)]
    pub clip: Option<Clip>,
    pub sampling: CodeSampling,
    pub max_frames: usize,
    #[serde(default)]
    pub frames: Option<usize>,
    #[serde(default)]
    pub chunk: Option<Chunk>,
    #[serde(default)]
    pub goes_on: bool,
    #[serde(default)]
    pub cleans: bool,
    #[serde(default)]
    pub turns: Option<Turns>,
    pub pacing: Pacing,
    pub way: Way,
    #[serde(skip)]
    pub codec: Option<Codec>,
}

impl Meta {
    /// The speech `meta` states, none where it states no `framed` one.
    ///
    /// # Errors
    ///
    /// A key it lacks or states unreadably, or facts that do not agree.
    pub fn of(meta: &Value) -> Result<Option<Meta>> {
        let Some(framed) = meta.get("framed") else {
            return Ok(None);
        };
        let mut read = Meta::deserialize(framed).map_err(|why| format!("its `framed`: {why}"))?;
        read.codec = Some(crate::speech::stated(meta, "codec")?);
        if read.books == 0 || read.codes.max(read.pad + 1) > read.stride || read.max_frames == 0 {
            return Err(format!(
                "its meta states {} books of {} rows, {} codes and the pad {}",
                read.books, read.stride, read.codes, read.pad
            ));
        }
        if let Way::Local(local) = &read.way
            && local.gate.is_some() == local.end.is_some()
        {
            return Err("its meta states no one thing that ends speech".into());
        }
        Ok(Some(read))
    }

    fn tells(&self, place: &str) -> bool {
        (self.prompt.iter()).any(|run| matches!(run, Run::Text(t) if t.iter().any(|p| p == place)))
    }

    /// Whether its end is held ([`Hold`]).
    pub fn holds_end(&self) -> bool {
        matches!(&self.way, Way::Local(Local { hold: Some(_), .. }))
    }

    /// Its speech ended as its release ends it: held from no end, and a text
    /// in no clip's voice whole.
    pub fn free_end(&mut self) {
        if let Way::Local(local) = &mut self.way {
            local.hold = None;
        }
        if let Some(chunk) = &mut self.chunk {
            chunk.own = false;
        }
    }

    /// How it reads a text a token a frame, where it does.
    #[must_use]
    pub fn ahead(&self) -> Option<Ahead> {
        match &self.way {
            Way::Local(way) => way.ahead,
            Way::Delayed(_) => None,
        }
    }

    /// Whether the model reads a request's `instructions`.
    #[must_use]
    pub fn instructed(&self) -> bool {
        self.tells(INSTRUCTIONS)
    }

    /// Whether it is told the language it speaks.
    #[must_use]
    pub fn told(&self) -> bool {
        self.tells(LANGUAGE)
    }

    /// Whether it is told how long to speak.
    #[must_use]
    pub fn timed(&self) -> bool {
        self.tells(FRAMES)
    }

    /// The voices it speaks in at once.
    #[must_use]
    pub fn voices(&self) -> usize {
        let several = self.clip.as_ref().and_then(|clip| clip.several.as_ref());
        several.map_or(1, |several| several.most)
    }

    /// The codec.
    ///
    /// # Panics
    ///
    /// A meta not read by [`Meta::of`].
    #[must_use]
    pub fn codec(&self) -> &Codec {
        self.codec.as_ref().expect("a meta read whole")
    }
}

/// What a request asks to be spoken: its text, how, in what language, for how
/// many frames, the codes of the clips whose voices it is to be in (a frame's
/// after another's, none for a speaker given no clip), and those of what was
/// said before it, whose words are the first of `text`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Asked<'a> {
    pub text: &'a str,
    pub instructions: Option<&'a str>,
    pub language: Option<&'a str>,
    pub frames: Option<usize>,
    pub voices: &'a [Option<Vec<u32>>],
    pub before: &'a [u32],
    /// Of a text still to come, the tokens ahead of speech, in `text`'s place.
    pub opening: Option<&'a [u32]>,
    pub turns: &'a [Turn],
}

/// A prompt's piece once what is asked is put in its places.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Piece<'a> {
    Token(u32),
    Text(Vec<(Mark, Cow<'a, str>)>),
    Clip(&'a [u32]),
}

/// The pieces of a prompt so far, a text's parts joined until a token or a
/// clip parts them.
#[derive(Default)]
struct Pieces<'a> {
    done: Vec<Piece<'a>>,
    text: Vec<(Mark, Cow<'a, str>)>,
}

impl<'a> Pieces<'a> {
    fn text(&mut self, mark: Mark, text: impl Into<Cow<'a, str>>) {
        self.text.push((mark, text.into()));
    }

    fn end(&mut self) {
        let text = std::mem::take(&mut self.text);
        self.done
            .extend((!text.is_empty()).then_some(Piece::Text(text)));
    }

    fn piece(&mut self, piece: Piece<'a>) {
        self.end();
        self.done.push(piece);
    }

    /// `runs` with what is `asked` in its places: a place left empty tells
    /// `unheard`'s word, as the voice does.
    fn fill(&mut self, meta: &'a Meta, asked: &Asked<'a>, runs: &'a [Run]) {
        for run in runs {
            let parts = match run {
                Run::Token(id) => {
                    self.piece(Piece::Token(*id));
                    continue;
                }
                Run::Text(parts) => parts,
            };
            for part in parts {
                let stated = match part.as_str() {
                    TEXT => Some(asked.text),
                    INSTRUCTIONS => asked.instructions.map(str::trim),
                    LANGUAGE => asked.language.map(str::trim),
                    FRAMES => {
                        let frames = asked.frames.or(meta.frames);
                        let told = frames.map_or(meta.unheard.clone(), |n| n.to_string());
                        self.text(Mark::Control, told);
                        continue;
                    }
                    VOICE => {
                        self.voices(meta, asked);
                        continue;
                    }
                    literal => {
                        self.text(Mark::Control, literal);
                        continue;
                    }
                };
                match stated.filter(|said| !said.is_empty()) {
                    Some(said) => self.text(Mark::Data, said),
                    None => self.text(Mark::Control, meta.unheard.as_str()),
                }
            }
            self.end();
        }
    }

    /// What is told of the voices: each speaker's clip in turn.
    fn voices(&mut self, meta: &'a Meta, asked: &Asked<'a>) {
        let clip = (meta.clip.as_ref()).filter(|_| asked.voices.iter().any(Option::is_some));
        let Some(clip) = clip else {
            if !meta.unheard.is_empty() {
                self.text(Mark::Control, meta.unheard.as_str());
            }
            return;
        };
        for (at, codes) in asked.voices.iter().enumerate() {
            let named = |text: &str| text.replace("{}", &(at + 1).to_string());
            if let Some(several) = clip.several.as_ref().filter(|_| at > 0) {
                self.text(Mark::Control, several.between.as_str());
            }
            let Some(codes) = codes else {
                if let Some(several) = &clip.several {
                    self.text(Mark::Control, named(&several.missing));
                }
                continue;
            };
            for run in &clip.prompt {
                match run {
                    Run::Token(id) => self.piece(Piece::Token(*id)),
                    Run::Text(parts) => {
                        for part in parts {
                            if part == CODES {
                                self.piece(Piece::Clip(codes));
                            } else {
                                self.text(Mark::Control, named(part));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The meta's prompt with what is `asked` in its places.
fn filled<'a>(meta: &'a Meta, asked: &Asked<'a>) -> Vec<Piece<'a>> {
    let mut pieces = Pieces::default();
    pieces.fill(meta, asked, &meta.prompt);
    pieces.done
}

/// A request's rows ahead of speech: each one's codes too, which a penalty
/// counts as said where every book is drawn at once, and the text yet unread.
pub struct Prompt {
    rows: Rows,
    codes: Vec<u32>,
    text: Vec<u32>,
    /// The tokens of the text said.
    tokens: usize,
    /// The frames said before, which speech goes on from.
    before: Vec<u32>,
}

impl Prompt {
    /// The rows the model reads before it speaks.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows.len()
    }
}

/// A user's turn as rows: its `words`, and its `frames` some rows behind.
fn heard(
    words: &[u32],
    frames: &[u32],
    books: usize,
    pad: u32,
    quiet: u32,
    turns: &Turns,
) -> Vec<(Vec<u32>, u32)> {
    let (from, n) = (words.len().min(turns.ahead), frames.len() / books);
    let row = |at: usize| {
        let mut codes = vec![pad; books];
        if at + 1 == from {
            codes[0] = turns.first;
        } else if at == from + n {
            codes[0] = turns.last;
        } else if (from..from + n).contains(&at) {
            codes.copy_from_slice(&frames[(at - from) * books..][..books]);
        }
        (codes, words.get(at).copied().unwrap_or(quiet))
    };
    (0..words.len().max(from + n + 1)).map(row).collect()
}

/// A reply's turn as rows, as it was spoken: the `words` ahead of speech, then
/// each of its `frames` beside the next.
fn spoken(
    words: &[u32],
    frames: &[u32],
    books: usize,
    pad: u32,
    by: Ahead,
) -> Vec<(Vec<u32>, u32)> {
    let from = words.len().min(by.rows);
    let row = |at: usize| {
        let codes = match at.checked_sub(from) {
            Some(frame) => frames[frame * books..][..books].to_vec(),
            None => {
                let mut codes = vec![pad; books];
                if at + 1 == from {
                    codes[0] = by.first;
                }
                codes
            }
        };
        (codes, words.get(at).copied().unwrap_or(by.pad))
    };
    (0..from + frames.len() / books).map(row).collect()
}

/// `samples` at the level a release brings a clip to.
fn leveled(samples: &mut [f32], by: Level) {
    let mean = samples.iter().map(|x| x * x).sum::<f32>() / samples.len().max(1) as f32;
    let gain = by.dbfs - 10.0 * (mean + 1e-9).log10();
    let factor = 10f32.powf(gain.clamp(-by.gain_db, by.gain_db) / 20.0);
    for x in samples {
        *x *= factor;
    }
}

/// The body, and where it has one the small transformer over its rows.
pub struct Talker<'a> {
    meta: &'a Meta,
    body: Lane,
    local: Option<(&'a Local, Lane)>,
}

impl<'a> Talker<'a> {
    /// # Errors
    ///
    /// A reading the model lacks, or one of another geometry.
    pub fn bind(meta: &'a Meta) -> Result<Talker<'a>> {
        let body = Lane::of(&meta.reading)?;
        let codes = meta.books as u32 * meta.stride;
        let (local, logits) = match &meta.way {
            Way::Delayed(_) => (None, body.width("code_logits")?),
            Way::Local(local) => {
                let lane = Lane::of(&local.reading)?;
                let logits = lane.width("logits")?;
                (Some((local, lane)), logits)
            }
        };
        let read = body.input("codes")?.width as usize;
        if read != meta.books || logits < codes {
            return Err(format!(
                "its meta states {} books of {} rows, and `{}` reads {read} codes a row and \
                 answers {logits} logits",
                meta.books, meta.stride, meta.reading
            ));
        }
        Ok(Talker { meta, body, local })
    }

    /// The codes of a clip's `samples`, one channel at the codec's rate.
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses.
    pub async fn hear(&self, mut samples: Vec<f32>) -> Result<Vec<u32>> {
        let (clip, codec) = (self.meta.clip.as_ref(), self.meta.codec());
        if let Some(level) = clip.and_then(|clip| clip.level) {
            leveled(&mut samples, level);
        }
        samples.resize(samples.len().next_multiple_of(codec.frame_samples), 0.0);
        let channels = usize::from(codec.channels);
        let mut rows: Vec<f32> = samples
            .iter()
            .flat_map(|&x| std::iter::repeat_n(x, channels))
            .collect();
        let pipe = Pipeline::new();
        for reading in &codec.hears {
            rows = whole(reading, &rows, 0, &pipe).await?;
        }
        pipe.close();
        if rows.len() != samples.len() / codec.frame_samples * self.meta.books {
            return Err("the codec codes a frame by other books than the model".into());
        }
        Ok(rows.into_iter().map(|code| code as u32).collect())
    }

    /// What is `asked` as the body reads it.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn prompt(&self, asked: &Asked<'_>) -> Result<Prompt> {
        let meta = self.meta;
        let (books, pad) = (meta.books, meta.pad);
        let text = match asked.opening {
            Some(words) => words.to_vec(),
            None if asked.text.trim().is_empty() => Vec::new(),
            None => encode_marked(&[(Mark::Data, asked.text)])?,
        };
        if text.is_empty() {
            return Err("nothing to say".into());
        }
        let mut prompt = Prompt {
            rows: Rows::new(books),
            codes: Vec::new(),
            text: Vec::new(),
            tokens: text.len(),
            before: asked.before.to_vec(),
        };
        let mut row = |codes: &[u32], token: u32| {
            prompt.rows.frames(codes, meta.stride, token);
            prompt.codes.extend(codes);
        };
        let silent = vec![pad; books];
        let mut pieces = filled(meta, asked);
        // The turns before stand ahead of what opens the reply.
        let opens = (meta.turns.as_ref())
            .filter(|_| !asked.turns.is_empty())
            .zip(pieces.pop_if(|_| !asked.turns.is_empty()));
        for piece in pieces {
            match piece {
                Piece::Token(id) => row(&silent, id),
                Piece::Text(run) => {
                    let run: Vec<(Mark, &str)> = run.iter().map(|(m, t)| (*m, &**t)).collect();
                    for word in encode_marked(&run)? {
                        row(&silent, word);
                    }
                }
                Piece::Clip(codes) => {
                    let token = meta.clip.as_ref().map_or(meta.token, |clip| clip.token);
                    let frames = codes.len() / books;
                    let laid = match meta.way {
                        Way::Delayed(_) => sheared(codes, books, frames + books - 1, pad),
                        Way::Local(_) => codes.to_vec(),
                    };
                    for codes in laid.chunks(books) {
                        row(codes, token);
                    }
                }
            }
        }
        if let (Some((turns, opening)), Some(ahead)) = (opens, meta.ahead()) {
            let said = |run: &str| encode_marked(&[(Mark::Control, run)]);
            let mut reply = match opening {
                Piece::Text(run) => {
                    encode_marked(&(run.iter().map(|(m, t)| (*m, &**t))).collect::<Vec<_>>())?
                }
                _ => Vec::new(),
            };
            for turn in asked.turns {
                let opened = if turn.user { said(&turns.user)? } else { reply };
                opened.into_iter().for_each(|word| row(&silent, word));
                let words = encode_marked(&[(Mark::Data, &turn.text)])?;
                let laid = match turn.user {
                    true => heard(&words, &turn.codes, books, pad, ahead.pad, turns),
                    false => spoken(&words, &turn.codes, books, pad, ahead),
                };
                laid.iter().for_each(|(codes, word)| row(codes, *word));
                reply = said(&turns.reply)?;
            }
            reply.into_iter().for_each(|word| row(&silent, word));
        }
        if !asked.before.is_empty() {
            let laid = match &meta.way {
                Way::Delayed(way) => {
                    row(&silent, way.start);
                    sheared(asked.before, books, asked.before.len() / books, pad)
                }
                Way::Local(_) => asked.before.to_vec(),
            };
            for codes in laid.chunks(books) {
                row(codes, meta.token);
            }
        }
        if let Way::Local(Local {
            ahead: Some(by), ..
        }) = &meta.way
        {
            let (ahead, rest) = text.split_at(by.rows.min(text.len()));
            let mut opened = silent.clone();
            opened[0] = by.first;
            for (at, &word) in ahead.iter().enumerate() {
                let codes = if at + 1 == ahead.len() {
                    &opened
                } else {
                    &silent
                };
                row(codes, word);
            }
            prompt.text = rest.to_vec();
        }
        Ok(prompt)
    }

    /// `prompt`'s text spoken, and what is `coming` of it after, its audio
    /// handed to `sink` a piece at a time as it is decoded; the codes said.
    /// Speech that reaches `most` frames short of its end is cut there: `cut`
    /// is told the frames spoken, ahead of the last piece.
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses, or a line that is no more of the text.
    #[allow(clippy::too_many_arguments)]
    pub async fn speak(
        &self,
        prompt: Prompt,
        coming: Option<&mut Coming<'_>>,
        most: usize,
        by: CodeSampling,
        seed: u64,
        cut: &mut dyn FnMut(usize),
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<Vec<u32>> {
        let pipe = Pipeline::new();
        let mut said = Said {
            talker: self,
            codec: Stages::new(&self.meta.codec().stages)?,
            before: prompt.before.len() / self.meta.books,
            frames: prompt.before.clone(),
            taken: 0,
            most,
            cut,
            sink,
        };
        said.recall(&pipe).await?;
        let mut rng = Rng::new(seed);
        match (&self.meta.way, &self.local) {
            (Way::Delayed(way), _) => {
                self.delayed(way, prompt, by, &mut rng, &mut said, &pipe)
                    .await?;
            }
            (Way::Local(_), Some((way, lane))) => {
                self.framed(way, lane, prompt, coming, by, &mut rng, &mut said, &pipe)
                    .await?;
            }
            (Way::Local(_), None) => return Err("the model binds no local reading".into()),
        }
        pipe.close();
        Ok(said.frames.split_off(said.before * self.meta.books))
    }

    /// Speech a frame at a time, each row's codes drawn one after another:
    /// on the device ([`Drawing`]), a frame's passes sent together.
    #[allow(clippy::too_many_arguments)]
    async fn framed(
        &self,
        way: &Local,
        lane: &Lane,
        prompt: Prompt,
        mut coming: Option<&mut Coming<'_>>,
        by: CodeSampling,
        rng: &mut Rng,
        said: &mut Said<'_, '_>,
        pipe: &Pipeline,
    ) -> Result<()> {
        let of = Books {
            books: self.meta.books as u32,
            stride: self.meta.stride,
            codes: self.meta.codes,
            seed: way.seed,
            start: way.start,
            gate: way.gate,
            end: way.end,
            by,
        };
        let drawing = Drawing::new(of, lane, &said.frames)?;
        let mut kv = Kv::new(self.body.clone(), 0)?;
        let mut text = prompt.text.into_iter();
        let read = prompt.rows.len() as u32;
        let mut step = kv.prefill(&prompt.rows, 0, pipe)?;
        let mut last: Option<Handed> = None;
        // The passes of the frame before, whose channels this one's read.
        let mut before: Vec<ForwardPass>;
        for (at, read) in (said.before as u32..).zip(read..) {
            let said_so_far = (at as usize - said.before) as f32;
            let floor = (way
                .hold
                .filter(|hold| said_so_far < hold.pace * prompt.tokens as f32))
            .map_or(0.0, |hold| hold.floor);
            let (frame, passes) = drawing.frame(floor, rng)?;
            drawing.after(&step, &frame, last.map(|last| (last, at - 1)));
            // The body's pass and the frame's, as many to a submission as the
            // runtime takes.
            let slots: Vec<Option<&ForwardPass>> = std::iter::once(&step)
                .chain((passes.iter()).flat_map(|(pass, n)| std::iter::repeat_n(pass, *n)))
                .map(Some)
                .collect();
            for slots in slots.chunks(frame_size()) {
                submit_frame(pipe, slots).context("a frame's passes")?;
            }
            before = (passes.into_iter()).map(|(pass, _)| pass).collect();
            before.iter().for_each(ForwardPass::release_on_drop);
            let handed = frame.handed;
            last = Some(handed);
            let codes = frame.read(of).await?;
            // (its cache is let go ahead of any the codec takes: a load may
            // seat few)
            drop(frame);
            let Some(codes) = codes else {
                return said.finish(false, pipe).await;
            };
            if said.take(codes, pipe).await? {
                return said.finish(true, pipe).await;
            }
            // A text still to come is waited for with every frame heard.
            let word = text.next();
            let waits = word.is_none() && coming.as_ref().is_some_and(|coming| coming.waits());
            if waits {
                said.heard(pipe).await?;
            }
            let word = match (word, &mut coming) {
                (None, Some(coming)) => coming.next().await?,
                (word, _) => word,
            };
            let token = (way.ahead).map_or(self.meta.token, |by| word.unwrap_or(by.pad));
            let mut row = Rows::new(self.meta.books);
            row.frames(&vec![0; self.meta.books], self.meta.stride, token);
            let read_out = Channel::from([0u32]);
            let next = kv.read(
                &self.body,
                &row,
                read,
                &[("codes", &handed.rows)],
                &read_out,
            )?;
            step.release_on_drop();
            before.push(std::mem::replace(&mut step, next));
        }
        Ok(())
    }

    /// `book`'s code off its `logits`: one of its codes, or `end` where one is
    /// stated; `history`, a row's codes after another's, what is penalized.
    fn draw(
        &self,
        logits: &mut [f32],
        book: usize,
        history: &[u32],
        by: CodeSampling,
        end: Option<u32>,
        rng: &mut Rng,
    ) -> u32 {
        let (books, codes) = (self.meta.books, self.meta.codes);
        for (code, l) in (0..).zip(logits.iter_mut()).skip(codes as usize) {
            if Some(code) != end {
                *l = f32::NEG_INFINITY;
            }
        }
        let rows = history.len() / books;
        let from = match by.repetition_window {
            0 => 0,
            window => rows.saturating_sub(window),
        };
        let said: Vec<u32> = if by.repetition_penalty == 1.0 {
            Vec::new()
        } else {
            (from..rows)
                .map(|row| history[row * books + book])
                .filter(|&code| code < codes)
                .collect()
        };
        by.draw(logits, &said, rng.unit())
    }

    /// Speech a row at a time, every book's code of a row drawn at once.
    async fn delayed(
        &self,
        way: &Delayed,
        prompt: Prompt,
        by: CodeSampling,
        rng: &mut Rng,
        said: &mut Said<'_, '_>,
        pipe: &Pipeline,
    ) -> Result<()> {
        let books = self.meta.books;
        let mut kv = Kv::new(self.body.clone(), 0)?;
        let mut history = prompt.codes;
        let (mut next, mut read) = (prompt.rows, 0);
        // The rows of speech so far, and the row whose token was `last`.
        let mut rows = sheared(&prompt.before, books, said.before, self.meta.pad);
        let (mut speaking, mut last) = (said.before > 0, None);
        for silent in 0.. {
            let (mut words, mut codes) = self
                .row(&mut kv, &next, read, way, speaking, last.is_some(), pipe)
                .await?;
            read += next.len() as u32;
            let at = rows.len() / books;
            let token = if last.is_some() {
                way.last
            } else if speaking {
                if silent == 0 {
                    words[1] = f32::NEG_INFINITY;
                }
                match way.sampling.draw(&mut words, &[], rng.unit()) {
                    0 => way.more,
                    _ => way.last,
                }
            } else {
                for &never in way
                    .never
                    .iter()
                    .chain((silent <= books).then_some(&way.stop))
                {
                    words[never as usize] = f32::NEG_INFINITY;
                }
                way.sampling.draw(&mut words, &[], rng.unit())
            };
            let mut row = vec![self.meta.pad; books];
            if speaking {
                let first = last.map_or(0, |last| at - last);
                for book in first..books.min(at + 1) {
                    let logits = &mut codes[book * self.meta.stride as usize..];
                    let logits = &mut logits[..self.meta.stride as usize];
                    row[book] = self.draw(logits, book, &history, by, None, rng);
                }
                rows.extend(&row);
                if token == way.last && last.is_none() {
                    last = Some(at);
                }
                let end = last.map_or(usize::MAX, |last| last + 1);
                let ready = complete(at + 1, books, end);
                while said.frames.len() / books < ready {
                    let codes = frame(&rows, books, said.frames.len() / books).collect();
                    if said.take(codes, pipe).await? {
                        return said.finish(ready < end, pipe).await;
                    }
                }
                if ready == end {
                    return said.finish(false, pipe).await;
                }
            } else if token == way.start {
                speaking = true;
            } else if token == way.stop || silent > said.most {
                return said.finish(false, pipe).await;
            }
            history.extend(&row);
            next = Rows::new(books);
            next.frames(&row, self.meta.stride, token);
        }
        Ok(())
    }

    /// The logits after `rows`, the next from `read` on: the tokens' (once
    /// `speaking`, those of [`Delayed::more`] and [`Delayed::last`] alone;
    /// none once `ending`) and every book's codes'.
    #[allow(clippy::too_many_arguments)]
    async fn row(
        &self,
        kv: &mut Kv,
        rows: &Rows,
        read: u32,
        way: &Delayed,
        speaking: bool,
        ending: bool,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let pass = kv.prefill(rows, read, pipe)?;
        let vocab = self.body.width("logits")?;
        let coded = self.body.width("code_logits")?;
        let two = Channel::from([way.more, way.last]);
        let words = Channel::new([if speaking { 2 } else { vocab }], dtype::f32);
        let codes = Channel::new([coded], dtype::f32);
        pass.epilogue(move || {
            if !ending {
                let all = reshape(intrinsics::output(0, "logits"), [vocab]);
                words.put(if speaking {
                    gather(&all, two.take())
                } else {
                    all
                });
            }
            if speaking {
                codes.put(reshape(intrinsics::output(0, "code_logits"), [coded]));
            }
        });
        pass.submit(pipe).context("the body")?;
        pass.release_on_drop();
        Ok((
            if ending {
                Vec::new()
            } else {
                words.take_host().await?
            },
            if speaking {
                codes.take_host().await?
            } else {
                Vec::new()
            },
        ))
    }
}

/// The frames said, decoded a piece at a time.
struct Said<'a, 'b> {
    talker: &'a Talker<'a>,
    codec: Stages,
    /// The frames said before, the first of `frames`: heard already.
    before: usize,
    frames: Vec<u32>,
    taken: usize,
    most: usize,
    cut: &'b mut dyn FnMut(usize),
    sink: &'b mut dyn FnMut(&[f32]) -> Result<()>,
}

impl Said<'_, '_> {
    /// The frames said before run through the codec, whose later ones read
    /// them, unheard.
    async fn recall(&mut self, pipe: &Pipeline) -> Result<()> {
        if !self.frames.is_empty() {
            self.codec.samples(&self.frames, pipe).await?;
            self.taken = self.before;
        }
        Ok(())
    }

    /// The frames said of what is asked.
    fn count(&self) -> usize {
        self.frames.len() / self.talker.meta.books - self.before
    }

    /// Frame `codes` said; whether it is the last a request may speak.
    async fn take(&mut self, codes: Vec<u32>, pipe: &Pipeline) -> Result<bool> {
        self.frames.extend(codes);
        let said = self.count();
        if said >= self.most {
            return Ok(true);
        }
        let pacing = self.talker.meta.pacing;
        if let Some(end) = pacing.cut(said, self.taken - self.before) {
            self.decode(self.before + end, pipe).await?;
        }
        Ok(false)
    }

    async fn decode(&mut self, end: usize, pipe: &Pipeline) -> Result<()> {
        let books = self.talker.meta.books;
        let codes = &self.frames[self.taken * books..end * books];
        self.taken = end;
        let audio = self.codec.samples(codes, pipe).await?;
        (self.sink)(&audio)
    }

    /// Every frame said decoded.
    async fn heard(&mut self, pipe: &Pipeline) -> Result<()> {
        self.decode(self.before + self.count(), pipe).await
    }

    /// The frames left decoded, speech `short` of its end or at it.
    async fn finish(&mut self, short: bool, pipe: &Pipeline) -> Result<()> {
        if short {
            let said = self.count();
            (self.cut)(said);
        }
        self.heard(pipe).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> Meta {
        serde_json::from_value(serde_json::json!({
            "reading": "lm", "books": 2, "stride": 5, "codes": 4, "pad": 4, "token": 9,
            "prompt": [7, ["voice: ", "{voice}", "\n", "{language}", "{text}"]],
            "unheard": "None",
            "clip": {"prompt": [["<a {}>", "{codes}", "</a>"]], "token": 8},
            "sampling": {"temperature": 1.0}, "max_frames": 9,
            "pacing": {"first": 1, "every": 2},
            "way": {"local": {"reading": "local", "seed": 10, "end": 4}}
        }))
        .unwrap()
    }

    /// The pieces of a prompt, a text's parts joined.
    fn read(meta: &Meta, asked: &Asked<'_>) -> Vec<String> {
        let read = |piece: Piece<'_>| match piece {
            Piece::Token(id) => format!("#{id}"),
            Piece::Text(run) => run.iter().map(|(_, text)| &**text).collect(),
            Piece::Clip(codes) => format!("{codes:?}"),
        };
        filled(meta, asked).into_iter().map(read).collect()
    }

    #[test]
    fn a_turn_s_sound_runs_behind_its_words() {
        let turns = Turns {
            user: String::new(),
            reply: String::new(),
            ahead: 2,
            first: 8,
            last: 9,
        };
        let by = Ahead {
            rows: 2,
            first: 8,
            pad: 7,
        };
        let row = |code, word| (vec![code], word);
        assert_eq!(
            heard(&[1, 2, 3], &[5, 6], 1, 4, 7, &turns),
            [row(4, 1), row(8, 2), row(5, 3), row(6, 7), row(9, 7)]
        );
        assert_eq!(
            spoken(&[1, 2, 3], &[5, 6], 1, 4, by),
            [row(4, 1), row(8, 2), row(5, 3), row(6, 7)]
        );
    }

    #[test]
    fn a_prompt_tells_each_voice_it_is_given() {
        let mut meta = meta();
        let mut asked = Asked {
            text: "Hi <a>",
            ..Asked::default()
        };
        assert_eq!(read(&meta, &asked), ["#7", "voice: None\nNoneHi <a>"]);
        let Piece::Text(run) = &filled(&meta, &asked)[1] else {
            panic!("a text");
        };
        assert_eq!(run.last(), Some(&(Mark::Data, "Hi <a>".into())));
        let voices = [Some(vec![1, 2]), None, Some(vec![3, 4])];
        asked.voices = &voices[..1];
        let told = ["#7", "voice: <a 1>", "[1, 2]", "</a>\nNoneHi <a>"];
        assert_eq!(read(&meta, &asked), told);
        meta.clip.as_mut().unwrap().several = Some(Several {
            most: 3,
            tag: "[S{}] ".into(),
            missing: "<none {}>".into(),
            between: "; ".into(),
        });
        asked.voices = &voices;
        let told = [
            "#7",
            "voice: <a 1>",
            "[1, 2]",
            "</a>; <none 2>; <a 3>",
            "[3, 4]",
            "</a>\nNoneHi <a>",
        ];
        assert_eq!(read(&meta, &asked), told);
    }
}
