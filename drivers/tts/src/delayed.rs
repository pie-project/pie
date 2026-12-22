//! A speech model that draws every book of a row at once, each book a row
//! behind the one before it: row `r` holds book `j`'s code of frame `r - j`.
//! A request's rows are its voice's frames, the rows of its conditions, the
//! text and a few silent frames, laid as the model's meta states them
//! ([`Pattern`]); the model then says a row at a time, until any book says
//! the code that ends speech. Each frame is decoded once its last book is
//! said ([`crate::codec`]).

use crate::Voices;
use crate::codec::{self, Decoder};
use crate::depth::Turn;
use crate::kv::{Kv, Rows};
use crate::sample::{CodeSampling, Rng};
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one, prefill_cuts};
use inferlet::pieces::{Mark, encode_marked};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// A voice's frames among the rows of the voices' table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Reference {
    pub first: u32,
    pub frames: u32,
}

/// Silence ahead of what is said: a frame's codes, so many times.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Silence {
    pub frame: Vec<u32>,
    pub frames: usize,
}

/// How a request's rows are laid and its codes drawn.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Pattern {
    /// The speech model's reading.
    pub reading: String,
    pub books: usize,
    /// A book's rows of the code table: its `codes`, the code that ends
    /// speech ([`End`]), and `pad`, a book's code in a row it has no frame
    /// for.
    pub stride: u32,
    pub codes: u32,
    pub pad: u32,
    /// The rows of the code table that stand, each alone, for what the
    /// request's conditions are.
    pub conditions: Vec<u32>,
    pub silence: Silence,
    /// The reading of the voices' table.
    pub voice: String,
}

/// The code that ends speech at the frame any one of whose books it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct End {
    pub code: u32,
}

/// What the model's meta states of its speech: the audio's `rate`, its
/// voices, the markers around the text (`turn`), the token of a row with no
/// text (`frame_token`), the most frames a request speaks, its silence
/// among them (`max_frames`), what ends speech, how a code is drawn, how
/// the rows are laid (`delayed`), and its codec.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Meta {
    pub rate: u32,
    pub voices: BTreeMap<String, Reference>,
    pub default_voice: String,
    pub turn: Turn,
    pub frame_token: u32,
    pub max_frames: usize,
    pub end: End,
    pub sampling: CodeSampling,
    pub delayed: Pattern,
    pub codec: codec::Meta,
}

impl Meta {
    /// The speech `meta` states, none where it is no `delayed` one's.
    ///
    /// # Errors
    ///
    /// A key it lacks or states unreadably, or facts that do not agree.
    pub fn of(meta: &Value) -> Result<Option<Meta>> {
        if meta.get("delayed").is_none() {
            return Ok(None);
        }
        let meta = Meta::deserialize(meta).map_err(|why| format!("its meta: {why}"))?;
        let p = &meta.delayed;
        if p.books == 0 || p.silence.frame.len() != p.books {
            return Err(format!(
                "its meta states {} books and a silent frame of {} codes",
                p.books,
                p.silence.frame.len()
            ));
        }
        if p.codes.max(meta.end.code + 1).max(p.pad + 1) > p.stride {
            return Err(format!(
                "its meta states {} rows a book, and codes past them",
                p.stride
            ));
        }
        Ok(Some(meta))
    }
}

impl Voices for Meta {
    type Speaker = Reference;

    fn names(&self) -> Vec<&str> {
        self.voices.keys().map(String::as_str).collect()
    }

    fn speaker(&self, name: &str) -> Option<&Reference> {
        (self.voices.iter())
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v)
    }

    fn default_speaker(&self) -> &str {
        &self.default_voice
    }

    fn language(&self, _name: &str) -> Option<&str> {
        None
    }
}

/// `text` with each run of whitespace that holds more than spaces made one
/// space, as the release reads a line's end.
fn one_line(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(char::is_whitespace) {
        let (word, tail) = rest.split_at(at);
        let next = tail
            .find(|c: char| !c.is_whitespace())
            .unwrap_or(tail.len());
        let (gap, tail) = tail.split_at(next);
        out.push_str(word);
        out.push_str(if gap.chars().all(|c| c == ' ') {
            gap
        } else {
            " "
        });
        rest = tail;
    }
    out + rest
}

/// `frames` (a frame's codes after another's) laid over `rows` rows, book
/// `j` a row behind book `j - 1`, `pad` where a row has no frame of a book.
fn sheared(frames: &[u32], books: usize, rows: usize, pad: u32) -> Vec<u32> {
    let mut out = vec![pad; rows * books];
    for (f, frame) in frames.chunks(books).enumerate() {
        for (j, &code) in frame.iter().enumerate().filter(|(j, _)| f + j < rows) {
            out[(f + j) * books + j] = code;
        }
    }
    out
}

/// A request's rows ahead of what the model says.
pub struct Prompt {
    rows: Rows,
    /// The silent frames' rows, which the frames said go on from.
    silence: Vec<u32>,
}

impl Prompt {
    /// The rows the model reads before it speaks.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows.len()
    }
}

/// The frames of `rows` (a row's codes after another's) whose every book is
/// said, but those from `end` on.
fn complete(rows: usize, books: usize, end: usize) -> usize {
    (rows + 1).saturating_sub(books).min(end)
}

/// Frame `f` of `rows`, each book's code a row below the one before.
fn frame(rows: &[u32], books: usize, f: usize) -> impl Iterator<Item = u32> + '_ {
    (0..books).map(move |j| rows[(f + j) * books + j])
}

/// The first piece's frames, and a later one's: a first one a listener
/// waits little for, then longer ones, which cost the codec less a frame.
const FIRST: usize = 12;
const LATER: usize = 24;

/// The speech model and its codec.
pub struct Talker<'a> {
    meta: &'a Meta,
    lane: Lane,
    markers: [u32; 2],
}

impl<'a> Talker<'a> {
    /// # Errors
    ///
    /// A reading or a marker the model lacks, or one of another geometry.
    pub fn bind(meta: &'a Meta) -> Result<Talker<'a>> {
        meta.codec.held()?;
        let p = &meta.delayed;
        let lane = Lane::of(&p.reading)?;
        let (read, logits) = (lane.input("codes")?.width, lane.width("logits")?);
        if read as usize != p.books || logits != p.books as u32 * p.stride {
            return Err(format!(
                "its meta states {} books of {}, and `{}` reads {read} codes a row and answers \
                 {logits} logits",
                p.books, p.stride, p.reading
            ));
        }
        Ok(Talker {
            meta,
            lane,
            markers: [one(&meta.turn.open)?, one(&meta.turn.close)?],
        })
    }

    /// `text` to be spoken as `voice`: every character of it is text, a
    /// marker it spells among them.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub async fn prompt(&self, text: &str, voice: Reference) -> Result<Prompt> {
        let p = &self.meta.delayed;
        let words = encode_marked(&[(Mark::Data, &one_line(text))])?;
        if words.is_empty() {
            return Err("nothing to say".into());
        }
        let pipe = Pipeline::new();
        let table = Lane::of(&p.voice)?;
        let held = voice.first..voice.first + voice.frames;
        let frames = crate::kv::table(&table, "codes", held, &pipe).await?;
        pipe.close();
        let frames: Vec<u32> = frames.iter().map(|&c| c as u32).collect();
        let token = self.meta.frame_token;
        let mut rows = Rows::new(p.books);
        let behind = voice.frames as usize + p.books - 1;
        rows.frames(&sheared(&frames, p.books, behind, p.pad), p.stride, token);
        for &row in &p.conditions {
            rows.stands(row, token);
        }
        let silent = vec![p.pad; p.books];
        let [open, close] = self.markers;
        for word in std::iter::once(open).chain(words).chain([close]) {
            rows.frames(&silent, p.stride, word);
        }
        let silence = sheared(
            &p.silence.frame.repeat(p.silence.frames),
            p.books,
            p.silence.frames,
            p.pad,
        );
        rows.frames(&silence, p.stride, token);
        Ok(Prompt { rows, silence })
    }

    /// `prompt`'s text spoken, its audio handed to `sink` a piece at a time
    /// as it is decoded. Speech that reaches `most` frames short of its end
    /// is cut there, the text not all said: `cut` is told the frames
    /// spoken, ahead of the last piece.
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses.
    pub async fn speak(
        &self,
        prompt: Prompt,
        most: usize,
        by: CodeSampling,
        seed: u64,
        cut: &mut dyn FnMut(usize),
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let p = &self.meta.delayed;
        let pipe = Pipeline::new();
        let mut decoder = Decoder::new(&self.meta.codec, &pipe).await?;
        let mut kv = Kv::new(self.lane.clone(), 0)?;
        let mut rng = Rng::new(seed);
        let mut read = 0;
        let mut next = prompt.rows;
        let ahead = prompt.silence.len();
        let mut rows = prompt.silence;
        let (mut taken, mut end) = (0, usize::MAX);
        loop {
            let mut logits = self.fire(&mut kv, &next, read, &pipe).await?;
            read += next.len() as u32;
            let row = self.draw(&mut logits, &rows[ahead..], by, &mut rng);
            // The last book to say the end is the one whose frame is first.
            if let Some(j) = row.iter().rposition(|&c| c == self.meta.end.code) {
                end = end.min((rows.len() / p.books).saturating_sub(j));
            }
            next = Rows::new(p.books);
            next.frames(&row, p.stride, self.meta.frame_token);
            rows.extend(row);
            let ready = complete(rows.len() / p.books, p.books, end).min(most);
            let done = ready == end || ready == most;
            if done && ready != end {
                cut(ready);
            }
            if done || ready - taken >= if taken == 0 { FIRST } else { LATER } {
                let codes: Vec<u32> = (taken..ready)
                    .flat_map(|f| frame(&rows, p.books, f))
                    .collect();
                sink(&decoder.decode(&codes, &pipe).await?)?;
                taken = ready;
            }
            if done {
                break;
            }
        }
        sink(&decoder.finish())?;
        pipe.close();
        Ok(())
    }

    /// The logits after `rows`, the next from `from` on: rows past one pass
    /// (a prompt) a pass at a time, the last piece's last row read out.
    async fn fire(&self, kv: &mut Kv, rows: &Rows, from: u32, pipe: &Pipeline) -> Result<Vec<f32>> {
        let cuts = prefill_cuts(rows.len() as u32, inferlet::model::max_pass_rows());
        let pass = match cuts.split_last() {
            Some((last, before)) if !before.is_empty() => {
                for cut in before {
                    let pass = kv.read(&rows.part(cut.clone()), from + cut.start)?;
                    let done = Channel::new([1], dtype::u32);
                    pass.epilogue(move || done.put(iota(1)));
                    pass.submit(pipe).context("the speech model's prefill")?;
                }
                kv.read(&rows.part(last.clone()), from + last.start)?
            }
            _ => kv.read(rows, from)?,
        };
        let width = self.lane.width("logits")?;
        let out = Channel::new([width], dtype::f32);
        pass.epilogue(move || out.put(reshape(intrinsics::output(0, "logits"), [width])));
        pass.submit(pipe).context("the speech model's fire")?;
        out.take_host::<Vec<f32>>().await
    }

    /// A row drawn off `logits`, a code a book, `said` the rows said so far.
    fn draw(&self, logits: &mut [f32], said: &[u32], by: CodeSampling, rng: &mut Rng) -> Vec<u32> {
        let p = &self.meta.delayed;
        let rows = said.len() / p.books;
        let window = match by.repetition_window {
            0 => 0,
            window => rows.saturating_sub(window),
        };
        (logits.chunks_mut(p.stride as usize).enumerate())
            .map(|(book, logits)| {
                for (code, l) in logits.iter_mut().enumerate().skip(p.codes as usize) {
                    if code != self.meta.end.code as usize {
                        *l = f32::NEG_INFINITY;
                    }
                }
                let penalized = by.repetition_books == 0 || book < by.repetition_books;
                let said: Vec<u32> = (window..if penalized { rows } else { window })
                    .map(|row| said[row * p.books + book])
                    .filter(|&code| code < p.codes)
                    .collect();
                by.draw(logits, &said, rng.unit())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_break_is_a_space_and_spaces_are_kept() {
        assert_eq!(one_line("One  two \r\n three\tfour"), "One  two three four");
    }

    #[test]
    fn a_frame_is_read_back_from_the_rows_it_was_laid_over() {
        let frames = [1, 2, 3, 4, 5, 6];
        let rows = sheared(&frames, 3, 4, 9);
        assert_eq!(rows, [1, 9, 9, 4, 2, 9, 9, 5, 3, 9, 9, 6]);
        assert_eq!(complete(4, 3, usize::MAX), 2);
        let back: Vec<u32> = (0..2).flat_map(|f| frame(&rows, 3, f)).collect();
        assert_eq!(back, frames);
        // Fewer rows than books hold no whole frame, and none is past the end.
        assert_eq!(complete(2, 3, usize::MAX), 0);
        assert_eq!(complete(4, 3, 1), 1);
    }
}
