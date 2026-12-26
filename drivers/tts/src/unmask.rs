//! Speech unmasked, as a masked discrete-diffusion model speaks: the whole
//! clip's codes, every book of every frame, start masked beside the text's
//! turn, and each step reads them all at once (bidirectionally, the turn and
//! the clip one attention group, the clip alone another for guidance),
//! commits the codes it is surest of, and feeds them back. The codec's
//! readings then turn the frames into audio. The books' geometry is read off
//! the model's lanes; the unmasking, the clip's length, the turn, its voices
//! and languages are its meta's ([`Meta`]).

use crate::sample::{Draw, Form, Rng, argmax, draw, guide_log_probs};
use crate::speech::stated;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::model;
use inferlet::pieces::{Pieces, encode_marked};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// How the clip is unmasked (the release's generation config).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Unmask {
    /// The code that masks a book of a frame.
    pub mask: u32,
    /// The steps the clip is unmasked in.
    pub steps: usize,
    /// The guidance scale: how far a code's log-probability given the turn
    /// is pushed from its log-probability given the clip alone (0: none).
    pub guidance: f32,
    /// The form the release combines the log-probabilities in.
    pub form: Form,
    /// The schedule's time shift (below 1 commits fewer codes early).
    pub t_shift: f32,
    /// What a later book's score loses a book, so earlier books commit first.
    pub book_penalty: f32,
    /// The temperature the positions committed are drawn at (0: the surest).
    pub position_temperature: f32,
    /// The temperature a code is drawn at (0: the argmax).
    pub temperature: f32,
    /// The share of the codes a drawn code is among.
    pub top_share: f32,
}

/// A text against which another's frames are reckoned.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Reference {
    pub text: String,
    pub frames: f32,
}

/// What a character weighs, by its kind.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Weights {
    pub letter: f32,
    pub space: f32,
    pub punctuation: f32,
    pub digit: f32,
    pub mark: f32,
    pub other: f32,
}

/// How many frames a text speaks for: its characters' weight against the
/// reference's, a count under `floor` stretched toward it by the `boost`th
/// root.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Duration {
    pub reference: Reference,
    pub floor: f32,
    pub boost: f32,
    pub weights: Weights,
    /// The letters of these code-point ranges, `[first, last, weight]`,
    /// weigh their own.
    #[serde(default)]
    pub scripts: Vec<(u32, u32, f32)>,
}

impl Duration {
    fn weight(&self, c: char) -> f32 {
        let w = &self.weights;
        let code = c as u32;
        if c.is_whitespace() {
            return w.space;
        }
        if (0x0300..=0x036F).contains(&code)
            || (0x1AB0..=0x1AFF).contains(&code)
            || (0x1DC0..=0x1DFF).contains(&code)
            || (0x20D0..=0x20FF).contains(&code)
            || (0xFE20..=0xFE2F).contains(&code)
        {
            return w.mark;
        }
        if c.is_numeric() {
            return w.digit;
        }
        if c.is_alphabetic() {
            return self
                .scripts
                .iter()
                .find(|(first, last, _)| (*first..=*last).contains(&code))
                .map_or(w.letter, |s| s.2);
        }
        if c.is_ascii_punctuation() || !c.is_alphanumeric() && !c.is_control() {
            return w.punctuation;
        }
        w.other
    }

    fn weigh(&self, text: &str) -> f32 {
        text.chars().map(|c| self.weight(c)).sum()
    }

    /// The frames `text` speaks for, one at least.
    pub fn frames(&self, text: &str) -> usize {
        let per_frame = self.weigh(&self.reference.text) / self.reference.frames;
        if per_frame <= 0.0 {
            return 1;
        }
        let mut frames = self.weigh(text) / per_frame;
        if frames < self.floor && self.floor > 0.0 && self.boost > 0.0 {
            frames = self.floor * (frames / self.floor).powf(1.0 / self.boost);
        }
        (frames as usize).max(1)
    }
}

/// The turn the model reads: its language, its voice's description and the
/// text, each between its markers, and what a part not told says.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Turn {
    pub language: [String; 2],
    pub voice: [String; 2],
    pub text: [String; 2],
    pub unsaid: String,
}

/// What a voice may be described by: the attributes of each category, of
/// which a voice takes one at most, and what joins them, by the language
/// they are spelled in.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Attributes {
    pub categories: Vec<Vec<Attribute>>,
    /// Between two of them, in English and in Chinese.
    pub join: [String; 2],
}

/// An attribute's English and Chinese spelling; an accent has only the
/// one, a dialect only the other.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Attribute {
    #[serde(default)]
    pub en: Option<String>,
    #[serde(default)]
    pub zh: Option<String>,
}

impl Attributes {
    /// The attribute `name` spells and its category.
    fn find(&self, name: &str) -> Option<(usize, &Attribute)> {
        let name = name.to_lowercase();
        let spells = |s: &Option<String>| s.as_deref() == Some(name.as_str());
        (self.categories.iter().enumerate()).find_map(|(i, of)| {
            (of.iter().find(|a| spells(&a.en) || spells(&a.zh))).map(|a| (i, a))
        })
    }

    /// The description the model is told of the attributes `instructions`
    /// names, comma between two, and of `voice`'s in the categories they
    /// leave, as OmniVoice's `_resolve_instruct` writes it: all in
    /// Chinese where one is a dialect or `text` holds Chinese characters,
    /// all in English beside an accent.
    ///
    /// # Errors
    ///
    /// An attribute the model has none of, two of one category, or a
    /// dialect beside an accent.
    pub fn resolve(
        &self,
        voice: Option<&str>,
        instructions: Option<&str>,
        text: &str,
    ) -> Result<Option<String>> {
        let mut held: Vec<(usize, &Attribute)> = Vec::new();
        let names = |said: Option<&'_ str>| -> Vec<String> {
            (said.unwrap_or_default().split([',', '，']))
                .map(|name| name.trim().to_string())
                .filter(|name| !name.is_empty())
                .collect()
        };
        for name in names(instructions) {
            let (category, attribute) = self.find(&name).ok_or_else(|| {
                let all: Vec<&str> = (self.categories.iter().flatten())
                    .filter_map(|a| a.en.as_deref().or(a.zh.as_deref()))
                    .collect();
                format!(
                    "`{name}` describes no voice of this model: it takes any of {}, comma \
                     between two",
                    all.join(", ")
                )
            })?;
            if held.iter().any(|(c, _)| *c == category) {
                return Err(format!(
                    "`{name}` is a second of its kind: a voice takes one"
                ));
            }
            held.push((category, attribute));
        }
        let voiced: Vec<_> = (names(voice).iter())
            .filter_map(|name| self.find(name))
            .filter(|(c, _)| held.iter().all(|(h, _)| h != c))
            .collect();
        held.splice(0..0, voiced);
        let dialect = held.iter().any(|(_, a)| a.en.is_none());
        let accent = held.iter().any(|(_, a)| a.zh.is_none());
        if dialect && accent {
            return Err("a voice takes a Chinese dialect or an English accent, not both".into());
        }
        let han = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
        let zh = dialect || !accent && text.chars().any(han);
        let spelled: Vec<&str> = (held.iter())
            .filter_map(|(_, a)| if zh { &a.zh } else { &a.en }.as_deref())
            .collect();
        Ok((!spelled.is_empty()).then(|| spelled.join(&self.join[usize::from(zh)])))
    }
}

/// A voice: the description the model is told (none: its own pick).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Speaker {
    #[serde(default)]
    pub voice: Option<String>,
}

/// A language the model is told: its English name.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Language {
    pub name: String,
}

/// What the model states of its speech ([`model::meta`]): the audio's
/// `rate` and a frame's samples, the frames its codec's decoder reads past
/// a frame each side (`decode_context`), how it is unmasked, how long a text
/// speaks, the positions its backbone reads (`max_positions`: a turn and
/// its clip together; the decoder's rows stated by the same), its turn,
/// its voices and languages by meta key, the voice an unnamed one speaks
/// in, and the peak its audio is scaled to (none: as decoded).
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub rate: u32,
    pub frame_samples: u32,
    pub decode_context: u32,
    pub unmask: Unmask,
    pub duration: Duration,
    pub max_positions: usize,
    pub turn: Turn,
    pub speakers: BTreeMap<String, Speaker>,
    pub default_speaker: String,
    /// What a request's instructions may describe its voice by.
    pub attributes: Attributes,
    pub languages: BTreeMap<String, Language>,
    pub peak: Option<f32>,
}

impl Meta {
    /// Whether `meta` states an unmasked speech.
    pub fn states(meta: &Value) -> bool {
        meta.get("unmask").is_some()
    }

    /// The speech `meta` states, refused by the key it lacks.
    ///
    /// # Errors
    ///
    /// A key `meta` does not state, or states unreadably.
    pub fn of(meta: &Value) -> Result<Meta> {
        Ok(Meta {
            rate: stated(meta, "rate")?,
            frame_samples: stated(meta, "frame_samples")?,
            decode_context: stated(meta, "decode_context")?,
            unmask: stated(meta, "unmask")?,
            duration: stated(meta, "duration")?,
            max_positions: stated(meta, "max_positions")?,
            turn: stated(meta, "turn")?,
            speakers: stated(meta, "speakers")?,
            default_speaker: stated(meta, "default_speaker")?,
            attributes: stated(meta, "attributes")?,
            languages: stated(meta, "languages")?,
            peak: compat::peak::stated(Some(meta), "meta")?,
        })
    }
}

impl crate::Voices for Meta {
    type Speaker = Speaker;

    fn names(&self) -> Vec<&str> {
        self.speakers.keys().map(String::as_str).collect()
    }

    fn speaker(&self, name: &str) -> Option<&Speaker> {
        self.speakers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, s)| s)
    }

    fn default_speaker(&self) -> &str {
        &self.default_speaker
    }

    fn language(&self, name: &str) -> Option<&str> {
        self.languages
            .iter()
            .find(|(key, l)| key.eq_ignore_ascii_case(name) || l.name.eq_ignore_ascii_case(name))
            .map(|(key, _)| key.as_str())
    }
}

/// The commits of each step: `total` codes over `steps` steps on the
/// shifted schedule, the last step taking what is left.
pub fn schedule(total: usize, steps: usize, shift: f32) -> Vec<usize> {
    let t = |i: usize| {
        let t = i as f32 / steps as f32;
        shift * t / (1.0 + (shift - 1.0) * t)
    };
    let mut left = total;
    (0..steps)
        .map(|step| {
            let n = if step + 1 == steps {
                left
            } else {
                ((total as f32 * (t(step + 1) - t(step))).ceil() as usize).min(left)
            };
            left -= n;
            n
        })
        .collect()
}

/// What to say, and how.
pub struct Speech<'a> {
    pub text: &'a str,
    /// The voice's description, none for the model's own.
    pub voice: Option<&'a str>,
    /// The language's meta key, none for the model to find.
    pub language: Option<&'a str>,
    pub max_frames: usize,
    pub seed: u64,
    /// The temperature a code is drawn at.
    pub temperature: f32,
}

/// The model's unmasking program, as the model bound states it.
pub struct Unmasker {
    text: Lane,
    audio: Lane,
    quantize: Lane,
    decode: Lane,
    books: usize,
    /// A book's codes (its logits' width), the mask among them.
    vocab: usize,
    /// The quantizer's inputs, a book's codes each, in order.
    book_inputs: Vec<String>,
    meta: Meta,
}

impl Unmasker {
    /// The model's unmasking program: its readings, the books' geometry they
    /// read, and `meta`'s.
    ///
    /// # Errors
    ///
    /// A reading the model lacks, or a geometry its lanes do not hold.
    pub fn bind(meta: &Meta) -> Result<Unmasker> {
        let text = Lane::on("lm", Some("text"))?;
        let audio = Lane::on("lm", Some("audio"))?;
        let quantize = Lane::of("codec.quantize")?;
        let decode = Lane::of("codec.decode")?;
        if text.decl.state || audio.decl.state {
            return Err("the `lm` lane holds state: it is not read whole each step".into());
        }
        let books = audio.input("codes")?.width as usize;
        audio.input("code_weights")?;
        let logits = only(&audio)?.width as usize;
        if books == 0 || !logits.is_multiple_of(books) {
            return Err(format!("{logits} logits are not {books} books'"));
        }
        let vocab = logits / books;
        if meta.unmask.mask as usize >= vocab {
            return Err(format!(
                "this model's meta masks with {}, past a book's {vocab} codes",
                meta.unmask.mask
            ));
        }
        let book_inputs: Vec<String> = quantize
            .decl
            .inputs
            .iter()
            .filter(|i| i.axis == model::InputAxis::Row && i.width == 1)
            .map(|i| i.name.clone())
            .collect();
        if book_inputs.len() != books {
            return Err(format!(
                "the codec quantizes {} books, and the model speaks {books}",
                book_inputs.len()
            ));
        }
        let latent = only(&quantize)?.width;
        let into = decode
            .decl
            .inputs
            .iter()
            .find(|i| i.axis == model::InputAxis::Voxel)
            .ok_or("the `codec.decode` lane takes no voxel input")?;
        if into.width != latent {
            return Err(format!(
                "the codec quantizes to {latent} columns, and decodes from {}",
                into.width
            ));
        }
        only(&decode)?;
        if meta.unmask.steps == 0 {
            return Err("this model's meta unmasks in no steps".into());
        }
        Ok(Unmasker {
            text,
            audio,
            quantize,
            decode,
            books,
            vocab,
            book_inputs,
            meta: meta.clone(),
        })
    }

    /// The rate it speaks at.
    pub fn rate(&self) -> u32 {
        self.meta.rate
    }

    /// The turn's tokens: its language, voice and text, each between its
    /// markers, every character of the request's text.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn turn(&self, speech: &Speech<'_>) -> Result<Vec<u32>> {
        let t = &self.meta.turn;
        let text = speech.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            return Err("nothing to say".into());
        }
        let mut turn = Pieces::new();
        for (marks, said) in [
            (&t.language, speech.language.unwrap_or(&t.unsaid)),
            (&t.voice, speech.voice.unwrap_or(&t.unsaid)),
            (&t.text, text.as_str()),
        ] {
            turn.control(&marks[0]).data(said).control(&marks[1]);
        }
        Ok(turn.try_encode(encode_marked)?.tokens)
    }

    /// The frames `text` speaks for, at most `most`.
    pub fn frames(&self, text: &str, most: usize) -> usize {
        self.meta.duration.frames(text).min(most).max(1)
    }

    /// The meta it was bound by.
    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    /// `speech` spoken over `turn` in `frames` frames: its audio whole,
    /// mono samples at [`Unmasker::rate`] in [-1, 1].
    pub async fn speak(
        &self,
        speech: &Speech<'_>,
        turn: &[u32],
        frames: usize,
    ) -> Result<Vec<f32>> {
        let pipe = Pipeline::new();
        let u = self.meta.unmask;
        let (books, vocab, t) = (self.books, self.vocab, frames);
        let n = turn.len() as u32;
        let mut rng = Rng::new(speech.seed);
        // `codes[book * t + frame]`, all masked to begin.
        let mut codes = vec![u.mask; books * t];
        let ones = vec![1f32; t * books];
        let width = (books * vocab) as u32;
        for k in schedule(books * t, u.steps, u.t_shift) {
            // The clip's rows: a frame's books, each its own book's code.
            let rows: Vec<i32> = (0..t)
                .flat_map(|f| {
                    let codes = &codes;
                    (0..books).map(move |b| (b * vocab) as i32 + codes[b * t + f] as i32)
                })
                .collect();
            let pass = ForwardPass::new();
            // The turn and its clip one group, the clip alone another, each
            // lane's rows at the positions its group reads them at.
            let at = |lane: &Lane, at: u32, from: u32, rows: u32| -> Result<()> {
                if lane.input("positions").is_ok() {
                    let positions: Vec<i32> = (from..from + rows).map(|p| p as i32).collect();
                    let ch = Channel::from_shaped([rows, 1], positions.as_slice());
                    pass.input(at, "positions", &ch)?;
                }
                Ok(())
            };
            self.text.switch(&pass, 0)?;
            pass.group(0, 0)?;
            at(&self.text, 0, 0, n)?;
            for (lane, group, from) in [(1u32, 0u32, n), (2, 1, 0)] {
                self.audio.switch(&pass, lane)?;
                pass.group(lane, group)?;
                // A channel binds one lane: each its own.
                let shape = [t as u32, books as u32];
                pass.input(lane, "codes", &Channel::from_shaped(shape, rows.as_slice()))?;
                let weights = Channel::from_shaped(shape, ones.as_slice());
                pass.input(lane, "code_weights", &weights)?;
                at(&self.audio, lane, from, t as u32)?;
            }
            let tokens = Channel::from_iter(turn.iter().map(|&x| x as i32));
            pass.embed(&tokens, &Channel::from([0u32, n, n, n]))?;
            let name = only(&self.audio)?.name.clone();
            let (given, alone) = (
                Channel::new([t as u32, width], dtype::f32),
                Channel::new([t as u32, width], dtype::f32),
            );
            let rows_t = t as u32;
            pass.epilogue(move || {
                given.put(intrinsics::output_rows(1, &name, rows_t));
                alone.put(intrinsics::output_rows(2, &name, rows_t));
            });
            pass.submit(&pipe).context("an unmasking step")?;
            let mut c = given.take_host::<Vec<f32>>().await?;
            let mut a = alone.take_host::<Vec<f32>>().await?;
            if k == 0 {
                continue;
            }
            // Each masked code's draw and score, `[book * t + frame]`.
            let mut drawn = vec![0u32; books * t];
            let mut scores = vec![f32::NEG_INFINITY; books * t];
            for f in 0..t {
                for b in 0..books {
                    let at = b * t + f;
                    if codes[at] != u.mask {
                        continue;
                    }
                    let span = f * books * vocab + b * vocab..f * books * vocab + (b + 1) * vocab;
                    let (code, score) = judge(
                        &mut c[span.clone()],
                        &mut a[span],
                        &u,
                        b,
                        speech.temperature,
                        &mut rng,
                    );
                    drawn[at] = code;
                    scores[at] = score;
                }
            }
            let mut order: Vec<usize> = (0..books * t)
                .filter(|&i| scores[i] > f32::NEG_INFINITY)
                .collect();
            order.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]));
            for &at in order.iter().take(k) {
                codes[at] = drawn[at];
            }
        }
        let audio = self.hear(&codes, t, &pipe).await;
        pipe.close();
        audio
    }

    /// The audio of the clip's `codes` (`[book * t + frame]`), scaled to the
    /// meta's peak and clamped to [-1, 1].
    async fn hear(&self, codes: &[u32], t: usize, pipe: &Pipeline) -> Result<Vec<f32>> {
        let tt = t as u32;
        let books: Vec<Vec<i32>> = (0..self.books)
            .map(|b| {
                codes[b * t..(b + 1) * t]
                    .iter()
                    .map(|&c| c as i32)
                    .collect()
            })
            .collect();
        let inputs: Vec<(&str, &[i32])> = self
            .book_inputs
            .iter()
            .zip(&books)
            .map(|(name, book)| (name.as_str(), book.as_slice()))
            .collect();
        let latent = only(&self.quantize)?;
        let width = latent.width;
        let latents = self
            .quantize
            .clip(tt, &inputs, &[(latent.name.as_str(), tt)], pipe)
            .await?
            .remove(0);

        // The decoder reads at most the frames its input seats a pass: the
        // clip in pieces, each read with the frames its decoder reaches past
        // it.
        let out = only(&self.decode)?;
        let (name, channels) = (out.name.clone(), out.width);
        let fs = self.meta.frame_samples as usize;
        let into = self
            .decode
            .decl
            .inputs
            .iter()
            .find(|i| i.axis == model::InputAxis::Voxel)
            .ok_or("the `codec.decode` lane takes no voxel input")?;
        let w = width as usize;
        let mut wave = Vec::with_capacity(t * fs);
        for piece in pieces(
            t,
            into.rows
                .and_then(model::RowCount::most)
                .map_or(t, |most| most as usize),
            self.meta.decode_context as usize,
        )? {
            let frames = (piece.read.end - piece.read.start) as u32;
            let samples = frames * fs as u32;
            let heard = self
                .decode
                .clip(
                    frames,
                    &[(
                        into.name.as_str(),
                        &latents[piece.read.start * w..piece.read.end * w],
                    )],
                    &[(name.as_str(), samples)],
                    pipe,
                )
                .await?
                .remove(0);
            // The audio is the decoder's first channel.
            let heard: Vec<f32> = heard.iter().step_by(channels as usize).copied().collect();
            let from = (piece.own.start - piece.read.start) * fs;
            wave.extend_from_slice(&heard[from..from + (piece.own.end - piece.own.start) * fs]);
        }
        if let Some(peak) = self.meta.peak {
            compat::peak::to_peak(&mut wave, peak);
        }
        Ok(wave.into_iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}

/// The one output `lane` writes.
fn only(lane: &Lane) -> Result<&model::OutputDecl> {
    match lane.decl.outputs.as_slice() {
        [one] => Ok(one),
        outs => Err(format!(
            "the `{}` lane writes {} outputs, not one",
            lane.reading,
            outs.len()
        )),
    }
}

/// A masked code's draw, and the score its position is committed by. The
/// code is drawn off `cond`'s logits guided from `uncond`'s in
/// log-probability space (`u`'s guidance), never the mask: the likeliest
/// at temperature 0, else at `temperature` among the likeliest
/// `u.top_share` of the codes. The score is the likeliest code's
/// log-probability whatever was drawn, as the release scores a position,
/// less book `book`'s penalty, and Gumbel-noised at the position
/// temperature.
fn judge(
    cond: &mut [f32],
    uncond: &mut [f32],
    u: &Unmask,
    book: usize,
    temperature: f32,
    rng: &mut Rng,
) -> (u32, f32) {
    guide_log_probs(u.form, cond, uncond, u.guidance);
    cond[u.mask as usize] = f32::NEG_INFINITY;
    let best = argmax(cond);
    let code = if temperature > 0.0 {
        let by = Draw {
            top_share: u.top_share,
            ..Draw::at(temperature)
        };
        draw(cond, by, rng.unit())
    } else {
        best
    };
    let mut score = cond[best as usize] - book as f32 * u.book_penalty;
    if u.position_temperature > 0.0 {
        score = score / u.position_temperature + rng.gumbel();
    }
    (code, score)
}

/// A piece of a clip decoded in one pass: the frames it reads, and its
/// own among them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub read: std::ops::Range<usize>,
    pub own: std::ops::Range<usize>,
}

/// The pieces `t` frames decode in, a pass reading at most `most` frames,
/// `context` of them past its own on each side the clip has.
///
/// # Errors
///
/// A pass too short to read a frame of its own beside its context.
pub fn pieces(t: usize, most: usize, context: usize) -> Result<Vec<Piece>> {
    let own = most.saturating_sub(2 * context);
    if own == 0 {
        return Err(format!(
            "the codec decodes {most} frames a pass, and reads {context} past a frame each side"
        ));
    }
    if t <= most {
        return Ok(vec![Piece {
            read: 0..t,
            own: 0..t,
        }]);
    }
    Ok((0..t)
        .step_by(own)
        .map(|a| {
            let b = (a + own).min(t);
            Piece {
                read: a.saturating_sub(context)..(b + context).min(t),
                own: a..b,
            }
        })
        .collect())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::sample::log_softmax;

    /// `models/omnivoice.poem`'s meta, its scripts left out.
    pub(crate) const OMNIVOICE: &str = r#"{
        "rate": 24000,
        "frame_samples": 960,
        "decode_context": 16,
        "max_positions": 40960,
        "unmask": {"mask": 1024, "steps": 32, "guidance": 2.0, "form": "push", "t_shift": 0.1,
            "book_penalty": 5.0, "position_temperature": 5.0, "temperature": 0.0,
            "top_share": 0.1},
        "duration": {"reference": {"text": "Nice to meet you.", "frames": 25},
            "floor": 50, "boost": 3,
            "weights": {"letter": 1.0, "space": 0.2, "punctuation": 0.5, "digit": 3.5,
                "mark": 0.0, "other": 1.0},
            "scripts": [[13312, 40959, 3.0]]},
        "turn": {"language": ["<|lang_start|>", "<|lang_end|>"],
            "voice": ["<|instruct_start|>", "<|instruct_end|>"],
            "text": ["<|text_start|>", "<|text_end|>"], "unsaid": "None"},
        "speakers": {"auto": {}, "female": {"voice": "female"}},
        "default_speaker": "auto",
        "attributes": {
            "categories": [
                [{"en": "male", "zh": "男"}, {"en": "female", "zh": "女"}],
                [{"en": "low pitch", "zh": "低音调"}],
                [{"en": "british accent"}],
                [{"zh": "四川话"}],
            ],
            "join": [", ", "，"],
        },
        "languages": {"en": {"name": "english"}, "zh": {"name": "chinese"}},
        "peak": 0.5
    }"#;

    pub(crate) fn omnivoice() -> Meta {
        Meta::of(&serde_json::from_str(OMNIVOICE).unwrap()).unwrap()
    }

    #[test]
    fn a_text_speaks_for_its_weight_and_a_short_one_is_stretched() {
        let d = omnivoice().duration;
        // 53.9 against the reference's 14.1 over 25 frames: 95 frames.
        let fox = "The quick brown fox jumps over the lazy dog near the river bank.";
        assert_eq!(d.frames(fox), 95);
        // 14.1 is 25 frames, under the floor of 50: 50 * (25 / 50)^(1/3).
        assert_eq!(d.frames("Nice to meet you."), 39);
        assert_eq!(d.frames("你好"), 29);
    }

    #[test]
    fn a_clip_past_a_pass_decodes_in_pieces_each_read_with_its_context() {
        let p = |read: std::ops::Range<usize>, own: std::ops::Range<usize>| Piece { read, own };
        assert_eq!(pieces(60, 68, 16).unwrap(), vec![p(0..60, 0..60)]);
        // 36 frames of their own a pass, 16 more each side the clip has.
        assert_eq!(
            pieces(95, 68, 16).unwrap(),
            vec![p(0..52, 0..36), p(20..88, 36..72), p(56..95, 72..95)]
        );
        assert!(pieces(95, 32, 16).is_err());
    }

    #[test]
    fn the_schedule_commits_every_code_by_its_last_step() {
        let s = schedule(760, 32, 0.1);
        assert_eq!(s.len(), 32);
        assert_eq!(s.iter().sum::<usize>(), 760);
        // A small shift commits few codes early and most late.
        assert!(s[0] < s[31], "{s:?}");
        assert_eq!(schedule(3, 4, 1.0), vec![1, 1, 1, 0]);
    }

    /// The release rounds each step's commits up, `min(ceil(total * (t[s +
    /// 1] - t[s])), left)`, the last step taking what is left
    /// (k2-fsa/OmniVoice `_generate_iterative`); these are its schedules,
    /// where rounding to nearest would commit `[3, 3, 4]` of 10.
    #[test]
    fn a_step_commits_its_share_of_the_codes_rounded_up_as_the_release_does() {
        assert_eq!(schedule(10, 3, 1.0), vec![4, 4, 2]);
        assert_eq!(schedule(64, 8, 0.1), vec![1, 2, 2, 3, 4, 6, 12, 34]);
        assert_eq!(
            schedule(320, 32, 0.1),
            vec![
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8, 9, 11, 13, 16,
                20, 26, 35, 50, 62
            ]
        );
    }

    /// The release scores a position by its likeliest code's
    /// log-probability, `log_probs.max(dim=-1)`, whatever code a
    /// temperature drew (k2-fsa/OmniVoice `_predict_tokens_with_scoring`):
    /// a drawn code less likely than the best scores as the best does.
    #[test]
    fn a_position_scores_its_likeliest_code_whatever_code_is_drawn() {
        let u = Unmask {
            mask: 3,
            guidance: 0.0,
            book_penalty: 5.0,
            position_temperature: 0.0,
            top_share: 1.0,
            ..omnivoice().unmask
        };
        let logits = [2.0f32, 1.9, 0.0, 9.0];
        // Normalized over every code, the mask's too, as the release's are
        // before the mask is struck out.
        let mut best = logits;
        log_softmax(&mut best);
        let mut rng = Rng::new(3);
        let mut others = 0;
        for _ in 0..200 {
            let (mut c, mut a) = (logits, logits);
            let (code, score) = judge(&mut c, &mut a, &u, 1, 5.0, &mut rng);
            assert_ne!(code, u.mask, "the mask is never drawn");
            others += usize::from(code != 0);
            // Book 1 loses one book's penalty.
            assert!((score - (best[0] - 5.0)).abs() < 1e-5, "{code}: {score}");
        }
        assert!(others > 0, "a temperature of 5 draws past the best");
        let (mut c, mut a) = (logits, logits);
        assert_eq!(judge(&mut c, &mut a, &u, 0, 0.0, &mut rng).0, 0);
    }

    #[test]
    fn a_meta_states_every_key_or_is_refused_by_the_one_it_lacks() {
        let meta: Value = serde_json::from_str(OMNIVOICE).unwrap();
        assert!(Meta::states(&meta));
        let mut lacking = meta.clone();
        lacking.as_object_mut().unwrap().remove("turn");
        assert!(Meta::of(&lacking).unwrap_err().contains("`turn`"));
        let mut plain = meta;
        plain.as_object_mut().unwrap().remove("peak");
        assert_eq!(Meta::of(&plain).unwrap().peak, None);
    }

    #[test]
    fn a_voice_is_described_by_one_attribute_of_a_kind() {
        let attributes = omnivoice().attributes;
        let told = |voice, said, text| attributes.resolve(voice, Some(said), text);
        let is = |s: &str| Ok(Some(s.to_string()));
        // The instructions' over the voice's of the same kind.
        assert_eq!(
            told(Some("female"), "Male， low pitch", "Hi"),
            is("male, low pitch")
        );
        assert_eq!(
            told(Some("female"), "british accent", "你好"),
            is("female, british accent")
        );
        assert_eq!(told(Some("female"), "low pitch", "你好"), is("女，低音调"));
        assert_eq!(told(None, "male, 四川话", "Hi"), is("男，四川话"));
        assert_eq!(attributes.resolve(None, None, "Hi"), Ok(None));
        for refused in ["cheerful", "male, female", "british accent, 四川话"] {
            assert!(told(None, refused, "Hi").is_err(), "{refused}");
        }
    }
}
