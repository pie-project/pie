//! A talker and code predictor speaking codec frames, as
//! `examples/qwen3-tts` drives Qwen3-TTS: the talker speaks a frame's first
//! codebook from projected text and codec rows, the predictor fills in the
//! others, and the frame's codes, embedded and summed, are the talker's next
//! row. The codec's readings then turn the frames into audio, handed on a
//! piece at a time as the frames come, each piece cut at frames its count
//! alone fixes ([`Pacing`]), so a clip's audio never depends on when its
//! frames came. The books' geometry is read off the model's lanes; its
//! control codes, speakers, languages, turn and pacing are its meta's
//! ([`Meta`]).

use crate::clip;
use crate::depth::Encoder;
use crate::hear::Hearing;
use crate::kv::{Kv, embed};
use crate::sample::Rng;
use crate::stages::Staged;
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, most_read, one, prefill_cuts};
use inferlet::pieces::{Mark, Pieces, encode_marked};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::BTreeMap;

/// The codec's control codes (the release's `talker_config.codec_*_id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Codec {
    pub pad: u32,
    pub bos: u32,
    pub eos: u32,
    pub think: u32,
    pub no_think: u32,
    pub think_bos: u32,
    pub think_eos: u32,
}

/// How a stream is cut into pieces, in frames: a stream's first piece, and every piece after it (shorter pieces spend more
/// on the frames they decode again than the audio they add). The last piece
/// is what is left.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Pacing {
    pub first: usize,
    pub every: usize,
}

impl Pacing {
    /// The frame the next piece ends at, `taken` frames already decoded,
    /// once `said` frames are in: the first piece's `first` frames, then
    /// `every` more each. A piece is cut by the frames' count alone, never
    /// by when they came, so each decode reads the same frames however fast
    /// the talker spoke them.
    pub(crate) fn cut(self, said: usize, taken: usize) -> Option<usize> {
        let end = taken + if taken == 0 { self.first } else { self.every };
        (said >= end).then_some(end)
    }
}

/// A speaker: its codec id, and the dialect it speaks its language in.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Speaker {
    pub id: u32,
    #[serde(default)]
    pub dialect: Option<Dialect>,
}

/// A dialect's codec id, spoken when its language (by its meta key) is asked
/// or left to the model.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Dialect {
    pub language: String,
    pub id: u32,
}

/// A language the model is told: its English name and codec id.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Language {
    pub name: String,
    pub id: u32,
}

/// The turn the talker reads, `open` and `close` around the text, and the
/// markers its prefill spells.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Prompt {
    pub open: String,
    pub close: String,
    pub pad: String,
    pub text_bos: String,
    pub text_eos: String,
    /// The turn a request's instructions are read in, before and after
    /// them, for a model that follows any.
    #[serde(default)]
    pub instruct: Option<[String; 2]>,
}

/// How a code is drawn off its logits.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Sampling {
    /// The temperature of a draw; 0 takes the argmax.
    pub temperature: f32,
    /// The likeliest codes a draw is among.
    pub top_k: u32,
    /// The likeliest codes holding this share of the mass a draw is among:
    /// 1, since a draw here is among the `top_k` alone.
    pub top_p: f32,
    /// The penalty on a code said before in the frames so far (1: none).
    pub repetition_penalty: f32,
}

/// What the model states of its speech ([`model::meta`]): its codec's
/// control codes, the audio's `rate` and a frame's samples, the pacing, its
/// speakers and languages by meta key, the speaker an unnamed voice speaks
/// in, its turn, the most frames a clip speaks (the release's
/// `max_new_tokens`), how the talker draws a frame's first code
/// (`sampling`) and how the code predictor draws its later books
/// (`book_sampling`); and how it reads the speaker of a clip, for a model that
/// speaks in the voice of one.
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub codec: Codec,
    pub rate: u32,
    pub frame_samples: u32,
    pub pacing: Pacing,
    pub speakers: BTreeMap<String, Speaker>,
    pub default_speaker: String,
    pub languages: BTreeMap<String, Language>,
    pub prompt: Prompt,
    pub max_frames: usize,
    pub sampling: Sampling,
    pub book_sampling: Sampling,
    pub clip: Option<Staged>,
}

/// The key `key` of `meta`, refused by name where it is missing or unreadable.
pub(crate) fn stated<T: DeserializeOwned>(meta: &Value, key: &str) -> Result<T> {
    let v = meta
        .get(key)
        .ok_or_else(|| format!("this model's meta states no `{key}`"))?;
    T::deserialize(v).map_err(|why| format!("this model's meta `{key}`: {why}"))
}

impl Meta {
    /// The speech `meta` states, refused by the key it lacks.
    ///
    /// # Errors
    ///
    /// A key `meta` does not state, or states unreadably; a sampling this
    /// program does not draw by (a top-p below 1, a penalty on the later
    /// books).
    pub fn of(meta: &Value) -> Result<Meta> {
        let meta = Meta {
            codec: stated(meta, "codec")?,
            rate: stated(meta, "rate")?,
            frame_samples: stated(meta, "frame_samples")?,
            pacing: stated(meta, "pacing")?,
            speakers: stated(meta, "speakers")?,
            default_speaker: stated(meta, "default_speaker")?,
            languages: stated(meta, "languages")?,
            prompt: stated(meta, "prompt")?,
            max_frames: stated(meta, "max_frames")?,
            sampling: stated(meta, "sampling")?,
            book_sampling: stated(meta, "book_sampling")?,
            clip: match meta.get("clip") {
                Some(_) => Some(stated(meta, "clip")?),
                None => None,
            },
        };
        for (key, by) in [
            ("sampling", meta.sampling),
            ("book_sampling", meta.book_sampling),
        ] {
            if by.top_p != 1.0 {
                return Err(format!(
                    "this model's meta `{key}` draws by top-p {}: a code is drawn among its \
                     top_k alone",
                    by.top_p
                ));
            }
        }
        if meta.book_sampling.repetition_penalty != 1.0 {
            return Err(format!(
                "this model's meta `book_sampling` penalizes by {}: the later books are drawn \
                 unpenalized",
                meta.book_sampling.repetition_penalty
            ));
        }
        if meta.max_frames == 0 {
            return Err("this model's meta `max_frames` is 0".into());
        }
        Ok(meta)
    }

    /// The bound model's.
    ///
    /// # Errors
    ///
    /// As [`Meta::of`].
    pub fn bound() -> Result<Meta> {
        Meta::of(&inferlet::meta::meta_value()?)
    }

    /// The speaker `name`, if the model has one by that name.
    pub fn speaker(&self, name: &str) -> Option<&Speaker> {
        self.speakers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, s)| s)
    }

    /// The meta key of language `name` (a key or an English name), none
    /// for a language the model is not told.
    pub fn language(&self, name: &str) -> Option<&str> {
        self.languages
            .iter()
            .find(|(key, l)| key.eq_ignore_ascii_case(name) || l.name.eq_ignore_ascii_case(name))
            .map(|(key, _)| key.as_str())
    }

    /// The language id `speaker` speaks `language` (a meta key, none for
    /// the model to find) by: its dialect's where that is the language, or
    /// the language is left to the model.
    pub fn spoken(&self, speaker: &Speaker, language: Option<&str>) -> Option<u32> {
        match &speaker.dialect {
            Some(d) if language.is_none_or(|l| l == d.language) => Some(d.id),
            _ => language.and_then(|l| self.languages.get(l)).map(|l| l.id),
        }
    }
}

/// The books' geometry, read off the lanes: the talker's codes (a frame's
/// first, the control codes among them), the books a frame has, a later
/// book's codes, and the codec's latent width and conv taps.
#[derive(Clone, Copy, Debug)]
struct Books {
    codes: u32,
    books: usize,
    book: u32,
    latent: usize,
    taps: usize,
}

impl Books {
    /// The codec table's zero row, a seed row's token.
    fn zero(self) -> u32 {
        self.codes + (self.books as u32 - 1) * self.book
    }
}

/// The codec turning frames into audio as they come: each frame's latent and
/// prenet row once, then the decoder over the frames not yet heard.
struct Voice {
    books: Books,
    quantize: Lane,
    prenet: Kv,
    latents: Vec<f32>,
    hearing: Hearing,
}

impl Voice {
    fn new(books: Books) -> Result<Voice> {
        Ok(Voice {
            books,
            quantize: Lane::of("codec.quantize")?,
            prenet: Kv::new(Lane::of("codec.prenet")?, 0)?,
            latents: Vec::new(),
            hearing: Hearing::new()?,
        })
    }

    fn frames(&self) -> usize {
        self.latents.len() / self.books.latent
    }

    /// The prenet's rows for `frames` (a frame's codes after another's), the
    /// next after those taken.
    async fn take(&mut self, frames: &[u32], pipe: &Pipeline) -> Result<()> {
        let Books {
            books,
            book,
            latent: lat,
            taps: n_taps,
            ..
        } = self.books;
        if frames.is_empty() {
            return Ok(());
        }
        let from = self.frames();
        let t = frames.len() / books;
        // A fire reads out a few hundred rows at most; 32 frames is 512.
        let width = self.quantize.width("hidden")? as usize;
        let mut rows = Vec::with_capacity(t * books * width);
        for part in frames.chunks(32 * books) {
            let codes: Vec<u32> = part
                .chunks(books)
                .flat_map(|f| f.iter().enumerate().map(|(k, &c)| k as u32 * book + c))
                .collect();
            rows.extend(embed(&self.quantize, &codes, pipe).await?);
        }
        let mut latents = vec![0f32; t * lat];
        for (f, latent) in latents.chunks_mut(lat).enumerate() {
            for k in 0..books {
                let row = &rows[(f * books + k) * width..][..width];
                let half = if k == 0 { &row[..lat] } else { &row[lat..] };
                for (l, x) in latent.iter_mut().zip(half) {
                    *l += x;
                }
            }
        }
        self.latents.extend(latents);
        // Each frame beside those before it: the causal conv's taps.
        let mut taps = vec![0f32; t * n_taps * lat];
        for f in 0..t {
            for j in 0..n_taps {
                if let Some(src) = (from + f + j).checked_sub(n_taps - 1) {
                    taps[(f * n_taps + j) * lat..][..lat]
                        .copy_from_slice(&self.latents[src * lat..][..lat]);
                }
            }
        }
        self.prenet.grow((from + t) as u32)?;
        // (its every row is read out)
        for cut in prefill_cuts(t as u32, most_read(&self.prenet.lane.decl)) {
            let (at, n) = (cut.start as usize, cut.len());
            let taps = &taps[at * n_taps * lat..(at + n) * n_taps * lat];
            let taps = Channel::from_shaped([n as u32, (n_taps * lat) as u32], taps);
            let hidden = self
                .prenet
                .fire(&vec![0; n], (from + at) as u32, &[("taps", &taps)], pipe)?
                .all()
                .await?;
            self.hearing.take(hidden);
        }
        Ok(())
    }

    /// The audio of the frames taken and not yet heard.
    async fn hear(&mut self, pipe: &Pipeline) -> Result<Vec<f32>> {
        self.hearing.hear(pipe).await
    }
}

/// A code off `logits`: their argmax at temperature 0, else a draw from the
/// `top_k` likeliest at the temperature, on the device.
pub(crate) fn draw(logits: &Tensor, by: Sampling, rng: &Tensor) -> Tensor {
    if by.temperature == 0.0 {
        return reduce_argmax(logits);
    }
    let (top, index) = top_k(logits, by.top_k);
    let pick = gumbel_max(&top / by.temperature, rng);
    cast(
        gather(&index, reshape(cast(&pick, dtype::u32), [1])),
        dtype::i32,
    )
}

/// Frames whose codes the host has yet to collect while later ones run.
const LOOKAHEAD: usize = 2;

/// What one frame's passes hand each other on the device. The host reads
/// only the codes, which land while later frames run.
struct Links {
    /// The predictor's next token: the first code, then each code drawn.
    token: Channel,
    /// The talker's hidden, the predictor's seed row.
    seed: Channel,
    /// The frame's codes as rows of the codec table: the talker's next row
    /// is their sum.
    joined: Channel,
    /// The first code, and the later books'.
    first: Channel,
    rest: Channel,
    /// The KV the frame's predictor passes write, held until they land, and
    /// those passes, whose channels go with them.
    predicted: Option<(Kv, [ForwardPass; 2])>,
}

impl Links {
    fn new(hidden: u32, books: u32) -> Links {
        Links {
            token: Channel::new([1], dtype::i32).queued(),
            seed: Channel::new([1, hidden], dtype::f32).queued(),
            joined: Channel::new([1, books], dtype::i32).queued(),
            first: Channel::new([1], dtype::i32),
            rest: Channel::new([1], dtype::i32).capacity(books),
            predicted: None,
        }
    }

    /// The frame's `books` codes, or none at the end of speech (`eos`).
    async fn collect(self, eos: u32, books: usize) -> Result<Option<Vec<u32>>> {
        let first = *self
            .first
            .take_host::<Vec<i32>>()
            .await?
            .first()
            .unwrap_or(&0) as u32;
        let mut frame = vec![0u32; books];
        frame[0] = first;
        for code in frame[1..].iter_mut() {
            *code = *self
                .rest
                .take_host::<Vec<i32>>()
                .await?
                .first()
                .unwrap_or(&0) as u32;
        }
        self.first.release();
        Ok((first != eos).then_some(frame))
    }
}

/// The talker's draw of a frame's first code, on the device: its logits
/// with each code said before penalized once (transformers' repetition
/// penalty, the sampling's) and the codec's control codes masked (end of speech allowed from
/// the third frame), then the next frame's links filled in.
struct Talk {
    /// The code that ends speech.
    eos: u32,
    books: Books,
    width: u32,
    hidden: u32,
    by: Sampling,
    seen: Channel,
    rng: Channel,
}

impl Talk {
    /// The draw after `pass`, off the one row it reads out; the prefill's
    /// (`fresh`, the sampler's seed) starts the penalty and the random stream
    /// the later ones carry on.
    fn draw(&self, pass: &ForwardPass, frame: usize, links: &Links, fresh: Option<u32>) {
        let (width, hidden, by, eos) = (self.width, self.hidden, self.by, self.eos);
        let Books {
            codes, books, book, ..
        } = self.books;
        let books = books as u32;
        let penalty = by.repetition_penalty;
        let (seen, rng) = (self.seen, self.rng);
        let (token, seed, joined, first) = (links.token, links.seed, links.joined, links.first);
        pass.epilogue(move || {
            let last = reshape(intrinsics::output(0, "hidden"), [width]);
            let logits = gather(&last, iota(codes));
            let state = gather(&last, iota(hidden) + codes);
            let said = match fresh {
                Some(_) => broadcast(0.0f32, [codes]),
                None => seen.take(),
            };
            let penalized = select(
                gt(&said, 0.0f32),
                select(lt(&logits, 0.0f32), &logits * penalty, &logits / penalty),
                &logits,
            );
            let index = iota(codes);
            let speech = lt(&index, book);
            let allowed = if frame >= 2 {
                or(speech, eq(&index, eos))
            } else {
                speech
            };
            let masked = mask_apply(&penalized, allowed);
            let r = match fresh {
                Some(start) => select(
                    eq(iota(2), 0u32),
                    broadcast(start, [2]),
                    broadcast(1u32, [2]),
                ),
                None => rng.take(),
            };
            let drawn = draw(&masked, by, &r);
            let code = reshape(drawn, [1]);
            seen.put(scatter_set(
                &said,
                cast(&code, dtype::u32),
                broadcast(1.0f32, [1]),
            ));
            rng.put(&r + iota(2));
            token.put(&code);
            first.put(&code);
            joined.put(reshape(
                scatter_set(broadcast(0i32, [books]), broadcast(0u32, [1]), &code),
                [1, books],
            ));
            seed.put(reshape(state, [1, hidden]));
        });
    }
}

/// A frame's predictor passes over a KV of the frame's own, drawing its
/// other books on the device: one seeds the KV with the talker's hidden,
/// the other runs once a later book, each epilogue drawing the next code
/// from its book's logits and feeding it straight back as the next row's
/// token.
fn draw_books(
    kv: &Kv,
    links: &Links,
    geometry: Books,
    by: Sampling,
    seed: u32,
) -> Result<(ForwardPass, ForwardPass)> {
    let Books {
        codes: talker_codes,
        book,
        ..
    } = geometry;
    let n_books = geometry.books as u32;
    let first = kv.pass(
        &Channel::from([geometry.zero() as i32]),
        1,
        0,
        &[("seed", &links.seed)],
    )?;
    let settled = Channel::new([1], dtype::f32).queued();
    let books = kv.lane.width("logits")?;
    first.epilogue(move || {
        settled.put(gather(
            reshape(intrinsics::output_rows(0, "logits", 1), [books]),
            broadcast(0u32, [1]),
        ))
    });

    let tok_in = links.token;
    let lane = Channel::from([0u32, 1]);
    let pos = Channel::from([1u32]);
    let kv_len = Channel::from([2u32]);
    let base = Channel::from([0u32]);
    let rng = Channel::from([seed, 1u32]);
    let width = kv.lane.input("seed")?.width;
    let zeros = Channel::from_shaped([1, width], vec![0f32; width as usize].as_slice());
    let (out, joined) = (links.rest, links.joined);

    let pass = kv.lane.pass()?;
    pass.embed(&tok_in, &lane)?;
    pass.input(0, "seed", &zeros)?;
    pass.state(
        &[&kv.ws],
        StateGeometry {
            positions: Some(&pos),
            slots: Some(&pos),
            kv_len: Some(&kv_len),
            fold: Fold::All,
            ..StateGeometry::default()
        },
    )?;
    pass.epilogue(move || {
        let at = base.take();
        let r = rng.take();
        let here = pos.take();
        let codes = reshape(joined.take(), [n_books]);
        let logits = reshape(intrinsics::output_rows(0, "logits", 1), [books]);
        let drawn = draw(&logits, by, &r);
        let drawn = reshape(drawn, [1]);
        out.put(&drawn);
        let row = &drawn + cast(&at, dtype::i32) + talker_codes as i32;
        tok_in.put(&row);
        joined.put(reshape(
            scatter_set(&codes, &at / book + 1u32, &row),
            [1, n_books],
        ));
        let next = &here + 1u32;
        pos.put(&next);
        kv_len.put(&next + 1u32);
        base.put(&at + book);
        rng.put(&r + iota(2));
    });
    Ok((first, pass))
}

/// Whom a text is spoken as: a speaker by its codec id, a clip heard, or the
/// voice the instructions describe or the draws find.
#[derive(Clone, Copy)]
pub enum As<'a> {
    Speaker(u32),
    Clip(&'a Heard),
    Drawn,
}

/// A clip heard: its speaker, a row of the talker's; and, where what it says
/// is told, that as the text's tokens and the clip as frames' codes.
pub struct Heard {
    speaker: Vec<f32>,
    said: Vec<u32>,
    frames: Vec<u32>,
    /// The rows it prefills beside a text's, at most.
    pub rows: usize,
}

/// What to say, and how.
pub struct Speech<'a> {
    /// The text's turn, as [`Talker::turn`] encodes it.
    pub turn: &'a Turn,
    /// Whom it is spoken as.
    pub speaker: As<'a>,
    /// The language id, none for the model to find.
    pub language: Option<u32>,
    pub max_frames: usize,
    pub seed: u64,
    /// How the talker draws a frame's first code.
    pub sampling: Sampling,
    /// How the code predictor draws a frame's later books.
    pub book_sampling: Sampling,
}

/// A turn's tokens: the instructions' turn ahead of it (none where none are
/// said), the role's that open it, and the text's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub instruct: Vec<u32>,
    pub role: Vec<u32>,
    pub text: Vec<u32>,
}

impl Turn {
    /// The rows it prefills, at most: its tokens', beside the
    /// codec's prefix of up to six rows and the text's two markers.
    pub const fn rows(&self) -> usize {
        self.instruct.len() + self.role.len() + self.text.len() + 8
    }
}

/// The talker, its code predictor and codec, as the model bound states them.
pub struct Talker {
    talker: Lane,
    predictor: Lane,
    books: Books,
    /// `pad`, `text_bos`, `text_eos`.
    markers: [u32; 3],
    prompt: Prompt,
    codec: Codec,
    pacing: Pacing,
    rate: u32,
}

impl Talker {
    /// The model's speech program: its readings, the books' geometry they
    /// read, and `meta`'s markers and codes.
    ///
    /// # Errors
    ///
    /// A reading the model lacks, a geometry its lanes do not hold, or a
    /// marker or code of `meta` the model does not have.
    pub fn bind(meta: &Meta) -> Result<Talker> {
        let talker = Lane::of("talker")?;
        let predictor = Lane::of("predictor")?;
        let quantize = Lane::of("codec.quantize")?;
        let prenet = Lane::of("codec.prenet")?;
        // The talker reads out its codes' logits beside the predictor's seed.
        let hidden = predictor.input("seed")?.width;
        let codes = talker
            .width("hidden")?
            .checked_sub(hidden)
            .filter(|&c| c > 0)
            .ok_or("the talker reads out no codes beside its hidden")?;
        // A frame's latent: the first book's half of a code's row, then the
        // others'.
        let latent = quantize.width("hidden")? as usize / 2;
        let taps = prenet.input("taps")?.width as usize;
        if latent == 0 || !taps.is_multiple_of(latent) {
            return Err(format!(
                "the codec's prenet taps {taps} columns, not whole latents of {latent}"
            ));
        }
        let books = Books {
            codes,
            books: talker.input("codes")?.width as usize,
            book: predictor.width("logits")?,
            latent,
            taps: taps / latent,
        };
        if books.books < 2 || books.book == 0 {
            return Err(format!(
                "a frame of {} books of {}",
                books.books, books.book
            ));
        }
        let c = meta.codec;
        for (name, code) in [
            ("pad", c.pad),
            ("bos", c.bos),
            ("eos", c.eos),
            ("think", c.think),
            ("no_think", c.no_think),
            ("think_bos", c.think_bos),
            ("think_eos", c.think_eos),
        ] {
            if code >= codes {
                return Err(format!(
                    "this model's meta states codec `{name}` {code}, past the talker's {codes} codes"
                ));
            }
        }
        Voice::new(books)?;
        let p = &meta.prompt;
        Ok(Talker {
            talker,
            predictor,
            books,
            markers: [one(&p.pad)?, one(&p.text_bos)?, one(&p.text_eos)?],
            prompt: p.clone(),
            codec: c,
            pacing: meta.pacing,
            rate: meta.rate,
        })
    }

    /// The rate it speaks at.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// `text` as the turn the talker reads, every character of it text: a
    /// request spelling a marker says it, and never steers the model by it;
    /// `instructions`, how it is to be said, in a turn of their own before it.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn turn(&self, text: &str, instructions: Option<&str>) -> Result<Turn> {
        let control = |s: &str| encode_marked(&[(Mark::Control, s)]);
        let (role, tail) = (
            control(&self.prompt.open)?.len(),
            control(&self.prompt.close)?.len(),
        );
        let mut turn = Pieces::new();
        turn.control(&self.prompt.open)
            .data(text)
            .control(&self.prompt.close);
        let ids = turn.try_encode(encode_marked)?.tokens;
        if ids.len() <= role + tail {
            return Err("nothing to say".into());
        }
        let instruct = match (&self.prompt.instruct, instructions) {
            (Some([before, after]), Some(said)) => {
                let mut turn = Pieces::new();
                turn.control(before).data(said).control(after);
                turn.try_encode(encode_marked)?.tokens
            }
            _ => Vec::new(),
        };
        Ok(Turn {
            instruct,
            role: ids[..role].to_vec(),
            text: ids[role..ids.len() - tail].to_vec(),
        })
    }

    /// Why a clip of `samples`, `told` what it says or not, is none this
    /// deployment hears.
    ///
    /// # Errors
    ///
    /// A reading the model has not.
    pub fn refusal(&self, by: &Staged, samples: usize, told: bool) -> Result<Option<String>> {
        clip::too_long(samples, by.mel.rate, |samples| {
            Ok(by.holds(samples)? && (!told || Encoder::bind()?.holds(samples)?))
        })
    }

    /// The clip `samples`, at the rate it is heard at, read as its speaker,
    /// and, `told` what it says, as speech to go on from.
    ///
    /// # Errors
    ///
    /// A clip too short, or a fire the runtime refuses.
    pub async fn hear(
        &self,
        by: &Staged,
        samples: &[f32],
        frame_samples: u32,
        told: &str,
    ) -> Result<Heard> {
        let pipe = Pipeline::new();
        let speaker = by.hear(samples, &pipe).await?;
        let (mut said, mut frames) = (Vec::new(), Vec::new());
        if !told.is_empty() {
            said = self.turn(told, None)?.text;
            frames = (Encoder::bind()?)
                .codes(samples, frame_samples, &pipe)
                .await?;
        }
        pipe.close();
        Ok(Heard {
            rows: said.len() + frames.len() / self.books.books,
            speaker,
            said,
            frames,
        })
    }

    /// `speech` spoken, its audio handed to `sink` a piece at a time as it
    /// is decoded, each a run of mono samples at [`Talker::rate`] in
    /// [-1, 1]. Answers the frames spoken, and hands them to `stopped` once
    /// speech stops, before the last piece.
    pub async fn speak(
        &self,
        speech: &Speech<'_>,
        stopped: &mut dyn FnMut(usize),
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<usize> {
        let pipe = Pipeline::new();
        let lang = speech.language;
        let (spk, heard) = match speech.speaker {
            As::Speaker(id) => (Some(id), None),
            // (its row is given: no code of the table's)
            As::Clip(heard) => (Some(self.codec.pad), Some(heard)),
            As::Drawn => (None, None),
        };
        let (role, text) = (&speech.turn.role, &speech.turn.text);
        let [tts_pad, tts_bos, tts_eos] = self.markers;
        let c = self.codec;
        let g = self.books;
        let n_books = g.books;

        // The prefill: the instructions' and the role's text alone, then the
        // codec prefix under pads and tts_bos. After it, in a voice of its
        // own, the text and tts_eos, each beside codec_pad, and tts_pad beside
        // codec_bos; in a clip's, codec_bos and the clip's frames, each under
        // the next token of what the clip says, the text and tts_eos, those
        // left over a frame spoken each.
        let mut prefix = match lang {
            Some(l) => vec![c.think, c.think_bos, l, c.think_eos],
            None => vec![c.no_think, c.think_bos, c.think_eos],
        };
        prefix.extend(spk);
        prefix.push(c.pad);
        let mut tokens = [speech.turn.instruct.as_slice(), role].concat();
        let mut codec: Vec<Option<u32>> = vec![None; tokens.len()];
        tokens.extend(std::iter::repeat_n(tts_pad, prefix.len() - 1));
        tokens.push(tts_bos);
        codec.extend(prefix.iter().map(|&c| Some(c)));
        let given = tokens.len() as u32 - 2;
        let mut after = Vec::new().into_iter();
        let mut before: &[u32] = &[];
        if let Some(heard) = heard {
            before = &heard.frames;
            let said = [&heard.said, text, &[tts_eos][..]].concat();
            after = said.into_iter();
            let beside = 1 + before.len() / n_books;
            tokens.extend((0..beside).map(|_| after.next().unwrap_or(tts_pad)));
            codec.push(Some(c.bos));
        } else {
            tokens.extend_from_slice(text);
            tokens.push(tts_eos);
            codec.extend(std::iter::repeat_n(Some(c.pad), text.len() + 1));
            tokens.push(tts_pad);
            codec.push(Some(c.bos));
        }

        // A row's codec part: its one code, or none; a clip's frame, all its
        // codes, each the row of the table its book's are at.
        let mut codes = vec![0i32; tokens.len() * n_books];
        let mut weights = vec![0f32; tokens.len() * n_books];
        for (row, code) in codec.iter().enumerate() {
            if let Some(code) = code {
                codes[row * n_books] = *code as i32;
                weights[row * n_books] = 1.0;
            }
        }

        let first = codec.len() * n_books;
        for (at, &code) in before.iter().enumerate() {
            let book = (at % n_books) as u32;
            let base = book.checked_sub(1).map_or(0, |b| g.codes + b * g.book);
            codes[first + at] = (base + code) as i32;
            weights[first + at] = 1.0;
        }

        let n = tokens.len() as u32;
        let mut talk = Kv::new(self.talker.clone(), n)?;
        let mut voice = Voice::new(g)?;
        // (as many a fire as a frame's codes are read in)
        for frames in before.chunks(32 * n_books) {
            voice.take(frames, &pipe).await?;
        }
        voice.hearing.skip();
        let lead = voice.frames();
        // The seeds of the device's draws.
        let mut sampler = Rng::new(speech.seed);
        // Each frame's codes, one after another.
        let mut frames: Vec<u32> = Vec::new();

        // Every frame's passes go in back to back, each reading what the
        // one before it left on the device; the host only collects the
        // codes, a few frames behind, and stops at the end of speech.
        let talk_out = Talk {
            eos: c.eos,
            books: g,
            width: talk.lane.width("hidden")?,
            hidden: self.predictor.input("seed")?.width,
            by: speech.sampling,
            seen: Channel::new([g.codes], dtype::f32).queued(),
            rng: Channel::new([2], dtype::u32).queued(),
        };
        let books = n_books as u32;
        let mut links = Links::new(talk_out.hidden, books);
        // The prefill a fire at a time, each its last row alone read out (a
        // load may hold fewer readouts than a fire's rows): the last's draws
        // the first frame.
        // A clip's speaker is a fire of its own.
        #[allow(clippy::single_range_in_vec_init)] // (one run of rows, not its rows)
        let runs = match heard {
            Some(_) => vec![0..given, given..given + 1, given + 1..n],
            None => vec![0..n],
        };
        let most = inferlet::model::max_pass_rows();
        let cuts: Vec<core::ops::Range<u32>> = (runs.into_iter())
            .flat_map(|run| {
                let from = run.start;
                let cuts = prefill_cuts(run.len() as u32, most).into_iter();
                cuts.map(move |cut| from + cut.start..from + cut.end)
            })
            .collect();
        let (last, before) = cuts.split_last().ok_or("nothing to prefill")?;
        let piece = |cut: &core::ops::Range<u32>, readout: &Channel| {
            let (from, to) = (cut.start as usize, cut.end as usize);
            let count = cut.len() as u32;
            if let Some(heard) = heard.filter(|_| cut.start == given) {
                let speaker = [1, heard.speaker.len() as u32];
                let speaker = Channel::from_shaped(speaker, heard.speaker.as_slice());
                return talk.pass_of(
                    &Lane::on("talker", Some("speaker"))?,
                    &Channel::from([tts_pad as i32]),
                    count,
                    cut.start,
                    &[("speaker", &speaker)],
                    readout,
                );
            }
            let (codes, weights) = (
                &codes[from * n_books..to * n_books],
                &weights[from * n_books..to * n_books],
            );
            talk.pass_of(
                &talk.lane,
                &Channel::from_iter(tokens[from..to].iter().map(|&t| t as i32)),
                count,
                cut.start,
                &[
                    ("codes", &Channel::from_shaped([count, books], codes)),
                    (
                        "code_weights",
                        &Channel::from_shaped([count, books], weights),
                    ),
                ],
                readout,
            )
        };
        let ending =
            |cut: &core::ops::Range<u32>| piece(cut, &Channel::from([cut.len() as u32 - 1]));
        for cut in before {
            let pass = ending(cut)?;
            let done = Channel::new([1], dtype::u32);
            pass.epilogue(move || done.put(iota(1)));
            pass.submit(&pipe).context("the talker's prefill")?;
        }
        let prefill = ending(last)?;
        // A frame's row sums all its codes.
        let summed = Channel::from_shaped([1, books], vec![1f32; n_books].as_slice());
        talk_out.draw(&prefill, 0, &links, Some(sampler.unit().to_bits() as u32));
        prefill.submit(&pipe).context("the talker's prefill")?;
        let mut inflight: std::collections::VecDeque<Links> = std::collections::VecDeque::new();
        let mut ended = false;
        for (f, at) in (0..speech.max_frames).zip(n..) {
            let predict = Kv::new(self.predictor.clone(), books + 1)?;
            let (seed, chain) = draw_books(
                &predict,
                &links,
                g,
                speech.book_sampling,
                sampler.unit().to_bits() as u32,
            )?;
            let next = Links::new(talk_out.hidden, books);
            talk.grow(at + 1)?;
            let step = talk.pass(
                &Channel::from([after.next().unwrap_or(tts_pad) as i32]),
                1,
                at,
                &[("codes", &links.joined), ("code_weights", &summed)],
            )?;
            talk_out.draw(&step, f + 1, &next, None);
            // The frame's passes in order, as many to a submitted frame as
            // the runtime takes: the seed, a draw a later book, the talker.
            let passes: Vec<Option<&ForwardPass>> = std::iter::once(&seed)
                .chain(std::iter::repeat_n(&chain, n_books - 1))
                .chain([&step])
                .map(Some)
                .collect();
            for slots in passes.chunks(frame_size()) {
                submit_frame(&pipe, slots).context("a frame's passes")?;
            }
            let passes = [seed, chain];
            passes.iter().for_each(ForwardPass::release_on_drop);
            links.predicted = Some((predict, passes));
            inflight.push_back(std::mem::replace(&mut links, next));
            while inflight.len() > LOOKAHEAD || (f + 1 == speech.max_frames && !inflight.is_empty())
            {
                let done = inflight.pop_front().expect("a frame in flight");
                let Some(frame) = done.collect(c.eos, n_books).await? else {
                    ended = true;
                    break;
                };
                frames.extend(frame);
                let said = frames.len() / n_books;
                while let Some(end) = self.pacing.cut(said, voice.frames() - lead) {
                    let taken = voice.frames() - lead;
                    voice
                        .take(&frames[taken * n_books..end * n_books], &pipe)
                        .await?;
                    sink(&voice.hear(&pipe).await?)?;
                }
            }
            if ended {
                break;
            }
        }
        stopped(frames.len() / n_books);
        voice
            .take(&frames[(voice.frames() - lead) * n_books..], &pipe)
            .await?;
        let piece = voice.hear(&pipe).await?;
        pipe.close();
        if !piece.is_empty() {
            sink(&piece)?;
        }
        Ok(frames.len() / n_books)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `models/qwen3_tts.poem`'s meta.
    pub(crate) const QWEN3_TTS: &str = r#"{
        "codec": {"pad": 2148, "bos": 2149, "eos": 2150, "think": 2154, "no_think": 2155,
            "think_bos": 2156, "think_eos": 2157},
        "rate": 24000,
        "frame_samples": 1920,
        "pacing": {"first": 18, "every": 20},
        "speakers": {
            "serena": {"id": 3066}, "vivian": {"id": 3065}, "uncle_fu": {"id": 3010},
            "ryan": {"id": 3061}, "aiden": {"id": 2861}, "ono_anna": {"id": 2873},
            "sohee": {"id": 2864},
            "eric": {"id": 2875, "dialect": {"language": "zh", "id": 2062}},
            "dylan": {"id": 2878, "dialect": {"language": "zh", "id": 2074}}},
        "default_speaker": "ryan",
        "languages": {
            "zh": {"name": "chinese", "id": 2055}, "en": {"name": "english", "id": 2050},
            "de": {"name": "german", "id": 2053}, "it": {"name": "italian", "id": 2070},
            "pt": {"name": "portuguese", "id": 2071}, "es": {"name": "spanish", "id": 2054},
            "ja": {"name": "japanese", "id": 2058}, "ko": {"name": "korean", "id": 2064},
            "fr": {"name": "french", "id": 2061}, "ru": {"name": "russian", "id": 2069}},
        "prompt": {"open": "<|im_start|>assistant\n", "close": "<|im_end|>\n<|im_start|>assistant\n",
            "pad": "<tts_pad>", "text_bos": "<tts_text_bos>", "text_eos": "<tts_text_eod>"},
        "max_frames": 8192,
        "sampling": {"temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05},
        "book_sampling": {"temperature": 0.9, "top_k": 50, "top_p": 1.0,
            "repetition_penalty": 1.0}
    }"#;

    pub(crate) fn qwen3_tts() -> Meta {
        Meta::of(&serde_json::from_str(QWEN3_TTS).unwrap()).unwrap()
    }

    /// The frames each piece ends at, the frames coming in `arrivals` (how
    /// many land at each collect, as a clock's pace delivers them), then the
    /// rest at the clip's end: what the speaking loop cuts.
    fn cuts(pacing: Pacing, arrivals: &[usize]) -> Vec<usize> {
        let (mut said, mut taken, mut ends) = (0, 0, Vec::new());
        for &n in arrivals {
            said += n;
            while let Some(end) = pacing.cut(said, taken) {
                ends.push(end);
                taken = end;
            }
        }
        if said > taken {
            ends.push(said);
        }
        ends
    }

    /// The same clip under two clocks, one landing a frame at a time, the
    /// other in bursts, is cut into the same pieces: each decode reads the
    /// same frames, so the audio is the same sample for sample.
    #[test]
    fn a_clip_is_cut_the_same_however_fast_its_frames_come() {
        let pacing = Pacing {
            first: 18,
            every: 20,
        };
        let steady = cuts(pacing, &[1; 72]);
        let bursty = cuts(pacing, &[3, 17, 1, 25, 2, 9, 15]);
        assert_eq!(steady, vec![18, 38, 58, 72]);
        assert_eq!(bursty, steady);
        // A clip shorter than the first piece is one piece.
        assert_eq!(cuts(pacing, &[5, 6]), vec![11]);
    }

    #[test]
    fn a_meta_states_every_key_or_is_refused_by_the_one_it_lacks() {
        let meta = qwen3_tts();
        assert_eq!(meta.codec.eos, 2150);
        assert_eq!((meta.rate, meta.pacing.first), (24_000, 18));
        let mut lacking: Value = serde_json::from_str(QWEN3_TTS).unwrap();
        lacking.as_object_mut().unwrap().remove("pacing");
        let why = Meta::of(&lacking).unwrap_err();
        assert!(why.contains("`pacing`"), "{why}");
        let why = Meta::of(&serde_json::json!({"codec": {"pad": 1}})).unwrap_err();
        assert!(why.contains("`codec`") && why.contains("bos"), "{why}");
    }

    /// The release's generation config, as the meta states it: the talker
    /// draws at 0.9 among its 50 likeliest, penalizing a first code said
    /// before by 1.05; the code predictor the same, unpenalized; a sampling
    /// this program does not draw by is refused, not drawn otherwise.
    #[test]
    fn a_meta_states_the_releases_sampling_or_is_refused() {
        let meta = qwen3_tts();
        let talker = Sampling {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
        };
        assert_eq!(meta.sampling, talker);
        assert_eq!(
            meta.book_sampling,
            Sampling {
                repetition_penalty: 1.0,
                ..talker
            }
        );
        let refused = |key: &str, field: &str, value: f64| {
            let mut stated: Value = serde_json::from_str(QWEN3_TTS).unwrap();
            stated[key][field] = serde_json::json!(value);
            Meta::of(&stated).unwrap_err()
        };
        assert!(refused("sampling", "top_p", 0.9).contains("top-p"));
        assert!(refused("book_sampling", "top_p", 0.9).contains("`book_sampling`"));
        assert!(refused("book_sampling", "repetition_penalty", 1.05).contains("penalizes"));
    }

    #[test]
    fn a_speaker_speaks_its_dialect_in_its_language_or_when_left_to_the_model() {
        let meta = qwen3_tts();
        let eric = meta.speaker("Eric").unwrap();
        let ryan = meta.speaker("ryan").unwrap();
        assert_eq!(meta.language("Chinese"), Some("zh"));
        assert_eq!(meta.language("auto"), None);
        assert_eq!(meta.language("xx"), None);
        assert_eq!(meta.spoken(eric, None), Some(2062));
        assert_eq!(meta.spoken(eric, Some("zh")), Some(2062));
        assert_eq!(meta.spoken(eric, Some("en")), Some(2050));
        assert_eq!(meta.spoken(ryan, Some("zh")), Some(2055));
        assert_eq!(meta.spoken(ryan, None), None);
    }
}
