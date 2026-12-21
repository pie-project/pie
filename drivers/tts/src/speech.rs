//! A talker and code predictor speaking codec frames, as
//! `examples/qwen3-tts` drives Qwen3-TTS: the talker speaks a frame's first
//! codebook from projected text and codec rows, the predictor fills in the
//! others, and the frame's codes, embedded and summed, are the talker's next
//! row. The codec's readings then turn the frames into audio, handed on a
//! piece at a time as the frames come, each piece as long as the device's
//! pace allows. The books' geometry is read off the model's lanes; its
//! control codes, speakers, languages, turn and pacing are its meta's
//! ([`Meta`]).

use inferlet::eta::prelude::*;
use inferlet::model;
use inferlet::pieces::{Mark, Pieces, encode_marked};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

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

/// How a stream is paced, in frames: the frames already decoded a decode
/// reads ahead of its new ones (the decoder's causal reach), and a stream's
/// first piece and its shortest after that (shorter pieces spend more on the
/// frames they decode again than the audio they add).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct Pacing {
    pub context: usize,
    pub first: usize,
    pub least: usize,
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
}

/// How a code is drawn off its logits.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Sampling {
    /// The temperature of a draw; 0 takes the argmax.
    pub temperature: f32,
    /// The likeliest codes a draw is among.
    pub top_k: u32,
    /// The talker's penalty on a first code said before (1: none).
    pub repetition_penalty: f32,
}

/// What the model states of its speech ([`model::meta`]): its codec's
/// control codes, the audio's `rate` and a frame's samples, the pacing, its
/// speakers and languages by meta key, the speaker an unnamed voice speaks
/// in, its turn, and its own sampling.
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
    pub sampling: Sampling,
}

fn stated<T: DeserializeOwned>(meta: &Value, key: &str) -> Result<T> {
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
    /// A key `meta` does not state, or states unreadably.
    pub fn of(meta: &Value) -> Result<Meta> {
        Ok(Meta {
            codec: stated(meta, "codec")?,
            rate: stated(meta, "rate")?,
            frame_samples: stated(meta, "frame_samples")?,
            pacing: stated(meta, "pacing")?,
            speakers: stated(meta, "speakers")?,
            default_speaker: stated(meta, "default_speaker")?,
            languages: stated(meta, "languages")?,
            prompt: stated(meta, "prompt")?,
            sampling: stated(meta, "sampling")?,
        })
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

    /// The meta key of language `name` (a key or an English name);
    /// `Some(None)` for `auto`, none for a language the model is not told.
    pub fn language(&self, name: &str) -> Option<Option<&str>> {
        if name.eq_ignore_ascii_case("auto") {
            return Some(None);
        }
        self.languages
            .iter()
            .find(|(key, l)| key.eq_ignore_ascii_case(name) || l.name.eq_ignore_ascii_case(name))
            .map(|(key, _)| Some(key.as_str()))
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

/// When a stream's next piece is due: the first once `pacing.first` frames
/// are in, each later one only when what was sent is about to run out, so
/// every piece is as long as the device's pace allows.
struct Pace {
    pacing: Pacing,
    rate: u32,
    runs_out: Option<Instant>,
    /// A frame's decode and a frame's generation, as last seen.
    decode: Duration,
    frame: Duration,
    last: Instant,
}

impl Pace {
    fn new(pacing: Pacing, rate: u32, ahead: f32) -> Pace {
        let now = Instant::now();
        Pace {
            pacing,
            rate,
            runs_out: (ahead > 0.0).then(|| now + Duration::from_secs_f32(ahead)),
            // Until a piece is timed, a frame's decode at a phone's pace.
            decode: Duration::from_millis(20),
            frame: Duration::ZERO,
            last: now,
        }
    }

    fn due(&mut self, pending: usize, first: bool) -> bool {
        let now = Instant::now();
        self.frame = now - self.last;
        self.last = now;
        let least = if first {
            self.pacing.first
        } else {
            self.pacing.least
        };
        pending >= least
            && self.runs_out.is_none_or(|end| {
                let need = self.decode * (pending + self.pacing.context) as u32
                    + self.frame
                    + Duration::from_millis(150);
                end.saturating_duration_since(now) < need
            })
    }

    fn sent(&mut self, decoded: usize, took: Duration, samples: usize) {
        self.decode = took / decoded.max(1) as u32;
        let now = Instant::now();
        let heard = Duration::from_secs_f64(samples as f64 / f64::from(self.rate));
        self.runs_out = Some(self.runs_out.map_or(now, |end| end.max(now)) + heard);
        self.last = now;
    }
}

/// The codec turning frames into audio as they come: each frame's latent and
/// prenet row once, then the decoder over the frames not yet heard behind
/// `context` already decoded.
struct Voice {
    books: Books,
    context: usize,
    frame_samples: u32,
    quantize: Lane,
    prenet: Kv,
    decode: Lane,
    latents: Vec<f32>,
    hidden: Vec<f32>,
    width: u32,
    heard: usize,
}

impl Voice {
    fn new(books: Books, context: usize, frame_samples: u32) -> Result<Voice> {
        let decode = Lane::of("codec.decode")?;
        let width = decode.input("frames")?.width;
        Ok(Voice {
            books,
            context,
            frame_samples,
            quantize: Lane::of("codec.quantize")?,
            prenet: Kv::new(Lane::of("codec.prenet")?, 0)?,
            decode,
            latents: Vec::new(),
            hidden: Vec::new(),
            width,
            heard: 0,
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
        let taps = Channel::from_shaped([t as u32, (n_taps * lat) as u32], taps.as_slice());
        let hidden = self
            .prenet
            .fire(&vec![0; t], from as u32, &[("taps", &taps)], pipe)?
            .all()
            .await?;
        self.hidden.extend(hidden);
        Ok(())
    }

    /// The audio of the frames taken and not yet heard, clamped to [-1, 1].
    async fn hear(&mut self, pipe: &Pipeline) -> Result<Vec<f32>> {
        let to = self.frames();
        if to == self.heard {
            return Ok(Vec::new());
        }
        let from = self.heard.saturating_sub(self.context);
        let t = (to - from) as u32;
        let w = self.width as usize;
        let samples = t * self.frame_samples;
        let pass = self.decode.pass()?;
        pass.input(
            0,
            "frames",
            &Channel::from_shaped([t, 1, 1, self.width], &self.hidden[from * w..to * w]),
        )?;
        // The audio is the decoder's first channel.
        let channels = self.decode.width("audio")?;
        let out = Channel::new([samples, 1], dtype::f32);
        pass.epilogue(move || {
            let all = reshape(
                intrinsics::output_rows(0, "audio", samples),
                [samples * channels],
            );
            out.put(reshape(
                gather(&all, iota(samples) * channels),
                [samples, 1],
            ));
        });
        pass.submit(pipe).context("the codec decode")?;
        let wave: Vec<f32> = out.take_host::<Vec<f32>>().await?;
        let skip = (self.heard - from) * self.frame_samples as usize;
        self.heard = to;
        Ok(wave[skip..].iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}

/// A lane of reading `reading`.
#[derive(Clone)]
struct Lane {
    reading: &'static str,
    decl: model::LaneDecl,
}

impl Lane {
    fn of(reading: &'static str) -> Result<Lane> {
        let decl = model::lane_of(&[("reading", reading)])
            .map_err(|why| format!("this model has no `{reading}` lane: {why}"))?;
        Ok(Lane { reading, decl })
    }

    fn input(&self, name: &str) -> Result<&model::InputDecl> {
        self.decl
            .inputs
            .iter()
            .find(|i| i.name == name)
            .ok_or_else(|| format!("the `{}` lane takes no input `{name}`", self.reading))
    }

    /// The width of its output `name`.
    fn width(&self, name: &str) -> Result<u32> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or_else(|| format!("the `{}` lane writes no `{name}`", self.reading))
    }

    fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        pass.switch(0, "reading", self.reading)?;
        Ok(pass)
    }
}

fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
    }
}

/// A reading's KV, its slots reserved as its rows need them.
struct Kv {
    lane: Lane,
    ws: WorkingSet,
    reserved: u32,
}

impl Kv {
    fn new(lane: Lane, rows: u32) -> Result<Kv> {
        let mut kv = Kv {
            lane,
            ws: WorkingSet::new(),
            reserved: 0,
        };
        kv.grow(rows)?;
        Ok(kv)
    }

    /// Slots for `rows` rows in all.
    fn grow(&mut self, rows: u32) -> Result<()> {
        if rows > self.reserved {
            self.ws.reserve(rows).context("reserve KV slots")?;
            self.reserved = rows;
        }
        Ok(())
    }

    /// A pass over `tokens` at rows `from..`, every row read out, its
    /// `inputs` bound, for the caller to give its epilogue.
    fn pass(
        &self,
        tokens: &Channel,
        count: u32,
        from: u32,
        inputs: &[(&str, &Channel)],
    ) -> Result<ForwardPass> {
        let to = from + count;
        let indptr = Channel::from([0u32, count]);
        let kv_len = Channel::from([to]);
        let slots = Channel::from_iter(from..to);
        let pass = self.lane.pass()?;
        pass.embed(tokens, &indptr)?;
        for (name, ch) in inputs {
            pass.input(0, name, ch)?;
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
        pass.readout(&Channel::from_iter(0..count))?;
        Ok(pass)
    }

    /// One fire over `tokens` at rows `from..`, its `inputs` bound,
    /// answering every row's readout.
    fn fire(
        &self,
        tokens: &[u32],
        from: u32,
        inputs: &[(&str, &Channel)],
        pipe: &Pipeline,
    ) -> Result<Fired> {
        let count = tokens.len() as u32;
        let toks = Channel::from_iter(tokens.iter().map(|&t| t as i32));
        let pass = self.pass(&toks, count, from, inputs)?;
        let width = self.lane.width("hidden")?;
        let out = Channel::new([count, width], dtype::f32);
        pass.epilogue(move || out.put(reshape(intrinsics::output(0, "hidden"), [count, width])));
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.lane.reading))?;
        Ok(Fired { out })
    }
}

/// A fire's readout, every row of it.
struct Fired {
    out: Channel,
}

impl Fired {
    async fn all(self) -> Result<Vec<f32>> {
        self.out.take_host::<Vec<f32>>().await
    }
}

/// The rows `lane` reads out for `codes`, one a code.
async fn embed(lane: &Lane, codes: &[u32], pipe: &Pipeline) -> Result<Vec<f32>> {
    let width = lane.width("hidden")?;
    let n = codes.len() as u32;
    let pass = lane.pass()?;
    pass.embed(
        &Channel::from_iter(codes.iter().map(|&t| t as i32)),
        &Channel::from([0u32, n]),
    )?;
    pass.readout(&Channel::from_iter(0..n))?;
    let out = Channel::new([n, width], dtype::f32);
    pass.epilogue(move || out.put(reshape(intrinsics::output(0, "hidden"), [n, width])));
    pass.submit(pipe)
        .with_context(|| format!("the `{}` fire", lane.reading))?;
    out.take_host::<Vec<f32>>().await
}

/// A code off `logits`: their argmax at temperature 0, else a draw from the
/// `top_k` likeliest at the temperature, on the device.
fn draw(logits: &Tensor, by: Sampling, rng: &Tensor) -> Tensor {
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
    /// The KV the frame's predictor passes write, held until they land.
    predicted: Option<Kv>,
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
    async fn collect(&self, eos: u32, books: usize) -> Result<Option<Vec<u32>>> {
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
    /// The draw after `pass`; the prefill's (`fresh`, the sampler's seed)
    /// starts the penalty and the random stream the later ones carry on.
    fn draw(&self, pass: &ForwardPass, rows: u32, frame: usize, links: &Links, fresh: Option<u32>) {
        let (width, hidden, by, eos) = (self.width, self.hidden, self.by, self.eos);
        let Books {
            codes, books, book, ..
        } = self.books;
        let books = books as u32;
        let penalty = by.repetition_penalty;
        let (seen, rng) = (self.seen, self.rng);
        let (token, seed, joined, first) = (links.token, links.seed, links.joined, links.first);
        pass.epilogue(move || {
            let all = reshape(intrinsics::output(0, "hidden"), [rows * width]);
            let last = gather(&all, iota(width) + (rows - 1) * width);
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

/// The seeds of the device's draws.
struct Sampler {
    state: u64,
}

impl Sampler {
    fn next(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// What to say, and how.
pub struct Speech<'a> {
    /// The text's turn, as [`Talker::turn`] encodes it.
    pub turn: &'a Turn,
    /// The speaker's codec id.
    pub speaker: u32,
    /// The language id, none for the model to find.
    pub language: Option<u32>,
    pub max_frames: usize,
    pub seed: u64,
    pub sampling: Sampling,
}

/// A turn's tokens: the role's that open it, and the text's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub role: Vec<u32>,
    pub text: Vec<u32>,
}

impl Turn {
    /// The rows it prefills, at most: the role's and the text's, beside the
    /// codec's prefix of up to six rows and the text's two markers.
    pub const fn rows(&self) -> usize {
        self.role.len() + self.text.len() + 8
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
    frame_samples: u32,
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
        Voice::new(books, meta.pacing.context, meta.frame_samples)?;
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
            frame_samples: meta.frame_samples,
        })
    }

    /// The rate it speaks at.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// `text` as the turn the talker reads, every character of it text: a
    /// request spelling a marker says it, and never steers the model by it.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn turn(&self, text: &str) -> Result<Turn> {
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
        Ok(Turn {
            role: ids[..role].to_vec(),
            text: ids[role..ids.len() - tail].to_vec(),
        })
    }

    /// `speech` spoken, its audio handed to `sink` a piece at a time as it
    /// is decoded, each a run of mono samples at [`Talker::rate`] in
    /// [-1, 1]. Answers
    /// the frames spoken.
    pub async fn speak(
        &self,
        speech: &Speech<'_>,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<usize> {
        let pipe = Pipeline::new();
        let (spk, lang) = (speech.speaker, speech.language);
        let (role, text) = (&speech.turn.role, &speech.turn.text);
        let [tts_pad, tts_bos, tts_eos] = self.markers;
        let c = self.codec;
        let g = self.books;
        let n_books = g.books;

        // The prefill: the role's text alone, then the codec prefix under
        // pads, tts_bos, the text, tts_eos, each beside codec_pad, and
        // tts_pad beside codec_bos.
        let mut prefix = match lang {
            Some(l) => vec![c.think, c.think_bos, l, c.think_eos],
            None => vec![c.no_think, c.think_bos, c.think_eos],
        };
        prefix.extend([spk, c.pad]);
        let mut tokens: Vec<u32> = role.clone();
        let mut codec: Vec<Option<u32>> = vec![None; role.len()];
        tokens.extend(std::iter::repeat_n(tts_pad, prefix.len() - 1));
        tokens.push(tts_bos);
        codec.extend(prefix.iter().map(|&c| Some(c)));
        tokens.extend_from_slice(text);
        tokens.push(tts_eos);
        codec.extend(std::iter::repeat_n(Some(c.pad), text.len() + 1));
        tokens.push(tts_pad);
        codec.push(Some(c.bos));

        // A row's codec part: its one code, or none.
        let mut codes = vec![0i32; tokens.len() * n_books];
        let mut weights = vec![0f32; tokens.len() * n_books];
        for (row, code) in codec.iter().enumerate() {
            if let Some(code) = code {
                codes[row * n_books] = *code as i32;
                weights[row * n_books] = 1.0;
            }
        }

        let n = tokens.len() as u32;
        let mut talk = Kv::new(self.talker.clone(), n)?;
        let mut voice = Voice::new(g, self.pacing.context, self.frame_samples)?;
        let mut pace = Pace::new(self.pacing, self.rate, 0.0);
        let mut sampler = Sampler {
            state: speech.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        };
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
        let prefill = talk.pass(
            &Channel::from_iter(tokens.iter().map(|&t| t as i32)),
            n,
            0,
            &[
                ("codes", &Channel::from_shaped([n, books], codes.as_slice())),
                (
                    "code_weights",
                    &Channel::from_shaped([n, books], weights.as_slice()),
                ),
            ],
        )?;
        // A frame's row sums all its codes.
        let summed = Channel::from_shaped([1, books], vec![1f32; n_books].as_slice());
        talk_out.draw(
            &prefill,
            n,
            0,
            &links,
            Some(sampler.next().to_bits() as u32),
        );
        prefill.submit(&pipe).context("the talker's prefill")?;
        let mut inflight: std::collections::VecDeque<Links> = std::collections::VecDeque::new();
        let mut ended = false;
        for (f, at) in (0..speech.max_frames).zip(n..) {
            let predict = Kv::new(self.predictor.clone(), books + 1)?;
            let (seed, chain) = draw_books(
                &predict,
                &links,
                g,
                speech.sampling,
                sampler.next().to_bits() as u32,
            )?;
            let next = Links::new(talk_out.hidden, books);
            talk.grow(at + 1)?;
            let step = talk.pass(
                &Channel::from([tts_pad as i32]),
                1,
                at,
                &[("codes", &links.joined), ("code_weights", &summed)],
            )?;
            talk_out.draw(&step, 1, f + 1, &next, None);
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
            links.predicted = Some(predict);
            inflight.push_back(std::mem::replace(&mut links, next));
            while inflight.len() > LOOKAHEAD || (f + 1 == speech.max_frames && !inflight.is_empty())
            {
                let done = inflight.pop_front().expect("a frame in flight");
                let Some(frame) = done.collect(c.eos, n_books).await? else {
                    ended = true;
                    break;
                };
                frames.extend(frame);
                let (said, taken) = (frames.len() / n_books, voice.frames());
                if pace.due(said - taken, taken == 0) {
                    let clock = Instant::now();
                    let decoded = said - taken + voice.heard.min(self.pacing.context);
                    voice.take(&frames[taken * n_books..], &pipe).await?;
                    let piece = voice.hear(&pipe).await?;
                    pace.sent(decoded, clock.elapsed(), piece.len());
                    sink(&piece)?;
                }
            }
            if ended {
                break;
            }
        }
        voice
            .take(&frames[voice.frames() * n_books..], &pipe)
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
        "pacing": {"context": 10, "first": 18, "least": 20},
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
        "sampling": {"temperature": 0.9, "top_k": 50, "repetition_penalty": 1.05}
    }"#;

    pub(crate) fn qwen3_tts() -> Meta {
        Meta::of(&serde_json::from_str(QWEN3_TTS).unwrap()).unwrap()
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

    #[test]
    fn a_speaker_speaks_its_dialect_in_its_language_or_when_left_to_the_model() {
        let meta = qwen3_tts();
        let eric = meta.speaker("Eric").unwrap();
        let ryan = meta.speaker("ryan").unwrap();
        assert_eq!(meta.language("Chinese"), Some(Some("zh")));
        assert_eq!(meta.language("auto"), Some(None));
        assert_eq!(meta.language("xx"), None);
        assert_eq!(meta.spoken(eric, None), Some(2062));
        assert_eq!(meta.spoken(eric, Some("zh")), Some(2062));
        assert_eq!(meta.spoken(eric, Some("en")), Some(2050));
        assert_eq!(meta.spoken(ryan, Some("zh")), Some(2055));
        assert_eq!(meta.spoken(ryan, None), None);
    }
}
