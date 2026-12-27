//! A backbone and a depth decoder speaking codec frames, as CSM speaks: the
//! backbone reads the turn's text, then each frame's codes summed, and draws
//! a frame's first book; the depth decoder, seeded with the backbone's
//! hidden, draws the frame's later books one after another. Speech ends at
//! the frame whose first books are all the end code (the meta's `end`). The
//! frames are then decoded whole by the Mimi codec's readings: each code
//! looked up and summed by its group, upsampled, through the decoder's
//! transformer, and decoded to audio.

use crate::kv::{Kv, Rows};
use crate::sample::Rng;
use crate::speech::{Sampling, draw, stated};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::pieces::{Pieces, encode_marked};
use serde::Deserialize;
use serde_json::Value;

/// The codec's books: a book's codes, and the books of each group of its
/// split quantizer (a group's codes decode into its own block of columns).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Codebooks {
    pub size: u32,
    pub groups: Vec<usize>,
}

/// The turn the backbone reads: `open`, the speaker as `[n]`, the text,
/// `close`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Turn {
    pub open: String,
    pub close: String,
}

/// The frame that ends speech: its first `books` books all `code`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct End {
    pub code: u32,
    pub books: usize,
}

/// What the depth decoder states: how it draws a frame's later books.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Depth {
    pub sampling: Sampling,
}

/// What a backbone-and-depth model states of its speech ([`model::meta`]):
/// the audio's `rate` and a frame's samples, the codec's books, the turn,
/// the text token of a frame's row (the text table's row of zeros), the
/// speaker an unnamed voice speaks as, the most frames a clip speaks
/// (its release's `max_new_tokens`), the frame that ends speech, and how
/// the backbone draws a frame's first book (`sampling`) and the depth
/// decoder its later ones (`depth.sampling`).
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub rate: u32,
    pub frame_samples: u32,
    pub codebooks: Codebooks,
    pub turn: Turn,
    pub frame_token: u32,
    pub default_speaker: u32,
    pub max_frames: usize,
    pub end: End,
    pub sampling: Sampling,
    pub depth: Depth,
}

impl Meta {
    /// The speech `meta` states, where it states a `depth` decoder.
    ///
    /// # Errors
    ///
    /// A key `meta` does not state, or states unreadably; a sampling this
    /// program does not draw by (a top-p below 1, a repetition penalty).
    pub fn of(meta: &Value) -> Option<Result<Meta>> {
        meta.get("depth")?;
        Some(Meta::read(meta))
    }

    fn read(meta: &Value) -> Result<Meta> {
        let meta = Meta {
            rate: stated(meta, "rate")?,
            frame_samples: stated(meta, "frame_samples")?,
            codebooks: stated(meta, "codebooks")?,
            turn: stated(meta, "turn")?,
            frame_token: stated(meta, "frame_token")?,
            default_speaker: stated(meta, "default_speaker")?,
            max_frames: stated(meta, "max_frames")?,
            end: stated(meta, "end")?,
            sampling: stated(meta, "sampling")?,
            depth: stated(meta, "depth")?,
        };
        for (key, by) in [
            ("sampling", meta.sampling),
            ("depth.sampling", meta.depth.sampling),
        ] {
            if by.top_p != 1.0 || by.repetition_penalty != 1.0 {
                return Err(format!(
                    "this model's meta `{key}` draws by top-p {} and penalty {}: a code is \
                     drawn among its top_k alone",
                    by.top_p, by.repetition_penalty
                ));
            }
        }
        if meta.max_frames == 0 {
            return Err("this model's meta `max_frames` is 0".into());
        }
        let books: usize = meta.codebooks.groups.iter().sum();
        if meta.end.books == 0 || meta.end.books > books {
            return Err(format!(
                "this model's meta `end` reads {} books of a frame's {books}",
                meta.end.books
            ));
        }
        Ok(meta)
    }
}

/// A turn spoken before: its speaker, what it says, and its audio at the
/// model's rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Spoken {
    pub speaker: u32,
    pub text: String,
    pub samples: Vec<f32>,
}

/// The readings, and the geometry they read.
pub struct Backbone {
    backbone: Lane,
    depth: Lane,
    q_dec: Lane,
    up: Lane,
    dec_tf: Lane,
    decode: Lane,
    meta: Meta,
    /// The backbone's codes a book (a book's rows of the audio table).
    vocab: u32,
    books: usize,
    /// The audio table's row of zeros: the depth decoder's seed row's token.
    seed: u32,
}

impl Backbone {
    /// The model's speech program: its readings, and the geometry they read.
    ///
    /// # Errors
    ///
    /// A reading the model lacks, or a geometry its lanes do not hold.
    pub fn bind(meta: &Meta) -> Result<Backbone> {
        let backbone = Lane::of("backbone")?;
        let depth = Lane::of("depth")?;
        let vocab = backbone.width("logits")?;
        let books = backbone.input("codes")?.width as usize;
        if depth.width("depth_logits")? != vocab {
            return Err("the depth decoder draws other codes than the backbone".into());
        }
        if meta.codebooks.groups.iter().sum::<usize>() != books {
            return Err(format!(
                "this model's meta states {:?} books, and its backbone reads {books}",
                meta.codebooks.groups
            ));
        }
        let speaker = Backbone {
            backbone,
            depth,
            q_dec: Lane::of("codec.quantize_dec")?,
            up: Lane::of("codec.upsample")?,
            dec_tf: Lane::of("codec.dec_tf")?,
            decode: Lane::of("codec.decode")?,
            meta: meta.clone(),
            vocab,
            books,
            seed: books as u32 * vocab,
        };
        Ok(speaker)
    }

    /// The rate it speaks at.
    pub fn rate(&self) -> u32 {
        self.meta.rate
    }

    /// `text` spoken by `speaker` as the backbone reads it: every character
    /// of it text.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn turn(&self, speaker: u32, text: &str) -> Result<Vec<u32>> {
        if text.trim().is_empty() {
            return Err("nothing to say".into());
        }
        let mut turn = Pieces::new();
        turn.control(&self.meta.turn.open)
            .data(&format!("[{speaker}]{text}"))
            .control(&self.meta.turn.close);
        Ok(turn.try_encode(encode_marked)?.tokens)
    }

    /// The turns `before` and then `speaker`'s of `text`, as the backbone
    /// reads them: each one before its text, its audio's frames, and the
    /// frame that ends it (every book the end code), as the release's
    /// `generator.py` lays a segment.
    ///
    /// # Errors
    ///
    /// As [`turn`](Self::turn); a clip its codec's encoder does not hear.
    pub async fn prompt(&self, before: &[Spoken], speaker: u32, text: &str) -> Result<Rows> {
        let mut rows = Rows::new(self.books);
        if !before.is_empty() {
            let encoder = Encoder::bind()?;
            let pipe = Pipeline::new();
            for turn in before {
                rows.words(&self.turn(turn.speaker, &turn.text)?);
                let codes = encoder
                    .codes(&turn.samples, self.meta.frame_samples, &pipe)
                    .await?;
                if codes.len() % self.books != 0 {
                    return Err(format!(
                        "the codec codes a frame other than by {} books",
                        self.books
                    ));
                }
                rows.frames(&codes, self.vocab, self.meta.frame_token);
                let end = vec![self.meta.end.code; self.books];
                rows.frames(&end, self.vocab, self.meta.frame_token);
            }
            pipe.close();
        }
        rows.words(&self.turn(speaker, text)?);
        Ok(rows)
    }

    /// The samples of the longest clip its codec's encoder hears, where
    /// this deployment bounds one.
    ///
    /// # Errors
    ///
    /// The model has no encoder.
    pub fn longest(&self) -> Result<Option<usize>> {
        let encode = Lane::of("codec.encode")?;
        let rows = encode.input("audio")?.rows;
        Ok(rows.and_then(inferlet::model::RowCount::most).map(|most| {
            most as usize / self.meta.frame_samples as usize * self.meta.frame_samples as usize
        }))
    }

    /// The frames `said` ([`prompt`](Self::prompt)) speaks, at most `max_frames`, each code drawn by
    /// `sampling` (the backbone's) and `book_sampling` (the depth
    /// decoder's) from the stream `seed` starts; then their audio, mono
    /// samples at [`Backbone::rate`] in [-1, 1], and the frames spoken (all
    /// `max_frames` where speech reached no end frame: the release's own
    /// generation stops at its `max_new_tokens` so, the text not all said).
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses.
    pub async fn speak(
        &self,
        said: &Rows,
        max_frames: usize,
        seed: u64,
        sampling: Sampling,
        book_sampling: Sampling,
    ) -> Result<(Vec<f32>, usize)> {
        let pipe = Pipeline::new();
        // A later depth row's seed: none.
        let zeros = vec![0f32; self.depth.input("seed")?.width as usize];
        let books = self.books as u32;
        let hidden = self.depth.input("seed")?.width;
        let mut rng = Rng::new(seed);
        let n = said.len() as u32;
        let mut talk = Kv::new(self.backbone.clone(), n)?;
        // The turn prefilled a pass at a time: the last's last row draws
        // the first frame.
        let mut step = talk.prefill(said, 0, &pipe)?;
        let mut frames: Vec<Vec<u32>> = Vec::new();
        for at in (n..).take(max_frames) {
            // The backbone's draw of the frame's first book, and the depth
            // decoder's seed: its hidden, then a row of zeros.
            let first = Channel::new([1], dtype::i32);
            let seeded = Channel::new([2, hidden], dtype::f32).queued();
            let (vocab, by) = (self.vocab, sampling);
            let r = Channel::from([(rng.bits() >> 32) as u32, 1u32]);
            step.epilogue(move || {
                let logits = reshape(intrinsics::output(0, "logits"), [vocab]);
                first.put(reshape(draw(&logits, by, &r.take()), [1]));
                let h = reshape(intrinsics::output(0, "hidden"), [hidden]);
                seeded.put(reshape(
                    scatter_set(broadcast(0f32, [2 * hidden]), iota(hidden), &h),
                    [2, hidden],
                ));
            });
            step.submit(&pipe).context("the backbone")?;
            let c0 = code(&first).await?;
            let mut frame = vec![c0];
            // The depth decoder over a KV of the frame's own: the seed row
            // and the first book, then each book drawn.
            let depth = Kv::new(self.depth.clone(), books + 1)?;
            let mut row = depth.pass_of(
                &self.depth,
                &Channel::from([self.seed as i32, c0 as i32]),
                2,
                0,
                &[("seed", &seeded)],
                &Channel::from([1u32]),
            )?;
            for b in 1..self.books {
                let drawn = Channel::new([1], dtype::i32);
                let r = Channel::from([(rng.bits() >> 32) as u32, 1u32]);
                let by = book_sampling;
                row.epilogue(move || {
                    let logits = reshape(intrinsics::output(0, "depth_logits"), [vocab]);
                    drawn.put(reshape(draw(&logits, by, &r.take()), [1]));
                });
                row.submit(&pipe).context("the depth decoder")?;
                let c = code(&drawn).await?;
                frame.push(c);
                if b + 1 < self.books {
                    row = depth.pass_of(
                        &self.depth,
                        &Channel::from([(b as u32 * vocab + c) as i32]),
                        1,
                        b as u32 + 1,
                        &[("seed", &Channel::from_shaped([1, hidden], zeros.as_slice()))],
                        &Channel::from([0u32]),
                    )?;
                }
            }
            let end = self.meta.end;
            if frame[..end.books].iter().all(|&c| c == end.code) {
                break;
            }
            // The frame's codes, summed: the backbone's next row.
            let mut said = Rows::new(self.books);
            said.frames(&frame, vocab, self.meta.frame_token);
            frames.push(frame);
            step = talk.read(&self.backbone, &said, at, &[], &Channel::from([0u32]))?;
        }
        let audio = self.hear(&frames, &pipe).await?;
        pipe.close();
        Ok((audio, frames.len()))
    }

    /// The audio of `frames`, decoded whole.
    async fn hear(&self, frames: &[Vec<u32>], pipe: &Pipeline) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let cb = &self.meta.codebooks;
        let t = frames.len() as u32;
        // Each code looked up within its own book, then summed into its
        // group's block.
        let ids: Vec<u32> = frames
            .iter()
            .flat_map(|f| f.iter().enumerate().map(|(b, &c)| b as u32 * cb.size + c))
            .collect();
        let width = self.q_dec.width("hidden")? as usize;
        let block = width / cb.groups.len();
        let mut rows = Vec::with_capacity(ids.len() * width);
        // A fire reads out a few hundred rows at most.
        for part in ids.chunks(512) {
            let n = part.len() as u32;
            let pass = self.q_dec.pass()?;
            pass.embed(
                &Channel::from_iter(part.iter().map(|&t| t as i32)),
                &Channel::from([0u32, n]),
            )?;
            pass.readout(&Channel::from_iter(0..n))?;
            let out = Channel::new([n, width as u32], dtype::f32);
            pass.epilogue(move || out.put(intrinsics::output_rows(0, "hidden", n)));
            pass.submit(pipe).context("the codec's lookup")?;
            rows.extend(out.take_host::<Vec<f32>>().await?);
        }
        let group_of: Vec<usize> = cb
            .groups
            .iter()
            .enumerate()
            .flat_map(|(g, &n)| std::iter::repeat_n(g, n))
            .collect();
        let mut latent = vec![0f32; frames.len() * block];
        for (f, frame) in frames.iter().enumerate() {
            for k in 0..frame.len() {
                let g = group_of[k];
                let row = &rows[(f * self.books + k) * width + g * block..][..block];
                for (l, v) in latent[f * block..][..block].iter_mut().zip(row) {
                    *l += v;
                }
            }
        }
        let b = block as u32;
        let fine = 2 * t;
        let h = run(&self.up, "features", &voxels(&latent, b), fine, pipe).await?;
        let dec = Kv::new(self.dec_tf.clone(), fine)?;
        let pass = dec.pass_of(
            &self.dec_tf,
            &Channel::from(vec![0i32; fine as usize]),
            fine,
            0,
            &[("frames", &Channel::from_shaped([fine, b], h.as_slice()))],
            &Channel::from_iter(0..fine),
        )?;
        let out = Channel::new([fine, b], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "hidden", fine)));
        pass.submit(pipe).context("the codec's transformer")?;
        let h = out.take_host::<Vec<f32>>().await?;
        let samples = t * self.meta.frame_samples;
        let channels = self.decode.width("audio")?;
        let pass = self.decode.pass()?;
        pass.input(0, "frames", &voxels(&h, b))?;
        let out = Channel::new([samples, 1], dtype::f32);
        pass.epilogue(move || {
            let all = reshape(
                intrinsics::output_rows(0, "audio", samples),
                [samples * channels],
            );
            // The audio is the decoder's first channel.
            out.put(reshape(
                gather(&all, iota(samples) * channels),
                [samples, 1],
            ));
        });
        pass.submit(pipe).context("the codec's decoder")?;
        let wave: Vec<f32> = out.take_host::<Vec<f32>>().await?;
        Ok(wave.iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}

/// The codec's encoder: a clip's samples to its frames' codes.
struct Encoder {
    encode: Lane,
    transformer: Lane,
    down: Lane,
    quantize: Lane,
}

impl Encoder {
    fn bind() -> Result<Encoder> {
        Ok(Encoder {
            encode: Lane::of("codec.encode")?,
            transformer: Lane::of("codec.enc_tf")?,
            down: Lane::of("codec.downsample")?,
            quantize: Lane::of("codec.quantize_enc")?,
        })
    }

    /// The codes of `samples`, a frame's books after another's, a frame
    /// `hop` samples and the last filled out with silence.
    async fn codes(&self, samples: &[f32], hop: u32, pipe: &Pipeline) -> Result<Vec<u32>> {
        let t = (samples.len() as u32).div_ceil(hop);
        if t == 0 {
            return Err("a clip of no samples".into());
        }
        let mut heard = samples.to_vec();
        heard.resize((t * hop) as usize, 0.0);
        let input = self.encode.input("audio")?;
        // The audio is the encoder's first channel, as the decoder's.
        let wide = input.width as usize;
        let mut x = vec![0f32; heard.len() * wide];
        for (at, sample) in heard.iter().enumerate() {
            x[at * wide] = *sample;
        }
        // Two of its transformer's frames a code frame, as `hear` reads them.
        let fine = 2 * t;
        let width = self.down.input("frames")?.width;
        let pass = self.encode.pass()?;
        pass.input(0, "audio", &voxels(&x, input.width))?;
        let h = lands(pass, "features", fine, width, pipe).await?;
        let kv = Kv::new(self.transformer.clone(), fine)?;
        let pass = kv.pass(
            &Channel::from(vec![0i32; fine as usize]),
            fine,
            0,
            &[("frames", &Channel::from_shaped([fine, width], h.as_slice()))],
        )?;
        let h = lands(pass, "hidden", fine, width, pipe).await?;
        let h = run(&self.down, "features", &voxels(&h, width), t, pipe).await?;
        let books = self.quantize.width("codes")?;
        let pass = self.quantize.pass()?;
        pass.input(0, "frames", &Channel::from_shaped([t, width], h.as_slice()))?;
        pass.readout(&Channel::from_iter(0..t))?;
        let out = Channel::new([t, books], dtype::i32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "codes", t)));
        pass.submit(pipe).context("the codec's quantizer")?;
        let codes = out.take_host::<Vec<i32>>().await?;
        Ok(codes.into_iter().map(|c| c as u32).collect())
    }
}

/// `pass`'s `output` for `rows` rows, once it lands.
async fn lands(
    pass: ForwardPass,
    output: &'static str,
    rows: u32,
    width: u32,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let out = Channel::new([rows, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, output, rows)));
    pass.submit(pipe)
        .with_context(|| format!("the codec's `{output}`"))?;
    out.take_host::<Vec<f32>>().await
}

/// The code `drawn` holds, once its fire lands.
async fn code(drawn: &Channel) -> Result<u32> {
    Ok(*drawn.take_host::<Vec<i32>>().await?.first().unwrap_or(&0) as u32)
}

/// `rows` rows of `width` as a voxel run along time.
fn voxels(rows: &[f32], width: u32) -> Channel {
    let t = rows.len() as u32 / width;
    Channel::from_shaped([t, 1, 1, width], rows)
}

/// `lane`'s `output` for `rows` rows, `x` its one voxel input `frames`.
async fn run(
    lane: &Lane,
    output: &'static str,
    x: &Channel,
    rows: u32,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let width = lane.width(output)?;
    let pass = lane.pass()?;
    pass.input(0, "frames", x)?;
    let out = Channel::new([rows, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, output, rows)));
    pass.submit(pipe)
        .with_context(|| format!("the `{}` pass", lane.reading))?;
    out.take_host::<Vec<f32>>().await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `models/csm.poem`'s meta.
    const CSM: &str = r#"{
        "rate": 24000, "frame_samples": 1920,
        "codebooks": {"size": 2048, "groups": [1, 31]},
        "turn": {"open": "<|begin_of_text|>", "close": "<|end_of_text|>"},
        "frame_token": 128256, "default_speaker": 0, "max_frames": 125,
        "end": {"code": 0, "books": 31},
        "sampling": {"temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.0},
        "depth": {"sampling": {"temperature": 0.9, "top_k": 50, "top_p": 1.0,
            "repetition_penalty": 1.0}}
    }"#;

    #[test]
    fn a_meta_stating_a_depth_decoder_reads_as_one() {
        let meta: Value = serde_json::from_str(CSM).unwrap();
        let read = Meta::of(&meta).unwrap().unwrap();
        assert_eq!(read.end, End { code: 0, books: 31 });
        assert_eq!(read.max_frames, 125);
        assert_eq!(read.frame_token, 128256);
        assert_eq!(read.depth.sampling.top_k, 50);
        let mut other = meta.clone();
        other.as_object_mut().unwrap().remove("depth");
        assert!(Meta::of(&other).is_none());
        let mut nucleus = meta;
        nucleus["depth"]["sampling"]["top_p"] = 0.8.into();
        assert!(Meta::of(&nucleus).unwrap().is_err());
    }
}
