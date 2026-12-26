//! `/v1/audio/generations`: a prompt in, a WAV out, over a model whose
//! latent decodes to a waveform (its meta's `audio`: sample rate and
//! channels; its `latent`: the channels of a frame and the samples it
//! covers, `temporal_compression`).
//!
//! The request (JSON): `prompt`; `negative_prompt` (by default the empty
//! one, under guidance; zeros where the prompt's inputs go, where the
//! latent space says `negative = "zeros"`); `lyrics`, over a model that
//! composes songs (its meta's `song`: [`crate::compose`]), and refused over
//! any other; `seconds`, the clip's length (by default 10, or as long as a
//! song's plan says); `seconds_start`, where in a longer piece it starts
//! (0); `steps` and `guidance` (by default the model's `sampling`); `seed`
//! (0); `audio` (`{"audio_url": ...}`, a WAV at the model's rate) and
//! `strength`, the sound it is made over and how much of it anew
//! ([`crate::start`]), as long as it where the request names no `seconds`; and
//! `response_format`, `wav` (the default) or `pcm` (raw
//! little-endian f32, interleaved).
//!
//! The latent is `ceil(seconds · rate / hop)` frames, one row each. The
//! `denoise` reading is fired over every stream its model states, a lane
//! each, the lanes of one prompt (and of its negative, under guidance) a
//! group; each lane binds the inputs it states by name: `context` the
//! prompt's `text` rows, `latents` the sample, `timestep`, and
//! `seconds_start` / `seconds_total`, the request's. Its `velocity` is the
//! latents lane's, stepped by the one denoise loop ([`crate::sampler`])
//! with the solver the release states. A song's latent is a frame a music
//! token, behind the rows of its words in the one lane that denoises it.
//! The `vae.decode` reading turns the latent into `audio` rows, cut to the
//! asked length; or, a piece at a time (`audio.chunk`), into the `spectrum`
//! whose inverse transform (`audio.istft`) is the sound.

use std::collections::BTreeMap;

use compat::ApiError;
use compat::images::{self, Reference};
use inferlet::frames::{AudioFormat, Pcm};
use inferlet::latent::prelude::*;
use inferlet::vocoder::{Master, Overlap, Stft};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{Failed, compose, lane, on, sampler, sampling, start};

/// The clip length a request that names none gets, in seconds.
pub const DEFAULT_SECONDS: f32 = 10.0;

#[derive(Clone, Debug, PartialEq)]
pub struct AudioRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub lyrics: Option<String>,
    pub seconds: Option<f32>,
    pub seconds_start: f32,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub seed: u32,
    pub raw: bool,
    /// The sound it is made over, and how much of it anew ([`crate::start`]).
    pub audio: Option<Reference>,
    pub strength: Option<f64>,
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

fn number(body: &Map<String, Value>, key: &str) -> std::result::Result<Option<f32>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(|x| Some(x as f32))
            .ok_or_else(|| invalid(format!("`{key}` must be a number"), key)),
    }
}

fn uint(body: &Map<String, Value>, key: &str) -> std::result::Result<Option<u32>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| invalid(format!("`{key}` must be a non-negative integer"), key)),
    }
}

pub fn parse(body: &Value) -> std::result::Result<AudioRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let text = |key: &str| match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(invalid(format!("`{key}` must be a string"), key)),
    };
    let prompt = text("prompt")?
        .filter(|p| !p.is_empty())
        .ok_or_else(|| invalid("`prompt` is required", "prompt"))?;
    crate::one_asked(uint(body, "n")?, "a sound")?;
    let seconds = number(body, "seconds")?;
    if seconds.is_some_and(|seconds| seconds <= 0.0) {
        return Err(invalid("`seconds` must be more than 0", "seconds"));
    }
    let seconds_start = number(body, "seconds_start")?.unwrap_or(0.0);
    if seconds_start < 0.0 {
        return Err(invalid(
            "`seconds_start` must be 0 or more",
            "seconds_start",
        ));
    }
    let raw = match text("response_format")?.as_deref() {
        None | Some("wav") => false,
        Some("pcm") => true,
        Some(other) => {
            return Err(invalid(
                format!("`response_format` is `wav` or `pcm`, not `{other}`"),
                "response_format",
            ));
        }
    };
    Ok(AudioRequest {
        prompt,
        negative_prompt: text("negative_prompt")?,
        lyrics: text("lyrics")?,
        seconds,
        seconds_start,
        steps: uint(body, "steps")?,
        guidance: number(body, "guidance")?,
        seed: uint(body, "seed")?.unwrap_or(0),
        raw,
        audio: match body.get("audio") {
            None | Some(Value::Null) => None,
            Some(clip) => Some(images::named_clip(clip, "audio_url", "audio")?),
        },
        strength: images::strength(body)?,
    })
}

/// The request's clip: its samples, interleaved, and the rate and channels
/// they are at.
pub struct Clip {
    pub samples: Vec<f32>,
    pub rate: u32,
    pub channels: u32,
}

impl Clip {
    /// The clip as the request asked it encoded, and its content type.
    pub fn encoded(&self, raw: bool) -> Result<(Vec<u8>, &'static str)> {
        let pcm = Pcm::from_f32(&self.samples, self.rate, self.channels)
            .map_err(|why| format!("the decoded audio: {why:?}"))?;
        Ok(if raw {
            (pcm.encode(AudioFormat::RawF32).bytes(), "audio/pcm")
        } else {
            (pcm.encode(AudioFormat::Wav).bytes(), "audio/wav")
        })
    }
}

pub async fn generate(
    req: &AudioRequest,
    template: &PromptTemplate,
) -> std::result::Result<Clip, Failed> {
    let space = inferlet::model::latent()?.ok_or("this model states no latent space")?;
    let audio = inferlet::model::audio()?
        .ok_or("this model's latent decodes to no audio: its meta states no `audio`")?;
    let peak = compat::peak::stated(inferlet::model::meta_value()?.get("audio"), "audio")?;
    let stated = sampling()?;
    let (stated_steps, stated_guidance) = (stated.steps, stated.guidance);
    let steps = req
        .steps
        .or(stated_steps)
        .ok_or_else(compat::images::steps_required)?;
    let guidance = req.guidance.or(stated_guidance).unwrap_or(1.0);
    let cfg = match space.guidance {
        inferlet::model::Guidance::Embedded => false,
        inferlet::model::Guidance::Cfg => guidance != 1.0,
        inferlet::model::Guidance::Unguided if guidance == 1.0 => false,
        inferlet::model::Guidance::Unguided => {
            return Err(crate::unguided(guidance).into());
        }
    };

    if let Some(refused) = crate::steps_refusal(steps, inferlet::latent::most_steps()) {
        return Err(refused.into());
    }

    let (hop, c) = (space.temporal_compression.max(1), space.channels);
    let song = compose::song()?;
    if song.is_none() && req.lyrics.is_some() {
        return Err(invalid("this model sings no `lyrics`", "lyrics").into());
    }
    let composed = match &song {
        None => None,
        Some(song) => {
            let (most, rate) = (song.seconds.most, audio.sample_rate as f32 / hop as f32);
            // Two frames, the shortest a song is.
            let least = 2.0 / rate;
            if let Some(seconds) = req.seconds
                && !(least..=most).contains(&seconds)
            {
                return Err(invalid(
                    format!(
                        "this model's songs are of {} to {most} `seconds`, not {seconds}",
                        (least * 100.0).ceil() / 100.0
                    ),
                    "seconds",
                )
                .into());
            }
            let lyrics = req.lyrics.as_deref().unwrap_or_default();
            Some(compose::compose(song, &req.prompt, lyrics, req.seconds, req.seed).await?)
        }
    };
    let over = start::Sound::asked(req, &inferlet::model::meta_value()?, &audio).await?;
    let held = over.as_ref().map(start::Sound::seconds);
    let seconds = req.seconds.or(held).unwrap_or(DEFAULT_SECONDS);
    let mut wanted = (seconds * audio.sample_rate as f32).round().max(1.0) as u32;
    let mut frames = wanted.div_ceil(hop);
    if let Some(composed) = &composed {
        frames = composed.codes.len() as u32;
        wanted = req.seconds.map_or(frames * hop, |_| wanted);
    }
    let chunk = Chunk::of_model()?;
    // A clip past the frames the decoder states it reads a lane is the
    // request's to fix: a 400 naming both, before any pass.
    let vae = lane("vae.decode", "latents")?;
    for input in vae.inputs.iter().filter(|i| i.name == "latents") {
        if let Some(most) = input.rows.and_then(inferlet::model::RowCount::most)
            && chunk.is_none()
            && frames > most
        {
            return Err(invalid(
                format!(
                    "these `seconds` are {frames} latent frames; this model's `vae.decode` \
                     reads at most {most}: ask for fewer `seconds`"
                ),
                "seconds",
            )
            .into());
        }
    }

    let mut sched = SamplingSchedule::of_model(steps, frames).await?;

    // The denoiser's lanes, one a stream it states: the one reading
    // `latents` denoises the clip's latent, `[frames, channels]`, behind
    // the rows of a song's words.
    let pipe = Pipeline::new();
    let laid = composed.map(|song| song.laid(&pipe)).transpose()?;
    let (first, rows) = laid.as_ref().map_or((0, frames), |l| (l.first, l.rows));
    let mut streams = sampler::streams(|_, decl| {
        Ok(decl
            .inputs
            .iter()
            .any(|i| i.name == "latents")
            .then(|| sampler::Sample {
                input: "latents".into(),
                shape: sampler::Shape::Rows([rows, c]),
                velocity: "velocity".into(),
            }))
    })?;
    let latents_at = streams
        .iter()
        .position(|s| s.sample.is_some())
        .ok_or("`denoise` reads no `latents`")?;

    // The prompt's text rows, and its negative's under guidance.
    let negative = crate::negative(
        req.negative_prompt.as_deref(),
        space.guidance,
        guidance,
        cfg,
    )?;
    // (zeros stand for no negative where its latent space says so: one
    // named is its text's)
    let zeros = cfg && space.zero_negative && negative.is_empty();
    let mut texts = vec![req.prompt.as_str()];
    if cfg && !zeros {
        texts.push(negative);
    }
    let made = match laid {
        // (a song's words are rows of its own lane)
        Some(laid) => {
            streams[latents_at].given = laid.given;
            vec![BTreeMap::new(); texts.len()]
        }
        None => sampler::prompted(&pipe, &streams, template, &texts, None, &mut None)?,
    };
    let (made, zeroed) = crate::beside_zeros(made, zeros);
    let from = match &over {
        None => None,
        Some(over) => {
            sched = sched.skip(over.over.skipped(steps)?);
            Some(sampler::Started {
                latent: over.encoded(&pipe, [rows, c], hop)?,
                drawn: None,
            })
        }
    };
    let denoised = sampler::denoise(
        &pipe,
        sampler::Denoise {
            streams: &streams,
            made: &made,
            items: 1,
            seed: req.seed,
            sched: &sched,
            cells: frames,
            guidance,
            by_expert: Vec::new(),
            cfg,
            constants: vec![
                ("seconds_start", req.seconds_start),
                ("seconds_total", req.seconds_start + seconds),
            ],
            zeroed,
            noised: Vec::new(),
            from,
            edit: None,
            stored: Vec::new(),
        },
    )
    .await?;
    let x = denoised.samples[0][latents_at].ok_or("the clip's latent")?;

    if let Some(chunk) = chunk {
        let mut samples = chunk
            .decode(&pipe, x, [rows, c], first..first + frames)
            .await?;
        pipe.close();
        samples.truncate((wanted * audio.channels) as usize);
        if let Some(master) = &chunk.master {
            master.level(&mut samples, audio.channels as usize, audio.sample_rate);
        }
        if let Some(peak) = peak {
            compat::peak::to_peak(&mut samples, peak);
        }
        return Ok(Clip {
            samples,
            rate: audio.sample_rate,
            channels: audio.channels,
        });
    }

    // The latent decoded: one clip of `frames` frames.
    let decode = ForwardPass::new();
    on(&decode, 0, "vae.decode", "latents")?;
    let ws = WorkingSet::new();
    if vae.state {
        decode.state(&[&ws], StateGeometry::default())?;
    }
    let clip = Channel::new([frames, 1, 1, c], dtype::f32).queued();
    decode.input(0, "latents", &clip)?;
    decode.prologue(move || {
        clip.put(reshape(x.read(), [frames, 1, 1, c]));
    });
    let rows = frames * hop;
    let ch = audio.channels;
    let wave = Channel::new([rows, ch], dtype::f32);
    decode.epilogue(move || {
        clip.take();
        wave.put(intrinsics::output_rows(0, "audio", rows));
    });
    decode.submit(&pipe)?;
    let mut samples: Vec<f32> = wave.take_host().await?;
    pipe.close();
    samples.truncate((wanted * ch) as usize);
    if let Some(peak) = peak {
        compat::peak::to_peak(&mut samples, peak);
    }
    Ok(Clip {
        samples,
        rate: audio.sample_rate,
        channels: ch,
    })
}

/// How a decoder that reads out a spectrum is fired: `frames` latent frames
/// at once, neighbours sharing `overlap`, each piece heard from the middle
/// of what it shares with the one before to the middle of what it shares
/// with the one after; and the transform (`audio.istft`) that makes them
/// sound.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Chunk {
    #[serde(rename = "chunk")]
    piece: Piece,
    istft: Stft,
    /// How the whole sound is leveled, where the release levels it.
    master: Option<Master>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Piece {
    frames: u32,
    overlap: u32,
}

impl Piece {
    /// The pieces of `total` frames: where each starts, and the frames of
    /// the whole it is heard at.
    fn of(self, total: u32) -> Vec<(u32, core::ops::Range<u32>)> {
        let last = total.saturating_sub(self.frames);
        let hop = (self.frames - self.overlap).max(1) as usize;
        let mut heard = 0;
        let mut pieces = Vec::new();
        for start in (0..last).step_by(hop).chain([last]) {
            let end = if start == last {
                total
            } else {
                start + self.frames - self.overlap / 2
            };
            pieces.push((start, heard..end));
            heard = end;
        }
        pieces
    }
}

impl Chunk {
    fn of_model() -> Result<Option<Chunk>> {
        match inferlet::model::meta_value()?.get("audio") {
            Some(audio) if audio.get("chunk").is_some() => serde_json::from_value(audio.clone())
                .map(Some)
                .map_err(|why| format!("the model's `audio`: {why}")),
            _ => Ok(None),
        }
    }

    /// The sound, interleaved, of the rows `at` of `x`, a latent of `shape`.
    async fn decode(
        &self,
        pipe: &Pipeline,
        x: Channel,
        shape: [u32; 2],
        at: core::ops::Range<u32>,
    ) -> Result<Vec<f32>> {
        let total = at.end - at.start;
        let (n, c) = (self.piece.frames.min(total), shape[1]);
        let vae = inferlet::lane::Lane::on("vae.decode", Some("latents"))?;
        // A row a bin of a frame of the transform, a real and an imaginary
        // part a channel; the bin past the last is zero.
        let width = vae.width("spectrum")?;
        let bins = self.istft.n_fft as u32 / 2;
        let hop = inferlet::model::latent()?.map_or(1, |l| l.temporal_compression);
        let each = bins * (hop / self.istft.hop as u32).max(1);
        let mut sides: Vec<Overlap> = (0..width / 2).map(|_| Overlap::new(self.istft)).collect();
        let mut sound: Vec<Vec<f32>> = vec![Vec::new(); sides.len()];
        for (start, heard) in self.piece.of(total) {
            let pass = vae.pass()?;
            let clip = Channel::new([n, 1, 1, c], dtype::f32).queued();
            pass.input(0, "latents", &clip)?;
            let (from, skip) = (
                Channel::from([at.start + start]),
                Channel::from([(heard.start - start) * each]),
            );
            pass.prologue(move || {
                let rows = iota(n) + &broadcast(from.read(), [n]);
                let latent = gather(reshape(x.read(), shape), rows);
                clip.put(reshape(latent, [n, 1, 1, c]));
            });
            let kept = (heard.end - heard.start) * each;
            let out = Channel::new([kept, width], dtype::f32);
            pass.epilogue(move || {
                clip.take();
                let rows = iota(kept) + &broadcast(skip.read(), [kept]);
                out.put(gather(
                    intrinsics::output_rows(0, "spectrum", n * each),
                    rows,
                ));
            });
            pass.submit(pipe).context("the `vae.decode` fire")?;
            let read: Vec<f32> = out.take_host().await?;
            let (bins, width) = (bins as usize, width as usize);
            let len = kept as usize / bins * (bins + 1);
            for (side, (overlap, sound)) in sides.iter_mut().zip(&mut sound).enumerate() {
                sound.extend(overlap.push_bins(len, |i| {
                    let (frame, bin) = (i / (bins + 1), i % (bins + 1));
                    if bin == bins {
                        return (0.0, 0.0);
                    }
                    let at = (frame * bins + bin) * width + 2 * side;
                    (f64::from(read[at]), f64::from(read[at + 1]))
                }));
            }
        }
        for (overlap, sound) in sides.into_iter().zip(&mut sound) {
            sound.extend(overlap.finish());
        }
        let long = sound.first().map_or(0, Vec::len);
        Ok((0..long)
            .flat_map(|i| sound.iter().map(move |s| s[i]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// One sound a request: `n` 1, or none, passes; more is refused by name.
    #[test]
    fn more_than_one_sound_a_request_is_refused_by_name() {
        for n in [json!(null), json!(1)] {
            assert!(parse(&json!({"prompt": "x", "n": n})).is_ok(), "{n}");
        }
        let why = parse(&json!({"prompt": "x", "n": 2})).unwrap_err();
        assert_eq!(why.body["error"]["param"], "n");
    }

    #[test]
    fn a_request_names_its_prompt_and_may_name_its_length() {
        let req = parse(&json!({"prompt": "rain", "seconds": 5, "steps": 50})).unwrap();
        assert_eq!(req.prompt, "rain");
        assert_eq!(req.seconds, Some(5.0));
        assert_eq!(req.seconds_start, 0.0);
        assert_eq!(req.steps, Some(50));
        assert!(!req.raw);
        assert_eq!(parse(&json!({"prompt": "rain"})).unwrap().seconds, None);
        for (body, param) in [
            (json!({}), "prompt"),
            (json!({"prompt": "rain", "seconds": 0}), "seconds"),
            (
                json!({"prompt": "rain", "seconds_start": -1}),
                "seconds_start",
            ),
            (
                json!({"prompt": "rain", "response_format": "mp3"}),
                "response_format",
            ),
        ] {
            let why = format!("{:?}", parse(&body).unwrap_err());
            assert!(why.contains(param), "{body}: {why}");
        }
    }
}
