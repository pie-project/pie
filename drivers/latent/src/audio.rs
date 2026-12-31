//! `/v1/audio/generations`: a prompt in, a WAV out, over a model whose
//! latent decodes to a waveform (its meta's `audio`: sample rate and
//! channels; its `latent`: the channels of a frame and the samples it
//! covers, `temporal_compression`).
//!
//! The request (JSON): `prompt`; `negative_prompt` (by default its
//! release's own, `sampling.negative_prompt`, else the empty one, under
//! guidance; zeros where the prompt's inputs go, where the latent space says `negative = "zeros"`); `lyrics`, over a model that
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
//! The latent is `ceil(seconds · rate / hop)` frames, one row each, or the
//! model's `audio.window` where it states one: its release denoises that length
//! whatever is asked, and cuts the sound from its start. The
//! `denoise` reading is fired over every stream its model states, a lane
//! each, the lanes of one prompt (and of its negative, under guidance) a
//! group; each lane binds the inputs it states by name: `context` the
//! prompt's `text` rows, `latents` the sample, `timestep`, and
//! `seconds_start` / `seconds_total`, the request's. Its `velocity` is the
//! latents lane's, stepped by the one denoise loop ([`crate::sampler`])
//! with the solver the release states. A song's latent is a frame a music
//! token, behind the rows of its words in the one lane that denoises it.
//! The `vae.decode` reading turns the latent into `audio` rows, cut to the
//! asked length, no more of a window's frames decoded than that sound
//! reads (a model whose text says that length, `text.seconds`, is told it
//! after the prompt, not after the negative); or into the `spectrum` whose inverse transform
//! (`audio.istft`) is the sound.

use std::collections::BTreeMap;

use compat::images::{self, Reference};
use compat::{ApiError, numbers};
use inferlet::frames::{AudioFormat, Pcm};
use inferlet::lane::{self, Lane};
use inferlet::latent::prelude::*;
use inferlet::vocoder::{Master, Overlap, Stft};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{Failed, compose, sampler, sampling, start};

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
    /// Whether the request names its `seed`.
    pub seeded: bool,
    pub raw: bool,
    /// The sound it is made over, and how much of it anew ([`crate::start`]).
    pub audio: Option<Reference>,
    pub strength: Option<f64>,
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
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
    let length = 0.0..=numbers::LARGEST;
    let seconds = numbers::read(body, "seconds", &length)?;
    if seconds.is_some_and(|seconds| seconds <= 0.0) {
        return Err(invalid("`seconds` must be more than 0", "seconds"));
    }
    let seconds_start = numbers::read(body, "seconds_start", &length)?.unwrap_or(0.0);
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
        guidance: numbers::read(body, "guidance", &numbers::GUIDANCE)?,
        seed: uint(body, "seed")?.unwrap_or(0),
        seeded: images::names_seed(body),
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
    /// The header of [`crate::default_negative`].
    pub negative: Option<(String, String)>,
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
    let spectrum = Spectrum::of_model()?;
    // A sound longer than the release makes, or than this deployment decodes
    // even in pieces, is the request's to fix, before any pass.
    if let Some(longest) = audio.longest.filter(|&longest| wanted > longest) {
        // (rounded down, so that what it says is one it makes)
        let most = f64::from(longest) / f64::from(audio.sample_rate);
        return Err(invalid(
            format!(
                "this model makes at most {} `seconds`, not {seconds}",
                (most * 100.0).floor() / 100.0
            ),
            "seconds",
        )
        .into());
    }
    // What is denoised: the window the model states, where it states one.
    let drawn = audio.window.map_or(frames, |w| w.div_ceil(hop).max(frames));
    let vae = Lane::on("vae.decode", Some("latents"))?;
    let output = if spectrum.is_some() {
        "spectrum"
    } else {
        "audio"
    };
    let settled = |frames: u32| {
        vae.cut("latents", output, [frames, 1, 1], 0)
            .map(|cut| cut.settled)
            .map_err(|why| invalid(why.trim_start_matches("[never_fits] "), "seconds"))
    };
    let read = read_of(wanted, hop, frames, drawn, settled)?;
    if let Some(over) = &over {
        over.read_at(drawn * hop)?;
    }

    let mut sched = SamplingSchedule::of_model(steps, drawn).await?;

    // The denoiser's lanes, one a stream it states: the one reading
    // `latents` denoises the clip's latent, `[drawn, channels]`, behind
    // the rows of a song's words.
    let pipe = Pipeline::new();
    let laid = composed.map(|song| song.laid(&pipe)).transpose()?;
    let (first, rows) = laid.as_ref().map_or((0, drawn), |l| (l.first, l.rows));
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
    let release_s = crate::stated_negative(&inferlet::model::meta_value()?)?;
    let named_negative = req.negative_prompt.as_deref();
    let said_negative = crate::default_negative(named_negative, release_s.as_deref(), cfg);
    let negative = crate::negative(
        named_negative,
        release_s.as_deref(),
        space.guidance,
        guidance,
        cfg,
    )?;
    let skips = crate::skips::Skips::asked(&inferlet::model::meta_value()?, None, None, cfg)?;
    // (zeros stand for no negative where its latent space says so: one
    // named is its text's)
    let zeros = cfg && space.zero_negative && negative.is_empty();
    let prompt = timed(&inferlet::model::meta_value()?, &req.prompt, seconds)?;
    let mut texts = vec![prompt.as_str()];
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
                latent: over.encoded(&pipe, [rows, c], hop).await?,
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
            cells: drawn,
            guidance,
            by_expert: Vec::new(),
            cfg,
            skips: skips.clone(),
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

    let clip = lane::Clip::whole(x, first, [read, 1, 1]);
    let mut samples = match &spectrum {
        Some(spectrum) => spectrum.decode(&vae, clip, &pipe).await?,
        None => {
            let mut samples = Vec::new();
            vae.read("latents", clip, "audio", &pipe, |part| {
                samples.extend(part.values);
                Ok(())
            })
            .await?;
            samples
        }
    };
    pipe.close();
    samples.truncate((wanted * audio.channels) as usize);
    if let Some(master) = spectrum.and_then(|spectrum| spectrum.master) {
        master.level(&mut samples, audio.channels as usize, audio.sample_rate);
    }
    if let Some(peak) = peak {
        compat::peak::to_peak(&mut samples, peak);
    }
    Ok(Clip {
        samples,
        rate: audio.sample_rate,
        channels: audio.channels,
        negative: said_negative,
    })
}

/// `prompt` and the length of its sound, for a model that reads it there: what
/// its meta's `text.seconds` writes after the prompt, `{}` the seconds to a
/// tenth.
fn timed(meta: &Value, prompt: &str, seconds: f32) -> Result<String> {
    let Some(stated) = meta.pointer("/text/seconds") else {
        return Ok(prompt.into());
    };
    let after = (stated.as_str().filter(|s| s.matches("{}").count() == 1))
        .ok_or_else(|| format!("`text.seconds` is a text with one `{{}}`, not {stated}"))?;
    Ok(prompt.trim().to_owned() + &after.replace("{}", &format!("{seconds:.1}")))
}

/// The latent frames decoded for the first `wanted` samples of a latent of
/// `drawn` frames, `frames` of which cover them: the fewest whose decode makes
/// those samples as the whole latent's does (`settled`, the samples a run of so
/// many frames makes that stay as they are where the latent goes on), else all.
fn read_of<E>(
    wanted: u32,
    hop: u32,
    frames: u32,
    drawn: u32,
    settled: impl Fn(u32) -> std::result::Result<u32, E>,
) -> std::result::Result<u32, E> {
    let mut read = frames;
    loop {
        let short = wanted.saturating_sub(settled(read)?);
        if short == 0 || read >= drawn {
            return Ok(read);
        }
        read = (read + short.div_ceil(hop)).min(drawn);
    }
}

/// What makes sound of a decoder's spectrum: the transform (`audio.istft`),
/// and how the whole is leveled, where the release levels it.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Spectrum {
    istft: Stft,
    master: Option<Master>,
}

impl Spectrum {
    fn of_model() -> Result<Option<Spectrum>> {
        match inferlet::model::meta_value()?.get("audio") {
            Some(audio) if audio.get("istft").is_some() => serde_json::from_value(audio.clone())
                .map(Some)
                .map_err(|why| format!("the model's `audio`: {why}")),
            _ => Ok(None),
        }
    }

    /// The sound, interleaved, of `clip`, frames of a latent.
    async fn decode(&self, vae: &Lane, clip: lane::Clip<'_>, pipe: &Pipeline) -> Result<Vec<f32>> {
        // A row a bin of a frame of the transform, a real and an imaginary
        // part a channel; the bin past the last is zero.
        let width = vae.width("spectrum")? as usize;
        let bins = self.istft.n_fft / 2;
        let mut sides: Vec<Overlap> = (0..width / 2).map(|_| Overlap::new(self.istft)).collect();
        let mut sound: Vec<Vec<f32>> = vec![Vec::new(); sides.len()];
        vae.read("latents", clip, "spectrum", pipe, |part| {
            let len = part.extent[0] as usize * (bins + 1);
            for (side, (overlap, sound)) in sides.iter_mut().zip(&mut sound).enumerate() {
                sound.extend(overlap.push_bins(len, |i| {
                    let (frame, bin) = (i / (bins + 1), i % (bins + 1));
                    if bin == bins {
                        return (0.0, 0.0);
                    }
                    let at = (frame * bins + bin) * width + 2 * side;
                    (f64::from(part.values[at]), f64::from(part.values[at + 1]))
                }));
            }
            Ok(())
        })
        .await?;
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

    /// The length is said to a tenth, by a model that reads it alone.
    #[test]
    fn a_prompt_says_its_sound_s_length_where_the_model_reads_it() {
        let meta = json!({"text": {"seconds": " duration: {}s"}});
        let said = timed(&meta, " rain\n", 10.0).unwrap();
        assert_eq!(said, "rain duration: 10.0s");
        assert_eq!(timed(&json!({}), "rain", 10.0).unwrap(), "rain");
        assert!(timed(&json!({"text": {"seconds": 3}}), "rain", 1.0).is_err());
    }

    /// A sound shorter than the model's window is decoded from the frames its
    /// last sample reads, however far the decoder reaches past it; one of the
    /// window's own length, or a model of none, from every frame it has.
    #[test]
    fn a_sound_cut_from_a_window_is_decoded_from_the_frames_it_reads() {
        // A decoder that reads `reach` samples past each it makes.
        let read = |wanted: u32, drawn: u32, reach: u32| {
            let settled = |frames: u32| Ok::<_, ()>((frames * 2048).saturating_sub(reach));
            read_of(wanted, 2048, wanted.div_ceil(2048), drawn, settled).unwrap()
        };
        assert_eq!(read(441_000, 1024, 0), 216);
        assert_eq!(read(441_000, 1024, 9000), 220);
        assert_eq!(read(441_000, 1024, u32::MAX), 1024);
        assert_eq!(read(2_097_152, 1024, 9000), 1024);
        assert_eq!(read(441_000, 216, 9000), 216);
        let refused = read_of(1, 2048, 1, 1024, |_| Err("past a fire"));
        assert_eq!(refused, Err("past a fire"));
    }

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
