//! `/v1/audio/generations`: a prompt in, a WAV out, over a model whose
//! latent decodes to a waveform (its meta's `audio`: sample rate and
//! channels; its `latent`: the channels of a frame and the samples it
//! covers, `temporal_compression`).
//!
//! The request (JSON): `prompt`; `negative_prompt` (by default the empty
//! one, under guidance); `seconds`, the clip's length (by default 10);
//! `seconds_start`, where in a longer piece it starts (0); `steps` and
//! `guidance` (by default the model's `sampling`); `seed` (0); and
//! `response_format`, `wav` (the default) or `pcm` (raw little-endian f32,
//! interleaved).
//!
//! The latent is `ceil(seconds · rate / hop)` frames, one row each. The
//! `denoise` reading is fired over every stream its model states, a lane
//! each, the lanes of one prompt (and of its negative, under guidance) a
//! group; each lane binds the inputs it states by name: `context` the
//! prompt's `text` rows, `latents` the sample, `timestep`, and
//! `seconds_start` / `seconds_total`, the request's. Its `velocity` is the
//! latents lane's. A flow schedule is integrated by Euler; an epsilon or
//! v-prediction one (`schedule.kind`, preconditioned at its `sigma_data`)
//! by DPM-Solver++ 2M ([`KDpm2m`]), the sample starting at the schedule's
//! noise. The `vae.decode` reading turns the latent into `audio` rows,
//! cut to the asked length.

use std::collections::BTreeMap;

use compat::ApiError;
use inferlet::frames::{AudioFormat, Pcm};
use inferlet::latent::prelude::*;
use inferlet::model::{InputAxis, ScheduleKind};
use serde_json::{Map, Value};

use crate::{Failed, encode, lane, on, sampling};

/// The clip length a request that names none gets, in seconds.
pub const DEFAULT_SECONDS: f32 = 10.0;

#[derive(Clone, Debug, PartialEq)]
pub struct AudioRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seconds: f32,
    pub seconds_start: f32,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub seed: u32,
    pub raw: bool,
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
    let seconds = number(body, "seconds")?.unwrap_or(DEFAULT_SECONDS);
    if seconds <= 0.0 {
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
        seconds,
        seconds_start,
        steps: uint(body, "steps")?,
        guidance: number(body, "guidance")?,
        seed: uint(body, "seed")?.unwrap_or(0),
        raw,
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

/// A scalar the sampler binds, as a lane input or a one-row input.
#[derive(Clone, Copy)]
struct Scalar {
    lane: Channel,
    row: Channel,
}

impl Scalar {
    fn new(queued: bool) -> Scalar {
        let (lane, row) = (
            Channel::new([1], dtype::f32),
            Channel::new([1, 1], dtype::f32),
        );
        if queued {
            Scalar {
                lane: lane.queued(),
                row: row.queued(),
            }
        } else {
            Scalar { lane, row }
        }
    }

    fn constant(x: f32) -> Scalar {
        let s = Scalar::new(false);
        s.lane.put([x]);
        s.row.put([x]);
        s
    }

    fn of(&self, axis: InputAxis) -> &Channel {
        match axis {
            InputAxis::Lane => &self.lane,
            _ => &self.row,
        }
    }

    /// Puts `x`, a one-element tensor, as both.
    fn put(&self, x: &Tensor) {
        self.lane.put(reshape(x, [1]));
        self.row.put(reshape(x, [1, 1]));
    }

    fn replace(&self, x: &Tensor) {
        self.lane.take();
        self.row.take();
        self.put(x);
    }
}

pub async fn generate(
    req: &AudioRequest,
    template: &PromptTemplate,
) -> std::result::Result<Clip, Failed> {
    let space = inferlet::model::latent()?.ok_or("this model states no latent space")?;
    let audio = inferlet::model::audio()?
        .ok_or("this model's latent decodes to no audio: its meta states no `audio`")?;
    let fact = inferlet::model::schedule()?;
    let kind = fact.as_ref().map_or(ScheduleKind::Flow, |f| f.kind);
    let (stated_steps, stated_guidance) = sampling()?;
    let steps = req
        .steps
        .or(stated_steps)
        .ok_or_else(compat::images::steps_required)?;
    let guidance = req.guidance.or(stated_guidance).unwrap_or(1.0);
    let cfg = guidance != 1.0;

    let (hop, c) = (space.temporal_compression.max(1), space.channels);
    let wanted = (req.seconds * audio.sample_rate as f32).round().max(1.0) as u32;
    let frames = wanted.div_ceil(hop);
    let lat = [frames, c];

    let sched = SamplingSchedule::of_model(steps, frames).await?;
    let num_steps = sched.steps();
    let mut ts = sched.timesteps();
    ts.push(0.0);

    // The denoiser's lanes: one a stream it states.
    let streams: Vec<(String, inferlet::model::LaneDecl)> = inferlet::model::switch("stream")
        .map(|s| s.values)
        .unwrap_or_else(|| vec!["latents".into()])
        .into_iter()
        .filter_map(|stream| lane("denoise", &stream).ok().map(|d| (stream, d)))
        .filter(|(_, d)| !d.inputs.is_empty())
        .collect();
    let latents_at = streams
        .iter()
        .position(|(_, d)| d.inputs.iter().any(|i| i.name == "latents"))
        .ok_or("`denoise` reads no `latents`")?;
    let per = streams.len() as u32;

    // The prompt's text rows, and its negative's under guidance.
    let pipe = Pipeline::new();
    let mut texts = vec![req.prompt.as_str()];
    if cfg {
        texts.push(req.negative_prompt.as_deref().unwrap_or(""));
    }
    let context = streams
        .iter()
        .find_map(|(_, d)| d.inputs.iter().find(|i| i.name == "context"));
    let made: Vec<BTreeMap<String, Channel>> = match context {
        Some(decl) => {
            let read = |prompt: &str| {
                let roles = (inferlet::model::role("bos"), inferlet::model::role("eos"));
                template.tokens(prompt, roles, inferlet::pieces::encode_marked)
            };
            (encode(&pipe, decl, &texts, read, template.drop, &mut None)?.into_iter())
                .map(|(ctx, len)| BTreeMap::from([("context".into(), ctx), ("length".into(), len)]))
                .collect()
        }
        None => texts.iter().map(|_| BTreeMap::new()).collect(),
    };

    // The sample, the model's input of it, and (for DPM-Solver) the last
    // denoised.
    let x = Channel::new(lat, dtype::f32).queued();
    let x_in = Channel::new(lat, dtype::f32).queued();
    let last = Channel::new(lat, dtype::f32).queued();
    let k = Channel::new([1], dtype::u32).queued();
    let t = Scalar::new(true);
    let start = Scalar::constant(req.seconds_start);
    let total = Scalar::constant(req.seconds_start + req.seconds);
    let guidance_s = Scalar::constant(guidance);
    let ts_ch = Channel::from(ts);
    let solver = match kind {
        ScheduleKind::Flow => None,
        kind => {
            let sigma_data = fact.as_ref().and_then(|f| f.sigma_data).unwrap_or(1.0);
            Some(KDpm2m::of(&sched.sigmas, sigma_data, kind)?)
        }
    };
    let table = |v: &[f32]| Channel::from(v.to_vec());
    let sigmas = table(&sched.sigmas);
    let tables = solver.as_ref().map(|s| {
        (
            table(&s.c_in),
            table(&s.c_skip),
            table(&s.c_out),
            table(&s.ratio),
            table(&s.gain),
            table(&s.mix),
        )
    });
    let init = solver.as_ref().map_or(1.0, |s| s.init);
    let seed = Channel::from([req.seed, 0u32]);

    let prologue = move || {
        let zero = Tensor::constant([0u32]);
        let noise = normal(
            scatter_set(seed.read(), Tensor::constant([1u32]), &zero),
            lat,
        );
        let x0 = &noise * init;
        let c_in = match tables {
            Some(tb) => at(&tb.0.read(), &zero),
            None => Tensor::constant([1.0f32]),
        };
        x_in.put(&x0 * &broadcast(c_in, lat));
        x.put(x0);
        last.put(&noise * 0.0);
        k.put(&zero);
        t.put(&at(&ts_ch.read(), &zero));
    };
    let epilogue = move || {
        let step = k.take();
        let next = &step + 1u32;
        let v = intrinsics::output_rows(latents_at as u32, "velocity", frames);
        let v = if cfg {
            let uncond = intrinsics::output_rows(per + latents_at as u32, "velocity", frames);
            cfg_combine(&v, &uncond, &Tensor::constant([guidance]))
        } else {
            v
        };
        let xs = reshape(x.take(), lat);
        let by = |table: &Channel, i: &Tensor| broadcast(at(&table.read(), i), lat);
        let (x1, c_in) = match tables {
            None => {
                let dt = &at(&sigmas.read(), &next) - &at(&sigmas.read(), &step);
                (
                    euler_step(&xs, &v, &dt),
                    broadcast(Tensor::constant([1.0f32]), lat),
                )
            }
            Some((c_in, c_skip, c_out, ratio, gain, mix)) => {
                let denoised = &(&by(&c_skip, &step) * &xs) + &(&by(&c_out, &step) * &v);
                let prev = last.take();
                let m = by(&mix, &step);
                let blended = &(&denoised + &(&m * &denoised)) - &(&m * &prev);
                let x1 = &(&by(&ratio, &step) * &xs) + &(&by(&gain, &step) * &blended);
                last.put(denoised);
                (x1, by(&c_in, &next))
            }
        };
        x_in.take();
        x_in.put(&x1 * &c_in);
        x.put(x1);
        t.replace(&at(&ts_ch.read(), &next));
        k.put(&next);
    };
    // One pass for the first step, which seeds the sample, and one for the
    // rest: each prompt (and its negative) a group, a lane a stream.
    let denoise = |first: bool| -> std::result::Result<ForwardPass, Failed> {
        let pass = ForwardPass::new();
        for (g, made) in made.iter().enumerate() {
            for (s, (stream, decl)) in streams.iter().enumerate() {
                let at = g as u32 * per + s as u32;
                on(&pass, at, "denoise", stream)?;
                pass.group(at, g as u32)?;
                for input in &decl.inputs {
                    let ch = match input.name.as_str() {
                        "latents" => &x_in,
                        "timestep" => t.of(input.axis),
                        "seconds_start" => start.of(input.axis),
                        "seconds_total" => total.of(input.axis),
                        "guidance" => guidance_s.of(input.axis),
                        other if made.contains_key(other) => &made[other],
                        other => {
                            return Err(format!(
                                "`denoise` reads `{other}`, which this sampler does not bind"
                            )
                            .into());
                        }
                    };
                    pass.input(at, &input.name, ch)?;
                }
            }
        }
        let rows = pass.rows()?;
        compat::images::rows_fit(
            rows.total,
            rows.widest_lane.unwrap_or(0),
            inferlet::model::max_pass_rows(),
            inferlet::model::max_sequence_tokens(),
        )?;
        if first {
            pass.prologue(prologue);
        }
        pass.epilogue(epilogue);
        Ok(pass)
    };
    let (head, rest) = (denoise(true)?, denoise(false)?);
    for step in 0..num_steps {
        if step == 0 { &head } else { &rest }.submit(&pipe)?;
    }

    // The latent decoded: one clip of `frames` frames.
    let vae = lane("vae.decode", "latents")?;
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
    Ok(Clip {
        samples,
        rate: audio.sample_rate,
        channels: ch,
    })
}

/// The rows a stream's latent of a clip of `frames` frames at `fps` takes,
/// a sound denoised beside a picture (a joint model's audio, [`crate::video`]):
/// `channels` packed one after another, each `rate` rows a second of the
/// clip, rounded to the nearest (a stereo latent's two channels each of as
/// many rows).
#[must_use]
pub fn stream_rows(rate: f64, channels: u32, frames: u32, fps: f32) -> u32 {
    channels.max(1) * (rate * f64::from(frames) / f64::from(fps)).round() as u32
}

/// [`stream_rows`] as the model's latent states them for `stream`: its
/// rows a second a channel (`stream_rates`) and its channels
/// (`stream_channels`, by default one).
pub(crate) fn stated_stream_rows(
    stream: &str,
    frames: u32,
    fps: f32,
) -> std::result::Result<Option<u32>, String> {
    let meta = inferlet::model::meta_value()?;
    Ok(stream_rows_of(&meta, stream, frames, fps))
}

fn stream_rows_of(meta: &Value, stream: &str, frames: u32, fps: f32) -> Option<u32> {
    let latent = meta.get("latent")?;
    let rate = latent.get("stream_rates")?.get(stream)?.as_f64()?;
    let channels = latent
        .get("stream_channels")
        .and_then(|c| c.get(stream))
        .and_then(Value::as_u64)
        .and_then(|c| u32::try_from(c).ok())
        .unwrap_or(1);
    Some(stream_rows(rate, channels, frames, fps))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_request_names_its_prompt_and_may_name_its_length() {
        let req = parse(&json!({"prompt": "rain", "seconds": 5, "steps": 50})).unwrap();
        assert_eq!(req.prompt, "rain");
        assert_eq!(req.seconds, 5.0);
        assert_eq!(req.seconds_start, 0.0);
        assert_eq!(req.steps, Some(50));
        assert!(!req.raw);
        assert_eq!(
            parse(&json!({"prompt": "rain"})).unwrap().seconds,
            DEFAULT_SECONDS
        );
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

    #[test]
    fn a_stereo_stream_takes_whole_rows_a_channel_for_the_clips_duration() {
        // H3: 40 latents a second a channel at 24 fps, two channels packed
        // one after the other; 56 frames are 93.3 latents, 93 a channel.
        assert_eq!(stream_rows(40.0, 2, 56, 24.0), 186);
        assert_eq!(stream_rows(40.0, 0, 56, 24.0), 93, "one channel by default");
        assert_eq!(stream_rows(40.0, 2, 9, 24.0), 30);
    }
}
