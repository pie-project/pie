//! A drawing that starts from what a request sends, an edit's picture, a clip
//! or a sound: its latent, noised as far as the request's `strength` says, where a
//! drawing of the prompt alone starts from noise, and the steps past there;
//! under an edit's `mask`, what it does not cover is laid back after every step.
//!
//! A model states it (`sampling.from_picture`, `sampling.from_clip`,
//! `sampling.from_sound`): the `strength` a request naming none is drawn at, and whether the steps a
//! fraction of them comes to round `up` or `down`, as its release's pipeline
//! counts them. Where the model reads references too, an edit's pictures are
//! those unless it names a `strength`; one whose release does both at once
//! states `reference`: under a `mask`, and only there, the first picture is
//! drawn over and read, beside any others.

use compat::error::ApiError;
use compat::images::ImageRequest;
use inferlet::frames::ImageFormat;
use inferlet::lane::{Clip, Held, Lane};
use inferlet::latent::prelude::*;
use inferlet::media::{Clip as Sent, Filter, Frames};
use serde_json::Value;

use crate::audio::AudioRequest;
use crate::video::{FrameGrid, VideoRequest};
use crate::{Failed, lane, on, reference, tile};

/// How much of what a drawing starts from is drawn anew: a fraction of its
/// steps, which its release rounds `up` or down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Over {
    strength: f64,
    up: bool,
}

/// The picture a drawing starts from, its mask, and how much is drawn anew.
pub struct From {
    pub picture: Frames,
    pub over: Over,
    mask: Option<Frames>,
    /// Whether the model reads the edit's pictures too, this one the first.
    pub read: bool,
}

/// The start `req` asks of the model of `meta`, which `reads` references or
/// does not: `None` for a request whose pictures are references, or none.
pub async fn asked(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
    meta: &Value,
    reads: bool,
) -> std::result::Result<Option<From>, Failed> {
    let stated = meta.pointer("/sampling/from_picture");
    let Some(over) = chosen(req, stated, reads)? else {
        return Ok(None);
    };
    let picture = reference::picture(0, &req.references[0], body).await?;
    let mask = match &req.mask {
        None => None,
        Some(mask) => Some(
            (reference::decoded(mask, body, true).await)
                .map_err(|why| ApiError::openai(format!("the mask: {why}"), Some("mask")))?,
        ),
    };
    Ok(Some(From {
        picture,
        over,
        mask,
        read: stated.is_some_and(both),
    }))
}

/// Whether a model reads as a reference the picture it draws over.
fn both(stated: &Value) -> bool {
    stated.get("reference").and_then(Value::as_bool) == Some(true)
}

/// Whether `req` starts from its picture, and how much of it is drawn anew, by
/// what the model states (`stated`).
fn chosen(
    req: &ImageRequest,
    stated: Option<&Value>,
    reads: bool,
) -> std::result::Result<Option<Over>, Failed> {
    let refused = |why: &str, param| Err(ApiError::openai(why, Some(param)).into());
    let named = if req.strength.is_some() {
        "strength"
    } else {
        "mask"
    };
    let asks = req.strength.is_some() || req.mask.is_some();
    if req.references.is_empty() {
        return match asks {
            true => refused(
                &format!("`{named}` is an edit's: send the picture it is drawn over"),
                named,
            ),
            false => Ok(None),
        };
    }
    let Some(stated) = stated else {
        return match asks {
            true => refused(
                &format!("this model draws over no picture: `{named}` is not served"),
                named,
            ),
            false => Ok(None),
        };
    };
    if both(stated) {
        return match (&req.mask, req.strength) {
            (Some(_), strength) => Ok(Some(Over::of(stated, strength)?)),
            (None, Some(_)) => refused(
                "this model draws over a picture under a `mask`: send one, or name no \
                 `strength` for it to read the picture whole",
                "strength",
            ),
            (None, None) => Ok(None),
        };
    }
    if reads && req.strength.is_none() {
        return match asks {
            true => refused(
                "this model reads a picture as a reference, whole: name a `strength` to draw \
                 over it under a `mask`",
                "mask",
            ),
            false => Ok(None),
        };
    }
    if req.references.len() > 1 {
        return refused(
            "a drawing starts from one picture: send one `image`",
            "image",
        );
    }
    Ok(Some(Over::of(stated, req.strength)?))
}

impl Over {
    /// What a model states (`stated`, its `strength` and how its `steps`
    /// round), at the `strength` a request names.
    fn of(stated: &Value, strength: Option<f64>) -> std::result::Result<Over, String> {
        let own = (stated.get("strength").and_then(Value::as_f64))
            .ok_or("what a drawing starts from states its `strength`, a number (`sampling`)")?;
        let up = match stated.get("steps").and_then(Value::as_str) {
            Some("up") => true,
            Some("down") => false,
            _ => return Err("the `steps` of a drawing's start round `up` or `down`".into()),
        };
        Ok(Over {
            strength: strength.unwrap_or(own),
            up,
        })
    }

    /// How many of `steps` steps are left out before the first.
    pub fn skipped(&self, steps: u32) -> std::result::Result<usize, ApiError> {
        skipped(steps, self.strength, self.up).ok_or_else(|| {
            ApiError::openai(
                format!(
                    "`strength` {} of {steps} steps is none: name a larger one, or more `steps`",
                    self.strength
                ),
                Some("strength"),
            )
        })
    }
}

impl From {
    /// The picture at the size drawn, stretched to it.
    pub fn sized(&self, width: u32, height: u32) -> std::result::Result<Frames, String> {
        stretched(&self.picture, width, height)
    }

    /// The mask as `[height * width, 1]` latents of `sc` pixels a side: 1
    /// where the pixel at the cell's corner is drawn anew, transparent, 0
    /// where the picture stays; a 400 where it stays everywhere.
    pub fn covered(
        &self,
        [height, width]: [u32; 2],
        sc: u32,
    ) -> std::result::Result<Option<Channel>, Failed> {
        let Some(mask) = &self.mask else {
            return Ok(None);
        };
        let mask = stretched(mask, width * sc, height * sc)?;
        // (what shows of the fill behind it is what an alpha lets through)
        let over = |fill: u8| -> std::result::Result<Vec<u8>, String> {
            let shown = mask.over((fill, fill, fill));
            Ok(shown.encode(ImageFormat::RawRgb8, None)?.bytes())
        };
        let (white, black) = (over(255)?, over(0)?);
        let drawn: Vec<f32> = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((y * width * sc + x) * sc * 3) as usize))
            .map(|at| f32::from(u8::from(white[at] - black[at] > 127)))
            .collect();
        if !drawn.contains(&1.0) {
            return Err(ApiError::openai(
                "the mask is opaque: its transparent pixels are where the picture is drawn anew",
                Some("mask"),
            )
            .into());
        }
        Ok(Some(Channel::from_shaped([height * width, 1], drawn)))
    }
}

fn stretched(picture: &Frames, width: u32, height: u32) -> std::result::Result<Frames, String> {
    picture.resize(width, height, Filter::Lanczos)
}

/// The steps `strength` leaves out of `steps`, as diffusers counts them: its
/// flow pipelines `int(steps - min(steps * strength, steps))`, its Stable
/// Diffusion and SDXL ones `steps - int(steps * strength)`. `None` where no
/// step is left.
fn skipped(steps: u32, strength: f64, up: bool) -> Option<usize> {
    let run = (f64::from(steps) * strength).min(f64::from(steps));
    let left_out = if up {
        (f64::from(steps) - run) as u32
    } else {
        steps - run as u32
    };
    (left_out < steps).then_some(left_out as usize)
}

/// The frames `range` of `frames`.
fn part(frames: &Frames, range: std::ops::Range<u32>) -> std::result::Result<Frames, String> {
    let part = range.map(|i| frames.frame(i));
    let part = part.collect::<std::result::Result<Vec<_>, _>>()?;
    Frames::concat(&part.iter().collect::<Vec<_>>())
}

/// The clip a drawing starts from, and how much is drawn anew.
pub struct Reel {
    pub clip: Sent,
    pub over: Over,
}

impl Reel {
    /// The clip `req` starts from, decoded, over the model of `meta`.
    pub async fn asked(
        req: &VideoRequest,
        meta: &Value,
    ) -> std::result::Result<Option<Reel>, Failed> {
        let refused = |why: String, param| ApiError::openai(why, Some(param));
        let Some(clip) = &req.video else {
            return match req.strength {
                Some(_) => Err(refused(
                    "`strength` is of a clip drawn over: send it as `video`".into(),
                    "strength",
                )
                .into()),
                None => Ok(None),
            };
        };
        let stated = meta.pointer("/sampling/from_clip").ok_or_else(|| {
            refused(
                "this model draws over no clip: `video` is not served".into(),
                "video",
            )
        })?;
        let over = Over::of(stated, req.strength)?;
        let none = inferlet::serve::Blob::from_bytes(&[], "");
        let bytes = reference::fetched(clip, &none).await;
        let clip = bytes.and_then(|bytes| Sent::open(&bytes));
        let clip = clip.map_err(|why| refused(format!("the video: {why}"), "video"))?;
        Ok(Some(Reel { clip, over }))
    }

    /// Its first `count` frames, at `width` x `height`.
    fn opening(
        &self,
        count: u32,
        (width, height): (u32, u32),
    ) -> std::result::Result<Frames, String> {
        let at: Vec<u32> = (0..count).collect();
        self.clip.frames(&at, width, height, Filter::Lanczos)
    }

    /// Its first frames as the latent `[frames, height, width, channels]`,
    /// `sc` pixels a side of one, by the model's `vae.encode`: a latent frame
    /// a pass over the state its lane keeps, or, of one that keeps none, in
    /// the runs its decode is read in.
    pub async fn encoded(
        &self,
        pipe: &Pipeline,
        grid: FrameGrid,
        lat: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        if (grid.first_latents, grid.latent_period) != (1, 1) {
            return Err("a clip is encoded a latent frame a period of its frames".into());
        }
        let vae = lane("vae.encode", "latents")?;
        if vae.state {
            self.by_frame(pipe, grid, lat, sc)
        } else {
            self.by_runs(pipe, grid, lat, sc).await
        }
    }

    fn by_frame(
        &self,
        pipe: &Pipeline,
        grid: FrameGrid,
        [lt, lh, lw, c]: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        let (set, cells) = (WorkingSet::new(), lh * lw);
        let latent = Channel::new([lt, lh, lw, c], dtype::f32).queued();
        let frames = self.opening(grid.at(lt - 1).0, (lw * sc, lh * sc))?;
        let mut from = 0;
        for j in 0..lt {
            let to = grid.at(j).0;
            let pass = ForwardPass::new();
            on(&pass, 0, "vae.encode", "latents")?;
            pass.state(&[&set], StateGeometry::default())?;
            let part = part(&frames, from..to)?;
            let pixels = Channel::seeded([to - from, lh * sc, lw * sc, 3], dtype::f32);
            pixels.set_frames(&part)?;
            pass.input(0, "pixels", &pixels)?;
            pass.epilogue(move || {
                let held = if j == 0 {
                    broadcast(Tensor::constant([0f32]), [lt * cells, c])
                } else {
                    reshape(latent.take(), [lt * cells, c])
                };
                let own = intrinsics::output_rows(0, "pixels", cells);
                let all = scatter_set(held, &iota(cells) + j * cells, own);
                latent.put(reshape(all, [lt, lh, lw, c]));
            });
            pass.submit(pipe)?;
            from = to;
        }
        Ok(latent)
    }

    async fn by_runs(
        &self,
        pipe: &Pipeline,
        grid: FrameGrid,
        [lt, lh, lw, c]: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        let (most, tiling) = reference::encode_seat(&lane("vae.encode", "latents")?, sc)?;
        let period = grid.frame_period;
        let runs = tile::ClipTiling::stated(&tile::args(), period)?;
        let all = |n| vec![(0, n)];
        let mut out = tile::Pixels {
            frames: lt as usize,
            height: lh as usize,
            width: lw as usize,
            colours: c as usize,
            values: vec![0.0; (lt * lh * lw * c) as usize],
        };
        let frames = self.opening(grid.at(lt - 1).0, (lw * sc, lh * sc))?;
        let mut before: Option<tile::Pixels> = None;
        for (at, n) in runs.map_or_else(|| all(lt), |runs| runs.runs(lt)) {
            let (first, count) = (at * period, grid.at(n - 1).0);
            let part = part(&frames, first..first + count)?;
            let mut run = encoded_run(pipe, &part, [n, lh, lw, c], sc, (most, tiling)).await?;
            let (mut to, mut kept) = (0, runs.map_or(lt, |runs| runs.stride + 1));
            if at > 0 {
                run.drop_first();
                (to, kept) = (at + 1, kept - 1);
            }
            if let (Some(before), Some(runs)) = (&before, runs) {
                tile::blend_on(before, &mut run, (runs.blend / period) as usize);
            }
            out.lay(&run, to as usize, kept as usize);
            before = Some(run);
        }
        Ok(Channel::from_shaped([lt, lh, lw, c], out.values))
    }
}

/// The sound a clip is made over, its samples interleaved, and how much is made
/// anew.
pub struct Sound {
    samples: Vec<f32>,
    rate: u32,
    channels: u32,
    pub over: Over,
}

impl Sound {
    /// The sound `req` starts from, over the model of `meta` whose latent
    /// decodes to `audio`: a mono one put on each channel of a stereo model's,
    /// a stereo one mixed for a mono model.
    pub async fn asked(
        req: &AudioRequest,
        meta: &Value,
        audio: &inferlet::model::AudioSpace,
    ) -> std::result::Result<Option<Sound>, Failed> {
        let refused = |why: String, param| Failed::from(ApiError::openai(why, Some(param)));
        let Some(sound) = &req.audio else {
            return match req.strength {
                Some(_) => Err(refused(
                    "`strength` is of a sound made over: send it as `audio`".into(),
                    "strength",
                )),
                None => Ok(None),
            };
        };
        let stated = meta.pointer("/sampling/from_sound").ok_or_else(|| {
            refused(
                "this model makes over no sound: `audio` is not served".into(),
                "audio",
            )
        })?;
        let over = Over::of(stated, req.strength)?;
        let none = inferlet::serve::Blob::from_bytes(&[], "");
        let bytes = reference::fetched(sound, &none).await;
        let wav = bytes.and_then(|blob| compat::wav::read(&blob.bytes()));
        let wav = wav.map_err(|why| refused(format!("the audio: {why}"), "audio"))?;
        if wav.rate != audio.sample_rate {
            return Err(refused(
                format!(
                    "the audio is at {} Hz; this model reads {}: resample it",
                    wav.rate, audio.sample_rate
                ),
                "audio",
            ));
        }
        let samples = match (wav.channels, audio.channels) {
            (sent, read) if sent == read => wav.samples,
            (1, 2) => wav.samples.iter().flat_map(|&s| [s, s]).collect(),
            (2, 1) => wav
                .samples
                .chunks(2)
                .map(|s| s.iter().sum::<f32>() / 2.0)
                .collect(),
            (sent, read) => {
                return Err(refused(
                    format!("the audio has {sent} channels; this model reads {read}"),
                    "audio",
                ));
            }
        };
        Ok(Some(Sound {
            samples,
            rate: audio.sample_rate,
            channels: audio.channels,
            over,
        }))
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn seconds(&self) -> f32 {
        (self.samples.len() as u32 / self.channels) as f32 / self.rate as f32
    }

    /// Refused where this deployment encodes no sound of `samples` a channel,
    /// not even in pieces.
    pub fn read_at(&self, samples: u32) -> std::result::Result<(), ApiError> {
        let cut = Lane::on("vae.encode", Some("latents"))
            .and_then(|vae| vae.cut("audio", "latents", [samples, 1, 1], 0));
        cut.map(drop)
            .map_err(|why| ApiError::openai(why.trim_start_matches("[never_fits] "), Some("audio")))
    }

    /// Its latent, `[frames, width]` of `hop` samples a frame, by the model's
    /// `vae.encode`: cut to them, or silence past its end.
    pub async fn encoded(
        &self,
        pipe: &Pipeline,
        [frames, width]: [u32; 2],
        hop: u32,
    ) -> std::result::Result<Channel, Failed> {
        let n = frames * hop;
        let mut samples = self.samples.clone();
        samples.resize((n * self.channels) as usize, 0.0);
        let clip = Clip {
            rows: Held::Host(&samples),
            extent: [n, 1, 1],
            made: 0,
        };
        let vae = Lane::on("vae.encode", Some("latents"))?;
        let mut latent = Vec::<f32>::with_capacity((frames * width) as usize);
        vae.read("audio", clip, "latents", pipe, |part| {
            latent.extend(part.values);
            Ok(())
        })
        .await?;
        Ok(Channel::from_shaped([frames, width], latent))
    }
}

/// `part`'s pixels encoded as `[n, lh, lw, c]` latents: whole where a fire
/// seats them (`most`), else a tile a fire.
async fn encoded_run(
    pipe: &Pipeline,
    part: &Frames,
    [n, lh, lw, c]: [u32; 4],
    sc: u32,
    (most, tiling): (Option<u32>, Option<tile::Tiling>),
) -> std::result::Result<tile::Pixels, Failed> {
    let count = part.count();
    let whole = tile::Tiling::strided(lh.max(lw), lh.max(lw), 0, 1);
    let tiling = match (most, tiling) {
        (Some(most), Some(tiling)) if count * lh * lw * sc * sc > most => {
            tiling.seated(most / (count * sc * sc), lh, lw)
        }
        _ => whole,
    };
    let mut out = tile::Pixels {
        frames: n as usize,
        height: lh as usize,
        width: lw as usize,
        colours: c as usize,
        values: vec![0.0; (n * lh * lw * c) as usize],
    };
    let mut above: Option<Vec<tile::Pixels>> = None;
    for row in tiling.tiles(lh, lw) {
        let mut made = Vec::with_capacity(row.len());
        for t in &row {
            let (height, width) = (t.height * sc, t.width * sc);
            let (left, top) = ((t.left * sc) as i32, (t.top * sc) as i32);
            let pixels = Channel::seeded([count, height, width, 3], dtype::f32);
            pixels.set_frames(&part.crop(left, top, width, height, (0, 0, 0))?)?;
            let pass = ForwardPass::new();
            on(&pass, 0, "vae.encode", "latents")?;
            pass.input(0, "pixels", &pixels)?;
            let rows = n * t.height * t.width;
            let latent = Channel::new([rows, c], dtype::f32);
            pass.epilogue(move || latent.put(intrinsics::output_rows(0, "pixels", rows)));
            pass.submit(pipe)?;
            made.push(tile::Pixels {
                frames: n as usize,
                height: t.height as usize,
                width: t.width as usize,
                colours: c as usize,
                values: latent.take_host::<Vec<f32>>().await?,
            });
            latent.release();
            pixels.release();
        }
        above = Some(tile::blend_row(
            &tiling,
            &row,
            above.as_deref(),
            made,
            &mut out,
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_strength_leaves_out_the_steps_its_release_does() {
        // diffusers' FluxImg2ImgPipeline and StableDiffusionXLImg2ImgPipeline
        assert_eq!(skipped(28, 0.6, true), Some(11));
        assert_eq!(skipped(28, 0.6, false), Some(12));
        assert_eq!(skipped(8, 1.0, true), Some(0));
        assert_eq!(skipped(4, 0.1, true), Some(3));
        assert_eq!(skipped(4, 0.1, false), None);
    }

    #[test]
    fn a_strength_chooses_the_start_where_a_model_reads_references_too() {
        let stated = json!({"strength": 0.6, "steps": "up"});
        let of = |extra: Value| {
            let mut body =
                json!({"prompt": "x", "images": [{"image_url": "data:image/png;base64,AA=="}]});
            (body.as_object_mut().unwrap()).extend(extra.as_object().unwrap().clone());
            compat::images::parse(&body).unwrap()
        };
        let at = |strength| Over { strength, up: true };
        let chosen = |extra, stated, reads| chosen(&of(extra), stated, reads).ok();
        assert_eq!(chosen(json!({}), Some(&stated), false), Some(Some(at(0.6))));
        assert_eq!(chosen(json!({}), Some(&stated), true), Some(None));
        let half = json!({"strength": 0.5});
        assert_eq!(
            chosen(half.clone(), Some(&stated), true),
            Some(Some(at(0.5)))
        );
        assert_eq!(chosen(half, None, true), None);
        let masked = json!({"mask": {"image_url": "data:image/png;base64,AA=="}});
        assert_eq!(chosen(masked.clone(), Some(&stated), true), None);
        // one that reads what it draws over does so under a mask alone
        let both = json!({"strength": 0.8, "steps": "up", "reference": true});
        assert_eq!(chosen(masked, Some(&both), true), Some(Some(at(0.8))));
        assert_eq!(chosen(json!({}), Some(&both), true), Some(None));
        assert_eq!(chosen(json!({"strength": 0.5}), Some(&both), true), None);
    }
}
