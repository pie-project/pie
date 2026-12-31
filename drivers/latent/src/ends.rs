//! The frames a clip is asked to start from and to end on (`first_frame`,
//! `last_frame`), for a model whose meta states the canvas they are put on
//! (`reference.canvas`): a clip of no size takes the shape of the first it
//! names ([`Canvas::of_shape`]); that one is stretched onto the clip's
//! frame, and one after it covers the frame, cut about its centre
//! ([`cover`]). Each is read by the model's text encoder as it is put, and
//! is a lane of its denoiser's `reference` stream: its latent as
//! `latents`, the model's own noise in it (`reference.noise`), and as
//! `reference` which end it is, 0 the first frame and 1 the last.

use compat::ApiError;
use compat::formats::latent::seen;
use compat::images::Reference;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames, Image};
use serde_json::Value;

use crate::reference::{self, STREAM, Sights};
use crate::{Failed, lane, sampler, video};

/// The key of the first end's noise, past every sample's of the clip.
const NOISE: u32 = 1 << 16;

/// The canvas a clip of no size takes from a frame: `short_edge` pixels on
/// its shorter side, or as many as `max_pixels` leaves, each side rounded to
/// a multiple of `multiple`; no frame longer than `max_ratio` to 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canvas {
    pub short_edge: u32,
    pub max_pixels: u32,
    pub multiple: u32,
    pub max_ratio: u32,
}

impl Canvas {
    /// The canvas `meta` states (`reference.canvas`); none where it states
    /// none.
    pub fn stated(meta: &Value) -> std::result::Result<Option<Canvas>, String> {
        let Some(stated) = meta.pointer("/reference/canvas") else {
            return Ok(None);
        };
        let count = |name: &str| {
            (stated.get(name).and_then(Value::as_u64))
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("`reference.canvas.{name}` is no positive count: {stated}"))
        };
        Ok(Some(Canvas {
            short_edge: count("short_edge")?,
            max_pixels: count("max_pixels")?,
            multiple: count("multiple")?,
            max_ratio: count("max_ratio")?,
        }))
    }

    /// The clip's width and height of a `width` x `height` frame's shape.
    pub fn of_shape(&self, width: u32, height: u32) -> std::result::Result<(u32, u32), String> {
        let ratio = f64::from(width) / f64::from(height);
        let most = f64::from(self.max_ratio);
        if !(1.0 / most..=most).contains(&ratio) {
            return Err(format!(
                "a {width}x{height} frame is past the {most} to 1 this model draws; name a `size`"
            ));
        }
        let short = f64::from(self.short_edge);
        let (w, h) = if ratio >= 1.0 {
            (short * ratio, short)
        } else {
            (short, short / ratio)
        };
        let scale = (f64::from(self.max_pixels) / (w * h)).sqrt().min(1.0);
        let side = |v: f64| {
            let of = (v * scale / f64::from(self.multiple)).round_ties_even() as u32;
            of.max(1) * self.multiple
        };
        Ok((side(w), side(h)))
    }
}

/// The size a `from` frame is scaled to so that it covers `to`, and the left
/// and top of the `to` cut out of it.
fn cover(from: (u32, u32), to: (u32, u32)) -> ((u32, u32), (u32, u32)) {
    let of = |a: u32, b: u32| f64::from(a) / f64::from(b);
    let scale = of(to.0, from.0).max(of(to.1, from.1));
    let side = |v: u32, least: u32| ((f64::from(v) * scale).round_ties_even() as u32).max(least);
    let sized = (side(from.0, to.0), side(from.1, to.1));
    (sized, ((sized.0 - to.0) / 2, (sized.1 - to.1) / 2))
}

/// The frames a clip is asked for, as sent, in order: each the request's
/// name for it and which end it is.
#[derive(Default)]
pub struct Ends {
    sent: Vec<(&'static str, f32, Frames)>,
}

/// The ends put on a clip's frame.
#[derive(Default)]
pub struct Put {
    frames: Vec<(f32, Frames)>,
    pub seen: Option<Sights>,
}

impl Ends {
    /// The request's frames decoded; one a model that states no canvas for
    /// it is asked for refused by name.
    pub async fn of(
        ends: [(&'static str, f32, Option<&Reference>); 2],
        canvas: Option<Canvas>,
    ) -> std::result::Result<Ends, Failed> {
        let mut sent = Vec::new();
        for (name, end, reference) in ends {
            let Some(reference) = reference else { continue };
            if canvas.is_none() {
                let why = "this model draws a clip of its prompt alone, from no picture";
                return Err(video::invalid(why, name).into());
            }
            let body = inferlet::frames::Blob::from_bytes(&[], "");
            let frames = reference::picture(0, reference, &body).await;
            sent.push((name, end, frames.map_err(|e| renamed(e, name))?));
        }
        Ok(Ends { sent })
    }

    /// The clip's size where the request names none: its first frame's shape.
    pub fn size(
        &self,
        canvas: Option<Canvas>,
    ) -> std::result::Result<Option<(u32, u32)>, ApiError> {
        let Some(((name, _, frame), canvas)) = self.sent.first().zip(canvas) else {
            return Ok(None);
        };
        (canvas.of_shape(frame.width(), frame.height()))
            .map(Some)
            .map_err(|why| video::invalid(why, name))
    }

    /// Each frame put on a `width` x `height` one.
    pub fn put(&self, width: u32, height: u32) -> std::result::Result<Put, Failed> {
        if self.sent.is_empty() {
            return Ok(Put::default());
        }
        let written = seen(&inferlet::model::meta_value()?)
            .ok_or("this model's `format` does not say how a clip's frames are written")?;
        let (mut frames, mut stills) = (Vec::new(), Vec::new());
        for (i, (name, end, sent)) in self.sent.iter().enumerate() {
            let from = (sent.width(), sent.height());
            let put = if from == (width, height) {
                sent.frame(0)
            } else if i == 0 {
                sent.resize(width, height, Filter::Lanczos)
            } else {
                let ((w, h), (left, top)) = cover(from, (width, height));
                (sent.resize(w, h, Filter::Lanczos))
                    .and_then(|f| f.crop(left as i32, top as i32, width, height, (0, 0, 0)))
            };
            let put = put.map_err(|why| video::invalid(why, name))?;
            stills.push(Image::from_frames(&put).map_err(|why| video::invalid(why, name))?);
            if let Some(refused) = reference::refusal(i, (put.width(), put.height()))? {
                return Err(refused.into());
            }
            frames.push((*end, put));
        }
        Ok(Put {
            frames,
            seen: Some(Sights { stills, written }),
        })
    }

    /// The lanes the frames take beside a clip of `cells` latents a side,
    /// `channels` wide, for the passes a refusal is asked of: nothing encoded.
    pub fn stand_ins(
        &self,
        (height, width): (u32, u32),
        channels: u32,
    ) -> std::result::Result<Vec<sampler::Stream>, Failed> {
        (self.sent.iter())
            .map(|&(_, end, _)| {
                let latent = Channel::new([1, height, width, channels], dtype::f32);
                laid(end, latent)
            })
            .collect()
    }
}

impl Put {
    /// The frames' lanes, each encoded on `pipe`, and the noise the loop
    /// mixes into each before it starts.
    pub async fn lanes(
        &self,
        pipe: &Pipeline,
        (height, width): (u32, u32),
        channels: u32,
        seed: u32,
    ) -> std::result::Result<(Vec<sampler::Stream>, Vec<sampler::Noised>), Failed> {
        let noise = reference::noise()?;
        let (mut lanes, mut noised) = (Vec::new(), Vec::new());
        for (i, (end, frame)) in self.frames.iter().enumerate() {
            let mut latent = reference::encode(pipe, frame).await?;
            if let Some(sigma) = noise {
                let shape = [1, height, width, channels];
                let to = Channel::new(shape, dtype::f32).queued();
                noised.push(sampler::Noised {
                    from: latent,
                    to,
                    shape: sampler::Shape::Clip(shape),
                    sigma,
                    key: [seed, NOISE + i as u32],
                });
                latent = to;
            }
            lanes.push(laid(*end, latent)?);
        }
        Ok((lanes, noised))
    }
}

/// The lane of the clip's `end` holding `latent`.
fn laid(end: f32, latent: Channel) -> std::result::Result<sampler::Stream, Failed> {
    Ok(sampler::Stream {
        name: STREAM.into(),
        decl: lane("denoise", STREAM)?,
        sample: None,
        given: vec![
            ("latents".into(), latent),
            (STREAM.into(), Channel::from([end])),
        ],
    })
}

/// `error`, a picture's, naming the request's `param`.
pub fn renamed(mut error: ApiError, param: &str) -> ApiError {
    if let Some(at) = error.body.pointer_mut("/error/param") {
        *at = param.into();
    }
    error
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (diffusers 0.43.0's `resolve_canvas_size` and the follower's crop in
    /// `MiniMaxH3ResizeStep`)
    #[test]
    fn a_clip_takes_its_first_frame_s_shape_and_the_last_covers_it() {
        let canvas = Canvas {
            short_edge: 768,
            max_pixels: 768 * 1344,
            multiple: 32,
            max_ratio: 4,
        };
        assert_eq!(canvas.of_shape(16, 9), Ok((1344, 768)));
        assert_eq!(canvas.of_shape(1000, 1000), Ok((768, 768)));
        assert_eq!(canvas.of_shape(600, 1800), Ok((576, 1760)));
        assert!(canvas.of_shape(5000, 1000).is_err());
        assert_eq!(cover((1000, 1000), (640, 384)), ((640, 640), (0, 128)));
        assert_eq!(cover((1920, 1080), (640, 384)), ((683, 384), (21, 0)));
    }
}
