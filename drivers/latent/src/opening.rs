//! The picture a clip is drawn from, for a model whose denoiser reads it
//! beside every latent (its meta's `latent.opening`): the clip's frames with
//! that picture first and nothing after it (zeros), encoded by the model's
//! `vae.encode` a latent frame a pass, bound as the input `opening.input` of
//! the clip's stream at each step. `opening.fit` says how it is put on the
//! clip's frame: `stretch`, or `cover`, cut about its centre. A clip naming
//! no size takes its shape where `opening.shape` says so. A request without
//! one is refused.

use compat::images::Reference;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};
use serde_json::Value;

use crate::video::{FrameGrid, invalid};
use crate::{Failed, SizeStep, lane, on, reference};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    pub input: String,
    cover: bool,
    shape: bool,
}

impl Opening {
    /// What `meta` states of it (`latent.opening`).
    pub fn stated(meta: &Value) -> Result<Option<Opening>> {
        let Some(stated) = meta.pointer("/latent/opening") else {
            return Ok(None);
        };
        let said = |key: &str| stated.get(key).and_then(Value::as_str);
        let cover = match said("fit") {
            Some("cover") => true,
            Some("stretch") => false,
            _ => {
                return Err(format!(
                    "`latent.opening.fit` is `cover` or `stretch`: {stated}"
                ));
            }
        };
        Ok(Some(Opening {
            input: said("input")
                .ok_or_else(|| format!("`latent.opening` names no `input`: {stated}"))?
                .into(),
            cover,
            shape: stated
                .get("shape")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }))
    }

    /// The picture `first` of a request, decoded.
    pub async fn picture(
        &self,
        first: Option<&Reference>,
        last: bool,
    ) -> std::result::Result<Frames, Failed> {
        let Some(first) = first else {
            let why = "this model opens a clip on a picture: send it as `first_frame`";
            return Err(invalid(why, "first_frame").into());
        };
        if last {
            let why = "this model opens a clip on a picture and ends it on none";
            return Err(invalid(why, "last_frame").into());
        }
        let body = inferlet::frames::Blob::from_bytes(&[], "");
        let frames = reference::picture(0, first, &body).await;
        Ok(frames.map_err(|e| crate::ends::renamed(e, "first_frame"))?)
    }

    /// The size of a clip naming none: `size`'s pixels in the picture's shape,
    /// each side cut to the model's grid.
    pub fn size(&self, picture: &Frames, size: (u32, u32), step: SizeStep) -> (u32, u32) {
        if self.shape {
            shaped((picture.width(), picture.height()), size, step.pixels())
        } else {
            size
        }
    }

    /// The latent `[frames, height, width, channels]`, `sc` pixels a side of
    /// one, of a clip that opens on `picture`.
    pub fn encoded(
        &self,
        pipe: &Pipeline,
        picture: &Frames,
        grid: FrameGrid,
        [lt, lh, lw, c]: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        let vae = lane("vae.encode", "latents")?;
        if !vae.state || (grid.first_frames, grid.first_latents, grid.latent_period) != (1, 1, 1) {
            return Err(
                "a clip opens on a picture where its encoder reads a frame, then a period \
                        a pass"
                    .into(),
            );
        }
        let (width, height, cells) = (lw * sc, lh * sc, lh * lw);
        let put = self.put(picture, (width, height));
        let first = Channel::seeded([1, height, width, 3], dtype::f32);
        first.set_frames(&put.map_err(|why| invalid(why, "first_frame"))?)?;
        // (the frames after it, the same of every pass)
        let after = [grid.frame_period, height, width, 3];
        let rest = Channel::from_shaped(after, vec![0f32; after.iter().product::<u32>() as usize]);
        let set = WorkingSet::new();
        let latent = Channel::new([lt, lh, lw, c], dtype::f32).queued();
        for j in 0..lt {
            let pass = ForwardPass::new();
            on(&pass, 0, "vae.encode", "latents")?;
            pass.state(&[&set], StateGeometry::default())?;
            pass.input(0, "pixels", if j == 0 { &first } else { &rest })?;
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
        }
        Ok(latent)
    }

    fn put(&self, picture: &Frames, to: (u32, u32)) -> std::result::Result<Frames, String> {
        let from = (picture.width(), picture.height());
        if from == to {
            return picture.frame(0);
        }
        if !self.cover {
            return picture.resize(to.0, to.1, Filter::Lanczos);
        }
        let ((left, top), (width, height)) = middle(from, to);
        (picture.crop(left as i32, top as i32, width, height, (0, 0, 0))?).resize(
            to.0,
            to.1,
            Filter::Bicubic,
        )
    }
}

/// The part of a `from` picture in the shape of `to`, about its centre: its
/// left and top, and its size.
fn middle(from: (u32, u32), to: (u32, u32)) -> ((u32, u32), (u32, u32)) {
    let of = |a: u32, b: u32, c: u32| ((f64::from(a) / f64::from(b) * f64::from(c)) as u32).max(1);
    let (w, h) = if u64::from(from.1) * u64::from(to.0) < u64::from(to.1) * u64::from(from.0) {
        (of(from.1, to.1, to.0), from.1)
    } else {
        (from.0, of(from.0, to.0, to.1))
    };
    (((from.0 - w) / 2, (from.1 - h) / 2), (w, h))
}

/// `size`'s pixels in the shape of `from`, each side cut to a multiple of
/// `multiple`.
fn shaped(from: (u32, u32), size: (u32, u32), multiple: u32) -> (u32, u32) {
    let area = f64::from(size.0) * f64::from(size.1);
    let ratio = f64::from(from.1) / f64::from(from.0);
    let cut = |side: f64| ((side.round_ties_even() as u32) / multiple).max(1) * multiple;
    (cut((area / ratio).sqrt()), cut((area * ratio).sqrt()))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// (MOVA's `crop_and_resize`; the size in the model card of
    /// Wan-AI/Wan2.2-I2V-A14B-Diffusers)
    #[test]
    fn a_picture_covers_its_clip_or_gives_it_its_shape() {
        assert_eq!(middle((1000, 1000), (640, 352)), ((0, 225), (1000, 550)));
        assert_eq!(middle((1920, 1080), (640, 640)), ((420, 0), (1080, 1080)));
        assert_eq!(shaped((1280, 720), (832, 480), 16), (832, 464));
        assert_eq!(shaped((600, 900), (832, 480), 16), (512, 768));
    }

    #[test]
    fn a_model_states_the_picture_its_clip_opens_on() {
        let of = |opening: Value| Opening::stated(&json!({"latent": {"opening": opening}}));
        let read = of(json!({"input": "opening", "fit": "cover"}));
        let read = read.unwrap().unwrap();
        assert!(read.cover && !read.shape);
        assert!(of(json!({"input": "opening", "fit": "fill"})).is_err());
        assert_eq!(Opening::stated(&json!({})), Ok(None));
    }
}
