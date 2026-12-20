//! The pictures an edit hands the model: its `reference` stream's.
//!
//! A model that reads references states a `denoise` stream named
//! `reference`, a lane a picture, grouped with its prompt's and its target's
//! lanes. The lane binds the picture's latent as `latents` and its place
//! among the request's pictures, `0..`, as an input of the stream's own
//! name: how that place sets the picture's positions apart from the target's
//! is the model's. A model that states no such stream refuses a picture by
//! name.
//!
//! Each picture is laid out as the model's meta states (`reference`): shrunk
//! by Lanczos under `max_pixels` where it is larger, its sides floored, then
//! its centre cut to whole multiples of `multiple` a side (by default the
//! latent's `spatial_compression`) ([`Layout::fit`]). It is read by the
//! `vae.encode` reading into the latent `[1, h, w, channels]` its lane binds,
//! in `[-1, 1]` as the frames seam puts it.

use compat::ApiError;
use compat::image::Picture;
use compat::images::{ImageRequest, Reference};
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};
use serde_json::Value;

use crate::{Failed, lane, on};

/// The stream a picture is read in, and the input its place is bound as.
pub const STREAM: &str = "reference";

/// How a picture is laid out before the model reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The most pixels a picture keeps; a larger one is shrunk under it.
    pub max_pixels: Option<u64>,
    /// What each side is cut to a whole multiple of.
    pub multiple: u32,
}

/// Where a picture of a size goes: resized to `resize` first where it
/// states one, then cut to the window `(left, top, width, height)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fitted {
    pub resize: Option<(u32, u32)>,
    pub crop: (u32, u32, u32, u32),
}

impl Layout {
    /// The layout the model's meta states (`reference`), its `multiple` by
    /// default `compression`, the latent's pixels a cell.
    pub fn of(meta: Option<&Value>, compression: u32) -> Layout {
        let int = |key: &str| meta.and_then(|m| m.get(key)).and_then(Value::as_u64);
        Layout {
            max_pixels: int("max_pixels").filter(|&n| n > 0),
            multiple: int("multiple")
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .unwrap_or(compression.max(1)),
        }
    }

    /// Where a `width` x `height` picture goes: past `max_pixels`, scaled by
    /// `sqrt(max_pixels / pixels)`, each side floored; then its centre cut to
    /// whole multiples. A side shorter than one multiple is refused.
    pub fn fit(&self, width: u32, height: u32) -> std::result::Result<Fitted, String> {
        let pixels = u64::from(width) * u64::from(height);
        let resize = self.max_pixels.filter(|&max| pixels > max).map(|max| {
            let scale = (max as f64 / pixels as f64).sqrt();
            let side = |v: u32| ((f64::from(v) * scale) as u32).max(1);
            (side(width), side(height))
        });
        let (w, h) = resize.unwrap_or((width, height));
        let m = self.multiple;
        let (cw, ch) = (w / m * m, h / m * m);
        if cw == 0 || ch == 0 {
            return Err(format!(
                "a picture of {width}x{height} is under the {m} pixels a side this model reads"
            ));
        }
        Ok(Fitted {
            resize,
            crop: ((w - cw) / 2, (h - ch) / 2, cw, ch),
        })
    }
}

/// The model's `reference` lane of `denoise`, refused by name where it
/// states none.
pub fn lane_of_model() -> std::result::Result<model::LaneDecl, ApiError> {
    let stated = model::switch("stream").is_some_and(|s| s.values.iter().any(|v| v == STREAM));
    let refused = || {
        ApiError::openai(
            format!(
                "this model reads no reference pictures: its `denoise` states no `{STREAM}` stream"
            ),
            Some("image"),
        )
    };
    let decl = stated
        .then(|| lane("denoise", STREAM).ok())
        .flatten()
        .ok_or_else(refused)?;
    if !decl.inputs.iter().any(|i| i.name == "latents") {
        return Err(refused());
    }
    Ok(decl)
}

/// The request's pictures, decoded (a clip's first frame) and laid out as
/// the model reads them; `body` is the request's, which a form's files are
/// slices of.
pub async fn pictures(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
) -> std::result::Result<Vec<Frames>, Failed> {
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let layout = Layout::of(
        inferlet::model::meta_value()?.get(STREAM),
        space.spatial_compression,
    );
    let refused =
        |i: usize, why: String| ApiError::openai(format!("image {i}: {why}"), Some("image"));
    let mut out = Vec::with_capacity(req.references.len());
    for (i, reference) in req.references.iter().enumerate() {
        let blob = match reference {
            Reference::Part(part) => part.blob(body).map_err(|e| refused(i, e.0))?,
            Reference::Picture(Picture::Bytes(bytes)) => {
                inferlet::frames::Blob::from_bytes(bytes, "")
            }
            Reference::Picture(Picture::Remote(url)) => {
                let bytes = compat::fetch::get(url)
                    .await
                    .map_err(|why| refused(i, why))?;
                inferlet::frames::Blob::from_bytes(&bytes, "")
            }
        };
        let mut frames = Frames::decode(&blob).map_err(|e| refused(i, e))?;
        if frames.count() > 1 {
            frames = frames.frame(0).map_err(|e| refused(i, e))?;
        }
        let fitted = layout
            .fit(frames.width(), frames.height())
            .map_err(|why| refused(i, why))?;
        if let Some((w, h)) = fitted.resize {
            frames = frames
                .resize(w, h, Filter::Lanczos)
                .map_err(|e| refused(i, e))?;
        }
        let (left, top, w, h) = fitted.crop;
        if (w, h) != (frames.width(), frames.height()) {
            frames = frames
                .crop(left as i32, top as i32, w, h, (0, 0, 0))
                .map_err(|e| refused(i, e))?;
        }
        out.push(frames);
    }
    Ok(out)
}

/// A picture's latent, `[1, h, w, channels]`, filled by a `vae.encode`
/// pass on `pipe`.
pub fn encode(pipe: &Pipeline, picture: &Frames) -> std::result::Result<Channel, Failed> {
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let (sc, c) = (space.spatial_compression.max(1), space.channels);
    let (width, height) = (picture.width(), picture.height());
    let (lh, lw) = (height / sc, width / sc);
    let vae = lane("vae.encode", "latents")?;
    let all = Channel::seeded([1, height * width * 3], dtype::f32);
    all.set_frames(picture)?;
    let pass = ForwardPass::new();
    on(&pass, 0, "vae.encode", "latents")?;
    let ws = WorkingSet::new();
    if vae.state {
        pass.state(&[&ws], StateGeometry::default())?;
    }
    let pixels = Channel::new([1, height, width, 3], dtype::f32).queued();
    pass.input(0, "pixels", &pixels)?;
    pass.prologue(move || {
        pixels.put(reshape(all.read(), [1, height, width, 3]));
    });
    let latent = Channel::new([1, lh, lw, c], dtype::f32).queued();
    pass.epilogue(move || {
        pixels.take();
        latent.put(reshape(
            intrinsics::output_rows(0, "pixels", lh * lw),
            [1, lh, lw, c],
        ));
    });
    pass.submit(pipe)?;
    Ok(latent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_shrunk_under_the_stated_pixels_and_its_centre_cut_to_the_multiple() {
        let layout = Layout::of(
            Some(&serde_json::json!({"max_pixels": 1048576, "multiple": 16})),
            8,
        );
        // Under the pixels: cut alone, its centre kept.
        assert_eq!(
            layout.fit(1000, 750),
            Ok(Fitted {
                resize: None,
                crop: (4, 7, 992, 736)
            })
        );
        // Over: scaled by sqrt(1048576 / 3000000), each side floored.
        assert_eq!(
            layout.fit(2000, 1500),
            Ok(Fitted {
                resize: Some((1182, 886)),
                crop: (7, 3, 1168, 880)
            })
        );
        assert_eq!(layout.fit(512, 512).unwrap().crop, (0, 0, 512, 512));
        assert!(layout.fit(10, 512).unwrap_err().contains("16"));
        // Stating nothing: the latent's cell, no limit.
        let plain = Layout::of(None, 8);
        assert_eq!(
            plain,
            Layout {
                max_pixels: None,
                multiple: 8
            }
        );
        assert_eq!(plain.fit(4100, 3).ok(), None);
        assert_eq!(plain.fit(4100, 9).unwrap().crop, (2, 0, 4096, 8));
    }
}
