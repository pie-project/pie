//! A part's media: how the host turns what a request carries (a still) into
//! what the part's forward reads. A declared value, not a function: a model
//! states it under its part's name (`model(..., media = {"vision":
//! media.image(...)})`), and it goes where the part is cut.

use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::starlark_simple_value;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::{NoSerialize, StarlarkValue};
use starlark_derive::{starlark_module, starlark_value};

/// A part's media.
#[derive(Clone, Debug, PartialEq)]
pub enum Media {
    /// Stills, cut into square patches.
    Image(Image),
}

/// How a still is read: resized, cut into `patch`-square patches merged in
/// `block`-square blocks, its tokens placed by M-RoPE where `mrope`, each
/// channel normalized by `mean` and `std`. Its tokens are a block's each,
/// row by row, `row_end` more after each row of blocks and `end` more after
/// the last (the rows' and the still's learned ends, which a model's forward
/// writes).
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub patch: u32,
    pub block: u32,
    pub mrope: bool,
    pub resize: Resize,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub row_end: u32,
    pub end: u32,
    /// TRANSITIONAL: the tokens today's host splices a still's run between
    /// and fills it with (`prefix`, `placeholder`, `suffix`), each a special
    /// of the model's tokenizer. Phase 4 deletes it: media.wit hands a
    /// driver the patches and the driver assembles the still's tokens.
    pub markers: Option<Markers>,
}

/// TRANSITIONAL ([`Image::markers`]): the tokens a still's run is spliced
/// between and filled with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Markers {
    pub prefix: String,
    pub placeholder: String,
    pub suffix: String,
}

impl Image {
    /// The rows and columns of blocks a still `h` by `w` pixels is cut
    /// into, as framed.
    pub fn blocks(&self, h: u32, w: u32) -> anyhow::Result<(u32, u32)> {
        let (fh, fw) = self.resize.frame(h, w)?;
        let side = self.patch * self.block;
        if !fh.is_multiple_of(side) || !fw.is_multiple_of(side) {
            anyhow::bail!(
                "a still framed {fh} x {fw} is no whole number of {side}-pixel blocks a side"
            );
        }
        Ok((fh / side, fw / side))
    }

    /// The tokens a still `h` by `w` pixels takes: `rows × (cols + row_end)
    /// + end`, its blocks' rows and columns as [`Image::blocks`] cuts them.
    pub fn tokens(&self, h: u32, w: u32) -> anyhow::Result<u64> {
        let (rows, cols) = self.blocks(h, w)?;
        Ok(u64::from(rows) * (u64::from(cols) + u64::from(self.row_end)) + u64::from(self.end))
    }
}

/// How a still's size is chosen before it is cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resize {
    /// Each side rounded to a multiple of `factor`, the area then scaled,
    /// aspect kept, into `min_pixels..=max_pixels` (Qwen's processors'
    /// `smart_resize`).
    Smart {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
    },
}

impl Resize {
    /// The `(height, width)` an `h` × `w` still is resized to.
    pub fn frame(&self, h: u32, w: u32) -> anyhow::Result<(u32, u32)> {
        match *self {
            Resize::Smart {
                factor,
                min_pixels,
                max_pixels,
            } => smart(h, w, factor, min_pixels, max_pixels),
        }
    }
}

fn smart(
    h: u32,
    w: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> anyhow::Result<(u32, u32)> {
    let (long, short) = (h.max(w), h.min(w));
    if short == 0 || u64::from(long) > 200 * u64::from(short) {
        anyhow::bail!("a {h} x {w} image has an aspect ratio past 200");
    }
    let f = f64::from(factor);
    // As the processors compute it, in floats, each quotient truncated.
    let whole = |x: f64| (x / f).trunc();
    let round = |x: f64| (x / f + 0.5).trunc() * f;
    let floor = |x: f64| whole(x) * f;
    let ceil = |x: f64| (whole(x) + if x > whole(x) * f { 1.0 } else { 0.0 }) * f;
    let (hf, wf) = (f64::from(h), f64::from(w));
    let (mut hb, mut wb) = (round(hf), round(wf));
    if hb * wb > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        hb = floor(hf / beta).max(f);
        wb = floor(wf / beta).max(f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        hb = ceil(hf * beta);
        wb = ceil(wf * beta);
    }
    Ok((hb as u32, wb as u32))
}

/// A media value as a file states it.
#[derive(Debug, Clone, PartialEq, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct MediaValue(#[allocative(skip)] pub(crate) Media);

starlark_simple_value!(MediaValue);

impl fmt::Display for MediaValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Media::Image(i) => write!(f, "media.image(patch = {}, block = {})", i.patch, i.block),
        }
    }
}

#[starlark_value(type = "media")]
impl<'v> StarlarkValue<'v> for MediaValue {}

/// A resize as a file states it.
#[derive(Debug, Clone, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct ResizeValue(#[allocative(skip)] pub(crate) Resize);

starlark_simple_value!(ResizeValue);

impl fmt::Display for ResizeValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Resize::Smart {
                factor,
                min_pixels,
                max_pixels,
            } => write!(f, "resize.smart({factor}, {min_pixels}, {max_pixels})"),
        }
    }
}

#[starlark_value(type = "resize")]
impl<'v> StarlarkValue<'v> for ResizeValue {}

#[starlark_module]
fn media_namespace(builder: &mut GlobalsBuilder) {
    /// Stills, resized by `resize`, cut into `patch`-square patches merged
    /// in `block`-square blocks, each channel normalized by `mean` and `std`;
    /// `mrope`, their tokens placed by M-RoPE. A still's tokens are a
    /// block's each, `row_end` more after each row of blocks and `end` more
    /// after the last.
    fn image(
        #[starlark(require = named)] patch: u32,
        #[starlark(require = named)] block: u32,
        #[starlark(require = named)] mrope: bool,
        #[starlark(require = named)] resize: &ResizeValue,
        #[starlark(require = named)] mean: UnpackList<UnpackFloat>,
        #[starlark(require = named)] std: UnpackList<UnpackFloat>,
        #[starlark(require = named, default = 0)] row_end: u32,
        #[starlark(require = named, default = 0)] end: u32,
        // TRANSITIONAL: read only by today's host splice; Phase 4 deletes it
        // (media.wit, a driver assembling a still's tokens).
        #[starlark(require = named, default = NoneOr::None)] markers: NoneOr<UnpackList<String>>,
    ) -> anyhow::Result<MediaValue> {
        if patch == 0 || block == 0 {
            anyhow::bail!("`media.image`: `patch` and `block` are counts above zero");
        }
        if mean.items.len() != std.items.len() || mean.items.is_empty() {
            anyhow::bail!("`media.image`: `mean` and `std` give each channel one value");
        }
        let markers = match markers.into_option() {
            None => None,
            Some(list) => {
                let [prefix, placeholder, suffix]: [String; 3] =
                    list.items.try_into().map_err(|items: Vec<String>| {
                        anyhow::anyhow!(
                            "`media.image`: `markers` is (prefix, placeholder, suffix), not {} \
                             strings",
                            items.len()
                        )
                    })?;
                Some(Markers {
                    prefix,
                    placeholder,
                    suffix,
                })
            }
        };
        Ok(MediaValue(Media::Image(Image {
            patch,
            block,
            mrope,
            resize: resize.0.clone(),
            mean: mean.items.into_iter().map(|x| x.0).collect(),
            std: std.items.into_iter().map(|x| x.0).collect(),
            row_end,
            end,
            markers,
        })))
    }
}

#[starlark_module]
fn resize_namespace(builder: &mut GlobalsBuilder) {
    /// Each side rounded to a multiple of `factor`, the area then scaled,
    /// aspect kept, into `min_pixels..=max_pixels`.
    fn smart(
        #[starlark(require = named)] factor: u32,
        #[starlark(require = named)] min_pixels: u64,
        #[starlark(require = named)] max_pixels: u64,
    ) -> anyhow::Result<ResizeValue> {
        if factor == 0 || min_pixels > max_pixels {
            anyhow::bail!(
                "`resize.smart`: `factor` is above zero and `min_pixels` at most `max_pixels`"
            );
        }
        Ok(ResizeValue(Resize::Smart {
            factor,
            min_pixels,
            max_pixels,
        }))
    }
}

pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    builder.namespace("media", media_namespace);
    builder.namespace("resize", resize_namespace);
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN: Resize = Resize::Smart {
        factor: 32,
        min_pixels: 65536,
        max_pixels: 16_777_216,
    };

    #[test]
    fn a_still_is_framed_as_qwen_s_processor_frames_it() {
        // In bounds: each side rounded to the factor.
        assert_eq!(QWEN.frame(480, 640).unwrap(), (480, 640));
        assert_eq!(QWEN.frame(500, 333).unwrap(), (512, 320));
        // Too small: scaled up to the least area.
        assert_eq!(QWEN.frame(10, 10).unwrap(), (256, 256));
        // Too large: scaled down within the most.
        let (h, w) = QWEN.frame(8000, 6000).unwrap();
        assert!(u64::from(h) * u64::from(w) <= 16_777_216 && h % 32 == 0 && w % 32 == 0);
        assert!(QWEN.frame(1, 201).is_err());
        assert!(QWEN.frame(0, 10).is_err());
    }

    #[test]
    fn a_still_s_tokens_are_its_blocks_and_the_ends_of_its_rows() {
        let image = |row_end, end| Image {
            patch: 16,
            block: 2,
            mrope: false,
            resize: QWEN,
            mean: vec![0.5],
            std: vec![0.5],
            row_end,
            end,
            markers: None,
        };
        // 512 x 512 frames as itself: 16 x 16 blocks of 32 pixels.
        assert_eq!(image(0, 0).blocks(512, 512).unwrap(), (16, 16));
        assert_eq!(image(0, 0).tokens(512, 512).unwrap(), 256);
        // A newline after each row and a separator after the still:
        // DeepSeek-OCR's 16 x 16 + 16 + 1.
        assert_eq!(image(1, 1).tokens(512, 512).unwrap(), 273);
    }
}
