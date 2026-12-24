//! A part's media: how the host cuts what a request carries (a still) into
//! what the part's forward reads. A declared value, not a function: a model
//! states it under its part's name (`program(..., media = {"vision":
//! media.image(...)})`), and it goes where the part is cut.
//!
//! What size a still is read at, and the tokens it is spelled with, are no
//! part of it: those are its driver's, which sizes the pixels before the
//! host cuts them and says where their run stands among its tokens.

use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::starlark_simple_value;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::{NoSerialize, StarlarkValue};
use starlark_derive::{starlark_module, starlark_value};

/// A part's media.
#[derive(Clone, Debug, PartialEq)]
pub enum Media {
    /// Stills, cut into square patches.
    Image(Image),
}

/// How a still is read: cut into `patch`-square patches merged in
/// `block`-square blocks, its tokens placed by M-RoPE where `mrope`, each
/// channel normalized by `mean` and `std`. Its tokens are a block's each,
/// row by row, `row_end` more after each row of blocks and `end` more after
/// the last (the rows' and the still's learned ends, which a model's forward
/// writes). Where `split_rows`, the trunk may take a still's rows across
/// several fires, each carrying the still's whole tower input. `most`
/// states the blocks of the largest still it reads, in `most_rows` rows
/// (as many as its blocks where unstated); zero where it states none.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub patch: u32,
    pub block: u32,
    pub mrope: bool,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub row_end: u32,
    pub end: u32,
    pub split_rows: bool,
    pub most: u32,
    pub most_rows: u32,
}

impl Image {
    /// The rows and columns of blocks a still `h` by `w` pixels is cut
    /// into; refused where it is no whole number of them.
    pub fn blocks(&self, h: u32, w: u32) -> anyhow::Result<(u32, u32)> {
        let side = self.patch * self.block;
        if h == 0 || w == 0 || !h.is_multiple_of(side) || !w.is_multiple_of(side) {
            anyhow::bail!("a still of {h} x {w} is no whole number of {side}-pixel blocks a side");
        }
        Ok((h / side, w / side))
    }

    /// The tokens a still `h` by `w` pixels takes: `rows × (cols + row_end)
    /// + end`, its blocks' rows and columns as [`Image::blocks`] cuts them.
    pub fn tokens(&self, h: u32, w: u32) -> anyhow::Result<u64> {
        let (rows, cols) = self.blocks(h, w)?;
        Ok(u64::from(rows) * (u64::from(cols) + u64::from(self.row_end)) + u64::from(self.end))
    }

    /// The token rows of the largest still it reads whole: its blocks, a
    /// row's ends and the still's; `None` where it states no largest still
    /// or may take a still's rows across fires.
    #[must_use]
    pub fn largest_span(&self) -> Option<u32> {
        let rows = if self.most_rows == 0 {
            self.most
        } else {
            self.most_rows
        };
        (self.most > 0 && !self.split_rows).then(|| self.most + rows * self.row_end + self.end)
    }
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

#[starlark_module]
fn media_namespace(builder: &mut GlobalsBuilder) {
    /// Stills cut into `patch`-square patches merged in `block`-square
    /// blocks, each channel normalized by `mean` and `std`; `mrope`, their
    /// tokens placed by M-RoPE. A still's tokens are a block's each,
    /// `row_end` more after each row of blocks and `end` more after the
    /// last; `split_rows`, its rows may span several fires; `most`, the
    /// blocks of the largest still it reads, in `most_rows` rows.
    fn image(
        #[starlark(require = named)] patch: u32,
        #[starlark(require = named)] block: u32,
        #[starlark(require = named)] mrope: bool,
        #[starlark(require = named)] mean: UnpackList<UnpackFloat>,
        #[starlark(require = named)] std: UnpackList<UnpackFloat>,
        #[starlark(require = named, default = 0)] row_end: u32,
        #[starlark(require = named, default = 0)] end: u32,
        #[starlark(require = named, default = false)] split_rows: bool,
        #[starlark(require = named, default = 0)] most: u32,
        #[starlark(require = named, default = 0)] most_rows: u32,
    ) -> anyhow::Result<MediaValue> {
        if patch == 0 || block == 0 {
            anyhow::bail!("`media.image`: `patch` and `block` are counts above zero");
        }
        if mean.items.len() != std.items.len() || mean.items.is_empty() {
            anyhow::bail!("`media.image`: `mean` and `std` give each channel one value");
        }
        Ok(MediaValue(Media::Image(Image {
            patch,
            block,
            mrope,
            mean: mean.items.into_iter().map(|x| x.0).collect(),
            std: std.items.into_iter().map(|x| x.0).collect(),
            row_end,
            end,
            split_rows,
            most,
            most_rows,
        })))
    }
}

pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    builder.namespace("media", media_namespace);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_still_s_tokens_are_its_blocks_and_the_ends_of_its_rows() {
        let image = |row_end, end| Image {
            patch: 16,
            block: 2,
            mrope: false,
            mean: vec![0.5],
            std: vec![0.5],
            row_end,
            end,
            split_rows: false,
            most: 0,
            most_rows: 0,
        };
        // 512 x 512: 16 x 16 blocks of 32 pixels.
        assert_eq!(image(0, 0).blocks(512, 512).unwrap(), (16, 16));
        assert_eq!(image(0, 0).tokens(512, 512).unwrap(), 256);
        // A newline after each row and a separator after the still:
        // 16 x 16 + 16 + 1.
        assert_eq!(image(1, 1).tokens(512, 512).unwrap(), 273);
        // A still no whole number of blocks is refused, not sized.
        assert!(image(0, 0).blocks(500, 512).is_err());
        assert!(image(0, 0).blocks(0, 512).is_err());
    }
}
