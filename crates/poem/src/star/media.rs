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
    /// The tokens the host splices a still's run between
    /// and fills it with (`prefix`, `placeholder`, `suffix`), each a special
    /// of the model's tokenizer, or an empty `prefix` or `suffix` for none.
    pub markers: Option<Markers>,
}

/// [`Image::markers`]: the tokens a still's run is spliced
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
    /// Each side rounded to a multiple of `factor` (halfway, to the even
    /// one), the area then scaled, aspect kept, into
    /// `min_pixels..=max_pixels` (Qwen's processors' `smart_resize`). With
    /// `min_side`, a still with a side under it is first taken as one scaled
    /// up, aspect kept, to that side, its other side rounded to a pixel
    /// (PaddleOCR-VL's processor). Sizes alone: the still itself is resized
    /// once, to the frame.
    Smart {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
        min_side: Option<u32>,
    },
    /// The aspect kept, scaled to fill `max_pixels`, each side then cut down
    /// to a multiple of `factor`; a side cut to nothing is one `factor`, the
    /// other its multiple of the aspect, at most `max_pixels / factor²`
    /// factors long (Gemma 4's processor's budgeted resize, `factor` its
    /// pooled block's side and `max_pixels` its soft-token budget's pixels).
    Budget { factor: u32, max_pixels: u64 },
    /// Stretched to exactly `height` by `width`, aspect not kept: the
    /// processors that read one fixed square (SigLIP, DaViT, SAM). An empty
    /// still is refused.
    Fixed { height: u32, width: u32 },
    /// Scaled down, aspect kept, so its longer side is at most `longest`
    /// (never up), each side then rounded to a multiple of `step`, at least
    /// `step` and at most `longest` (Pixtral's processor). An empty still is
    /// refused.
    Fit { longest: u32, step: u32 },
    /// Each side up to a multiple of `factor`. An area then under
    /// `min_pixels`: the still scaled to it first, aspect kept, each side up
    /// to a whole pixel and then to a multiple. One over `max_pixels`: the
    /// tallest still of its aspect whose sides, so raised, are within it,
    /// one `factor` square where none is. An empty still is refused.
    Ceil {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
    },
    /// Aspect kept: the still scaled to lie within the canvas `canvas`
    /// frames for it, the rest of the canvas `pad`ded.
    Pad { canvas: Box<Resize>, pad: Pad },
}

/// How a still lies on a canvas it does not fill ([`Resize::Pad`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pad {
    /// A still of fewer pixels than this is scaled up to meet the canvas,
    /// and any other only ever down; `None`, every still is scaled to it.
    pub enlarge_below: Option<u64>,
    pub place: Place,
    /// Each channel of the canvas past the still, 0 to 255: as it is before
    /// the channels are normalized.
    pub fill: [u8; 3],
    pub round: Round,
    pub filter: Filter,
}

/// Where a still lies on its canvas, along both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// At the top left, the padding after it.
    Start,
    Center,
    /// At the bottom right, the padding before it.
    End,
}

/// How a still's scaled sides, and a centered one's offsets, come to whole
/// pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// Down, a side being its length times the lesser of canvas over still.
    Down,
    /// Down, a side being its length over the greater of still over canvas:
    /// in floats not always the same pixel (720 x 1280 on 224 x 224 is 126
    /// rows so, and 125 by `Down`).
    DownRatio,
    /// To the nearest, a half to the even one.
    Nearest,
}

/// How a still's pixels are resampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// Cubic (Catmull-Rom, a = -1/2), over every source pixel a target one
    /// covers.
    Bicubic,
    /// Linear, over every source pixel a target one covers.
    Bilinear,
    /// Linear between the four source pixels nearest a target one's center,
    /// however many it covers: what shrinks a still without antialiasing.
    Bilinear4,
}

/// How a still is laid out before it is cut: resampled by `filter` to
/// `still`, set at `at` on a `canvas` of `fill`. Sizes are `(height,
/// width)`, and `at` is `(top, left)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Laid {
    pub canvas: (u32, u32),
    pub still: (u32, u32),
    pub at: (u32, u32),
    pub fill: [u8; 3],
    pub filter: Filter,
}

impl Laid {
    /// A still stretched to the whole of `canvas`.
    #[must_use]
    pub fn stretched(canvas: (u32, u32)) -> Laid {
        Laid {
            canvas,
            still: canvas,
            at: (0, 0),
            fill: [0; 3],
            filter: Filter::Bicubic,
        }
    }
}

impl Resize {
    /// How an `h` × `w` still is laid out: stretched to its frame, but by a
    /// `Pad`.
    pub fn laid(&self, h: u32, w: u32) -> anyhow::Result<Laid> {
        let canvas = self.frame(h, w)?;
        Ok(match self {
            Resize::Pad { pad, .. } => pad.laid(h, w, canvas),
            _ => Laid::stretched(canvas),
        })
    }

    /// The `(height, width)` of what is cut of an `h` × `w` still.
    pub fn frame(&self, h: u32, w: u32) -> anyhow::Result<(u32, u32)> {
        match *self {
            Resize::Ceil {
                factor,
                min_pixels,
                max_pixels,
            } => ceil(h, w, factor, min_pixels, max_pixels),
            Resize::Pad { ref canvas, .. } => {
                if h == 0 || w == 0 {
                    anyhow::bail!("a {h} x {w} image is empty");
                }
                canvas.frame(h, w)
            }
            Resize::Smart {
                factor,
                min_pixels,
                max_pixels,
                min_side,
            } => {
                let (h, w) = min_side.map_or((h, w), |side| widened(h, w, side));
                smart(h, w, factor, min_pixels, max_pixels)
            }
            Resize::Budget { factor, max_pixels } => budget(h, w, factor, max_pixels),
            Resize::Fixed { height, width } => {
                if h == 0 || w == 0 {
                    anyhow::bail!("a {h} x {w} image is empty");
                }
                Ok((height, width))
            }
            Resize::Fit { longest, step } => {
                if h == 0 || w == 0 {
                    anyhow::bail!("a {h} x {w} image is empty");
                }
                let (l, st) = (f64::from(longest), f64::from(step));
                let scale = (l / f64::from(h.max(w))).min(1.0);
                let side = |x: u32| {
                    let rounded = (f64::from(x) * scale / st + 0.5).trunc() * st;
                    rounded.max(st).min(l) as u32
                };
                Ok((side(h), side(w)))
            }
        }
    }
}

/// `h` by `w` scaled up to `side` where one is under it, as PaddleOCR-VL's
/// processor rounds the other. An empty still stays empty.
fn widened(h: u32, w: u32, side: u32) -> (u32, u32) {
    if h == 0 || w == 0 {
        return (h, w);
    }
    let scaled = |long: u32, short: u32| {
        (f64::from(long) * f64::from(side) / f64::from(short)).round_ties_even() as u32
    };
    let (h, w) = if h < side {
        (side, scaled(w, h))
    } else {
        (h, w)
    };
    if w < side {
        (scaled(h, w), side)
    } else {
        (h, w)
    }
}

impl Pad {
    fn laid(&self, h: u32, w: u32, canvas: (u32, u32)) -> Laid {
        let (ch, cw) = canvas;
        // As the processors compute it, in floats.
        let mut scale = (f64::from(ch) / f64::from(h)).min(f64::from(cw) / f64::from(w));
        let mut ratio = (f64::from(h) / f64::from(ch)).max(f64::from(w) / f64::from(cw));
        if (self.enlarge_below).is_some_and(|least| u64::from(h) * u64::from(w) >= least) {
            scale = scale.min(1.0);
            ratio = ratio.max(1.0);
        }
        let whole = |x: f64| match self.round {
            Round::Down | Round::DownRatio => x.floor(),
            Round::Nearest => x.round_ties_even(),
        };
        let scaled = |x: f64| match self.round {
            Round::DownRatio => x / ratio,
            Round::Down | Round::Nearest => x * scale,
        };
        let side = |x: u32, most: u32| (whole(scaled(f64::from(x))) as u32).clamp(1, most);
        let still = (side(h, ch), side(w, cw));
        let offset = |left: u32| match self.place {
            Place::Start => 0,
            Place::Center => whole(f64::from(left) / 2.0) as u32,
            Place::End => left,
        };
        Laid {
            canvas,
            still,
            at: (offset(ch - still.0), offset(cw - still.1)),
            fill: self.fill,
            filter: self.filter,
        }
    }
}

fn ceil(
    h: u32,
    w: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> anyhow::Result<(u32, u32)> {
    if h == 0 || w == 0 {
        anyhow::bail!("a {h} x {w} image is empty");
    }
    let (h, w, f) = (u64::from(h), u64::from(w), u64::from(factor));
    let up = |x: u64| x.div_ceil(f) * f;
    let (mut th, mut tw) = (up(h), up(w));
    if th * tw < min_pixels {
        // As the processor computes it, in floats.
        let scale = (min_pixels as f64 / (h * w) as f64).sqrt();
        let scaled = |x: u64| up((x as f64 * scale).ceil().max(1.0) as u64);
        (th, tw) = (scaled(h), scaled(w));
    }
    if th * tw > max_pixels {
        (th, tw) = (f, f);
        let (mut low, mut high) = (1, h);
        while low <= high {
            let tall = u64::midpoint(low, high);
            let sides = (up(tall), up((w * tall / h).max(1)));
            if sides.0 * sides.1 <= max_pixels {
                (th, tw) = sides;
                low = tall + 1;
            } else {
                high = tall - 1;
            }
        }
    }
    let side = |x: u64| u32::try_from(x).map_err(|_| anyhow::anyhow!("a side of {x} pixels"));
    Ok((side(th)?, side(tw)?))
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
    let round = |x: f64| (x / f).round_ties_even() * f;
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

fn budget(h: u32, w: u32, factor: u32, max_pixels: u64) -> anyhow::Result<(u32, u32)> {
    if h == 0 || w == 0 {
        anyhow::bail!("a {h} x {w} image is empty");
    }
    let f = u64::from(factor);
    // As the processor computes it: the scale in floats, each side truncated
    // to its factors.
    let scale = (max_pixels as f64 / (f64::from(h) * f64::from(w))).sqrt();
    let down = |ideal: f64| (ideal / f as f64).trunc() as u64 * f;
    let (mut th, mut tw) = (down(scale * f64::from(h)), down(scale * f64::from(w)));
    if th == 0 && tw == 0 {
        anyhow::bail!("a {h} x {w} image resizes to 0 x 0");
    }
    let max_side = (max_pixels / (f * f)) * f;
    let (h, w) = (u64::from(h), u64::from(w));
    if th == 0 {
        (th, tw) = (f, (w / h * f).min(max_side));
    } else if tw == 0 {
        (th, tw) = ((h / w * f).min(max_side), f);
    }
    if th * tw > max_pixels {
        anyhow::bail!("resizing {h} x {w} to {th} x {tw} exceeds {max_pixels} pixels");
    }
    let side = |x: u64| u32::try_from(x).map_err(|_| anyhow::anyhow!("a side of {x} pixels"));
    Ok((side(th)?, side(tw)?))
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
                min_side,
            } => {
                write!(f, "resize.smart({factor}, {min_pixels}, {max_pixels}")?;
                if let Some(side) = min_side {
                    write!(f, ", min_side = {side}")?;
                }
                write!(f, ")")
            }
            Resize::Budget { factor, max_pixels } => {
                write!(f, "resize.budget({factor}, {max_pixels})")
            }
            Resize::Fixed { height, width } => write!(f, "resize.fixed({height}, {width})"),
            Resize::Fit { longest, step } => write!(f, "resize.fit({longest}, {step})"),
            Resize::Ceil {
                factor,
                min_pixels,
                max_pixels,
            } => write!(f, "resize.ceil({factor}, {min_pixels}, {max_pixels})"),
            Resize::Pad { canvas, .. } => {
                write!(f, "resize.pad({})", ResizeValue((**canvas).clone()))
            }
        }
    }
}

/// The value `word` names among `named`, the argument `what` of `resize.pad`.
fn one_of<T: Copy>(what: &str, word: &str, named: &[(&str, T)]) -> anyhow::Result<T> {
    let found = named.iter().find(|(name, _)| *name == word);
    found.map(|(_, value)| *value).ok_or_else(|| {
        let names: Vec<String> = named.iter().map(|(n, _)| format!("\"{n}\"")).collect();
        anyhow::anyhow!(
            "`resize.pad`: `{what}` is one of {}, not \"{word}\"",
            names.join(", ")
        )
    })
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
    /// Each side rounded to a multiple of `factor` (halfway, to the even
    /// one), the area then scaled, aspect kept, into `min_pixels..=max_pixels`.
    /// A still with a side under `min_side` is sized as one scaled up to it.
    fn smart(
        #[starlark(require = named)] factor: u32,
        #[starlark(require = named)] min_pixels: u64,
        #[starlark(require = named)] max_pixels: u64,
        #[starlark(require = named, default = NoneOr::None)] min_side: NoneOr<u32>,
    ) -> anyhow::Result<ResizeValue> {
        let min_side = min_side.into_option();
        if min_side == Some(0) {
            anyhow::bail!("`resize.smart`: `min_side` is above zero");
        }
        if factor == 0 || min_pixels > max_pixels {
            anyhow::bail!(
                "`resize.smart`: `factor` is above zero and `min_pixels` at most `max_pixels`"
            );
        }
        Ok(ResizeValue(Resize::Smart {
            factor,
            min_pixels,
            max_pixels,
            min_side,
        }))
    }

    /// The aspect kept, scaled to fill `max_pixels`, each side cut down to a
    /// multiple of `factor` (a side cut to nothing one `factor`, the other
    /// its multiple of the aspect, capped); refused where nothing is left or
    /// the frame exceeds `max_pixels`.
    fn budget(
        #[starlark(require = named)] factor: u32,
        #[starlark(require = named)] max_pixels: u64,
    ) -> anyhow::Result<ResizeValue> {
        if factor == 0 || max_pixels < u64::from(factor) * u64::from(factor) {
            anyhow::bail!(
                "`resize.budget`: `factor` is above zero and `max_pixels` one factor square at least"
            );
        }
        Ok(ResizeValue(Resize::Budget { factor, max_pixels }))
    }

    /// Stretched to exactly `height` by `width`, aspect not kept; an empty
    /// still refused.
    fn fixed(
        #[starlark(require = named)] height: u32,
        #[starlark(require = named)] width: u32,
    ) -> anyhow::Result<ResizeValue> {
        if height == 0 || width == 0 {
            anyhow::bail!("`resize.fixed`: `height` and `width` are above zero");
        }
        Ok(ResizeValue(Resize::Fixed { height, width }))
    }

    /// Scaled down, aspect kept, so its longer side is at most `longest`,
    /// each side then rounded to a multiple of `step` within
    /// `step..=longest`; an empty still refused.
    fn fit(
        #[starlark(require = named)] longest: u32,
        #[starlark(require = named)] step: u32,
    ) -> anyhow::Result<ResizeValue> {
        if step == 0 || longest < step {
            anyhow::bail!("`resize.fit`: `step` is above zero and `longest` at least `step`");
        }
        Ok(ResizeValue(Resize::Fit { longest, step }))
    }

    /// Each side up to a multiple of `factor`, the area brought into
    /// `min_pixels..=max_pixels` with the still's aspect; an empty still
    /// refused.
    fn ceil(
        #[starlark(require = named)] factor: u32,
        #[starlark(require = named)] min_pixels: u64,
        #[starlark(require = named)] max_pixels: u64,
    ) -> anyhow::Result<ResizeValue> {
        if factor == 0
            || min_pixels > max_pixels
            || max_pixels < u64::from(factor) * u64::from(factor)
        {
            anyhow::bail!(
                "`resize.ceil`: `factor` is above zero, `max_pixels` one factor square at least \
                 and `min_pixels` at most that"
            );
        }
        Ok(ResizeValue(Resize::Ceil {
            factor,
            min_pixels,
            max_pixels,
        }))
    }

    /// Aspect kept: the still scaled to lie within the frame `canvas` gives
    /// it, at the canvas's `"start"` (its top left), `"center"` or `"end"`,
    /// the rest `fill` (a value a channel, 0 to 255, before they are
    /// normalized). A still of `enlarge_below` pixels or more is never
    /// scaled up (none stated, every still is). Its sides come to whole
    /// pixels `"down"` or to the `"nearest"` (a half to the even one), or
    /// `"down_ratio"`, down from the side divided by the greater ratio of
    /// still to canvas, not multiplied by the lesser of canvas to still; a
    /// centered one's offsets come to them alike. Its pixels are by the `filter`
    /// `"bicubic"`, `"bilinear"`, or `"bilinear4"` (no antialiasing).
    fn pad(
        #[starlark(require = named)] canvas: &ResizeValue,
        #[starlark(require = named)] place: &str,
        #[starlark(require = named)] fill: UnpackList<u32>,
        #[starlark(require = named)] round: &str,
        #[starlark(require = named)] filter: &str,
        #[starlark(require = named, default = NoneOr::None)] enlarge_below: NoneOr<u64>,
    ) -> anyhow::Result<ResizeValue> {
        if matches!(canvas.0, Resize::Pad { .. }) {
            anyhow::bail!("`resize.pad`: `canvas` is a resize that pads nothing itself");
        }
        let fill = (fill.items.iter())
            .map(|&x| u8::try_from(x).ok())
            .collect::<Option<Vec<u8>>>()
            .and_then(|fill| fill.try_into().ok())
            .ok_or_else(|| {
                anyhow::anyhow!("`resize.pad`: `fill` is three channels, each 0 to 255")
            })?;
        let pad = Pad {
            enlarge_below: enlarge_below.into_option(),
            place: one_of(
                "place",
                place,
                &[
                    ("start", Place::Start),
                    ("center", Place::Center),
                    ("end", Place::End),
                ],
            )?,
            fill,
            round: one_of(
                "round",
                round,
                &[
                    ("down", Round::Down),
                    ("down_ratio", Round::DownRatio),
                    ("nearest", Round::Nearest),
                ],
            )?,
            filter: one_of(
                "filter",
                filter,
                &[
                    ("bicubic", Filter::Bicubic),
                    ("bilinear", Filter::Bilinear),
                    ("bilinear4", Filter::Bilinear4),
                ],
            )?,
        };
        Ok(ResizeValue(Resize::Pad {
            canvas: Box::new(canvas.0.clone()),
            pad,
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
        min_side: None,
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

    /// GLM-5.3-Flash's: whole 28-pixel blocks, between 16 and 8000 of them.
    fn padded_up() -> Resize {
        Resize::Pad {
            canvas: Box::new(Resize::Ceil {
                factor: 28,
                min_pixels: 16 * 784,
                max_pixels: 8000 * 784,
            }),
            pad: Pad {
                enlarge_below: Some(16 * 784),
                place: Place::Start,
                fill: [0; 3],
                round: Round::Down,
                filter: Filter::Bicubic,
            },
        }
    }

    #[test]
    fn a_still_is_raised_to_whole_blocks_and_padded_as_its_processor_pads_it() {
        // The release's processor's grids (transformers 5.27.1's
        // `Glm5NextImageProcessor`), in patches of 14.
        for (h, w, grid) in [
            (56, 56, (8, 8)),
            (112, 112, (8, 8)),
            (224, 224, (16, 16)),
            (336, 448, (24, 32)),
            (480, 640, (36, 46)),
            (512, 512, (38, 38)),
            (720, 1280, (52, 92)),
            (1080, 1920, (78, 138)),
            (3000, 4000, (154, 206)),
        ] {
            let laid = padded_up().laid(h, w).unwrap();
            assert_eq!(laid.canvas, (grid.0 * 14, grid.1 * 14), "{h} x {w}");
            assert_eq!(laid.at, (0, 0));
            assert!(laid.still.0 <= laid.canvas.0 && laid.still.1 <= laid.canvas.1);
        }
        // Scaled neither up nor down: its own pixels, and padding.
        assert_eq!(padded_up().laid(480, 640).unwrap().still, (480, 640));
        // Under the least area, scaled up to it; a sliver past the most is
        // one block.
        assert_eq!(padded_up().laid(56, 56).unwrap().still, (112, 112));
        assert_eq!(padded_up().frame(1, 1_000_000).unwrap(), (28, 28));
        for empty in [(0, 4), (4, 0)] {
            assert!(padded_up().laid(empty.0, empty.1).is_err());
        }
    }

    #[test]
    fn a_still_lies_on_a_canvas_where_it_is_placed() {
        let on = |place, round| Resize::Pad {
            canvas: Box::new(Resize::Fixed {
                height: 100,
                width: 100,
            }),
            pad: Pad {
                enlarge_below: None,
                place,
                fill: [127; 3],
                round,
                filter: Filter::Bilinear,
            },
        };
        // 30 x 40 scales by 2.5 to 75 x 100, 25 rows over.
        for (place, round, at) in [
            (Place::Start, Round::Down, (0, 0)),
            (Place::Center, Round::Down, (12, 0)),
            (Place::Center, Round::Nearest, (12, 0)),
            (Place::End, Round::Down, (25, 0)),
        ] {
            let laid = on(place, round).laid(30, 40).unwrap();
            assert_eq!((laid.still, laid.at), ((75, 100), at), "{place:?}");
        }
        // 27 over: a half goes to the even row, or down.
        let (near, down) = (Round::Nearest, Round::Down);
        let at = |round| on(Place::Center, round).laid(73, 100).unwrap().at;
        assert_eq!((at(near), at(down)), ((14, 0), (13, 0)));
        // The same scale, multiplied by and divided by.
        let rows = |round| {
            let Resize::Pad { pad, .. } = on(Place::Center, round) else {
                unreachable!()
            };
            pad.laid(720, 1280, (224, 224)).still
        };
        assert_eq!(rows(Round::Down), (125, 224));
        assert_eq!(rows(Round::DownRatio), (126, 224));
        // A sliver keeps a row.
        assert_eq!(on(Place::End, down).laid(1, 1000).unwrap().still, (1, 100));
        // Every other resize stretches.
        assert_eq!(QWEN.laid(500, 333).unwrap(), Laid::stretched((512, 320)));
    }

    /// Gemma 4's still budget: 280 soft tokens of 3x3 pooled 16-pixel
    /// patches, its sides multiples of 48.
    const GEMMA4: Resize = Resize::Budget {
        factor: 48,
        max_pixels: 280 * 9 * 256,
    };

    /// The older package's `budget_resize`, step by step in floats as its
    /// Starlark computed it.
    fn gemma4_lambda(h: u32, w: u32) -> Option<(u64, u64)> {
        let (pool, patch, soft) = (3u64, 16u64, 280u64);
        let max_patches = soft * pool * pool;
        let side_mult = pool * patch;
        let target_px = max_patches * patch * patch;
        let (h, w) = (u64::from(h), u64::from(w));
        if h * w == 0 {
            return None;
        }
        let factor = (target_px as f64 / (h * w) as f64).sqrt();
        let down = |ideal: f64| ((ideal / side_mult as f64) as i64) as u64 * side_mult;
        let (mut th, mut tw) = (down(factor * h as f64), down(factor * w as f64));
        if th == 0 && tw == 0 {
            return None;
        }
        let max_side = (max_patches / (pool * pool)) * side_mult;
        if th == 0 {
            (th, tw) = (side_mult, (w / h * side_mult).min(max_side));
        } else if tw == 0 {
            (th, tw) = ((h / w * side_mult).min(max_side), side_mult);
        }
        (th * tw <= target_px).then_some((th, tw))
    }

    #[test]
    fn a_still_is_framed_within_gemma_4_s_budget() {
        // In budget: the aspect kept, each side a multiple of 48.
        assert_eq!(GEMMA4.frame(480, 640).unwrap(), (672, 912));
        assert_eq!(GEMMA4.frame(1, 1).unwrap(), (768, 768));
        // Wide enough that one side truncates to nothing: one factor, the
        // other its multiple of the aspect (tw = 0, th = 0), capped at 280
        // factors.
        assert_eq!(GEMMA4.frame(20000, 100).unwrap(), (11328, 48));
        assert_eq!(GEMMA4.frame(30000, 100).unwrap(), (13440, 48));
        assert_eq!(GEMMA4.frame(100, 30000).unwrap(), (48, 13440));
        assert_eq!(GEMMA4.frame(1, 100_000).unwrap(), (48, 13440));
        assert_eq!(GEMMA4.frame(1000, 3000).unwrap(), (432, 1344));
        // An empty still is refused, as the older division by zero was.
        assert!(GEMMA4.frame(0, 10).is_err());
        assert!(GEMMA4.frame(10, 0).is_err());
        // Both sides to nothing: only below one factor's square of budget,
        // which `resize.budget` refuses to state; the frame refuses it too.
        assert!(budget(10, 10, 48, 48 * 48 - 1).is_err());
        // Over the budget: unreachable (a frame is at most the scaled
        // area, a capped one one factor by the cap), still refused.
        let sides = [
            1, 2, 3, 10, 17, 31, 33, 47, 48, 49, 100, 224, 333, 480, 500, 640, 896, 1000, 1080,
            1920, 3400, 4096, 6000, 8000, 20000, 65535,
        ];
        for h in sides {
            for w in sides {
                let framed = GEMMA4
                    .frame(h, w)
                    .ok()
                    .map(|(a, b)| (u64::from(a), u64::from(b)));
                assert_eq!(framed, gemma4_lambda(h, w), "{h} x {w}");
            }
        }
    }

    #[test]
    fn a_still_is_stretched_to_a_fixed_frame_and_an_empty_one_refused() {
        let fixed = Resize::Fixed {
            height: 1024,
            width: 1024,
        };
        assert_eq!(fixed.frame(480, 640).unwrap(), (1024, 1024));
        assert_eq!(fixed.frame(1, 1).unwrap(), (1024, 1024));
        assert_eq!(fixed.frame(20000, 100).unwrap(), (1024, 1024));
        assert!(fixed.frame(0, 10).is_err());
        assert!(fixed.frame(10, 0).is_err());
        let wide = Resize::Fixed {
            height: 224,
            width: 448,
        };
        assert_eq!(wide.frame(100, 100).unwrap(), (224, 448));
    }

    #[test]
    fn a_still_is_fit_within_its_longest_side_as_pixtral_s_processor_fits_it() {
        let fit = |longest, step| Resize::Fit { longest, step };
        // In bounds: each side rounded to the step, at most the longest.
        assert_eq!(fit(1024, 16).frame(1024, 768).unwrap(), (1024, 768));
        assert_eq!(fit(1024, 28).frame(1024, 768).unwrap(), (1024, 756));
        // Too long: scaled down by its longer side, aspect kept.
        assert_eq!(fit(1024, 16).frame(300, 2000).unwrap(), (160, 1024));
        assert_eq!(fit(1024, 28).frame(300, 2000).unwrap(), (140, 1024));
        // Too small: never scaled up, each side at least one step.
        assert_eq!(fit(1024, 28).frame(10, 10).unwrap(), (28, 28));
        assert_eq!(fit(1024, 28).frame(1, 1).unwrap(), (28, 28));
        assert!(fit(1024, 28).frame(0, 10).is_err());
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
