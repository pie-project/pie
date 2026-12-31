//! How a model reads a picture, as its program's `meta.picture` states it
//! (`models/lib/pictures.poem` says how): the size a still is read at, how it
//! lies on its canvas, the filter it is resampled by, and the tokens its run
//! is spelled between and filled with. The host decodes, resizes and cuts; the
//! arithmetic of what size is a driver's, and it is here. A model whose meta
//! states none takes no pictures.

use inferlet::media;
use inferlet::pieces::{Mark, Span};
use serde::Deserialize;

use crate::request::{Group, Message, Still};

/// What `meta.picture` states.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vision {
    pub frame: Frame,
    #[serde(deserialize_with = "crate::look::named")]
    pub filter: media::Filter,
    /// The tokens before a still's run (none, empty), the run's own and
    /// those after it, each a special of the model's tokenizer; those before
    /// it say the picture's own height and width at `{h}` and `{w}`.
    pub span: [String; 3],
    /// How a page is cut into tiles, each a still of its own run, where the
    /// family reads one so; `None`, a still is one run.
    #[serde(default)]
    pub tiles: Option<Tiles>,
    /// How a picture is cut into overlapping crops beside its whole, where
    /// the family reads one so.
    #[serde(default)]
    pub crops: Option<Crops>,
    /// A picture's run holds a still of one block of this side beside it,
    /// placed at no row, where the tower attends a class row with a
    /// picture's patches: what that still shows is not read.
    #[serde(default)]
    pub class: Option<u32>,
    /// The tokens each row of a still's blocks is closed by, and its last
    /// row, where the family's run closes them: the program leaves theirs.
    #[serde(default)]
    pub closed: Option<(String, String)>,
    /// What a picture that shows through is set over, white where unstated;
    /// `None`, its own colours are read as the file holds them, whatever
    /// their alpha.
    #[serde(default = "Ground::white")]
    pub ground: Option<Ground>,
    /// A picture's rows stand ahead of the text, keys of cross layers alone
    /// ([`inferlet::step::ahead`]).
    #[serde(default)]
    pub ahead: bool,
    /// The pixels a conversation's pictures share, each by its own area,
    /// within what its frame bounds one to.
    #[serde(default)]
    pub budget: Option<u64>,
}

/// What a family sets a picture that shows through over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Ground {
    /// One colour, before the picture is resized.
    Plain([u8; 3]),
    /// Squares of two greys by turns, `side` pixels each, at the picture's
    /// size as it comes, or as it is `resized`; a blend rounded to the
    /// `nearest` byte, else down.
    Checkers {
        greys: (u8, u8),
        side: u32,
        #[serde(default)]
        resized: bool,
        #[serde(default)]
        nearest: bool,
    },
}

impl Ground {
    /// What a release's processor sets a picture over that says nothing else.
    #[allow(clippy::unnecessary_wraps)]
    fn white() -> Option<Ground> {
        Some(Ground::Plain([255; 3]))
    }

    /// `frames` over it, where it lies under a picture `resized` already or
    /// one that is not yet.
    fn under(self, frames: media::Frames, now_resized: bool) -> media::Frames {
        match self {
            Ground::Plain([r, g, b]) if !now_resized => frames.over((r, g, b)),
            Ground::Checkers {
                greys,
                side,
                resized,
                nearest,
            } if resized == now_resized => frames.over_checkers(greys, side, nearest),
            _ => frames,
        }
    }
}

/// A picture read whole and as at most `most` crops of `side` pixels
/// overlapping by `margin` patches of `patch` (Moondream 2's
/// `overlap_crop_image`): the picture less its margins tiled by
/// `select_tiling`, stretched so its tiles' windows and margins cover it,
/// each crop cut from it. The whole is laid in the run; each crop is placed
/// in the program's mosaic, at its row and column of the tiling.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Crops {
    pub side: u32,
    pub patch: u32,
    pub margin: u32,
    pub most: u32,
    /// A picture written first takes the conversation's opening, where it
    /// is the still's pad, as its run's first row: the release's prefix,
    /// the opening and the picture, read both ways.
    #[serde(default)]
    pub opens: bool,
}

impl Crops {
    /// The pixels a crop steps by: its patches less a margin each side.
    #[must_use]
    pub const fn window(&self) -> u32 {
        (self.side / self.patch - 2 * self.margin) * self.patch
    }

    /// The `(rows, cols)` of crops of an `h` x `w` picture, as
    /// `select_tiling` reckons them, in floats where it does.
    #[must_use]
    pub fn tiling(&self, h: u32, w: u32) -> (u32, u32) {
        let edge = i64::from(2 * self.margin * self.patch);
        let (h, w) = (i64::from(h) - edge, i64::from(w) - edge);
        let crop = i64::from(self.window());
        let ceil = |n: i64| (n + crop - 1) / crop;
        if h <= crop || w <= crop {
            return (1, 1);
        }
        let most = f64::from(self.most);
        let (least_h, least_w) = (ceil(h), ceil(w));
        if least_h * least_w > i64::from(self.most) {
            let ratio = (most / (least_h * least_w) as f64).sqrt();
            let floor = |n: i64| ((n as f64 * ratio).floor() as u32).max(1);
            return (floor(least_h), floor(least_w));
        }
        let (hf, wf) = (h as f64, w as f64);
        let mut rows = ((most * hf / wf).sqrt().floor() as i64).max(least_h);
        let mut cols = ((most * wf / hf).sqrt().floor() as i64).max(least_w);
        if rows * cols > i64::from(self.most) {
            if cols > rows {
                cols = i64::from(self.most) / rows;
            } else {
                rows = i64::from(self.most) / cols;
            }
        }
        let at_least_one = |n: i64| u32::try_from(n.max(1)).unwrap_or(u32::MAX);
        (at_least_one(rows), at_least_one(cols))
    }
}

/// A page cut into `side`-pixel tiles on the grid of the nearest aspect, of
/// `least..=most` tiles and at most `per_side` along a side (the
/// processors' `get_optimal_tiled_canvas`): the page stretched to the grid,
/// each tile cut from it. Or, `fitted`, on the grid it fills best with its
/// aspect kept ([`Tiles::fitted`]).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tiles {
    pub side: u32,
    pub least: u32,
    pub most: u32,
    pub per_side: u32,
    /// A page whose longer side is this or less is not cut (0: every page).
    #[serde(default)]
    pub from: u32,
    #[serde(default)]
    pub fitted: bool,
    #[serde(default)]
    pub spread: Option<Spread>,
    pub spelling: Spelling,
}

/// A wider budget of tiles for a page the grid of `most` reads coarsely:
/// `most` tiles where the grid's width over the page's is under
/// `under_scale` and its aspect at most `most_aspect` (Granite-Docling's
/// `dense_max_patches`, for spreads).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spread {
    pub most: u32,
    /// A fraction, `(numerator, denominator)`.
    pub under_scale: (u64, u64),
    pub most_aspect: (u64, u64),
}

/// How the tiles' runs are spelled.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Spelling {
    /// Each tile `around` and its `<row_r_col_c>` marker, then its run of
    /// the pad; a newline after each row of tiles; past one tile, a blank
    /// line and then the whole page stretched to one tile, spelled as the
    /// family's prefix, pad and suffix spell a still (Granite-Docling's).
    Cells { around: String },
    /// One run of the pad: the tiles' rows of blocks side by side, each
    /// row of the mosaic closed by a newline, then the whole page as the
    /// family reads a still, each of its rows closed by a newline, then a
    /// separator (Unlimited-OCR's). The newlines and the separator are the
    /// program's own rows, by mark.
    Mosaic,
    /// Each tile's run of the pad, the first after `open`, closed by
    /// `across` or, the last of its row, by `down`; then the whole page
    /// stretched to one tile, spelled as the family spells a still. A page
    /// of one tile is that tile alone, spelled so after `open`.
    Separated {
        open: String,
        across: String,
        down: String,
    },
}

/// Where a mosaic's stills land in its run ([`Spelling::Mosaic`]): each
/// tile's, row by row, and then the whole's, and the rows of its marks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mosaic {
    pub rows: u32,
    /// Each tile's `(offset, stride)`, row-major, then the whole's.
    pub laid: Vec<(u32, u32)>,
    pub row_ends: Vec<u32>,
    pub ends: Vec<u32>,
}

impl Mosaic {
    /// A `rows` x `columns` grid of tiles each `tile` blocks `(high, wide)`,
    /// and a whole of `whole` blocks.
    #[must_use]
    pub fn of(rows: u32, columns: u32, tile: (u32, u32), whole: (u32, u32)) -> Mosaic {
        let wide = columns * tile.1 + 1;
        let local = rows * tile.0 * wide;
        let mut laid: Vec<(u32, u32)> = (0..rows)
            .flat_map(|r| (0..columns).map(move |c| (r * tile.0 * wide + c * tile.1, wide)))
            .collect();
        laid.push((local, whole.1 + 1));
        let row_ends = (0..rows * tile.0)
            .map(|r| r * wide + wide - 1)
            .chain((0..whole.0).map(|r| local + r * (whole.1 + 1) + whole.1))
            .collect();
        let end = local + whole.0 * (whole.1 + 1);
        Mosaic {
            rows: end + 1,
            laid,
            row_ends,
            ends: vec![end],
        }
    }
}

/// How a still's size is chosen, and a frame's of a clip.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Frame {
    /// Each side rounded to a multiple of `factor` (halfway, to the even
    /// one), the area then scaled, aspect kept, into
    /// `min_pixels..=max_pixels` (Qwen's processors' `smart_resize`); one
    /// with a side under `factor` first `raised` to it, aspect kept.
    Smart {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
        #[serde(default)]
        raised: Option<Raised>,
        /// The least and the most pixels of each still, where the bounds
        /// are of several together (a clip's frames).
        #[serde(default)]
        each: Option<(u64, u64)>,
    },
    /// The aspect kept, scaled to fill `max_pixels`, each side then cut down
    /// to a multiple of `factor`; a side cut to nothing is one `factor`, the
    /// other its multiple of the aspect, at most `max_pixels / factor²`
    /// factors long (Gemma 4's processor's budgeted resize).
    Budget { factor: u32, max_pixels: u64 },
    /// Exactly `height` by `width`: the still stretched to it, or, where
    /// `around` states a colour, scaled to fit it, its aspect kept, each side
    /// to the nearest pixel, and centered on that colour.
    Fixed {
        height: u32,
        width: u32,
        #[serde(default)]
        around: Option<[u8; 3]>,
    },
    /// Each side up to a multiple of `factor`. An area then under
    /// `min_pixels`: the still scaled to it first, aspect kept, each side up
    /// to a whole pixel and then to a multiple. One over `max_pixels`: the
    /// tallest still of its aspect whose sides, so raised, are within it,
    /// one `factor` square where none is. `padded`: the still at the top left
    /// of a black canvas of that size, no larger than it came where it is of
    /// `min_pixels`; else stretched to it.
    Ceil {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
        #[serde(default)]
        padded: bool,
    },
    /// The grid of `factor`-pixel blocks nearest the still's aspect within
    /// `max_blocks` of them: the still's count of blocks each side (scaled
    /// down, aspect kept, to the budget), each floored or ceiled, the pair
    /// of the least aspect error taken, a tie to the one first in the order
    /// Python's set of them iterates (Muse Glimmer's processor).
    Nearest { factor: u32, max_blocks: u64 },
    /// The longer side down to `side` where it is over it, aspect kept, both
    /// rounded to a pixel (a half to the even one), each then up to a
    /// multiple of `factor`.
    Longest { factor: u32, side: u32 },
    /// The still, no larger than it came, at the top left of black of whole
    /// blocks of `factor` pixels: as many as cover its height, and one more
    /// than lie within its width (Inkling's processor's patches); too many
    /// for a pass, those of the still scaled down until they are not.
    Past { factor: u32 },
    /// The largest whole blocks of its aspect within the still, at most
    /// `max_frame_pixels`, a row of them closed by one more token: a clip's
    /// tokens within `max_pixels` of blocks.
    Rows {
        factor: u32,
        max_pixels: u64,
        max_frame_pixels: u64,
    },
}

/// How the sides of a still raised to a least one come to whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Raised {
    /// Cut down.
    Cut,
    /// To the nearest, a half to the even one (PaddleOCR-VL's processor).
    Nearest,
}

/// How a still is laid out before it is cut: resampled to `still`, set at
/// `at` on a `canvas` of `fill`. Sizes are `(height, width)`, and `at` is
/// `(top, left)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Laid {
    pub canvas: (u32, u32),
    pub still: (u32, u32),
    pub at: (u32, u32),
    pub fill: [u8; 3],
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
        }
    }

    /// An `h` x `w` still scaled to lie within `canvas`, its aspect kept:
    /// centered on `around`, or, where that is `None`, at the top left of
    /// black, one of `least` pixels or more only ever scaled down.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn within((h, w): (u32, u32), canvas: (u32, u32), least: u64, around: Option<[u8; 3]>) -> Laid {
        // As the processors compute it, in floats.
        let of = |most: u32, side: u32| f64::from(most) / f64::from(side);
        let mut scale = of(canvas.0, h).min(of(canvas.1, w));
        if around.is_none() && u64::from(h) * u64::from(w) >= least {
            scale = scale.min(1.0);
        }
        let whole = |x: f64| match around {
            Some(_) => x.round_ties_even() as u32,
            None => x as u32,
        };
        let side = |x: u32, most: u32| whole(f64::from(x) * scale).clamp(1, most);
        let still = (side(h, canvas.0), side(w, canvas.1));
        let before = |left: u32| around.map_or(0, |_| whole(f64::from(left) / 2.0));
        Laid {
            canvas,
            still,
            at: (before(canvas.0 - still.0), before(canvas.1 - still.1)),
            fill: around.unwrap_or_default(),
        }
    }

    /// `frames`, resampled to `still`, on the canvas.
    pub(crate) fn set(&self, frames: media::Frames) -> Result<media::Frames, String> {
        if self.still == self.canvas {
            return Ok(frames);
        }
        let (top, left) = self.at;
        let [r, g, b] = self.fill;
        let side = |v: u32| i32::try_from(v).map_err(|_| format!("an offset of {v}"));
        let (top, left) = (-side(top)?, -side(left)?);
        frames.crop(left, top, self.canvas.1, self.canvas.0, (r, g, b))
    }
}

impl Vision {
    /// The bound model's, `None` where it takes no pictures.
    ///
    /// # Errors
    ///
    /// A `meta.picture` that does not read.
    pub fn of_model() -> Result<Option<Vision>, String> {
        Vision::stated(inferlet::meta::meta_value()?.get("picture"))
    }

    /// What `picture` states.
    ///
    /// # Errors
    ///
    /// One that does not read.
    pub fn stated(picture: Option<&serde_json::Value>) -> Result<Option<Vision>, String> {
        picture
            .map(Vision::deserialize)
            .transpose()
            .map_err(|why| format!("the model's `meta.picture` does not read: {why}"))
    }

    /// How an `h` × `w` still is laid out.
    ///
    /// # Errors
    ///
    /// A still the frame refuses (empty, or of an aspect it reads none of).
    pub fn laid(&self, h: u32, w: u32) -> Result<Laid, String> {
        self.frame.laid((h, w), 1, 0)
    }

    /// The picture `still` is: decoded, laid out as the family reads it,
    /// cut by the host, and spelled.
    ///
    /// # Errors
    ///
    /// Bytes that are no picture, a still the frame refuses, markers the
    /// model's tokenizer does not spell, or a family that reads a picture as
    /// more than its own still ([`Vision::read`], [`Vision::stills`]).
    pub fn picture(&self, still: &Still) -> Result<(Span, media::Image), String> {
        if self.class.is_some() {
            return Err("this model reads a picture beside a still of its class row".into());
        }
        self.one(still)
    }

    /// The picture of `bytes` as its run is bound: [`Vision::picture`], and
    /// the still of its class row where the tower reads one.
    ///
    /// # Errors
    ///
    /// As [`Vision::picture`]'s.
    pub fn read(&self, still: &Still) -> Result<(Span, media::Picture), String> {
        let (span, image) = self.one(still)?;
        match still {
            Still::Frames(group) if group.time > 0 => Ok((span, timed(image, group.time))),
            _ => Ok((span, self.classed(image)?)),
        }
    }

    /// `image` as a run of its own, beside it the still of its class row
    /// where the tower reads one.
    fn classed(&self, image: media::Image) -> Result<media::Picture, String> {
        let Some(side) = self.class else {
            return Ok(image.into());
        };
        let refused = |e| format!("image: {e}");
        let blank = vec![0; (side * side * 3) as usize];
        let blank = media::Frames::from_rgb8(&blank, side, side, 1, 0.0).map_err(refused)?;
        let class = media::Image::from_frames(&blank).map_err(refused)?;
        let laid = media::Lay::At(media::Strided {
            offset: 0,
            stride: image.grid().w,
        });
        let run = media::Stills {
            rows: image.token_count(),
            stills: vec![
                (image, laid),
                (class, media::Lay::Placed(media::Place { row: 0, col: 0 })),
            ],
            times: Vec::new(),
            row_ends: Vec::new(),
            ends: Vec::new(),
            text: Vec::new(),
        };
        Ok(media::Picture::Stills(run))
    }

    fn one(&self, still: &Still) -> Result<(Span, media::Image), String> {
        let bytes = match still {
            Still::Encoded(bytes) => bytes,
            // Sized already, and spelled as its model's release spells it.
            Still::Frames(group) => {
                let image =
                    media::Image::from_frames(&group.frames).map_err(|e| format!("video: {e}"))?;
                let [prefix, pad, suffix] = &group.span;
                let count = image.token_count();
                let encode = inferlet::pieces::encode_marked;
                return Ok((spelled_span(prefix, pad, count, suffix, encode)?, image));
            }
        };
        if self.tiles.is_some() || self.crops.is_some() {
            return Err(
                "this model reads a picture as tiles or crops, which this template does not write"
                    .into(),
            );
        }
        self.whole(bytes)
    }

    /// The picture of `bytes` as one still, cut into no tiles.
    fn whole(&self, bytes: &[u8]) -> Result<(Span, media::Image), String> {
        let (frames, (h, w)) = self.frames(bytes)?;
        let image = media::Image::from_frames(&frames).map_err(|e| format!("image: {e}"))?;
        let [prefix, pad, suffix] = &self.span;
        let mut span = spelled_span(
            &(prefix.replace("{h}", &h.to_string())).replace("{w}", &w.to_string()),
            pad,
            image.token_count(),
            suffix,
            inferlet::pieces::encode_marked,
        )?;
        let grid = image.grid();
        self.close_rows(&mut span, (grid.h, grid.w), inferlet::pieces::encode_marked)?;
        Ok((span, image))
    }

    /// The stills of `bytes` and their spans, in the order they are
    /// written: the picture, or a page's tiles.
    ///
    /// # Errors
    ///
    /// As [`Vision::picture`]'s.
    pub fn stills(
        &self,
        still: &Still,
        opening: &mut Option<&str>,
    ) -> Result<Vec<(Span, media::Picture)>, String> {
        if self.crops.is_none() && self.tiles.is_none() {
            let (span, image) = self.picture(still)?;
            return Ok(vec![(span, image.into())]);
        }
        let bytes = still.bytes()?;
        if let Some(crops) = &self.crops {
            let opened = crops.opens && *opening == Some(self.span[1].as_str());
            if opened {
                *opening = None;
            }
            return self.cropped(bytes, crops, opened);
        }
        let one = |(span, image): (Span, media::Image)| vec![(span, image.into())];
        let Some(tiles) = &self.tiles else {
            return Ok(one(self.whole(bytes)?));
        };
        let page = self.decoded(bytes)?;
        let (h, w) = (page.height(), page.width());
        let image = |frames: &media::Frames| {
            media::Image::from_frames(frames).map_err(|e| format!("image: {e}"))
        };
        let Some((columns, rows)) = tiles.grid(h, w) else {
            return Ok(one(self.whole(bytes)?));
        };
        let side = tiles.side;
        let (th, tw) = tiles.laid(h, w, columns, rows);
        let laid = page
            .resize(tw, th, self.filter)
            .map_err(|e| format!("image: {e}"))?;
        let mut cut = Vec::new();
        for (row, column) in (0..rows).flat_map(|r| (0..columns).map(move |c| (r, c))) {
            let at =
                |v: u32| i32::try_from(v * side).map_err(|_| "image: a page too large".to_string());
            let tile = laid
                .crop(at(column)?, at(row)?, side, side, (0, 0, 0))
                .map_err(|e| format!("image: {e}"))?;
            cut.push(image(&tile)?);
        }
        let around = match &tiles.spelling {
            Spelling::Cells { around } => around.as_str(),
            Spelling::Separated { .. } => "",
            Spelling::Mosaic => return self.mosaic(bytes, rows, columns, cut),
        };
        let [prefix, pad, suffix] = &self.span;
        let mut stills = Vec::new();
        for (k, tile) in (0u32..).zip(cut) {
            let (row, column) = (k / columns, k % columns);
            let (before, after) = match &tiles.spelling {
                Spelling::Separated { .. } if rows * columns == 1 => {
                    (tiles.spelling.before(0) + prefix, suffix.clone())
                }
                Spelling::Separated { .. } => {
                    let after = tiles.spelling.after(column + 1 == columns);
                    (tiles.spelling.before(k), after.into())
                }
                _ => Spelling::cell(around, row, column, rows, columns),
            };
            let span = spelled_span(
                &before,
                pad,
                tile.token_count(),
                &after,
                inferlet::pieces::encode_marked,
            )?;
            stills.push((span, self.classed(tile)?));
        }
        if rows * columns > 1 {
            let whole = page
                .resize(side, side, self.filter)
                .map_err(|e| format!("image: {e}"))?;
            let whole = image(&whole)?;
            let span = self.spelled(whole.token_count(), inferlet::pieces::encode_marked)?;
            stills.push((span, self.classed(whole)?));
        }
        Ok(stills)
    }

    /// A picture's whole, laid, and its `crops`, placed, in one run: where
    /// `opened`, after the conversation's opening as the run's first row,
    /// a mark, that its program leaves the opening's token.
    fn cropped(
        &self,
        bytes: &[u8],
        crops: &Crops,
        opened: bool,
    ) -> Result<Vec<(Span, media::Picture)>, String> {
        let (_, whole) = self.whole(bytes)?;
        let first = u32::from(opened);
        let span = self.spelled(first + whole.token_count(), inferlet::pieces::encode_marked)?;
        let page = self.decoded(bytes)?;
        let (rows, cols) = crops.tiling(page.height(), page.width());
        let (window, edge) = (crops.window(), 2 * crops.margin * crops.patch);
        let canvas = page
            .resize(cols * window + edge, rows * window + edge, self.filter)
            .map_err(|e| format!("image: {e}"))?;
        let at = |v: u32| {
            i32::try_from(v * window).map_err(|_| "image: a picture too large".to_string())
        };
        let laid = media::Lay::At(media::Strided {
            offset: first,
            stride: whole.grid().w,
        });
        let mut stills = vec![(whole, laid)];
        for (row, col) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))) {
            let crop = canvas
                .crop(at(col)?, at(row)?, crops.side, crops.side, (0, 0, 0))
                .map_err(|e| format!("image: {e}"))?;
            let crop = media::Image::from_frames(&crop).map_err(|e| format!("image: {e}"))?;
            stills.push((crop, media::Lay::Placed(media::Place { row, col })));
        }
        let run = media::Stills {
            rows: first + stills[0].0.token_count(),
            stills,
            times: Vec::new(),
            row_ends: Vec::new(),
            ends: if opened { vec![0] } else { Vec::new() },
            text: Vec::new(),
        };
        Ok(vec![(span, media::Picture::Stills(run))])
    }

    /// A page's `rows` x `columns` tiles and its whole in one run, as a
    /// [`Spelling::Mosaic`] lays them.
    fn mosaic(
        &self,
        bytes: &[u8],
        rows: u32,
        columns: u32,
        tiles: Vec<media::Image>,
    ) -> Result<Vec<(Span, media::Picture)>, String> {
        let (_, whole) = self.whole(bytes)?;
        let blocks = |image: &media::Image| {
            let g = image.grid();
            (g.h, g.w)
        };
        let tile = tiles.first().map_or((0, 0), blocks);
        let mosaic = Mosaic::of(rows, columns, tile, blocks(&whole));
        let span = self.spelled(mosaic.rows, inferlet::pieces::encode_marked)?;
        let stills = tiles
            .into_iter()
            .chain([whole])
            .zip(&mosaic.laid)
            .map(|(still, &(offset, stride))| {
                (still, media::Lay::At(media::Strided { offset, stride }))
            })
            .collect();
        let run = media::Stills {
            rows: mosaic.rows,
            stills,
            times: Vec::new(),
            row_ends: mosaic.row_ends,
            ends: mosaic.ends,
            text: Vec::new(),
        };
        Ok(vec![(span, media::Picture::Stills(run))])
    }

    /// The still of `bytes`, decoded (its first frame) and laid out as the
    /// family reads it, and its own `(height, width)`.
    ///
    /// # Errors
    ///
    /// Bytes that are no picture, or a still the frame refuses.
    pub fn frames(&self, bytes: &[u8]) -> Result<(media::Frames, (u32, u32)), String> {
        let mut frames = self.decoded(bytes)?;
        let size = (frames.height(), frames.width());
        // The class row's block is one of those the engine reads.
        let blocks = match (inferlet::model::max_picture_blocks(), self.class) {
            (blocks, Some(_)) if blocks > 1 => blocks - 1,
            (blocks, _) => blocks,
        };
        let laid = self.frame.laid(size, 1, blocks)?;
        let (sh, sw) = laid.still;
        if (sh, sw) != (frames.height(), frames.width()) {
            frames = frames
                .resize(sw, sh, self.filter)
                .map_err(|e| format!("image: {e}"))?;
        }
        if let Some(ground) = self.ground {
            frames = ground.under(frames, true);
        }
        let frames = laid.set(frames).map_err(|e| format!("image: {e}"))?;
        Ok((frames, size))
    }

    /// The pictures of `messages`, where there are several, each sized
    /// within its share of the `budget`.
    ///
    /// # Errors
    ///
    /// Bytes that are no picture, or a still the frame refuses.
    pub fn share(&self, messages: &mut [Message]) -> Result<(), String> {
        let (Some(budget), Frame::Smart { .. }) = (self.budget, &self.frame) else {
            return Ok(());
        };
        let mut stills: Vec<(&mut Still, u64)> = Vec::new();
        for still in messages.iter_mut().flat_map(|m| &mut m.images) {
            if let Still::Encoded(bytes) = still {
                let blob = inferlet::frames::Blob::from_bytes(bytes, "");
                let frame = media::Frames::decode(&blob).map_err(|e| format!("image: {e}"))?;
                stills.push((still, u64::from(frame.height()) * u64::from(frame.width())));
            }
        }
        let total: u64 = stills.iter().map(|(_, area)| area).sum();
        if stills.len() < 2 {
            return Ok(());
        }
        for (still, area) in stills {
            let own = Vision {
                frame: self.frame.within(shared(budget, area, total)),
                ..self.clone()
            };
            let (frames, _) = own.frames(still.bytes()?)?;
            *still = Still::Frames(std::rc::Rc::new(Group {
                frames,
                span: self.span.clone(),
                time: 0,
            }));
        }
        Ok(())
    }

    /// The first frame of the picture of `bytes`, decoded, over the ground
    /// its own size is laid on.
    fn decoded(&self, bytes: &[u8]) -> Result<media::Frames, String> {
        let blob = inferlet::frames::Blob::from_bytes(bytes, "");
        let decoded = match self.ground {
            Some(_) => media::Frames::decode_rgba(&blob),
            None => media::Frames::decode(&blob),
        };
        let refused = |e| format!("image: {e}");
        let mut frames = decoded.map_err(refused)?;
        if frames.count() > 1 {
            frames = frames.frame(0).map_err(refused)?;
        }
        Ok(match self.ground {
            Some(ground) => ground.under(frames, false),
            None => frames,
        })
    }

    /// A run of `count` pads between the prefix and the suffix, each as
    /// `encode` spells the template's text.
    ///
    /// # Errors
    ///
    /// What `encode` refuses, or a pad that is not one token.
    pub fn spelled(
        &self,
        count: u32,
        encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    ) -> Result<Span, String> {
        let [prefix, pad, suffix] = &self.span;
        spelled_span(prefix, pad, count, suffix, encode)
    }

    /// The last token of each row of a run of `grid` blocks as the family
    /// closes it.
    fn close_rows(
        &self,
        span: &mut Span,
        (rows, columns): (u32, u32),
        encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    ) -> Result<(), String> {
        let Some((row_end, end)) = &self.closed else {
            return Ok(());
        };
        let one = |text: &str| match encode(&[(Mark::Control, text)])?[..] {
            [token] => Ok(token),
            _ => Err(format!("this model's tokenizer has no token `{text}`")),
        };
        for row in 1..=rows {
            let at = span.run + row * (columns + 1) - 1;
            let token = span
                .tokens
                .get_mut(at as usize)
                .ok_or("a picture's rows are not closed as this model's are")?;
            *token = one(if row == rows { end } else { row_end })?;
        }
        Ok(())
    }
}

/// `image` as a run of its own, at `time` of its clip's.
fn timed(image: media::Image, time: u32) -> media::Picture {
    let laid = media::Lay::At(media::Strided {
        offset: 0,
        stride: image.grid().w,
    });
    media::Picture::Stills(media::Stills {
        rows: image.token_count(),
        stills: vec![(image, laid)],
        times: vec![time],
        row_ends: Vec::new(),
        ends: Vec::new(),
        text: Vec::new(),
    })
}

/// `pictures`, whose runs start `at`, those of a clip past its tower's first
/// ([`Group::time`](crate::request::Group)) each gone on in the run before
/// it, the prompt's rows between them that run's text.
#[must_use]
pub fn joined(pictures: Vec<media::Picture>, at: Vec<u32>) -> (Vec<media::Picture>, Vec<u32>) {
    let mut runs: Vec<(media::Picture, u32)> = Vec::new();
    for (picture, start) in pictures.into_iter().zip(at) {
        let later = match &picture {
            media::Picture::Stills(run) => run.times.first().is_some_and(|&time| time > 0),
            media::Picture::Still(_) => false,
        };
        match (picture, runs.pop()) {
            (media::Picture::Stills(next), Some((first, from))) if later => {
                let first = match first {
                    media::Picture::Still(image) => timed(image, 0),
                    run @ media::Picture::Stills(_) => run,
                };
                let media::Picture::Stills(mut run) = first else {
                    unreachable!("a run of stills")
                };
                run.go_on(next, start - from);
                runs.push((media::Picture::Stills(run), from));
            }
            (picture, before) => {
                runs.extend(before);
                runs.push((picture, start));
            }
        }
    }
    runs.into_iter().unzip()
}

/// A run of `count` of `pad` between `prefix` and `suffix`, each as
/// `encode` spells the template's text.
fn spelled_span(
    prefix: &str,
    pad: &str,
    count: u32,
    suffix: &str,
    encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
) -> Result<Span, String> {
    let spelled = |text: &str| {
        if text.is_empty() {
            Ok(Vec::new())
        } else {
            encode(&[(Mark::Control, text)])
        }
    };
    let [pad_token] = spelled(pad)?[..] else {
        return Err(format!(
            "this model's tokenizer spells `{pad}` as other than one token: a picture's run is \
             one token, repeated"
        ));
    };
    Ok(Span::new(
        &spelled(prefix)?,
        pad_token,
        count,
        &spelled(suffix)?,
    ))
}

impl Tiles {
    /// The `(columns, rows)` of tiles an `h` x `w` page is cut into; `None`,
    /// a page not cut.
    #[must_use]
    pub fn grid(&self, h: u32, w: u32) -> Option<(u32, u32)> {
        if h.max(w) <= self.from {
            return None;
        }
        if self.fitted {
            return Some(self.fitted(h, w));
        }
        let most = self.budget(h, w);
        if most <= 1 {
            return Some((1, 1));
        }
        Some(self.canvas(h, w, self.least.min(most), most))
    }

    /// The grid an `h` x `w` page fills best, its aspect kept: of those it
    /// is not shrunk on, the one it grows least on; else the one it shrinks
    /// least on; of several, that of the fewest tiles.
    #[allow(clippy::cast_precision_loss)]
    fn fitted(&self, h: u32, w: u32) -> (u32, u32) {
        // In the processor's single floats.
        let scale = |gw: u32, gh: u32| {
            ((gw * self.side) as f32 / w as f32).min((gh * self.side) as f32 / h as f32)
        };
        let grids = (1..=self.most)
            .flat_map(|gw| (1..=self.most / gw).map(move |gh| (gw, gh)))
            .map(|(gw, gh)| (scale(gw, gh), gw, gh));
        let better = |a: &(f32, u32, u32), b: &(f32, u32, u32)| {
            let by_scale = match (a.0 >= 1.0, b.0 >= 1.0) {
                (true, true) => a.0.total_cmp(&b.0),
                (false, false) => b.0.total_cmp(&a.0),
                (grows, other) => other.cmp(&grows),
            };
            by_scale.then((a.1 * a.2).cmp(&(b.1 * b.2)))
        };
        grids.min_by(better).map_or((1, 1), |(_, gw, gh)| (gw, gh))
    }

    /// The `(height, width)` an `h` x `w` page is resized to on its grid:
    /// all of it, or, `fitted`, its aspect kept, never past the page's own
    /// side but up to one tile's.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn laid(&self, h: u32, w: u32, columns: u32, rows: u32) -> (u32, u32) {
        let (th, tw) = (rows * self.side, columns * self.side);
        if !self.fitted {
            return (th, tw);
        }
        let (th, tw) = (h.max(self.side).min(th), w.max(self.side).min(tw));
        let (down, across) = (f64::from(th) / f64::from(h), f64::from(tw) / f64::from(w));
        let scaled =
            |x: u32, by: f64, most: u32| ((f64::from(x) * by).floor() as u32).clamp(1, most);
        if across < down {
            (scaled(h, across, th), tw)
        } else {
            (th, scaled(w, down, tw))
        }
    }

    /// The most tiles of an `h` x `w` page: a spread's, where it is one.
    fn budget(&self, h: u32, w: u32) -> u32 {
        let Some(spread) = &self.spread else {
            return self.most;
        };
        let (n, d) = spread.most_aspect;
        if u64::from(w) * d > u64::from(h) * n {
            return self.most;
        }
        let (columns, _) = self.canvas(h, w, self.least, self.most);
        let (n, d) = spread.under_scale;
        if u64::from(columns * self.side) * d < u64::from(w) * n {
            spread.most
        } else {
            self.most
        }
    }

    /// The grid of `least..=most` tiles of the aspect nearest the page's, a
    /// tie to the larger while the page's area is over half of it: in
    /// floats, as the processors reckon it.
    fn canvas(&self, h: u32, w: u32, least: u32, most: u32) -> (u32, u32) {
        let along = most.min(self.per_side);
        let mut grids: Vec<(u32, u32)> = (1..=along)
            .flat_map(|gw| (1..=along).map(move |gh| (gw, gh)))
            .filter(|(gw, gh)| (least..=most).contains(&(gw * gh)))
            .collect();
        grids.sort_by_key(|(gw, gh)| gw * gh);
        let aspect = f64::from(w) / f64::from(h);
        let area = f64::from(w) * f64::from(h);
        let side = f64::from(self.side);
        let (mut best, mut best_diff) = ((1, 1), f64::INFINITY);
        for (gw, gh) in grids {
            let diff = (aspect - f64::from(gw) / f64::from(gh)).abs();
            if diff < best_diff {
                (best, best_diff) = ((gw, gh), diff);
            } else if diff == best_diff && area > 0.5 * side * side * f64::from(gw) * f64::from(gh)
            {
                best = (gw, gh);
            }
        }
        best
    }
}

impl Spelling {
    /// What is written before the `k`th tile, where tiles are separated.
    fn before(&self, k: u32) -> String {
        match self {
            Spelling::Separated { open, .. } if k == 0 => open.clone(),
            _ => String::new(),
        }
    }

    /// What closes a tile, the `last` of its row, where they are separated.
    fn after(&self, last: bool) -> &str {
        match self {
            Spelling::Separated { down, .. } if last => down,
            Spelling::Separated { across, .. } => across,
            _ => "",
        }
    }

    /// The text before and after the run of the tile at `row`, `column` of
    /// a `rows` x `columns` grid, each tile spelled `around` its cell
    /// ([`Spelling::Cells`]).
    #[must_use]
    pub fn cell(around: &str, row: u32, column: u32, rows: u32, columns: u32) -> (String, String) {
        let before = format!("{around}<row_{}_col_{}>", row + 1, column + 1);
        let after = match (column + 1 == columns, row + 1 == rows && rows * columns > 1) {
            (false, _) => "",
            (true, false) => "\n",
            (true, true) => "\n\n",
        };
        (before, after.to_string())
    }
}

/// `area`'s part of a `budget` that `total` shares, cut down as Python does.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(crate) fn shared(budget: u64, area: u64, total: u64) -> u64 {
    (budget as f64 * (area as f64 / total.max(1) as f64)) as u64
}

impl Frame {
    /// This rule, its most pixels no more than `share` nor less than its
    /// least; one that bounds no area, as it is.
    pub(crate) fn within(&self, share: u64) -> Frame {
        let mut own = self.clone();
        if let Frame::Smart {
            min_pixels,
            max_pixels,
            ..
        } = &mut own
        {
            *max_pixels = share.max(*min_pixels).min(*max_pixels);
        }
        own
    }

    /// How `count` stills of one size, whose pixels a [`Frame::Smart`], a
    /// [`Frame::Ceil`] and a [`Frame::Rows`] bound together, are each laid
    /// out, none past `blocks` of its `factor`-pixel blocks (0: any number).
    /// A fixed size is as it is, the engine left to refuse what it cannot
    /// read.
    ///
    /// # Errors
    ///
    /// A still the frame refuses, or a least size past `blocks`: the model
    /// reads no picture so small.
    pub fn laid(&self, (h, w): (u32, u32), count: u32, blocks: u32) -> Result<Laid, String> {
        if h == 0 || w == 0 {
            return Err(format!("a {h} x {w} image is empty"));
        }
        let count = count.max(1);
        let area = |factor: u32| u64::from(factor).pow(2);
        // Within what one pass takes, as many of `unit` as it has blocks.
        let within = |most: u64, unit: u64| match blocks {
            0 => most,
            blocks => most.min(u64::from(blocks) * unit),
        };
        let together = |factor: u32, least: u64, most: u64| {
            let most = within(most, area(factor) * u64::from(count));
            if least > most {
                return Err(format!(
                    "this model cannot read a picture at this memory setting: it reads none \
                     under {least} pixels, and the engine reads at most {blocks} blocks of \
                     {factor} x {factor} pixels of one"
                ));
            }
            Ok(most)
        };
        let size = match *self {
            Frame::Smart {
                factor,
                min_pixels,
                max_pixels,
                raised,
                each,
            } => {
                let most = together(factor, min_pixels, max_pixels)?;
                let (h, w) = raised.map_or((h, w), |by| by.to(factor, h, w));
                let size = smart(count, h, w, factor, min_pixels, most)?;
                let pixels = u64::from(size.0) * u64::from(size.1);
                match each {
                    // (either bound is one still's own, whatever the clip's)
                    Some((least, most)) if !(least..=most).contains(&pixels) => {
                        smart(1, h, w, factor, least, within(most, area(factor)))?
                    }
                    _ => size,
                }
            }
            Frame::Ceil {
                factor,
                min_pixels,
                max_pixels,
                padded,
            } => {
                let most = together(factor, min_pixels, max_pixels)?;
                let canvas = ceil(count, h, w, factor, min_pixels, most)?;
                if padded {
                    let least = min_pixels.div_ceil(u64::from(count));
                    return Ok(Laid::within((h, w), canvas, least, None));
                }
                canvas
            }
            Frame::Fixed {
                height,
                width,
                around,
            } => match around {
                Some(_) => return Ok(Laid::within((h, w), (height, width), 0, around)),
                None => (height, width),
            },
            Frame::Budget { factor, max_pixels } => {
                budget(h, w, factor, within(max_pixels, area(factor)))?
            }
            Frame::Nearest { factor, max_blocks } => nearest(h, w, factor, within(max_blocks, 1))?,
            Frame::Longest { factor, side } => {
                let most = match blocks {
                    0 => side,
                    blocks => side.min(blocks.isqrt() * factor),
                };
                longest(h, w, factor, most)
            }
            Frame::Past { factor } => {
                let canvas = past(h, w, factor, within(u64::MAX, 1));
                return Ok(Laid::within((h, w), canvas, 0, None));
            }
            Frame::Rows {
                factor,
                max_pixels,
                max_frame_pixels,
            } => {
                let tokens = max_pixels / area(factor);
                let most = within(max_frame_pixels, area(factor));
                rows((h, w), count, factor, tokens, most)?
            }
        };
        Ok(Laid::stretched(size))
    }
}

/// [`Frame::Past`].
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn past(h: u32, w: u32, factor: u32, max_blocks: u64) -> (u32, u32) {
    let (mut high, mut wide) = (h, w);
    loop {
        let (rows, columns) = (high.div_ceil(factor), wide / factor + 1);
        let blocks = u64::from(rows) * u64::from(columns);
        if blocks <= max_blocks || (high, wide) == (1, 1) {
            return (rows * factor, columns * factor);
        }
        let by = (max_blocks as f64 / blocks as f64).sqrt().min(0.99);
        let scaled = |x: u32| ((f64::from(x) * by) as u32).max(1);
        (high, wide) = (scaled(high), scaled(wide));
    }
}

/// [`Frame::Longest`], in floats as the processor computes it.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn longest(h: u32, w: u32, factor: u32, side: u32) -> (u32, u32) {
    let ratio = f64::from(h.max(w)) / f64::from(side);
    let scaled = |x: u32| {
        let x = if ratio > 1.0 {
            ((f64::from(x) / ratio).round_ties_even() as u32).max(1)
        } else {
            x
        };
        x.next_multiple_of(factor)
    };
    (scaled(h), scaled(w))
}

impl Raised {
    /// `h` by `w` scaled up to `side` where one is under it.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn to(self, side: u32, h: u32, w: u32) -> (u32, u32) {
        if h >= side && w >= side {
            return (h, w);
        }
        match self {
            Raised::Cut => {
                let of = |short: u32| f64::from(side) / f64::from(short);
                let scale = of(h).max(of(w));
                let scaled = |x: u32| (f64::from(x) * scale) as u32;
                (scaled(h), scaled(w))
            }
            Raised::Nearest => {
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
        }
    }
}

/// [`Frame::Ceil`] of `count` stills.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn ceil(
    count: u32,
    h: u32,
    w: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    let (h, w, f) = (u64::from(h), u64::from(w), u64::from(factor));
    let count = u64::from(count);
    let up = |x: u64| x.div_ceil(f) * f;
    let (mut th, mut tw) = (up(h), up(w));
    if count * th * tw < min_pixels {
        // As the processor computes it, in floats.
        let scale = (min_pixels as f64 / (count * h * w) as f64).sqrt();
        let scaled = |x: u64| up((x as f64 * scale).ceil().max(1.0) as u64);
        (th, tw) = (scaled(h), scaled(w));
    }
    if count * th * tw > max_pixels {
        (th, tw) = (f, f);
        let (mut low, mut high) = (1, h);
        while low <= high {
            let tall = u64::midpoint(low, high);
            let sides = (up(tall), up((w * tall / h).max(1)));
            if count * sides.0 * sides.1 <= max_pixels {
                (th, tw) = sides;
                low = tall + 1;
            } else {
                high = tall - 1;
            }
        }
    }
    let side = |x: u64| u32::try_from(x).map_err(|_| format!("a side of {x} pixels"));
    Ok((side(th)?, side(tw)?))
}

/// [`Frame::Smart`] of `count` stills.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn smart(
    count: u32,
    h: u32,
    w: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    let (long, short) = (h.max(w), h.min(w));
    if u64::from(long) > 200 * u64::from(short) {
        return Err(format!("a {h} x {w} image has an aspect ratio past 200"));
    }
    let f = f64::from(factor);
    // As the processors compute it, in floats, each quotient truncated.
    let whole = |x: f64| (x / f).trunc();
    let round = |x: f64| (x / f).round_ties_even() * f;
    let floor = |x: f64| whole(x) * f;
    let ceil = |x: f64| (whole(x) + if x > whole(x) * f { 1.0 } else { 0.0 }) * f;
    let (t, hf, wf) = (f64::from(count), f64::from(h), f64::from(w));
    let (mut hb, mut wb) = (round(hf), round(wf));
    if t * hb * wb > max_pixels as f64 {
        let beta = (t * hf * wf / max_pixels as f64).sqrt();
        hb = floor(hf / beta).max(f);
        wb = floor(wf / beta).max(f);
    } else if t * hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (t * hf * wf)).sqrt();
        hb = ceil(hf * beta);
        wb = ceil(wf * beta);
    }
    Ok((hb as u32, wb as u32))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn budget(h: u32, w: u32, factor: u32, max_pixels: u64) -> Result<(u32, u32), String> {
    let f = u64::from(factor);
    // As the processor computes it: the scale in floats, each side truncated
    // to its factors.
    let scale = (max_pixels as f64 / (f64::from(h) * f64::from(w))).sqrt();
    let down = |ideal: f64| (ideal / f as f64).trunc() as u64 * f;
    let (mut th, mut tw) = (down(scale * f64::from(h)), down(scale * f64::from(w)));
    if th == 0 && tw == 0 {
        return Err(format!("a {h} x {w} image resizes to 0 x 0"));
    }
    let max_side = (max_pixels / (f * f)) * f;
    let (h, w) = (u64::from(h), u64::from(w));
    if th == 0 {
        (th, tw) = (f, (w / h * f).min(max_side));
    } else if tw == 0 {
        (th, tw) = ((h / w * f).min(max_side), f);
    }
    if th * tw > max_pixels {
        return Err(format!(
            "resizing {h} x {w} to {th} x {tw} exceeds {max_pixels} pixels"
        ));
    }
    let side = |x: u64| u32::try_from(x).map_err(|_| format!("a side of {x} pixels"));
    Ok((side(th)?, side(tw)?))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn nearest(h: u32, w: u32, factor: u32, max_blocks: u64) -> Result<(u32, u32), String> {
    // As the processor computes it, in floats.
    let (hf, wf, most) = (f64::from(h), f64::from(w), max_blocks as f64);
    let (mut tall, mut wide) = (hf / f64::from(factor), wf / f64::from(factor));
    let ratio = wide / tall;
    if tall * wide > most {
        tall = (most / ratio).sqrt();
        wide = tall * ratio;
    }
    let mut grids = Vec::new();
    for rows in [tall.floor(), tall.ceil()] {
        for cols in [wide.floor(), wide.ceil()] {
            grids.push((rows as u64, cols as u64));
        }
    }
    let mut grids: Vec<(u64, u64)> = python_set(&grids)
        .into_iter()
        .filter(|&(rows, cols)| rows >= 1 && cols >= 1 && rows * cols <= max_blocks)
        .collect();
    if grids.is_empty() {
        let at_least_one = |x: f64| (x.round_ties_even() as u64).max(1);
        grids.push((at_least_one(tall), at_least_one(wide)));
    }
    let error = |(rows, cols): (u64, u64)| (rows as f64 / cols as f64 - hf / wf).abs();
    let mut best = grids[0];
    for &grid in &grids[1..] {
        if error(grid) < error(best) {
            best = grid;
        }
    }
    let side = |blocks: u64| {
        u32::try_from(blocks * u64::from(factor)).map_err(|_| format!("a side of {blocks} blocks"))
    };
    Ok((side(best.0)?, side(best.1)?))
}

/// At most four pairs of small counts, each once, in the order CPython
/// iterates a set made of them: its table of eight slots, each pair at its
/// tuple hash's slot or the next its probe finds.
fn python_set(pairs: &[(u64, u64)]) -> Vec<(u64, u64)> {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    let hash = |(a, b): (u64, u64)| {
        let mut acc = PRIME_5;
        for lane in [a, b] {
            acc = acc.wrapping_add(lane.wrapping_mul(PRIME_2));
            acc = acc.rotate_left(31);
            acc = acc.wrapping_mul(PRIME_1);
        }
        acc = acc.wrapping_add(2 ^ (PRIME_5 ^ 3_527_539));
        if acc == u64::MAX { 1_546_275_796 } else { acc }
    };
    let mut table = [None; 8];
    for &pair in pairs {
        let h = hash(pair);
        let (mut slot, mut perturb) = (h & 7, h);
        loop {
            match table[slot as usize] {
                None => {
                    table[slot as usize] = Some(pair);
                    break;
                }
                Some(held) if held == pair => break,
                Some(_) => {
                    perturb >>= 5;
                    slot = (slot * 5 + 1 + perturb) & 7;
                }
            }
        }
    }
    table.into_iter().flatten().collect()
}

/// [`Frame::Rows`], searched as the processor searches it.
fn rows(
    (h, w): (u32, u32),
    count: u32,
    factor: u32,
    tokens: u64,
    most: u64,
) -> Result<(u32, u32), String> {
    let (long, short) = (h.max(w), h.min(w));
    if u64::from(long) > 200 * u64::from(short) {
        return Err(format!("frames of {h} x {w} have an aspect ratio past 200"));
    }
    let (hh, ww, f) = (u64::from(h), u64::from(w), u64::from(factor));
    let across = (ww / f).max(1);
    for down in (1..=(hh / f).max(1)).rev() {
        let low = if down == 1 {
            1
        } else {
            (ww * down / hh).max(1)
        };
        let high = ((ww * (down + 1)).div_ceil(hh))
            .saturating_sub(1)
            .max(1)
            .min(across);
        let by_clip = (tokens / (u64::from(count) * down)).saturating_sub(1);
        let cols = high.min(by_clip).min(most / (f * f * down));
        if cols >= low {
            return Ok(((down * f) as u32, (cols * f) as u32));
        }
    }
    Ok((factor, factor))
}

#[cfg(test)]
mod tests;
