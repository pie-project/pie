//! Each family's pictures as its release's processor reads them: the size a
//! still is read at, how it lies on its canvas, the filter it is resampled
//! by, and the tokens its run is spelled between and filled with. The host
//! decodes, resizes and cuts; the arithmetic of what size is a driver's, and
//! it is here.

use inferlet::media;
use inferlet::pieces::{Mark, Span};

/// How a family reads a still.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vision {
    pub frame: Frame,
    pub filter: media::Filter,
    /// The tokens a still's run is spelled between (each empty for none)
    /// and filled with, each a special of the model's tokenizer.
    pub prefix: &'static str,
    pub pad: &'static str,
    pub suffix: &'static str,
    /// How a page is cut into tiles, each a still of its own run, where the
    /// family reads one so; `None`, a still is one run.
    pub tiles: Option<Tiles>,
    /// How a picture is cut into overlapping crops beside its whole, where
    /// the family reads one so.
    pub crops: Option<Crops>,
    /// A picture's run holds a still of one block of this side beside it,
    /// placed at no row, where the tower attends a class row with a
    /// picture's patches: what that still shows is not read.
    pub class: Option<u32>,
    /// The tokens each row of a still's blocks is closed by, and its last
    /// row, where the family's run closes them: the program leaves theirs.
    pub closed: Option<(&'static str, &'static str)>,
}

/// A picture read whole and as at most `most` crops of `side` pixels
/// overlapping by `margin` patches of `patch` (Moondream 2's
/// `overlap_crop_image`): the picture less its margins tiled by
/// `select_tiling`, stretched so its tiles' windows and margins cover it,
/// each crop cut from it. The whole is laid in the run; each crop is placed
/// in the program's mosaic, at its row and column of the tiling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crops {
    pub side: u32,
    pub patch: u32,
    pub margin: u32,
    pub most: u32,
    /// A picture written first takes the conversation's opening, where it
    /// is the still's pad, as its run's first row: the release's prefix,
    /// the opening and the picture, read both ways.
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub side: u32,
    pub least: u32,
    pub most: u32,
    pub per_side: u32,
    /// A page whose longer side is this or less is not cut (0: every page).
    pub from: u32,
    pub fitted: bool,
    pub spread: Option<Spread>,
    pub spelling: Spelling,
}

/// A wider budget of tiles for a page the grid of `most` reads coarsely:
/// `most` tiles where the grid's width over the page's is under
/// `under_scale` and its aspect at most `most_aspect` (Granite-Docling's
/// `dense_max_patches`, for spreads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spread {
    pub most: u32,
    /// A fraction, `(numerator, denominator)`.
    pub under_scale: (u64, u64),
    pub most_aspect: (u64, u64),
}

/// How the tiles' runs are spelled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spelling {
    /// Each tile `around` and its `<row_r_col_c>` marker, then its run of
    /// the pad; a newline after each row of tiles; past one tile, a blank
    /// line and then the whole page stretched to one tile, spelled as the
    /// family's prefix, pad and suffix spell a still (Granite-Docling's).
    Cells { around: &'static str },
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
        open: &'static str,
        across: &'static str,
        down: &'static str,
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

/// How a still's size is chosen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Frame {
    /// Each side rounded to a multiple of `factor` (halfway, to the even
    /// one), the area then scaled, aspect kept, into
    /// `min_pixels..=max_pixels` (Qwen's processors' `smart_resize`). With
    /// `min_side`, a still with a side under it is first taken as one scaled
    /// up, aspect kept, to that side, its other side rounded to a pixel
    /// (PaddleOCR-VL's processor).
    Smart {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
        min_side: Option<u32>,
    },
    /// The aspect kept, scaled to fill `max_pixels`, each side then cut down
    /// to a multiple of `factor`; a side cut to nothing is one `factor`, the
    /// other its multiple of the aspect, at most `max_pixels / factor²`
    /// factors long (Gemma 4's processor's budgeted resize).
    Budget { factor: u32, max_pixels: u64 },
    /// Stretched to exactly `height` by `width`, aspect not kept.
    Fixed { height: u32, width: u32 },
    /// Each side up to a multiple of `factor`. An area then under
    /// `min_pixels`: the still scaled to it first, aspect kept, each side up
    /// to a whole pixel and then to a multiple. One over `max_pixels`: the
    /// tallest still of its aspect whose sides, so raised, are within it,
    /// one `factor` square where none is.
    Ceil {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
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
    /// Aspect kept: the still scaled to lie within the canvas `canvas`
    /// frames for it, the rest of the canvas `pad`ded.
    Pad { canvas: Box<Frame>, pad: Pad },
}

/// How a still lies on a canvas it does not fill ([`Frame::Pad`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pad {
    /// A still of fewer pixels than this is scaled up to meet the canvas,
    /// and any other only ever down; `None`, every still is scaled to it.
    pub enlarge_below: Option<u64>,
    pub place: Place,
    /// Each channel of the canvas past the still, 0 to 255.
    pub fill: [u8; 3],
    pub round: Round,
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
}

const QWEN_MARKERS: (&str, &str, &str) = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>");

impl Vision {
    fn marked(
        frame: Frame,
        (prefix, pad, suffix): (&'static str, &'static str, &'static str),
    ) -> Vision {
        Vision {
            frame,
            filter: media::Filter::Bicubic,
            prefix,
            pad,
            suffix,
            tiles: None,
            crops: None,
            class: None,
            closed: None,
        }
    }

    /// Qwen 3-VL's, 3.5's, 3.6's and 4's: 16-pixel patches in 2 x 2 blocks.
    #[must_use]
    pub fn qwen() -> Vision {
        Vision::marked(
            Frame::Smart {
                factor: 32,
                min_pixels: 65_536,
                max_pixels: 16_777_216,
                min_side: None,
            },
            QWEN_MARKERS,
        )
    }

    /// Qwen 2.5-VL's: 14-pixel patches in 2 x 2 blocks.
    #[must_use]
    pub fn qwen25() -> Vision {
        Vision::marked(
            Frame::Smart {
                factor: 28,
                min_pixels: 3136,
                max_pixels: 12_845_056,
                min_side: None,
            },
            QWEN_MARKERS,
        )
    }

    /// PaddleOCR-VL's: Qwen 2.5-VL's blocks within its own bounds, a still
    /// under one block's side first scaled up to it.
    #[must_use]
    pub fn paddleocr() -> Vision {
        Vision::marked(
            Frame::Smart {
                factor: 28,
                min_pixels: 112_896,
                max_pixels: 1_003_520,
                min_side: Some(28),
            },
            ("<|IMAGE_START|>", "<|IMAGE_PLACEHOLDER|>", "<|IMAGE_END|>"),
        )
    }

    /// Moondream 2's: the global view, the still stretched to 378 pixels
    /// square (Lanczos, as the release's resize), its 27 x 27 patches each
    /// a token, and up to 12 crops of 378 beside it, overlapping by 4
    /// patches, that the program pools onto the global view's patches; the
    /// run opens after the text's opening and is followed by the query's
    /// opening, as the release's `query` template frames a question.
    #[must_use]
    pub fn moondream2() -> Vision {
        Vision {
            filter: media::Filter::Lanczos,
            crops: Some(Crops {
                side: 378,
                patch: 14,
                margin: 4,
                most: 12,
                opens: true,
            }),
            ..Vision::marked(
                Frame::Fixed {
                    height: 378,
                    width: 378,
                },
                (
                    "",
                    "<|endoftext|>",
                    "<|md_reserved_0|>query<|md_reserved_1|>",
                ),
            )
        }
    }

    /// Gemma 3's: a square of `side` (896 for the release's tower, smaller
    /// for a miniature's), the still stretched to it bilinearly, as its
    /// processor's `resample` states.
    #[must_use]
    pub fn gemma3(side: u32) -> Vision {
        Vision {
            filter: media::Filter::Bilinear,
            ..Vision::marked(
                Frame::Fixed {
                    height: side,
                    width: side,
                },
                ("<start_of_image>", "<image_soft_token>", "<end_of_image>"),
            )
        }
    }

    /// Gemma 4's: 280 soft tokens of 3 x 3 pooled 16-pixel patches.
    #[must_use]
    pub fn gemma4() -> Vision {
        Vision::marked(
            Frame::Budget {
                factor: 48,
                max_pixels: 280 * 9 * 256,
            },
            ("<|image>", "<|image|>", "<image|>"),
        )
    }

    /// Granite-Docling's: 512-pixel tiles of 16-pixel patches in 2 x 2
    /// blocks, up to 32 of them (54 for a spread), 16 a side; past one, the
    /// page stretched to one tile as well (its processor's thumbnail).
    #[must_use]
    pub fn granite_docling() -> Vision {
        Vision {
            tiles: Some(Tiles {
                side: 512,
                least: 1,
                most: 32,
                per_side: 16,
                from: 0,
                fitted: false,
                spread: Some(Spread {
                    most: 54,
                    under_scale: (3, 4),
                    most_aspect: (5, 2),
                }),
                spelling: Spelling::Cells {
                    around: "<fake_token_around_image>",
                },
            }),
            ..Vision::marked(
                Frame::Fixed {
                    height: 512,
                    width: 512,
                },
                (
                    "<fake_token_around_image><global-img>",
                    "<image>",
                    "<fake_token_around_image>",
                ),
            )
        }
    }

    /// Unlimited-OCR's: a page over 640 pixels a side cut into 2 to 32
    /// tiles of 640 (bicubic, as the release's `dynamic_preprocess`), their
    /// 10 x 10 tokens a mosaic before the page's 1024-pixel base view, the
    /// page scaled to fit, centered on a gray square; every token of the
    /// run, its newlines and separator too, is `<image>`.
    #[must_use]
    pub fn unlimited_ocr() -> Vision {
        Vision {
            tiles: Some(Tiles {
                side: 640,
                least: 2,
                most: 32,
                per_side: 32,
                from: 640,
                fitted: false,
                spread: None,
                spelling: Spelling::Mosaic,
            }),
            ..Vision::unlimited_ocr_base()
        }
    }

    fn unlimited_ocr_base() -> Vision {
        Vision::marked(
            Frame::Pad {
                canvas: Box::new(Frame::Fixed {
                    height: 1024,
                    width: 1024,
                }),
                pad: Pad {
                    enlarge_below: None,
                    place: Place::Center,
                    fill: [127; 3],
                    round: Round::Nearest,
                },
            },
            ("", "<image>", ""),
        )
    }

    /// GLM-5.3-Flash's: whole 28-pixel blocks, between 16 and 8000 of them,
    /// the still at the top left of a black canvas.
    #[must_use]
    pub fn glm53_flash() -> Vision {
        let least = 16 * 28 * 28;
        Vision::marked(
            Frame::Pad {
                canvas: Box::new(Frame::Ceil {
                    factor: 28,
                    min_pixels: least,
                    max_pixels: 8000 * 28 * 28,
                }),
                pad: Pad {
                    enlarge_below: Some(least),
                    place: Place::Start,
                    fill: [0; 3],
                    round: Round::Down,
                },
            },
            ("<|begin_of_image|>", "<|image|>", "<|end_of_image|>"),
        )
    }

    /// Hy4.1's: 16-pixel patches in 2 x 2 blocks, each row of blocks closed
    /// by one more of the pad.
    #[must_use]
    pub fn hunyuan4() -> Vision {
        Vision::marked(
            Frame::Smart {
                factor: 32,
                min_pixels: 4096,
                max_pixels: 4_194_304,
                min_side: None,
            },
            (
                "<｜hy_image▁start:opensource｜>",
                "<｜hy_image▁pad:opensource｜>",
                "<｜hy_image▁end:opensource｜>",
            ),
        )
    }

    /// Pixtral's (mistral-common's `ImageEncoder`): 14-pixel patches in 2 x 2
    /// blocks, 1540 pixels a side at most, OpenCV's cubic resize.
    #[must_use]
    pub fn pixtral() -> Vision {
        Vision {
            filter: media::Filter::BicubicNoAntialias,
            closed: Some(("[IMG_BREAK]", "[IMG_END]")),
            ..Vision::marked(
                Frame::Longest {
                    factor: 28,
                    side: 1540,
                },
                ("", "[IMG]", ""),
            )
        }
    }

    /// Llama 4's: up to 16 tiles of 336 pixels, of 14-pixel patches in 2 x 2
    /// blocks, and past one the whole picture stretched to one more; its
    /// tower reads a class row beside each.
    #[must_use]
    pub fn llama4() -> Vision {
        Vision {
            filter: media::Filter::Bilinear,
            tiles: Some(Tiles {
                side: 336,
                least: 1,
                most: 16,
                per_side: 16,
                from: 0,
                fitted: true,
                spread: None,
                spelling: Spelling::Separated {
                    open: "<|image_start|>",
                    across: "<|tile_x_separator|>",
                    down: "<|tile_y_separator|>",
                },
            }),
            class: Some(28),
            ..Vision::marked(
                Frame::Fixed {
                    height: 336,
                    width: 336,
                },
                ("<|image|>", "<|patch|>", "<|image_end|>"),
            )
        }
    }

    /// Inkling 2's: as it is, on a canvas of whole 40-pixel blocks, a token
    /// each, at its top left; its tower reads a class row.
    #[must_use]
    pub fn inkling2() -> Vision {
        Vision {
            class: Some(40),
            ..Vision::marked(
                Frame::Pad {
                    canvas: Box::new(Frame::Ceil {
                        factor: 40,
                        min_pixels: 0,
                        max_pixels: u64::from(u32::MAX),
                    }),
                    pad: Pad {
                        enlarge_below: Some(0),
                        place: Place::Start,
                        fill: [0; 3],
                        round: Round::Down,
                    },
                },
                ("", "<|unused_200054|>", ""),
            )
        }
    }

    /// The side of a fixed square `args.image_size` states, where it states
    /// one.
    ///
    /// # Errors
    ///
    /// An `image_size` that is no side.
    pub fn side(stated: Option<serde_json::Value>) -> Result<Option<u32>, String> {
        stated
            .map(|v| {
                v.as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| format!("`args.image_size` is a side, not {v}"))
            })
            .transpose()
    }

    /// How an `h` × `w` still is laid out.
    ///
    /// # Errors
    ///
    /// A still the frame refuses (empty, or of an aspect it reads none of).
    pub fn laid(&self, h: u32, w: u32) -> Result<Laid, String> {
        self.frame.laid(h, w)
    }

    /// The picture of `bytes`: decoded, laid out as the family reads it,
    /// cut by the host, and spelled.
    ///
    /// # Errors
    ///
    /// Bytes that are no picture, a still the frame refuses, markers the
    /// model's tokenizer does not spell, or a family that reads a picture as
    /// more than its own still ([`Vision::read`], [`Vision::stills`]).
    pub fn picture(&self, bytes: &[u8]) -> Result<(Span, media::Image), String> {
        if self.class.is_some() {
            return Err("this model reads a picture beside a still of its class row".into());
        }
        self.one(bytes)
    }

    /// The picture of `bytes` as its run is bound: [`Vision::picture`], and
    /// the still of its class row where the tower reads one.
    ///
    /// # Errors
    ///
    /// As [`Vision::picture`]'s.
    pub fn read(&self, bytes: &[u8]) -> Result<(Span, media::Picture), String> {
        let (span, image) = self.one(bytes)?;
        Ok((span, self.classed(image)?))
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
            row_ends: Vec::new(),
            ends: Vec::new(),
        };
        Ok(media::Picture::Stills(run))
    }

    fn one(&self, bytes: &[u8]) -> Result<(Span, media::Image), String> {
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
        let (frames, _) = self.frames(bytes)?;
        let image = media::Image::from_frames(&frames).map_err(|e| format!("image: {e}"))?;
        let mut span = self.span(image.token_count(), inferlet::pieces::encode_marked)?;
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
        bytes: &[u8],
        opening: &mut Option<&str>,
    ) -> Result<Vec<(Span, media::Picture)>, String> {
        if let Some(crops) = &self.crops {
            let opened = crops.opens && *opening == Some(self.pad);
            if opened {
                *opening = None;
            }
            return self.cropped(bytes, crops, opened);
        }
        let one = |(span, image): (Span, media::Image)| vec![(span, image.into())];
        let Some(tiles) = &self.tiles else {
            return Ok(one(self.picture(bytes)?));
        };
        let page = decoded(bytes)?;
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
            Spelling::Cells { around } => *around,
            Spelling::Separated { .. } => "",
            Spelling::Mosaic => return self.mosaic(bytes, rows, columns, cut),
        };
        let mut stills = Vec::new();
        for (k, tile) in (0u32..).zip(cut) {
            let (row, column) = (k / columns, k % columns);
            let (before, after) = match &tiles.spelling {
                Spelling::Separated { .. } if rows * columns == 1 => {
                    (tiles.spelling.before(0) + self.prefix, self.suffix.into())
                }
                Spelling::Separated { .. } => {
                    let after = tiles.spelling.after(column + 1 == columns);
                    (tiles.spelling.before(k), after.into())
                }
                _ => Spelling::cell(around, row, column, rows, columns),
            };
            let span = spelled_span(
                &before,
                self.pad,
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
            let span = self.span(whole.token_count(), inferlet::pieces::encode_marked)?;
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
        let span = self.span(first + whole.token_count(), inferlet::pieces::encode_marked)?;
        let page = decoded(bytes)?;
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
            row_ends: Vec::new(),
            ends: if opened { vec![0] } else { Vec::new() },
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
        let span = self.span(mosaic.rows, inferlet::pieces::encode_marked)?;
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
            row_ends: mosaic.row_ends,
            ends: mosaic.ends,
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
        let mut frames = decoded(bytes)?;
        let size = (frames.height(), frames.width());
        // The class row's block is one of those the engine reads.
        let blocks = match (inferlet::model::max_picture_blocks(), self.class) {
            (blocks, Some(_)) if blocks > 1 => blocks - 1,
            (blocks, _) => blocks,
        };
        let frame = self.frame.capped(blocks)?;
        let laid = frame.laid(size.0, size.1)?;
        let (sh, sw) = laid.still;
        if (sh, sw) != (frames.height(), frames.width()) {
            frames = frames
                .resize(sw, sh, self.filter)
                .map_err(|e| format!("image: {e}"))?;
        }
        if laid.still != laid.canvas {
            let (top, left) = laid.at;
            let [r, g, b] = laid.fill;
            let side = |v: u32| i32::try_from(v).map_err(|_| format!("image: an offset of {v}"));
            frames = frames
                .crop(
                    -side(left)?,
                    -side(top)?,
                    laid.canvas.1,
                    laid.canvas.0,
                    (r, g, b),
                )
                .map_err(|e| format!("image: {e}"))?;
        }
        Ok((frames, size))
    }

    /// A run of `count` pads between the prefix and the suffix, each as
    /// `encode` spells the template's text.
    ///
    /// # Errors
    ///
    /// What `encode` refuses, or a pad that is not one token.
    pub fn span(
        &self,
        count: u32,
        encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    ) -> Result<Span, String> {
        spelled_span(self.prefix, self.pad, count, self.suffix, encode)
    }

    /// The last token of each row of a run of `grid` blocks as the family
    /// closes it.
    fn close_rows(
        &self,
        span: &mut Span,
        (rows, columns): (u32, u32),
        encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    ) -> Result<(), String> {
        let Some((row_end, end)) = self.closed else {
            return Ok(());
        };
        let one = |text| match encode(&[(Mark::Control, text)])?[..] {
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

/// The first frame of the picture of `bytes`, decoded.
fn decoded(bytes: &[u8]) -> Result<media::Frames, String> {
    let blob = inferlet::frames::Blob::from_bytes(bytes, "");
    let frames = media::Frames::decode(&blob).map_err(|e| format!("image: {e}"))?;
    if frames.count() > 1 {
        return frames.frame(0).map_err(|e| format!("image: {e}"));
    }
    Ok(frames)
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
            Spelling::Separated { open, .. } if k == 0 => (*open).into(),
            _ => String::new(),
        }
    }

    /// What closes a tile, the `last` of its row, where they are separated.
    fn after(&self, last: bool) -> &'static str {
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

impl Frame {
    /// How an `h` × `w` still is laid out: stretched to its frame, but by a
    /// `Pad`.
    ///
    /// # Errors
    ///
    /// A still the frame refuses.
    pub fn laid(&self, h: u32, w: u32) -> Result<Laid, String> {
        let canvas = self.size(h, w)?;
        Ok(match self {
            Frame::Pad { pad, .. } => pad.laid(h, w, canvas),
            _ => Laid::stretched(canvas),
        })
    }

    /// This frame within `blocks` of its `factor`-pixel blocks, each one
    /// token (0: as it is): its most pixels lowered to them. A fixed size
    /// is as it is, the engine left to refuse what it cannot read.
    ///
    /// # Errors
    ///
    /// A least size past them: the model reads no picture so small.
    pub fn capped(&self, blocks: u32) -> Result<Frame, String> {
        if blocks == 0 {
            return Ok(self.clone());
        }
        let most = |factor: u32, max_pixels: u64| {
            max_pixels.min(u64::from(blocks) * u64::from(factor).pow(2))
        };
        let within = |factor: u32, min_pixels: u64, max_pixels: u64| {
            let max_pixels = most(factor, max_pixels);
            if min_pixels > max_pixels {
                return Err(format!(
                    "this model cannot read a picture at this memory setting: it reads none \
                     under {min_pixels} pixels, and the engine reads at most {blocks} blocks of \
                     {factor} x {factor} pixels of one"
                ));
            }
            Ok(max_pixels)
        };
        Ok(match self {
            Frame::Smart {
                factor,
                min_pixels,
                max_pixels,
                min_side,
            } => Frame::Smart {
                factor: *factor,
                min_pixels: *min_pixels,
                max_pixels: within(*factor, *min_pixels, *max_pixels)?,
                min_side: *min_side,
            },
            Frame::Ceil {
                factor,
                min_pixels,
                max_pixels,
            } => Frame::Ceil {
                factor: *factor,
                min_pixels: *min_pixels,
                max_pixels: within(*factor, *min_pixels, *max_pixels)?,
            },
            Frame::Budget { factor, max_pixels } => Frame::Budget {
                factor: *factor,
                max_pixels: most(*factor, *max_pixels),
            },
            Frame::Nearest { factor, max_blocks } => Frame::Nearest {
                factor: *factor,
                max_blocks: (*max_blocks).min(u64::from(blocks)),
            },
            Frame::Longest { factor, side } => Frame::Longest {
                factor: *factor,
                side: (*side).min(blocks.isqrt() * factor),
            },
            Frame::Fixed { .. } => self.clone(),
            Frame::Pad { canvas, pad } => Frame::Pad {
                canvas: Box::new(canvas.capped(blocks)?),
                pad: pad.clone(),
            },
        })
    }

    /// The `(height, width)` of what is cut of an `h` × `w` still.
    ///
    /// # Errors
    ///
    /// A still the frame refuses.
    pub fn size(&self, h: u32, w: u32) -> Result<(u32, u32), String> {
        let refuse_empty = || {
            if h == 0 || w == 0 {
                Err(format!("a {h} x {w} image is empty"))
            } else {
                Ok(())
            }
        };
        match *self {
            Frame::Ceil {
                factor,
                min_pixels,
                max_pixels,
            } => ceil(h, w, factor, min_pixels, max_pixels),
            Frame::Pad { ref canvas, .. } => {
                refuse_empty()?;
                canvas.size(h, w)
            }
            Frame::Smart {
                factor,
                min_pixels,
                max_pixels,
                min_side,
            } => {
                let (h, w) = min_side.map_or((h, w), |side| widened(h, w, side));
                smart(h, w, factor, min_pixels, max_pixels)
            }
            Frame::Budget { factor, max_pixels } => budget(h, w, factor, max_pixels),
            Frame::Nearest { factor, max_blocks } => nearest(h, w, factor, max_blocks),
            Frame::Longest { factor, side } => {
                refuse_empty()?;
                Ok(longest(h, w, factor, side))
            }
            Frame::Fixed { height, width } => {
                refuse_empty()?;
                Ok((height, width))
            }
        }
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

/// `h` by `w` scaled up to `side` where one is under it, as PaddleOCR-VL's
/// processor rounds the other. An empty still stays empty.
fn widened(h: u32, w: u32, side: u32) -> (u32, u32) {
    if h == 0 || w == 0 {
        return (h, w);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn ceil(
    h: u32,
    w: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    if h == 0 || w == 0 {
        return Err(format!("a {h} x {w} image is empty"));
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
    let side = |x: u64| u32::try_from(x).map_err(|_| format!("a side of {x} pixels"));
    Ok((side(th)?, side(tw)?))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn smart(
    h: u32,
    w: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    let (long, short) = (h.max(w), h.min(w));
    if short == 0 || u64::from(long) > 200 * u64::from(short) {
        return Err(format!("a {h} x {w} image has an aspect ratio past 200"));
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

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn budget(h: u32, w: u32, factor: u32, max_pixels: u64) -> Result<(u32, u32), String> {
    if h == 0 || w == 0 {
        return Err(format!("a {h} x {w} image is empty"));
    }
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
    if h == 0 || w == 0 {
        return Err(format!("a {h} x {w} image is empty"));
    }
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

#[cfg(test)]
mod tests;
