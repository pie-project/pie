//! A decode, or an encode, a tile at a time, as the release's own VAE
//! decodes and encodes with its tiling enabled: past what one fire of it
//! seats, the latent (the picture) is read in overlapping square tiles,
//! each decoded (encoded) alone, and each tile's pixels (latents) blended
//! into the one above it and the one to its left before it is cropped to
//! its stride. The geometry is the model's meta's (`latent.decode_tile`,
//! `latent.encode_tile`, cited to the release's tiling code); a model
//! stating none is read in one fire or refused past it. A picture's tile
//! is the largest one fire of the deployment seats ([`Tiling::seated`]),
//! the release's at least, as near its untiled decode as the card allows.
//!
//! A release may instead lay full tiles over each side, as few as keep
//! every overlap at least its `min_overlap`, the slack spread over the
//! overlaps a latent at a time, each tile blended over its own overlap
//! with its neighbours as they were made and cropped by the next one's
//! (P-Image's `_split_tiles`, `_stitch_tiles`). Where tiling is its
//! decoder's own way of working (`always`), every picture is read so, at
//! the release's tile.

use serde_json::Value;

/// The tiling a model's meta states (`latent.decode_tile`,
/// `latent.encode_tile`): square tiles of `tile` latents a side, `stride`
/// latents apart, each blended over `blend` of what it makes (`scale`
/// pixels a latent: a decode's pixels; 1: an encode's latents) into its
/// neighbours above and left of it, then cropped to its stride's; or, with
/// a `min_overlap` (in latents), full tiles spread over each side
/// ([`spread`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiling {
    /// A tile's side, in latents.
    pub tile: u32,
    /// The latents from one tile's edge to the next's (a strided tiling's).
    pub stride: u32,
    /// What a tile's edge is blended over into its neighbour's, of what
    /// it makes (a strided tiling's).
    pub blend: u32,
    /// What a tile makes of a latent a side: a decode's pixels (the VAE's
    /// spatial compression), an encode's 1.
    pub scale: u32,
    /// The least overlap of two tiles, in latents, where the tiles are
    /// spread over each side; 0 where they are strided.
    pub min_overlap: u32,
    /// Whether every picture is read so, its decoder's own way of working,
    /// at the release's tile; else only past what one fire seats.
    pub always: bool,
}

/// One tile of a latent `[height, width]`: its first latent row and column
/// and its extent, short at the latent's far edges; and, of what it makes,
/// what its first rows (columns) are blended over from the tile above it
/// (left of it), and the rows (columns) of it the picture keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub top: u32,
    pub left: u32,
    pub height: u32,
    pub width: u32,
    pub blend_top: u32,
    pub blend_left: u32,
    pub keep_height: u32,
    pub keep_width: u32,
}

/// One side's tiles, as a tiling lays them: each tile's first latent, its
/// extent, what it is blended over from the one before it, and what of it
/// is kept (in what a tile makes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    at: u32,
    extent: u32,
    blend: u32,
    keep: u32,
}

/// Full tiles of `tile` laid over `length`, as P-Image's release lays them
/// (diffusers 0.43.0 models/autoencoders/autoencoder_kl_p_h3_image.py:
/// 604-626, `_split_tiles`): one of `length` where a tile covers it; else
/// as few as cover it with every overlap at least `min_overlap`, the slack
/// handed round the overlaps a latent at a time, first to last. Each
/// tile's first latent and the overlaps after each but the last.
#[must_use]
pub fn spread(length: u32, tile: u32, min_overlap: u32) -> (Vec<u32>, Vec<u32>) {
    if tile >= length {
        return (vec![0], Vec::new());
    }
    let mut n = length.div_ceil(tile);
    while tile * n < min_overlap * (n - 1) + length {
        n += 1;
    }
    let mut overlaps = vec![min_overlap; (n - 1) as usize];
    let slack = tile * n - min_overlap * (n - 1) - length;
    for i in 0..slack as usize {
        overlaps[i % (n - 1) as usize] += 1;
    }
    let mut starts = vec![0];
    for overlap in &overlaps {
        starts.push(starts[starts.len() - 1] + tile - overlap);
    }
    (starts, overlaps)
}

impl Tiling {
    /// The decode tiling `meta` states (`latent.decode_tile`, in pixels:
    /// `pixels` a tile's side, `stride`, `blend`), for a VAE of `scale`
    /// pixels a latent; none where it states none.
    pub fn stated(meta: &Value, scale: u32) -> Result<Option<Tiling>, String> {
        Tiling::of(meta, "decode_tile", scale)
    }

    /// The encode tiling `meta` states (`latent.encode_tile`, in pixels as
    /// a decode's), in latents: its tiles' latents encoded from their
    /// pixels, blended over the latents of its `blend` pixels.
    pub fn encoding(meta: &Value, scale: u32) -> Result<Option<Tiling>, String> {
        let Some(tiling) = Tiling::of(meta, "encode_tile", scale)? else {
            return Ok(None);
        };
        if tiling.blend % tiling.scale != 0 {
            return Err(format!(
                "`latent.encode_tile` blends over {} pixels: not whole latents of {}",
                tiling.blend, tiling.scale
            ));
        }
        Ok(Some(Tiling {
            blend: tiling.blend / tiling.scale,
            scale: 1,
            ..tiling
        }))
    }

    /// A strided tiling: tiles of `tile` latents, `stride` apart, blended
    /// over `blend` of what they make at `scale` a latent.
    #[must_use]
    pub const fn strided(tile: u32, stride: u32, blend: u32, scale: u32) -> Tiling {
        Tiling {
            tile,
            stride,
            blend,
            scale,
            min_overlap: 0,
            always: false,
        }
    }

    fn of(meta: &Value, key: &str, scale: u32) -> Result<Option<Tiling>, String> {
        let Some(tile) = meta.get("latent").and_then(|latent| latent.get(key)) else {
            return Ok(None);
        };
        let always = match tile.get("always") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("`latent.{key}.always` is no bool: {tile}"))?,
        };
        let scale = scale.max(1);
        if tile.get("min_overlap").is_some() {
            if tile.get("stride").is_some() || tile.get("blend").is_some() {
                return Err(format!(
                    "`latent.{key}` states a `min_overlap` beside a `stride` or `blend`: \
                     tiles spread over a side, or strided, not both: {tile}"
                ));
            }
            let field = |name: &str| -> Result<u32, String> {
                tile.get(name)
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| format!("`latent.{key}.{name}` is no count: {tile}"))
            };
            let (pixels, overlap) = (field("pixels")?, field("min_overlap")?);
            // (no overlap is a strided tiling's to state: here 0 marks one)
            if overlap == 0 {
                return Err(format!(
                    "`latent.{key}` spreads its tiles over no overlap: a tiling of tiles that \
                     meet edge to edge states its `stride` and `blend`: {tile}"
                ));
            }
            if pixels == 0 || pixels % scale != 0 || overlap % scale != 0 || overlap >= pixels {
                return Err(format!(
                    "`latent.{key}` states {pixels}-pixel tiles overlapping at least \
                     {overlap}: not whole latents of {scale} pixels, or no tile past its overlap"
                ));
            }
            return Ok(Some(Tiling {
                tile: pixels / scale,
                stride: 0,
                blend: 0,
                scale,
                min_overlap: overlap / scale,
                always,
            }));
        }
        let field = |name: &str| -> Result<u32, String> {
            tile.get(name)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("`latent.{key}.{name}` is no positive count: {tile}"))
        };
        let (pixels, stride, blend) = (field("pixels")?, field("stride")?, field("blend")?);
        if pixels % scale != 0 || stride % scale != 0 || stride > pixels || blend > pixels {
            return Err(format!(
                "`latent.{key}` states {pixels}-pixel tiles {stride} apart, blended over \
                 {blend}: not whole latents of {scale} pixels, or past the tile"
            ));
        }
        Ok(Some(Tiling {
            always,
            ..Tiling::strided(pixels / scale, stride / scale, blend, scale)
        }))
    }

    /// The tiling of a fire seating `seat` of a tile's latents: the
    /// largest square tile it seats, in whole latents, never less than the
    /// release's (a seat holding less is the caller's refusal) nor wider
    /// than the latent `[height, width]`'s longer side; its overlap, and
    /// the blend over it, the release's fraction of it. The release decodes
    /// a picture whole unless asked to tile, so the deployment's tile is as
    /// large as its fire holds: the fewest seams it can, in the fewest
    /// fires.
    /// A tiling read `always` is its release's, whatever the fire seats.
    #[must_use]
    pub fn seated(self, seat: u32, height: u32, width: u32) -> Tiling {
        if self.always || self.min_overlap > 0 {
            return self;
        }
        let side = seat.isqrt().min(height.max(width)).max(self.tile);
        let overlap = side * (self.tile - self.stride) / self.tile;
        Tiling::strided(
            side,
            side - overlap,
            (self.blend * overlap)
                .checked_div(self.tile - self.stride)
                .unwrap_or(0),
            self.scale,
        )
    }

    /// The latents a tile reads at most.
    pub fn latents(&self) -> u32 {
        self.tile * self.tile
    }

    /// Whether a fire seating `seat` rows reads `whole` rows by this
    /// tiling: all of them in one fire, else a tile a fire, a tile's
    /// latents `per` rows each (its frames, or its pixels a latent). A
    /// deployment seating less than one tile serves only what one fire
    /// reads whole.
    #[must_use]
    pub fn seats(&self, seat: u32, whole: u32, per: u32) -> bool {
        whole <= seat || self.latents().saturating_mul(per) <= seat
    }

    /// The tiles of a latent `[height, width]`, a row of them at a time,
    /// in the release's order: strided, a tile every `stride` latents down
    /// and across, from the first, each at most `tile` a side; spread
    /// ([`spread`]), full tiles over each side.
    pub fn tiles(&self, height: u32, width: u32) -> Vec<Vec<Tile>> {
        let rows = self.pieces(height);
        let cols = self.pieces(width);
        rows.iter()
            .map(|r| {
                cols.iter()
                    .map(|c| Tile {
                        top: r.at,
                        left: c.at,
                        height: r.extent,
                        width: c.extent,
                        blend_top: r.blend,
                        blend_left: c.blend,
                        keep_height: r.keep,
                        keep_width: c.keep,
                    })
                    .collect()
            })
            .collect()
    }

    /// One side's tiles over `length` latents.
    fn pieces(&self, length: u32) -> Vec<Piece> {
        let sc = self.scale;
        if self.min_overlap == 0 {
            let step = self.stride.max(1) as usize;
            return (0..length)
                .step_by(step)
                .map(|at| {
                    let extent = self.tile.min(length - at);
                    Piece {
                        at,
                        extent,
                        blend: if at == 0 { 0 } else { self.blend },
                        keep: (self.stride * sc).min(extent * sc),
                    }
                })
                .collect();
        }
        let (starts, overlaps) = spread(length, self.tile, self.min_overlap);
        let extent = self.tile.min(length);
        (starts.iter().enumerate())
            .map(|(i, &at)| Piece {
                at,
                extent,
                blend: if i == 0 { 0 } else { overlaps[i - 1] * sc },
                keep: (extent - overlaps.get(i).copied().unwrap_or(0)) * sc,
            })
            .collect()
    }
}

/// A tile's decoded pixels: `frames` frames of `height x width`, `colours`
/// values a pixel, frame-major then row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Pixels {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub colours: usize,
    pub values: Vec<f32>,
}

impl Pixels {
    /// Its RGB8, as the host makes a decode's pixels into frames
    /// (`frames.from-channel`): `[-1, 1]` to `[0, 255]`, clamped, rounded.
    pub fn rgb8(&self) -> Vec<u8> {
        (self.values.iter())
            .map(|v| (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    /// Lets go of the first frame.
    pub fn drop_first(&mut self) {
        self.values.drain(..self.height * self.width * self.colours);
        self.frames -= 1;
    }

    /// Lays `run`'s first `most` frames from frame `at` on, as far as this goes.
    pub fn lay(&mut self, run: &Pixels, at: usize, most: usize) {
        let size = self.height * self.width * self.colours;
        let n = run.frames.min(most).min(self.frames.saturating_sub(at));
        self.values[at * size..(at + n) * size].copy_from_slice(&run.values[..n * size]);
    }

    /// Its last `rows` rows of every frame (all where it holds fewer): what
    /// the row of tiles below it blends from.
    #[must_use]
    pub fn last_rows(&self, rows: usize) -> Pixels {
        let rows = rows.min(self.height);
        let line = self.width * self.colours;
        let mut values = Vec::with_capacity(self.frames * rows * line);
        for frame in 0..self.frames {
            let from = self.at(frame, self.height - rows, 0);
            values.extend_from_slice(&self.values[from..from + rows * line]);
        }
        Pixels {
            height: rows,
            values,
            ..*self
        }
    }

    fn at(&self, frame: usize, y: usize, x: usize) -> usize {
        ((frame * self.height + y) * self.width + x) * self.colours
    }
}

/// `b`'s first rows blended from `a`'s last, as the release's `blend_v`:
/// over `extent` rows (no more than either holds), row `y` of `b` is
/// `a[-extent + y] * (1 - y / extent) + b[y] * (y / extent)`.
fn blend_down(a: &Pixels, b: &mut Pixels, extent: usize) {
    let extent = extent.min(a.height).min(b.height);
    let width = (a.width.min(b.width)) * b.colours;
    for frame in 0..b.frames {
        for y in 0..extent {
            let r = y as f64 / extent as f64;
            let (wa, wb) = ((1.0 - r) as f32, r as f32);
            let from = a.at(frame, a.height - extent + y, 0);
            let to = b.at(frame, y, 0);
            for k in 0..width {
                b.values[to + k] = a.values[from + k] * wa + b.values[to + k] * wb;
            }
        }
    }
}

/// `b`'s first columns blended from `a`'s last, as the release's
/// `blend_h`: over `extent` columns, column `x` of `b` is
/// `a[:, -extent + x] * (1 - x / extent) + b[:, x] * (x / extent)`.
fn blend_across(a: &Pixels, b: &mut Pixels, extent: usize) {
    let extent = extent.min(a.width).min(b.width);
    let colours = b.colours;
    for frame in 0..b.frames {
        for y in 0..a.height.min(b.height) {
            for x in 0..extent {
                let r = x as f64 / extent as f64;
                let (wa, wb) = ((1.0 - r) as f32, r as f32);
                let from = a.at(frame, y, a.width - extent + x);
                let to = b.at(frame, y, x);
                for k in 0..colours {
                    b.values[to + k] = a.values[from + k] * wa + b.values[to + k] * wb;
                }
            }
        }
    }
}

/// The picture a tiled decode makes, a row of tiles at a time: each tile
/// of `row` blended into the one above it (`above`) and then the one left
/// of it over the tile's own blends, as the release blends them in order,
/// and the first rows and columns of it the tile keeps (fewer at the far
/// edges) written into `into` (`frames x height x width x colours`,
/// row-major) at the tile's place. A strided tiling blends each tile with
/// its neighbours as blended (AutoencoderKL's `blend_v`, `blend_h` write
/// into the tile), a spread one with its neighbours as made (P-Image's
/// `_blend` makes a new tile and `_stitch_tiles` reads the made ones).
/// Returns the row its next row blends from.
pub fn blend_row(
    tiling: &Tiling,
    tiles: &[Tile],
    above: Option<&[Pixels]>,
    row: Vec<Pixels>,
    into: &mut Pixels,
) -> Vec<Pixels> {
    let (height, width) = (into.height, into.width);
    blend_row_into(tiling, tiles, above, row, (height, width), |tile, kept| {
        for frame in 0..into.frames.min(tile.frames) {
            for y in 0..kept.rows {
                let from = tile.at(frame, y, 0);
                let to = into.at(frame, kept.top + y, kept.left);
                let n = kept.cols * into.colours;
                into.values[to..to + n].copy_from_slice(&tile.values[from..from + n]);
            }
        }
    })
}

/// What of a blended tile a picture keeps: its first `rows` and `cols`,
/// at pixel `top`, `left` of the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kept {
    pub top: usize,
    pub left: usize,
    pub rows: usize,
    pub cols: usize,
}

/// [`blend_row`], each blended tile handed to `keep` with what of it a
/// picture of `height x width` pixels keeps, in place of a picture written.
pub fn blend_row_into(
    tiling: &Tiling,
    tiles: &[Tile],
    above: Option<&[Pixels]>,
    mut row: Vec<Pixels>,
    (height, width): (usize, usize),
    mut keep: impl FnMut(&Pixels, Kept),
) -> Vec<Pixels> {
    let made = (tiling.min_overlap > 0).then(|| row.clone());
    for j in 0..row.len() {
        let place = tiles[j];
        let (left, rest) = row.split_at_mut(j);
        let tile = &mut rest[0];
        if let Some(above) = above {
            blend_down(&above[j], tile, place.blend_top as usize);
        }
        if j > 0 {
            let neighbour = made.as_ref().map_or(&left[j - 1], |made| &made[j - 1]);
            blend_across(neighbour, tile, place.blend_left as usize);
        }
        let (top, at_left) = (
            (place.top * tiling.scale) as usize,
            (place.left * tiling.scale) as usize,
        );
        let rows = (place.keep_height as usize)
            .min(tile.height)
            .min(height - top);
        let cols = (place.keep_width as usize)
            .min(tile.width)
            .min(width - at_left);
        keep(
            tile,
            Kept {
                top,
                left: at_left,
                rows,
                cols,
            },
        );
    }
    made.unwrap_or(row)
}

/// A clip's decode a run of latent frames at a time, as its release's
/// frame-wise decode reads a clip (`latent.decode_clip_tile`): past
/// `latents` latent frames, a run of `latents + 1` every `stride`, each
/// decoded alone as a clip of its own (its causal start its own first
/// latent frame), its first frame dropped past the first run, then blended
/// over `blend` frames into the run before it as blended and cut to its
/// stride's frames (the first run one more), the clip cut to its frames.
/// Its runs are the release's at every size: the frame it drops and the
/// frames it blends are counted from them. A frame of `period` pixel frames
/// a latent frame past the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipTiling {
    /// The latent frames a clip is read whole within; a run reads one more.
    pub latents: u32,
    /// The latent frames from one run's first to the next's.
    pub stride: u32,
    /// The pixel frames a run is blended over into the one before it.
    pub blend: u32,
    /// The pixel frames a latent frame past the first makes.
    pub period: u32,
}

impl ClipTiling {
    /// The frame-wise decodes `meta` states (`latent.decode_clip_tile`, one
    /// or a list of them, each `latents`, `stride`, `blend` in pixel
    /// frames), in its order, at `period` pixel frames a latent frame;
    /// none where it states none.
    pub fn stated(meta: &Value, period: u32) -> Result<Vec<ClipTiling>, String> {
        let Some(stated) = meta.get("latent").and_then(|l| l.get("decode_clip_tile")) else {
            return Ok(Vec::new());
        };
        let each: Vec<&Value> = match stated {
            Value::Array(list) => list.iter().collect(),
            one => vec![one],
        };
        each.into_iter()
            .map(|tile| Self::one(tile, period))
            .collect()
    }

    fn one(tile: &Value, period: u32) -> Result<ClipTiling, String> {
        let field = |name: &str| -> Result<u32, String> {
            tile.get(name)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    format!("`latent.decode_clip_tile.{name}` is no positive count: {tile}")
                })
        };
        let (latents, stride, blend) = (field("latents")?, field("stride")?, field("blend")?);
        let period = period.max(1);
        if stride > latents || blend > latents * period {
            return Err(format!(
                "`latent.decode_clip_tile` states runs of {latents} latent frames {stride} \
                 apart, blended over {blend} frames: past the run"
            ));
        }
        Ok(ClipTiling {
            latents,
            stride,
            blend,
            period,
        })
    }

    /// The first of `stated` whose widest run one fire seating `seat`
    /// latent rows decodes, `per` latent rows a latent frame of it (a
    /// tile's, or a frame's where none tiles it): the loaded rows choose,
    /// not the clip; the last where none is seated (its refusal names it).
    #[must_use]
    pub fn first_seated(stated: &[ClipTiling], seat: Option<u32>, per: u32) -> Option<ClipTiling> {
        let seats = |runs: &ClipTiling| {
            seat.is_none_or(|most| (runs.latents + 1).saturating_mul(per) <= most)
        };
        stated
            .iter()
            .find(|runs| seats(runs))
            .or(stated.last())
            .copied()
    }

    /// The runs a clip of `frames` latent frames is decoded in, each its
    /// first latent frame and its latent frames, in the release's order:
    /// the clip whole where it is `latents` or fewer.
    #[must_use]
    pub fn runs(&self, frames: u32) -> Vec<(u32, u32)> {
        if frames <= self.latents {
            return vec![(0, frames)];
        }
        (0..frames)
            .step_by(self.stride.max(1) as usize)
            .map(|at| (at, (self.latents + 1).min(frames - at)))
            .collect()
    }
}

/// A clip's decode in chunks, as a release whose encoder reads `frames`
/// pixel frames a chunk and drops the last `dropped` latent frames of each
/// decodes it (`latent.decode_clip_chunks`): a run of `chunk + overlap`
/// latent frames every `chunk` (the clip's last repeated past its end),
/// each decoded alone and its first `pre_pad` frames dropped (the
/// decoder's own trim); of what a run makes, its first chunk's frames are
/// the clip's, its first `blend` blended from the frames the run before
/// it made past its chunk; and past its chunk, `pre_pad` more dropped, the
/// rest blends into the next run, or ends the clip after the last. A
/// temporal compression of `period` pixel frames a latent frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipChunks {
    /// The latent frames from one run's first to the next's.
    pub chunk: u32,
    /// The latent frames a run reads past its chunk.
    pub overlap: u32,
    /// The latent frames the encoder drops from each chunk.
    pub dropped: u32,
    /// The pixel frames a chunk's decode makes before its first.
    pub pre_pad: u32,
    /// The pixel frames a run is blended over from the one before it.
    pub blend: u32,
    /// The pixel frames a latent frame makes.
    pub period: u32,
}

impl ClipChunks {
    /// The chunked decode `meta` states (`latent.decode_clip_chunks`: the
    /// pixel `frames` its encoder reads a chunk, the latent frames it
    /// drops of each, `dropped`), at `period` pixel frames a latent frame:
    /// the geometry its release derives from them. None where it states
    /// none.
    pub fn stated(meta: &Value, period: u32) -> Result<Option<ClipChunks>, String> {
        let Some(stated) = meta.get("latent").and_then(|l| l.get("decode_clip_chunks")) else {
            return Ok(None);
        };
        let field = |name: &str| -> Result<u32, String> {
            stated
                .get(name)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("`latent.decode_clip_chunks.{name}` is no count: {stated}"))
        };
        let (frames, dropped) = (field("frames")?, field("dropped")?);
        let period = period.max(1);
        let chunk = frames.div_ceil(period);
        if frames == 0 || dropped >= chunk {
            return Err(format!(
                "`latent.decode_clip_chunks` states chunks of {frames} frames, {dropped} of \
                 their {chunk} latent frames dropped: no chunk past what it drops"
            ));
        }
        let pre_pad = (period - frames % period) % period;
        let overlap = (chunk - dropped % chunk) % chunk;
        Ok(Some(ClipChunks {
            chunk,
            overlap,
            dropped,
            pre_pad,
            blend: (overlap * period).saturating_sub(pre_pad),
            period,
        }))
    }

    /// The runs a clip of `frames` latent frames is decoded in, each its
    /// first latent frame and the latent frames it reads (past the clip,
    /// its last repeated), in the release's order: the clip and what it
    /// drops held out to whole chunks, a run a chunk past the first, at
    /// least one.
    #[must_use]
    pub fn runs(&self, frames: u32) -> Vec<(u32, u32)> {
        let tokens = frames + self.dropped;
        let n = (tokens.div_ceil(self.chunk) - u32::from(self.dropped > 0)).max(1);
        (0..n)
            .map(|i| (i * self.chunk, self.chunk + self.overlap))
            .collect()
    }

    /// The pixel frames a run's decode reads out: all it makes.
    #[must_use]
    pub fn run_frames(&self) -> u32 {
        ((self.chunk + self.overlap) * self.period).saturating_sub(self.pre_pad)
    }
}

/// How a clip its release reads a run at a time is decoded: frame-wise
/// ([`ClipTiling`]) or in chunks ([`ClipChunks`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipRuns {
    Framewise(ClipTiling),
    Chunked(ClipChunks),
}

impl ClipRuns {
    /// The runs a clip of `frames` latent frames is decoded in, each its
    /// first latent frame and its latent frames.
    #[must_use]
    pub fn runs(&self, frames: u32) -> Vec<(u32, u32)> {
        match self {
            ClipRuns::Framewise(runs) => runs.runs(frames),
            ClipRuns::Chunked(chunks) => chunks.runs(frames),
        }
    }

    /// Whether a clip of `frames` latent frames is read a run at a time:
    /// a chunked one always (what a run makes is cut as its release cuts
    /// it), a frame-wise one past one run.
    #[must_use]
    pub fn by_runs(&self, frames: u32) -> bool {
        match self {
            ClipRuns::Framewise(runs) => runs.runs(frames).len() > 1,
            ClipRuns::Chunked(_) => true,
        }
    }
}

/// A clip's frames made a run at a time, as its runs' release stitches
/// them ([`ClipRuns`]), each run handed on as it is decoded, a region of
/// it at a time (a tile's kept part, or the whole frame), its finished
/// frames written as 8 bits and of the run only what the next run blends
/// from kept. Frame-wise ([`ClipTiling`]): every run past the first
/// without its first frame, blended over `blend` frames from the run
/// before it as blended (the release's `blend_t` writes into its run, so
/// its last `blend` frames are kept), and cut to its stride's frames (the
/// first run one more). In chunks ([`ClipChunks`]): each run's first
/// chunk's frames, the first `blend` of them blended from what the run
/// before made past its chunk (kept as made, `pre_pad` frames dropped
/// there), the last run's past its chunk after them. The clip cut to its
/// frames. A value is rounded to 8 bits once, after its blend, as
/// [`Pixels::rgb8`] rounds it.
#[derive(Debug, Clone)]
pub struct Stitcher {
    runs: ClipRuns,
    frames: usize,
    plane: usize,
    line: usize,
    clip: Vec<u8>,
    tail: Vec<f32>,
    tail_frames: usize,
    next: Vec<f32>,
    next_frames: usize,
    /// The clip's frame the run's first kept frame is.
    at: usize,
    /// The runs handed on before this one.
    run: usize,
    /// The frames this run's decode made.
    made: usize,
}

impl Stitcher {
    /// A clip of `frames` frames of `height x width`, `colours` values a
    /// pixel, stitched by `runs`.
    #[must_use]
    pub fn new(
        runs: ClipRuns,
        frames: usize,
        (height, width, colours): (usize, usize, usize),
    ) -> Stitcher {
        let plane = height * width * colours;
        Stitcher {
            runs,
            frames,
            plane,
            line: width * colours,
            clip: vec![0; frames * plane],
            tail: Vec::new(),
            tail_frames: 0,
            next: Vec::new(),
            next_frames: 0,
            at: 0,
            run: 0,
            made: 0,
        }
    }

    /// Of this run, as its kind reads it ([`Own`]).
    fn own(&self) -> Own {
        match self.runs {
            ClipRuns::Framewise(runs) => {
                let skip = usize::from(self.run > 0);
                let frames = self.made.saturating_sub(skip);
                let keep = (runs.stride * runs.period) as usize + usize::from(self.run == 0);
                let blend = (runs.blend as usize).min(frames);
                Own {
                    skip,
                    frames,
                    keep: keep.min(frames),
                    blend,
                    next: frames - blend,
                }
            }
            ClipRuns::Chunked(chunks) => {
                let head = (chunks.chunk * chunks.period).saturating_sub(chunks.pre_pad) as usize;
                let head = head.min(self.made);
                let past = if chunks.dropped > 0 {
                    (chunks.chunk * chunks.period) as usize
                } else {
                    self.made
                };
                Own {
                    skip: 0,
                    frames: self.made,
                    keep: head,
                    blend: (chunks.blend as usize).min(head),
                    next: past.min(self.made),
                }
            }
        }
    }

    /// The next run, of `made` frames as its decode makes them.
    pub fn begin(&mut self, made: usize) {
        self.made = made;
        let own = self.own();
        self.next_frames = own.frames - own.next;
        self.next = vec![0.0; self.next_frames * self.plane];
    }

    /// A region of the run: of `made` (its frames the run's), the first
    /// `kept.rows` and `kept.cols`, at `kept.top`, `kept.left` of the
    /// frame.
    pub fn put(&mut self, made: &Pixels, kept: Kept) {
        let Own {
            skip,
            frames,
            keep,
            blend,
            next,
        } = self.own();
        let extent = blend.min(self.tail_frames);
        let n = kept.cols * made.colours;
        let mut line = vec![0.0f32; n];
        for g in 0..frames.min(made.frames.saturating_sub(skip)) {
            let weights = (g < extent).then(|| {
                let r = g as f64 / extent as f64;
                ((1.0 - r) as f32, r as f32)
            });
            let tail_at = (self.tail_frames + g).checked_sub(extent);
            let next_at = g.checked_sub(next);
            let clip_at = (g < keep && self.at + g < self.frames).then_some(self.at + g);
            if clip_at.is_none() && next_at.is_none() {
                continue;
            }
            for y in 0..kept.rows {
                let from = made.at(g + skip, y, 0);
                line.copy_from_slice(&made.values[from..from + n]);
                let to = (kept.top + y) * self.line + kept.left * made.colours;
                if let (Some((wa, wb)), Some(t)) = (weights, tail_at) {
                    let tail = &self.tail[t * self.plane + to..t * self.plane + to + n];
                    for (v, a) in line.iter_mut().zip(tail) {
                        *v = a * wa + *v * wb;
                    }
                }
                if let Some(f) = clip_at {
                    let into = &mut self.clip[f * self.plane + to..f * self.plane + to + n];
                    for (b, v) in into.iter_mut().zip(&line) {
                        *b = (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                if let Some(t) = next_at {
                    self.next[t * self.plane + to..t * self.plane + to + n].copy_from_slice(&line);
                }
            }
        }
    }

    /// The run handed on whole.
    pub fn end(&mut self) {
        self.at += self.own().keep;
        self.tail = std::mem::take(&mut self.next);
        self.tail_frames = self.next_frames;
        self.run += 1;
    }

    /// The clip's frames as 8 bits, `frames x height x width x colours`:
    /// as many as its runs made, its frames at most.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        // What the last chunked run made past its chunk ends the clip.
        if matches!(self.runs, ClipRuns::Chunked(_)) {
            let plane = self.plane;
            for f in 0..self.tail_frames.min(self.frames.saturating_sub(self.at)) {
                let from = &self.tail[f * plane..(f + 1) * plane];
                let at = (self.at + f) * plane;
                for (b, v) in self.clip[at..at + plane].iter_mut().zip(from) {
                    *b = (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            self.at += self.tail_frames;
        }
        self.clip.truncate(self.at.min(self.frames) * self.plane);
        self.clip
    }
}

/// Of a run, as its kind reads it: its first frame of its own (past the
/// first frame-wise run, the frame its decode makes before it dropped),
/// its own frames, those of them the clip keeps, those it blends over from
/// the run before at most, and its first the next run blends from.
#[derive(Debug, Clone, Copy)]
struct Own {
    skip: usize,
    frames: usize,
    keep: usize,
    blend: usize,
    next: usize,
}

/// Blends `run`'s first `over` frames over the last of the run `before` it, as
/// a release's `blend_t`: from the one to the other, frame by frame.
pub fn blend_on(before: &Pixels, run: &mut Pixels, over: usize) {
    let over = over.min(before.frames).min(run.frames);
    let size = run.height * run.width * run.colours;
    for frame in 0..over {
        let share = frame as f32 / over as f32;
        let from = (before.frames - over + frame) * size;
        for (i, value) in run.values[frame * size..(frame + 1) * size]
            .iter_mut()
            .enumerate()
        {
            *value = before.values[from + i] * (1.0 - share) + *value * share;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_run_is_laid_over_the_one_before_it() {
        let run = |values: &[f32]| super::Pixels {
            frames: values.len(),
            height: 1,
            width: 1,
            colours: 1,
            values: values.to_vec(),
        };
        let (before, mut next) = (run(&[0.0, 0.0, 4.0, 4.0]), run(&[9.0, 0.0, 0.0, 0.0]));
        next.drop_first();
        super::blend_on(&before, &mut next, 2);
        assert_eq!(next.values, [4.0, 2.0, 0.0]);
        let mut out = run(&[1.0; 4]);
        out.lay(&next, 2, 3);
        assert_eq!(out.values, [1.0, 1.0, 4.0, 2.0]);
    }

    use serde_json::json;

    use super::*;

    /// The clip of `frames` pixel frames `chunks` stitches its runs into,
    /// every run held whole in f32 at once (what [`Stitcher`] makes a run
    /// at a time is checked against it): each run's first
    /// chunk's frames, the first `blend` of them blended from what the run
    /// before made past its chunk (`pre_pad` frames dropped there, as at
    /// its start), the last run's past its chunk after them; cut to
    /// `frames`.
    fn stitch_chunks(chunks: &ClipChunks, runs: Vec<Pixels>, frames: usize) -> Pixels {
        let Some((height, width, colours)) = runs.first().map(|r| (r.height, r.width, r.colours))
        else {
            return Pixels {
                frames: 0,
                height: 0,
                width: 0,
                colours: 0,
                values: Vec::new(),
            };
        };
        let plane = height * width * colours;
        let head = (chunks.chunk * chunks.period).saturating_sub(chunks.pre_pad) as usize;
        let past = (chunks.chunk * chunks.period) as usize;
        let mut values = Vec::with_capacity(plane * frames);
        let mut before: Option<Vec<f32>> = None;
        for run in runs {
            let made = run.values.len() / plane.max(1);
            let mut first = run.values[..plane * head.min(made)].to_vec();
            if let Some(tail) = &before {
                let extent = (chunks.blend as usize)
                    .min(tail.len() / plane.max(1))
                    .min(head.min(made));
                let from = tail.len() / plane.max(1) - extent;
                for x in 0..extent {
                    let r = x as f64 / extent as f64;
                    let (wa, wb) = ((1.0 - r) as f32, r as f32);
                    for k in 0..plane {
                        let at = x * plane + k;
                        first[at] = tail[(from + x) * plane + k] * wa + first[at] * wb;
                    }
                }
            }
            values.extend_from_slice(&first);
            before = (chunks.dropped > 0).then(|| run.values[plane * past.min(made)..].to_vec());
        }
        if let Some(tail) = before {
            values.extend_from_slice(&tail);
        }
        values.truncate(plane * frames);
        Pixels {
            frames: values.len() / plane.max(1),
            height,
            width,
            colours,
            values,
        }
    }

    /// The clip of `frames` pixel frames `runs_of` stitches its runs into,
    /// every run held whole in f32 at once: every run past the first
    /// without its first frame, blended over `blend` frames from the run
    /// before it as blended, cut to its stride's frames (the first run one
    /// more), the clip cut to `frames`. What [`Stitcher`] makes a run at a
    /// time is checked against it.
    fn stitch(runs_of: &ClipTiling, runs: Vec<Pixels>, frames: usize) -> Pixels {
        let mut runs = runs.into_iter();
        let Some(first) = runs.next() else {
            return Pixels {
                frames: 0,
                height: 0,
                width: 0,
                colours: 0,
                values: Vec::new(),
            };
        };
        let (height, width, colours) = (first.height, first.width, first.colours);
        let plane = height * width * colours;
        let keep = (runs_of.stride * runs_of.period) as usize;
        let mut values = first.values[..plane * first.frames.min(keep + 1)].to_vec();
        let mut before = first;
        for run in runs {
            let mut run = Pixels {
                frames: run.frames.saturating_sub(1),
                values: run.values[plane.min(run.values.len())..].to_vec(),
                ..run
            };
            let extent = (runs_of.blend as usize).min(before.frames).min(run.frames);
            for x in 0..extent {
                let r = x as f64 / extent as f64;
                let (wa, wb) = ((1.0 - r) as f32, r as f32);
                let from = (before.frames - extent + x) * plane;
                let to = x * plane;
                for k in 0..plane {
                    run.values[to + k] = before.values[from + k] * wa + run.values[to + k] * wb;
                }
            }
            values.extend_from_slice(&run.values[..plane * run.frames.min(keep)]);
            before = run;
        }
        values.truncate(plane * frames);
        Pixels {
            frames: values.len() / plane.max(1),
            height,
            width,
            colours,
            values,
        }
    }

    /// MiniMax H3's chunked decode as its release reads it (diffusers
    /// autoencoder_kl_minimax_h3.py:604-610 the geometry of `clip_length`
    /// 17 and `token_drop` 3, :804-853 `_decode`): runs of 7 latent frames
    /// every 5, each run's frames past its pre-pad of 3 its first 17 the
    /// clip's, then 3 dropped and the last 5 blended into the next run's
    /// first. Each frame here is its run's first latent frame times 1000
    /// plus the frame's index in what the run's decode made before its
    /// pre-pad was dropped; the frames are the release's `_decode` run over
    /// the same.
    #[test]
    fn a_clip_is_decoded_in_chunks_as_its_release_reads_it() {
        let meta = json!({"latent": {"decode_clip_chunks": {"frames": 17, "dropped": 3}}});
        let h3 = ClipChunks::stated(&meta, 4).unwrap().unwrap();
        assert_eq!(
            (h3.chunk, h3.overlap, h3.pre_pad, h3.blend, h3.run_frames()),
            (5, 2, 3, 5, 25)
        );
        assert_eq!(h3.runs(2), [(0, 7)], "a clip under one chunk is one run");
        assert_eq!(h3.runs(7), [(0, 7)]);
        assert_eq!(h3.runs(12), [(0, 7), (5, 7)]);
        assert_eq!(h3.runs(17), [(0, 7), (5, 7), (10, 7)]);
        let decoded = |latents: u32| {
            let made: Vec<Pixels> = (h3.runs(latents).iter())
                .map(|&(start, _)| Pixels {
                    frames: 25,
                    height: 1,
                    width: 1,
                    colours: 1,
                    values: (0..25).map(|t| (1000 * start + t + 3) as f32).collect(),
                })
                .collect();
            let frames = 5 + (latents as usize - 2) / 5 * 17;
            stitch_chunks(&h3, made, frames).values
        };
        let own: Vec<f32> = (3..20).chain(23..28).map(|v| v as f32).collect();
        assert_eq!(decoded(7), own, "one run keeps its 17 and its last 5");
        let twelve = decoded(12);
        assert_eq!(twelve.len(), 39);
        assert_eq!(twelve[..17], own[..17]);
        let blended = [23.0, 1020.0, 2017.0, 3014.0, 4011.0];
        for (got, want) in twelve[17..22].iter().zip(blended) {
            assert!((got - want).abs() < 1e-3, "{got} against {want}");
        }
        let second: Vec<f32> = (5008..5020).chain(5023..5028).map(|v| v as f32).collect();
        assert_eq!(twelve[22..], second[..]);
        let seventeen = decoded(17);
        assert_eq!(seventeen.len(), 56);
        let blended = [5023.0, 6020.0, 7017.0, 8014.0, 9011.0];
        for (got, want) in seventeen[34..39].iter().zip(blended) {
            assert!((got - want).abs() < 1e-3, "{got} against {want}");
        }
        assert_eq!(seventeen[39], 10008.0);
        assert_eq!(seventeen[55], 10027.0);
        assert!(
            ClipChunks::stated(&json!({"latent": {}}), 4)
                .unwrap()
                .is_none()
        );
        let past = json!({"latent": {"decode_clip_chunks": {"frames": 17, "dropped": 5}}});
        assert!(ClipChunks::stated(&past, 4).is_err());
    }

    /// HunyuanVideo's temporal tiled decode as its maker's code reads it
    /// (hyvideo/vae/autoencoder_kl_causal_3d.py:500-527, sample_tsize 64):
    /// 33 latent frames (129 pixel frames) in runs of 17, 12 apart, each
    /// past the first without its first frame and blended over 16 into the
    /// one before. Each pixel here is its run's index plus its frame's
    /// within it, so a frame of the clip shows which runs made it and with
    /// what weights.
    #[test]
    fn a_clip_is_decoded_a_run_at_a_time_as_its_release_reads_it() {
        let meta =
            json!({"latent": {"decode_clip_tile": {"latents": 16, "stride": 12, "blend": 16}}});
        let hv = ClipTiling::stated(&meta, 4).unwrap()[0];
        assert_eq!(hv.runs(16), [(0, 16)], "16 latent frames are read whole");
        let runs = hv.runs(33);
        assert_eq!(runs, [(0, 17), (12, 17), (24, 9)], "the last run is short");
        let made: Vec<Pixels> = (runs.iter().enumerate())
            .map(|(i, &(_, n))| {
                let frames = ((n - 1) * 4 + 1) as usize;
                Pixels {
                    frames,
                    height: 1,
                    width: 1,
                    colours: 1,
                    values: (0..frames).map(|f| (100 * i + f) as f32).collect(),
                }
            })
            .collect();
        let clip = stitch(&hv, made, 129);
        assert_eq!(clip.frames, 129);
        // The first run's 49 frames as made.
        assert_eq!(
            clip.values[..49],
            (0..49).map(|f| f as f32).collect::<Vec<_>>()[..]
        );
        // The second's first 16 (its frames 1-16, its first dropped) are
        // blended from the first's last 16 (49-64) at 0, 1/16, ..., 15/16.
        let blend = |a: f32, b: f32, x: f32| a * (1.0 - x / 16.0) + b * (x / 16.0);
        for x in 0..16 {
            let want = blend(49.0 + x as f32, 101.0 + x as f32, x as f32);
            assert!(
                (clip.values[49 + x] - want).abs() < 1e-4,
                "frame {}",
                49 + x
            );
        }
        // Past the blend, the second run as made, to its 48 frames.
        assert_eq!(clip.values[65], 117.0);
        assert_eq!(clip.values[96], 148.0);
        // The third, 9 latent frames (32 kept), blends from the second's
        // last frames as made, which its blend did not reach.
        assert!((clip.values[97] - 149.0).abs() < 1e-4);
        assert!((clip.values[128] - 232.0).abs() < 1e-4);
        let flat = |n: usize, v: f32| Pixels {
            frames: n,
            height: 1,
            width: 1,
            colours: 1,
            values: vec![v; n],
        };
        // A last run of one latent frame keeps none of it, its one frame
        // the one it drops: 25 latent frames are 97 pixel frames.
        assert_eq!(hv.runs(25), [(0, 17), (12, 13), (24, 1)]);
        let made: Vec<Pixels> = (hv.runs(25).iter())
            .map(|&(_, n)| flat(((n - 1) * 4 + 1) as usize, 0.0))
            .collect();
        assert_eq!(stitch(&hv, made, 97).frames, 97);
        // At its diffusers port's numbers (runs of 5, 3 apart, blended
        // over 4), the shortest clip it tiles, five latent frames: a run of
        // two after the first, its four frames all blended.
        let port = json!({"latent": {"decode_clip_tile": {"latents": 4, "stride": 3, "blend": 4}}});
        let port = ClipTiling::stated(&port, 4).unwrap()[0];
        assert_eq!(port.runs(5), [(0, 5), (3, 2)]);
        let short = stitch(&port, vec![flat(17, 0.0), flat(5, 1.0)], 17);
        assert_eq!(short.frames, 17);
        assert_eq!(short.values[13..], [0.0, 0.25, 0.5, 0.75]);
        assert!(
            ClipTiling::stated(&json!({"latent": {}}), 4)
                .unwrap()
                .is_empty()
        );
        let past = json!({"latent": {"decode_clip_tile": {"latents": 4, "stride": 5, "blend": 4}}});
        assert!(ClipTiling::stated(&past, 4).is_err());
    }

    /// A run's values, each a value of its own in [-1.1, 1.1] (a seeded
    /// sequence, past [-1, 1] so a frame's clamp is met), `frames` frames of
    /// `height x width x 3`.
    fn noisy(frames: usize, (height, width): (usize, usize), seed: u64) -> Pixels {
        let mut at = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let values = (0..frames * height * width * 3)
            .map(|_| {
                at = at
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((at >> 40) as f32 / (1u64 << 24) as f32) * 2.2 - 1.1
            })
            .collect();
        Pixels {
            frames,
            height,
            width,
            colours: 3,
            values,
        }
    }

    /// A run at a time, a region of it at a time, the stitched clip's
    /// bytes are those of the clip stitched from every run held whole:
    /// HunyuanVideo's maker's runs over 33 and 25 latent frames (a short
    /// last run, and one of a single latent frame), its port's over 5 and 9,
    /// MiniMax H3's chunks over 2, 7, 12 and 17; each frame handed on in
    /// four regions of unequal sides.
    #[test]
    fn a_clip_stitched_a_run_at_a_time_is_the_clip_stitched_whole() {
        let framewise = |latents: u32, stride: u32, blend: u32| {
            let meta = json!({"latent": {"decode_clip_tile":
                {"latents": latents, "stride": stride, "blend": blend}}});
            ClipTiling::stated(&meta, 4).unwrap()[0]
        };
        let (maker, port) = (framewise(16, 12, 16), framewise(4, 3, 4));
        let h3 = ClipChunks::stated(
            &json!({"latent": {"decode_clip_chunks": {"frames": 17, "dropped": 3}}}),
            4,
        )
        .unwrap()
        .unwrap();
        let (height, width) = (5, 7);
        let mut cases: Vec<(ClipRuns, u32)> = [(maker, 33), (maker, 25), (port, 5), (port, 9)]
            .map(|(runs, latents)| (ClipRuns::Framewise(runs), latents))
            .to_vec();
        cases.extend([2, 7, 12, 17].map(|latents| (ClipRuns::Chunked(h3), latents)));
        for (runs, latents) in cases {
            let made: Vec<Pixels> = (runs.runs(latents).iter().enumerate())
                .map(|(i, &(_, n))| {
                    let frames = match runs {
                        ClipRuns::Framewise(_) => (n - 1) * 4 + 1,
                        ClipRuns::Chunked(chunks) => chunks.run_frames(),
                    };
                    noisy(frames as usize, (height, width), i as u64)
                })
                .collect();
            let (frames, whole) = match runs {
                ClipRuns::Framewise(runs) => {
                    let frames = ((latents - 1) * 4 + 1) as usize;
                    (frames, stitch(&runs, made.clone(), frames).rgb8())
                }
                ClipRuns::Chunked(chunks) => {
                    let frames = 5 + (latents as usize - 2) / 5 * 17;
                    (frames, stitch_chunks(&chunks, made.clone(), frames).rgb8())
                }
            };
            let mut stitched = Stitcher::new(runs, frames, (height, width, 3));
            for run in &made {
                stitched.begin(run.frames);
                for (top, rows) in [(0, 2), (2, 3)] {
                    for (left, cols) in [(0, 4), (4, 3)] {
                        let mut region = Pixels {
                            height: rows,
                            width: cols,
                            values: Vec::new(),
                            ..*run
                        };
                        for f in 0..run.frames {
                            for y in 0..rows {
                                let from = run.at(f, top + y, left);
                                region
                                    .values
                                    .extend_from_slice(&run.values[from..from + cols * 3]);
                            }
                        }
                        let kept = Kept {
                            top,
                            left,
                            rows,
                            cols,
                        };
                        stitched.put(&region, kept);
                    }
                }
                stitched.end();
            }
            let bytes = stitched.finish();
            assert_eq!(bytes.len(), whole.len(), "{runs:?} over {latents}");
            assert!(bytes == whole, "{runs:?} over {latents}: the bytes differ");
        }
    }

    /// A tile's last rows are what the row of tiles below it blends from,
    /// every frame of them.
    #[test]
    fn a_tile_keeps_its_last_rows_for_the_row_below() {
        let tile = noisy(3, (6, 4), 7);
        let last = tile.last_rows(2);
        assert_eq!((last.frames, last.height, last.width), (3, 2, 4));
        for f in 0..3 {
            for y in 0..2 {
                let (a, b) = (last.at(f, y, 0), tile.at(f, 4 + y, 0));
                assert_eq!(last.values[a..a + 12], tile.values[b..b + 12]);
            }
        }
        assert_eq!(tile.last_rows(9), tile);
    }

    /// The runs a load decodes by are the first stated whose widest run a
    /// fire of it seats, a tile of 32x32 latents a latent frame: the
    /// maker's 17 latent frames where 17,408 rows seat, else its port's 5,
    /// else (seated by neither) the last, which its refusal names.
    #[test]
    fn a_load_decodes_by_the_first_runs_it_seats() {
        let meta = json!({"latent": {"decode_clip_tile": [
            {"latents": 16, "stride": 12, "blend": 16},
            {"latents": 4, "stride": 3, "blend": 4},
        ]}});
        let stated = ClipTiling::stated(&meta, 4).unwrap();
        assert_eq!(stated.len(), 2);
        let (maker, port) = (stated[0], stated[1]);
        let tile = 32 * 32;
        assert_eq!(
            ClipTiling::first_seated(&stated, Some(17 * tile), tile),
            Some(maker)
        );
        assert_eq!(
            ClipTiling::first_seated(&stated, Some(17 * tile - 1), tile),
            Some(port)
        );
        assert_eq!(
            ClipTiling::first_seated(&stated, Some(3980), tile),
            Some(port)
        );
        assert_eq!(
            ClipTiling::first_seated(&stated, Some(4 * tile), tile),
            Some(port)
        );
        assert_eq!(ClipTiling::first_seated(&stated, None, tile), Some(maker));
        assert_eq!(ClipTiling::first_seated(&[], Some(3980), tile), None);
    }

    fn tiling(tile: u32, stride: u32, blend: u32, scale: u32) -> Tiling {
        Tiling::strided(tile, stride, blend, scale)
    }

    /// The release's tiles as its meta states them: Qwen-Image's VAE
    /// (256-pixel tiles 192 apart at 16 pixels a latent); where they fall
    /// over a latent, [`every_seated_tiling_covers_its_latent_and_blends_where_its_neighbour_ends`].
    #[test]
    fn a_latent_is_tiled_as_the_release_tiles_it() {
        let meta = json!({"latent": {"decode_tile": {"pixels": 256, "stride": 192, "blend": 64}}});
        let qwen = Tiling::stated(&meta, 16).unwrap().unwrap();
        assert_eq!(qwen, tiling(16, 12, 64, 16));
        // a meta stating none decodes untiled; one stating part of a latent
        // is refused
        assert_eq!(Tiling::stated(&json!({"latent": {}}), 16), Ok(None));
        let off = json!({"latent": {"decode_tile": {"pixels": 250, "stride": 192, "blend": 64}}});
        assert!(Tiling::stated(&off, 16).is_err());
        // its encode: the same tiles, blended over the 4 latents of its 64
        // pixels and cropped to 12 (autoencoder_kl_qwenimage21.py:1406-1407,
        // :1447)
        let meta = json!({"latent": {"encode_tile": {"pixels": 256, "stride": 192, "blend": 64}}});
        assert_eq!(Tiling::stated(&meta, 16), Ok(None));
        assert_eq!(Tiling::encoding(&meta, 16), Ok(Some(tiling(16, 12, 4, 1))));
    }

    /// A fire seating more than the release's tile reads the largest
    /// square it holds, overlapped by the release's quarter: Qwen-Image's
    /// 16-latent tiles 12 apart, in a fire of 3414 latents (the L40S's),
    /// are 58 a side and 44 apart, blended over 224 pixels, so a 2048-pixel
    /// picture's 128 latents are three tiles a side, not eleven; never
    /// wider than the latent, nor less than the release's; its encode's
    /// blend (in latents) scales alike.
    #[test]
    fn a_tile_is_the_largest_its_fire_seats() {
        let qwen = tiling(16, 12, 64, 16);
        let big = qwen.seated(3414, 128, 128);
        assert_eq!(big, tiling(58, 44, 224, 16));
        let tiles = big.tiles(128, 128);
        assert_eq!((tiles.len(), tiles[0].len()), (3, 3));
        assert_eq!(qwen.tiles(128, 128).len(), 11);
        assert_eq!(qwen.seated(100_000, 172, 96), tiling(172, 129, 688, 16));
        assert_eq!(qwen.seated(200, 128, 128), qwen);
        assert_eq!(
            tiling(16, 12, 4, 1).seated(3414, 128, 128),
            tiling(58, 44, 14, 1)
        );
        let kl = tiling(128, 96, 256, 8);
        assert_eq!(kl.seated(200 * 200, 256, 256), tiling(200, 150, 400, 8));
    }

    /// Every tiling a decode or encode of the released VAEs reads, seated
    /// in every fire that takes more than one piece, over sides from one
    /// latent to 300 (4,372 cases, the readers' count on 3b5a92356): a tile never past its seat (nor the release's), the
    /// tiles along each side cropping to their strides cover it exactly,
    /// each at the row the one before it ends, and each blend's first row
    /// is that same row, so no blend reads past or short of its
    /// neighbour's overlap.
    #[test]
    fn every_seated_tiling_covers_its_latent_and_blends_where_its_neighbour_ends() {
        let released = [
            (16, 12, 64, 16),
            (32, 24, 64, 8),
            (128, 96, 256, 8),
            (16, 12, 4, 1),
            (32, 24, 8, 1),
            (128, 96, 32, 1),
        ];
        let sides: Vec<u32> = (1..=69)
            .chain([90, 127, 128, 129, 150, 172, 200, 255, 256, 300])
            .collect();
        let mut cases = 0;
        for (t, s, b, sc) in released {
            let release = tiling(t, s, b, sc);
            let seats = [
                t * t,
                t * t + t,
                t * t * 17 / 10,
                3414,
                5000,
                10_000,
                20_000,
            ];
            for &h in &sides {
                for w in [h, h / 2, h + 1, 2 * h, h.saturating_sub(3)].map(|w| w.max(1)) {
                    for seat in seats {
                        if seat < t * t || h * w <= seat {
                            continue;
                        }
                        cases += 1;
                        let at = release.seated(seat, h, w);
                        let case = format!("{release:?} seated {seat} over {h}x{w}: {at:?}");
                        assert!(at.latents() <= seat.max(t * t), "{case}");
                        let tiles = at.tiles(h, w);
                        let along = [
                            (
                                h,
                                tiles
                                    .iter()
                                    .map(|row| (row[0].top, row[0].height))
                                    .collect(),
                            ),
                            (w, tiles[0].iter().map(|t| (t.left, t.width)).collect()),
                        ];
                        for (side, pieces) in along {
                            let pieces: Vec<(u32, u32)> = pieces;
                            let mut covered = 0;
                            let mut before: Option<(u32, u32)> = None;
                            for (top, e) in pieces {
                                assert_eq!(top * sc, covered, "{case}");
                                if let Some((prev_top, prev_e)) = before {
                                    let ext = at.blend.min(prev_e * sc).min(e * sc);
                                    assert_eq!(
                                        prev_top * sc + prev_e * sc - ext,
                                        top * sc,
                                        "{case}"
                                    );
                                }
                                covered += (at.stride * sc).min(e * sc);
                                before = Some((top, e));
                            }
                            assert_eq!(covered, side * sc, "{case}");
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4372);
    }

    /// Three rows of three tiles, each of one value: each tile's first
    /// `blend` pixels ramp from its neighbour's last (the one above as
    /// blended, then the one left of it) to its own, `1 - x / blend` of the
    /// neighbour's at `x`, and each is cropped to its stride.
    #[test]
    fn a_tile_is_blended_into_its_neighbours_and_cropped_to_its_stride() {
        // 1-pixel latents: tiles 4 wide, 2 apart, blended over 2
        let t = tiling(4, 2, 2, 1);
        let tiles = t.tiles(6, 6);
        assert_eq!(tiles.len(), 3);
        let flat = |tile: &Tile, v: f32| Pixels {
            frames: 1,
            height: tile.height as usize,
            width: tile.width as usize,
            colours: 1,
            values: vec![v; (tile.height * tile.width) as usize],
        };
        let mut picture = Pixels {
            frames: 1,
            height: 6,
            width: 6,
            colours: 1,
            values: vec![f32::NAN; 36],
        };
        // the tile of row r, column c is 10 * r + c throughout
        let mut above: Option<Vec<Pixels>> = None;
        for (r, row) in tiles.iter().enumerate() {
            let decoded = row
                .iter()
                .enumerate()
                .map(|(c, tile)| flat(tile, (10 * r + c) as f32))
                .collect();
            above = Some(blend_row(&t, row, above.as_deref(), decoded, &mut picture));
        }
        // as the release's `tiled_decode` blends and crops the same tiles
        // (diffusers 0.43.0 `AutoencoderKLWan.blend_v`, `blend_h`, in
        // float64)
        #[rustfmt::skip]
        let release = [
            0.0, 0.0, 0.0, 0.5, 1.0, 1.5,
            0.0, 0.0, 0.0, 0.5, 1.0, 1.5,
            0.0, 0.0, 0.0, 0.25, 1.0, 1.25,
            5.0, 5.0, 5.0, 5.375, 6.0, 6.375,
            10.0, 10.0, 10.0, 10.25, 11.0, 11.25,
            15.0, 15.0, 15.0, 15.375, 16.0, 16.375,
        ];
        assert_eq!(picture.values, release);
    }

    /// P-Image's tiles spread over a side: as few as keep every overlap at
    /// least its least, the slack handed round, each tile ending where the
    /// side does; one where a tile covers it.
    #[test]
    fn a_side_is_spread_over_as_p_image_lays_its_tiles() {
        // (diffusers 0.43.0 `AutoencoderKLPH3Image._split_tiles`, at a
        // latent a step: 9 over tiles of 4 at least 1 apart)
        assert_eq!(spread(9, 4, 1), (vec![0, 2, 5], vec![2, 1]));
        assert_eq!(spread(4, 4, 1), (vec![0], vec![]));
        assert_eq!(spread(3, 4, 1), (vec![0], vec![]));
        // 1024 pixels over 256-pixel tiles at least 64 apart, in 16-pixel
        // latents: five a side, no slack; 2912 pixels: fifteen, its slack of
        // 2 to the first two overlaps
        assert_eq!(spread(64, 16, 4), (vec![0, 12, 24, 36, 48], vec![4; 4]));
        let (starts, overlaps) = spread(182, 16, 4);
        assert_eq!((starts.len(), &overlaps[..3]), (15, &[5, 5, 4][..]));
        assert_eq!(starts[14] + 16, 182);
        let meta =
            json!({"latent": {"decode_tile": {"pixels": 256, "min_overlap": 64, "always": true}}});
        let p = Tiling::stated(&meta, 16).unwrap().unwrap();
        assert_eq!((p.tile, p.min_overlap, p.always), (16, 4, true));
        assert_eq!(p.seated(100_000, 64, 64), p);
        // a picture one tile high is one tile high
        assert_eq!(p.tiles(16, 64).len(), 1);
        let mixed =
            json!({"latent": {"decode_tile": {"pixels": 256, "min_overlap": 64, "stride": 192}}});
        assert!(Tiling::stated(&mixed, 16).is_err());
        let edge_to_edge = json!({"latent": {"decode_tile": {"pixels": 256, "min_overlap": 0}}});
        assert!(Tiling::stated(&edge_to_edge, 16).is_err());
    }

    /// Nine 4x4 tiles spread over 9x9 (overlaps 2 then 1 a side), each
    /// blended with its neighbours as they were made, not as blended: the
    /// corners where four meet are the release's.
    #[test]
    fn a_spread_tiling_is_stitched_as_p_image_stitches_it() {
        let t = Tiling {
            min_overlap: 1,
            always: true,
            ..Tiling::strided(4, 0, 0, 1)
        };
        let tiles = t.tiles(9, 9);
        // random tiles, and the release's `_stitch_tiles` of them (diffusers
        // 0.43.0 autoencoder_kl_p_h3_image.py:650-670, in float64)
        let made: [[[f32; 16]; 3]; 3] = [
            [
                [
                    4.0, 9.0, 3.0, 0.0, 3.0, 9.0, 7.0, 3.0, 7.0, 3.0, 1.0, 6.0, 6.0, 9.0, 8.0, 6.0,
                ],
                [
                    6.0, 8.0, 4.0, 3.0, 6.0, 9.0, 1.0, 4.0, 4.0, 1.0, 9.0, 9.0, 9.0, 0.0, 1.0, 2.0,
                ],
                [
                    3.0, 0.0, 5.0, 5.0, 2.0, 9.0, 1.0, 8.0, 8.0, 3.0, 6.0, 9.0, 1.0, 7.0, 3.0, 5.0,
                ],
            ],
            [
                [
                    2.0, 1.0, 0.0, 9.0, 3.0, 1.0, 1.0, 0.0, 3.0, 6.0, 6.0, 7.0, 9.0, 6.0, 3.0, 4.0,
                ],
                [
                    5.0, 0.0, 8.0, 2.0, 8.0, 2.0, 7.0, 5.0, 0.0, 0.0, 8.0, 1.0, 9.0, 6.0, 1.0, 0.0,
                ],
                [
                    2.0, 9.0, 4.0, 3.0, 9.0, 3.0, 9.0, 3.0, 9.0, 8.0, 5.0, 3.0, 2.0, 8.0, 5.0, 6.0,
                ],
            ],
            [
                [
                    6.0, 5.0, 7.0, 2.0, 5.0, 6.0, 6.0, 5.0, 4.0, 0.0, 8.0, 1.0, 7.0, 8.0, 5.0, 4.0,
                ],
                [
                    4.0, 8.0, 4.0, 4.0, 9.0, 0.0, 7.0, 4.0, 5.0, 3.0, 3.0, 7.0, 3.0, 0.0, 9.0, 9.0,
                ],
                [
                    3.0, 1.0, 8.0, 1.0, 7.0, 8.0, 4.0, 1.0, 0.0, 4.0, 0.0, 4.0, 9.0, 7.0, 0.0, 0.0,
                ],
            ],
        ];
        let mut picture = Pixels {
            frames: 1,
            height: 9,
            width: 9,
            colours: 1,
            values: vec![f32::NAN; 81],
        };
        let mut above: Option<Vec<Pixels>> = None;
        for (r, row) in tiles.iter().enumerate() {
            let decoded = (0..3)
                .map(|c| Pixels {
                    frames: 1,
                    height: 4,
                    width: 4,
                    colours: 1,
                    values: made[r][c].to_vec(),
                })
                .collect();
            above = Some(blend_row(&t, row, above.as_deref(), decoded, &mut picture));
        }
        #[rustfmt::skip]
        let release: [f32; 81] = [
            4.0, 9.0, 3.0, 4.0, 4.0, 3.0, 0.0, 5.0, 5.0,
            3.0, 9.0, 7.0, 6.0, 1.0, 4.0, 9.0, 1.0, 8.0,
            7.0, 3.0, 0.0, 5.0, 9.0, 2.0, 3.0, 6.0, 9.0,
            4.5, 5.0, 1.0, 0.5, 4.0, 5.0, 5.0, 6.0, 4.0,
            3.0, 6.0, 6.0, 3.5, 8.0, 1.0, 8.0, 5.0, 3.0,
            9.0, 6.0, 7.0, 4.0, 1.0, 4.0, 8.0, 5.0, 6.0,
            5.0, 6.0, 6.0, 2.5, 7.0, 4.0, 8.0, 4.0, 1.0,
            4.0, 0.0, 8.0, 2.0, 3.0, 7.0, 4.0, 0.0, 4.0,
            7.0, 8.0, 5.0, 2.0, 9.0, 9.0, 7.0, 0.0, 0.0,
        ];
        assert_eq!(picture.values, release);
    }
}
