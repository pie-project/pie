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
    mut row: Vec<Pixels>,
    into: &mut Pixels,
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
            .min(into.height - top);
        let cols = (place.keep_width as usize)
            .min(tile.width)
            .min(into.width - at_left);
        for frame in 0..into.frames.min(tile.frames) {
            for y in 0..rows {
                let from = tile.at(frame, y, 0);
                let to = into.at(frame, top + y, at_left);
                let n = cols * into.colours;
                into.values[to..to + n].copy_from_slice(&tile.values[from..from + n]);
            }
        }
    }
    made.unwrap_or(row)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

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
