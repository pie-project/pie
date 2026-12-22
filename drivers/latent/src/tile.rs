//! A decode, or an encode, a tile at a time, as the release's own VAE
//! decodes and encodes with its tiling enabled: past what one fire of it
//! seats, the latent (the picture) is read in overlapping square tiles,
//! each decoded (encoded) alone, and each tile's pixels (latents) blended
//! into the one above it and the one to its left before it is cropped to
//! its stride. The geometry is the model's meta's (`latent.decode_tile`,
//! `latent.encode_tile`, cited to the release's tiling code); a model
//! stating none is read in one fire or refused past it.

use serde_json::Value;

/// The tiling a model's meta states (`latent.decode_tile`,
/// `latent.encode_tile`): square tiles of `tile` latents a side, `stride`
/// latents apart, each blended over `blend` of what it makes (`scale`
/// pixels a latent: a decode's pixels; 1: an encode's latents) into its
/// neighbours above and left of it, then cropped to its stride's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiling {
    /// A tile's side, in latents.
    pub tile: u32,
    /// The latents from one tile's edge to the next's.
    pub stride: u32,
    /// What a tile's edge is blended over into its neighbour's, of what
    /// it makes.
    pub blend: u32,
    /// What a tile makes of a latent a side: a decode's pixels (the VAE's
    /// spatial compression), an encode's 1.
    pub scale: u32,
}

/// One tile of a latent `[height, width]`: its first latent row and column
/// and its extent, short at the latent's far edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub top: u32,
    pub left: u32,
    pub height: u32,
    pub width: u32,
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

    fn of(meta: &Value, key: &str, scale: u32) -> Result<Option<Tiling>, String> {
        let Some(tile) = meta.get("latent").and_then(|latent| latent.get(key)) else {
            return Ok(None);
        };
        let field = |name: &str| -> Result<u32, String> {
            tile.get(name)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("`latent.{key}.{name}` is no positive count: {tile}"))
        };
        let (pixels, stride, blend) = (field("pixels")?, field("stride")?, field("blend")?);
        let scale = scale.max(1);
        if pixels % scale != 0 || stride % scale != 0 || stride > pixels || blend > pixels {
            return Err(format!(
                "`latent.{key}` states {pixels}-pixel tiles {stride} apart, blended over \
                 {blend}: not whole latents of {scale} pixels, or past the tile"
            ));
        }
        Ok(Some(Tiling {
            tile: pixels / scale,
            stride: stride / scale,
            blend,
            scale,
        }))
    }

    /// The latents a tile reads at most.
    pub fn latents(&self) -> u32 {
        self.tile * self.tile
    }

    /// The tiles of a latent `[height, width]`, a row of them at a time,
    /// in the release's order: a tile every `stride` latents down and
    /// across, from the first, each at most `tile` a side.
    pub fn tiles(&self, height: u32, width: u32) -> Vec<Vec<Tile>> {
        let step = self.stride.max(1) as usize;
        (0..height)
            .step_by(step)
            .map(|top| {
                (0..width)
                    .step_by(step)
                    .map(|left| Tile {
                        top,
                        left,
                        height: self.tile.min(height - top),
                        width: self.tile.min(width - left),
                    })
                    .collect()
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
/// of `row` blended into the one above it (`above`, the last row's, as
/// blended) and then the one left of it (as blended), as the release
/// blends them in order, and its first `stride` pixels a side (fewer at
/// the far edges) written into `into` (`frames x height x width x
/// colours`, row-major) at the tile's place. Returns the row as blended,
/// the next row's `above`.
pub fn blend_row(
    tiling: &Tiling,
    tiles: &[Tile],
    above: Option<&[Pixels]>,
    mut row: Vec<Pixels>,
    into: &mut Pixels,
) -> Vec<Pixels> {
    let blend = tiling.blend as usize;
    let crop = (tiling.stride * tiling.scale) as usize;
    for j in 0..row.len() {
        let (left, rest) = row.split_at_mut(j);
        let tile = &mut rest[0];
        if let Some(above) = above {
            blend_down(&above[j], tile, blend);
        }
        if let Some(left) = left.last() {
            blend_across(left, tile, blend);
        }
        let place = tiles[j];
        let (top, at_left) = (
            (place.top * tiling.scale) as usize,
            (place.left * tiling.scale) as usize,
        );
        let rows = crop.min(tile.height).min(into.height - top);
        let cols = crop.min(tile.width).min(into.width - at_left);
        for frame in 0..into.frames.min(tile.frames) {
            for y in 0..rows {
                let from = tile.at(frame, y, 0);
                let to = into.at(frame, top + y, at_left);
                let n = cols * into.colours;
                into.values[to..to + n].copy_from_slice(&tile.values[from..from + n]);
            }
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tiling(tile: u32, stride: u32, blend: u32, scale: u32) -> Tiling {
        Tiling {
            tile,
            stride,
            blend,
            scale,
        }
    }

    /// The release's tiles: Qwen-Image's VAE (256-pixel tiles 192 apart at
    /// 16 pixels a latent) over a 1024-pixel picture's 64 latents is a tile
    /// every 12, the last four wide; AutoencoderKL's (1024-pixel tiles,
    /// overlap 0.25, at 8) over a 2048-pixel picture's 256, one every 96.
    #[test]
    fn a_latent_is_tiled_as_the_release_tiles_it() {
        let meta = json!({"latent": {"decode_tile": {"pixels": 256, "stride": 192, "blend": 64}}});
        let qwen = Tiling::stated(&meta, 16).unwrap().unwrap();
        assert_eq!(qwen, tiling(16, 12, 64, 16));
        let tiles = qwen.tiles(64, 64);
        assert_eq!(tiles.len(), 6);
        let lefts: Vec<(u32, u32)> = tiles[0].iter().map(|t| (t.left, t.width)).collect();
        assert_eq!(
            lefts,
            [(0, 16), (12, 16), (24, 16), (36, 16), (48, 16), (60, 4)]
        );
        let kl = tiling(128, 96, 256, 8);
        let tiles = kl.tiles(256, 200);
        let tops: Vec<(u32, u32)> = tiles
            .iter()
            .map(|row| (row[0].top, row[0].height))
            .collect();
        assert_eq!(tops, [(0, 128), (96, 128), (192, 64)]);
        let lefts: Vec<(u32, u32)> = tiles[0].iter().map(|t| (t.left, t.width)).collect();
        assert_eq!(lefts, [(0, 128), (96, 104), (192, 8)]);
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
}
