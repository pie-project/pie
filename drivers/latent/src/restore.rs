//! A picture restored from its own latent, larger: `/v1/images/edits` over
//! a model whose meta states `latent.restore`, a one-step restorer (a
//! super-resolution model) that reads no prompt. The picture is cut into
//! overlapping tiles of its source, each scaled up to the tile the
//! denoiser reads (`tile` pixels a side, by Keys' cubic convolution at
//! a = -0.75, sampled at pixel centres), encoded, stepped once from the
//! stated timestep to none along its velocity (`x - t * v`), decoded, and
//! blended into its neighbours under a raised-cosine window whose halves
//! at the picture's edges are flat, as the release tiles it. A tile's
//! passes and buffers are released before the next, and only the output
//! rows tiles still reach are held as sums: the card holds a tile, the
//! guest a band of them, whatever the picture's size.
//!
//! What the meta states (`latent.restore`):
//! - `tile`: a tile's side in output pixels, what the denoiser reads;
//! - `overlap`: the fraction of a source tile its neighbour shares;
//! - `factors` and `timesteps`: each scale it draws at, and the timestep
//!   a picture at it is stepped from;
//! - `default`: the scale of an edit naming no `size`;
//! - `baked` and `index`: the timesteps its denoiser was baked at, and the
//!   lane input it reads a timestep by, as its index among them.
//!
//! An edit's `size` names the scale (the picture's sides times one of the
//! stated factors); its prompt is not read.

use compat::ApiError;
use compat::images::ImageRequest;
use inferlet::latent::prelude::*;
use serde_json::Value;

use crate::{Failed, MORE_MEMORY, decode_appended, decode_whole, lane, on, reference, video};

/// A one-step restorer's statement in its meta (`latent.restore`).
#[derive(Debug, Clone, PartialEq)]
pub struct Restore {
    pub tile: u32,
    pub overlap: f64,
    /// Each scale it draws at, and the timestep it steps a picture from.
    pub factors: Vec<(u32, f32)>,
    pub default: u32,
    /// The timesteps its denoiser was baked at.
    pub baked: Vec<f32>,
    /// The lane input its denoiser reads a timestep by: its index in
    /// `baked`.
    pub index: String,
}

impl Restore {
    /// What `meta` states (`latent.restore`); none where it states none.
    /// One stated unreadably is refused by name.
    pub fn stated(meta: &Value) -> std::result::Result<Option<Restore>, String> {
        let Some(at) = meta.get("latent").and_then(|l| l.get("restore")) else {
            return Ok(None);
        };
        let bad = |what: &str| format!("`latent.restore.{what}` is unreadable: {at}");
        let count = |key: &str| {
            at.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| bad(key))
        };
        let numbers = |key: &str| -> std::result::Result<Vec<f64>, String> {
            at.get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| bad(key))?
                .iter()
                .map(|v| v.as_f64().ok_or_else(|| bad(key)))
                .collect()
        };
        let tile = count("tile")?;
        let default = count("default")?;
        let overlap = at
            .get("overlap")
            .and_then(Value::as_f64)
            .filter(|o| (0.0..1.0).contains(o))
            .ok_or_else(|| bad("overlap"))?;
        let factors = numbers("factors")?;
        let timesteps = numbers("timesteps")?;
        if factors.len() != timesteps.len() || factors.is_empty() {
            return Err(bad("timesteps"));
        }
        let factors = (factors.iter().zip(&timesteps))
            .map(|(&f, &t)| {
                let whole = f as u32;
                (f64::from(whole) == f && whole > 0 && tile.is_multiple_of(whole))
                    .then_some((whole, t as f32))
                    .ok_or_else(|| bad("factors"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if !factors.iter().any(|&(f, _)| f == default) {
            return Err(bad("default"));
        }
        let baked = numbers("baked")?.into_iter().map(|t| t as f32).collect();
        let index = at
            .get("index")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("index"))?
            .to_string();
        Ok(Some(Restore {
            tile,
            overlap,
            factors,
            default,
            baked,
            index,
        }))
    }

    /// The index of timestep `t` among those its denoiser was baked at;
    /// a timestep it was not baked at is refused by name, never rounded.
    pub fn baked_index(&self, t: f32) -> std::result::Result<u32, String> {
        (self.baked.iter())
            .position(|&b| (b - t).abs() <= 1e-6)
            .map(|at| at as u32)
            .ok_or_else(|| {
                format!(
                    "the timestep {t} is not one the denoiser was baked at: {:?}",
                    self.baked
                )
            })
    }

    /// The scale a picture of `source` is drawn at for an edit asking
    /// `asked` (none: the default), and its timestep; a size no stated
    /// scale makes is refused, naming the sizes it does.
    pub fn factor(
        &self,
        source: (u32, u32),
        asked: Option<(u32, u32)>,
    ) -> std::result::Result<(u32, f32), ApiError> {
        let at = |f: u32| self.factors.iter().find(|&&(g, _)| g == f).copied();
        let Some((w, h)) = asked else {
            return Ok(at(self.default).expect("the default is a stated factor"));
        };
        let of = (self.factors.iter())
            .find(|&&(f, _)| (source.0 * f, source.1 * f) == (w, h))
            .copied();
        of.ok_or_else(|| {
            let sizes: Vec<String> = (self.factors.iter())
                .map(|&(f, _)| format!("{}x{}", source.0 * f, source.1 * f))
                .collect();
            video::invalid(
                format!(
                    "this model draws a {}x{} picture at {}, not {w}x{h}",
                    source.0,
                    source.1,
                    sizes.join(", ")
                ),
                "size",
            )
        })
    }
}

/// The source tiles' first rows (or columns) along a side of `length`:
/// one every `stride` from the first, and one flush with the far edge.
pub fn tile_positions(length: u32, tile: u32, stride: u32) -> Vec<u32> {
    if length <= tile {
        return vec![0];
    }
    let mut at: Vec<u32> = (0..length - tile).step_by(stride.max(1) as usize).collect();
    if at.last().is_some_and(|&last| last + tile < length) {
        at.push(length - tile);
    }
    at
}

/// The weight of a tile's pixel `i` of `n` along a side: a raised cosine
/// over the tile, flat (1) over its half at a picture's edge.
pub fn window(n: u32, i: u32, near_edge: bool, far_edge: bool) -> f32 {
    if (near_edge && i < n / 2) || (far_edge && i >= n / 2) {
        return 1.0;
    }
    0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()
}

/// Keys' cubic convolution kernel at a = -0.75.
fn cubic(x: f32) -> f32 {
    const A: f32 = -0.75;
    let x = x.abs();
    if x <= 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// The taps and weights of each of `out` samples of a side of `n`: its
/// centre mapped onto the source's (`(o + 0.5) * n / out - 0.5`), the four
/// source pixels about it, held to the side.
fn taps(n: u32, out: u32) -> Vec<([usize; 4], [f32; 4])> {
    let scale = n as f32 / out as f32;
    (0..out)
        .map(|o| {
            let src = (o as f32 + 0.5) * scale - 0.5;
            let floor = src.floor();
            let t = src - floor;
            let at = |k: i32| (floor as i32 + k).clamp(0, n as i32 - 1) as usize;
            (
                [at(-1), at(0), at(1), at(2)],
                [cubic(t + 1.0), cubic(t), cubic(1.0 - t), cubic(2.0 - t)],
            )
        })
        .collect()
}

/// `pixels` (`[height, width, 3]`) scaled to `side` x `side` by cubic
/// convolution at a = -0.75 (along rows, then columns), each value held to
/// [-1, 1], the picture's own range.
pub fn upsample_cubic(pixels: &[f32], [height, width]: [u32; 2], side: u32) -> Vec<f32> {
    let (across, down) = (taps(width, side), taps(height, side));
    let (w, s) = (width as usize, side as usize);
    let mut rows = vec![0.0f32; height as usize * s * 3];
    for y in 0..height as usize {
        for (x, (at, k)) in across.iter().enumerate() {
            for ch in 0..3 {
                rows[(y * s + x) * 3 + ch] = (0..4)
                    .map(|i| k[i] * pixels[(y * w + at[i]) * 3 + ch])
                    .sum();
            }
        }
    }
    let mut out = vec![0.0f32; s * s * 3];
    for (y, (at, k)) in down.iter().enumerate() {
        for x in 0..s {
            for ch in 0..3 {
                let v: f32 = (0..4).map(|i| k[i] * rows[(at[i] * s + x) * 3 + ch]).sum();
                out[(y * s + x) * 3 + ch] = v.clamp(-1.0, 1.0);
            }
        }
    }
    out
}

/// The output rows tiles still reach: from `top`, `rows` of them across
/// `width` pixels, each pixel's weighted sum and its weights.
struct Band {
    top: u32,
    rows: u32,
    width: u32,
    sums: Vec<f32>,
    weights: Vec<f32>,
}

impl Band {
    fn new(rows: u32, width: u32) -> Band {
        let n = (rows * width) as usize;
        Band {
            top: 0,
            rows,
            width,
            sums: vec![0.0; n * 3],
            weights: vec![0.0; n],
        }
    }

    /// Writes the rows above `next` into `out` (`[height, width, 3]` of
    /// 8 bits; rows and columns past it are the padding's, left out) and
    /// moves the band to start at `next`.
    fn settle(&mut self, next: u32, out: &mut [u8], [height, width]: [u32; 2]) {
        let done = next.saturating_sub(self.top).min(self.rows);
        for r in 0..done {
            let y = self.top + r;
            if y >= height {
                break;
            }
            for x in 0..width {
                let at = (r * self.width + x) as usize;
                let weight = self.weights[at].max(1e-6);
                for ch in 0..3 {
                    // The release's conversion: [0, 1] scaled to 8 bits,
                    // truncated.
                    let v =
                        ((self.sums[at * 3 + ch] / weight + 1.0) * 0.5 * 255.0).clamp(0.0, 255.0);
                    out[((y * width + x) * 3) as usize + ch] = v as u8;
                }
            }
        }
        let kept = ((self.rows - done) * self.width) as usize;
        let from = (done * self.width) as usize;
        self.sums.copy_within(from * 3.., 0);
        self.weights.copy_within(from.., 0);
        self.sums[kept * 3..].fill(0.0);
        self.weights[kept..].fill(0.0);
        self.top = next;
    }
}

/// A tile submitted and not yet read: its cell (row, column), its decode's
/// pixels, the state its decoder holds until they are read, and the
/// channels its passes read.
struct Submitted {
    cell: (usize, usize),
    decoded: Channel,
    held: Vec<WorkingSet>,
    channels: [Channel; 3],
}

/// An edit of `req` restored by the model `restore` states: its one
/// picture's PNG and its size.
pub async fn draw(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
    restore: &Restore,
) -> std::result::Result<(Vec<u8>, (u32, u32)), Failed> {
    let refused = |why: String, param: &str| -> Failed { video::invalid(why, param).into() };
    match req.references.len() {
        1 => {}
        0 => {
            return Err(refused(
                "this model restores a picture: an edit of one `image`".into(),
                "image",
            ));
        }
        n => {
            return Err(refused(
                format!("this model restores one picture an edit, not {n}"),
                "image",
            ));
        }
    }
    if req.n != 1 {
        return Err(refused(
            format!(
                "this model restores a picture the same each time: `n` is 1, not {}",
                req.n
            ),
            "n",
        ));
    }
    if req.steps.is_some_and(|steps| steps != 1) {
        return Err(refused(
            "this model restores in one step from its stated timestep: `steps` is 1".into(),
            "steps",
        ));
    }
    if let Some(guidance) = req.guidance.filter(|&g| g != 1.0) {
        return Err(crate::unguided(guidance).into());
    }
    let space = model::latent()?.ok_or("this model states no latent space")?;
    let (sc, c) = (space.spatial_compression.max(1), space.channels);
    let picture = reference::picture(0, &req.references[0], body).await?;
    let (sw, sh) = (picture.width(), picture.height());
    let (f, t) = restore.factor((sw, sh), req.sized.then_some((req.width, req.height)))?;
    let index = restore.baked_index(t)?;
    let tile = restore.tile;
    if !tile.is_multiple_of(sc) {
        return Err(format!("`latent.restore.tile` {tile} is no whole latents of {sc}").into());
    }
    let lt = tile / sc;
    let denoise = lane("denoise", "latents")?;
    let decode = lane("vae.decode", "latents")?;
    for (reading, decl) in [("denoise", &denoise), ("vae.decode", &decode)] {
        let most = (decl.inputs.iter())
            .filter(|i| i.name == "latents")
            .find_map(|i| i.rows.and_then(model::RowCount::most));
        if let Some(most) = most.filter(|&most| most < lt * lt) {
            return Err(refused(
                format!(
                    "this deployment seats {most} latents a `{reading}`, less than a tile of \
                     {}; {MORE_MEMORY}",
                    lt * lt
                ),
                "image",
            ));
        }
    }
    for input in &denoise.inputs {
        if input.name != "latents" && input.name != restore.index {
            return Err(crate::unservable(format!(
                "this deployment cannot serve its program: its `denoise` reads `{}`, which a \
                 restored picture binds nothing to",
                input.name
            ))
            .into());
        }
    }
    let colours = (decode.outputs.iter().find(|o| o.name == "pixels")).map_or(0, |o| o.width);
    if colours < 3 {
        return Err(format!("`vae.decode` reads out {colours}-wide pixels, not RGB").into());
    }
    let (appended, stateful) = decode_appended(decode.state)?;

    // The source's pixels, [-1, 1], padded to a tile by its edge pixels.
    let source: Vec<f32> = (picture.encode(inferlet::frames::ImageFormat::RawRgb8, None)?)
        .bytes()
        .iter()
        .map(|&b| f32::from(b) / 255.0 * 2.0 - 1.0)
        .collect();
    let st = tile / f;
    let (pw, ph) = (sw.max(st), sh.max(st));
    let at =
        |x: u32, y: u32, ch: u32| source[((y.min(sh - 1) * sw + x.min(sw - 1)) * 3 + ch) as usize];
    let stride = ((f64::from(st) * (1.0 - restore.overlap)) as u32).max(1);
    let (tops, lefts) = (
        tile_positions(ph, st, stride),
        tile_positions(pw, st, stride),
    );
    let (width, height) = (sw * f, sh * f);
    let mut out = vec![0u8; (width * height * 3) as usize];
    let mut band = Band::new(tile, pw * f);
    let pipe = Pipeline::new();
    // (the denoiser's timestep, by its index among those it was baked at)
    let baked = Channel::from([index as i32]);
    let cells: Vec<(usize, usize)> = (0..tops.len())
        .flat_map(|r| (0..lefts.len()).map(move |col| (r, col)))
        .collect();
    // Each tile is cut and submitted before the one ahead of it is awaited,
    // so its host work runs while the card restores that one: one tile
    // ahead at most, its channels released once its decode is read.
    let mut ahead: Option<Submitted> = None;
    for next in cells.iter().map(Some).chain([None]) {
        let submitted = match next {
            Some(&(r, col)) => {
                let (top, left) = (tops[r], lefts[col]);
                let mut cut = Vec::with_capacity((st * st * 3) as usize);
                for y in top..top + st {
                    for x in left..left + st {
                        cut.extend((0..3).map(|ch| at(x, y, ch)));
                    }
                }
                let pixels = if f == 1 {
                    cut
                } else {
                    upsample_cubic(&cut, [st, st], tile)
                };
                let all = Channel::from_shaped([1, tile * tile * 3], pixels);
                let x = reference::encode_pixels(&pipe, all, [tile, tile]).await?;
                let stepped = step(&pipe, x, [lt, c], &restore.index, baked, t)?;
                let (decoded, held) = decode_whole(
                    &pipe,
                    stepped,
                    [lt, lt, c],
                    (&appended, stateful),
                    colours,
                    sc,
                )?;
                Some(Submitted {
                    cell: (r, col),
                    decoded,
                    held,
                    channels: [all, x, stepped],
                })
            }
            None => None,
        };
        if let Some(done) = ahead.take() {
            let (r, col) = done.cell;
            let (top, left) = (tops[r], lefts[col]);
            let values: Vec<f32> = done.decoded.take_host().await?;
            drop(done.held);
            for ch in done.channels.into_iter().chain([done.decoded]) {
                ch.release();
            }
            // (a row's first tile: every tile above it is in the band)
            if col == 0 {
                band.settle(top * f, &mut out, [height, width]);
            }
            let (first_row, last_row) = (r == 0, r + 1 == tops.len());
            let (first_col, last_col) = (col == 0, col + 1 == lefts.len());
            let wx: Vec<f32> = (0..tile)
                .map(|i| window(tile, i, first_col, last_col))
                .collect();
            for y in 0..tile {
                let wy = window(tile, y, first_row, last_row);
                let row = y + top * f - band.top;
                for xx in 0..tile {
                    let weight = wy * wx[xx as usize];
                    let at = (row * band.width + left * f + xx) as usize;
                    band.weights[at] += weight;
                    for ch in 0..3 {
                        let v =
                            values[((y * tile + xx) * 3) as usize + ch as usize].clamp(-1.0, 1.0);
                        band.sums[at * 3 + ch as usize] += weight * v;
                    }
                }
            }
        }
        ahead = submitted;
    }
    band.settle(u32::MAX, &mut out, [height, width]);
    pipe.close();
    baked.release();
    let frames = inferlet::frames::Frames::from_rgb8(&out, width, height, 1, 24.0)?;
    Ok((
        frames
            .encode(inferlet::frames::ImageFormat::Png, None)?
            .bytes(),
        (width, height),
    ))
}

/// One step of the restorer: a latent `x` (`[1, lt, lt, c]`) stepped from
/// timestep `t` to none along the velocity `denoise` reads out,
/// `x - t * v`; its denoiser reads `t` by its index among those it was
/// baked at, `baked`, as its input `index`.
fn step(
    pipe: &Pipeline,
    x: Channel,
    [lt, c]: [u32; 2],
    index: &str,
    baked: Channel,
    t: f32,
) -> std::result::Result<Channel, Failed> {
    let pass = ForwardPass::new();
    on(&pass, 0, "denoise", "latents")?;
    let latents = Channel::new([1, lt, lt, c], dtype::f32).queued();
    pass.input(0, "latents", &latents)?;
    pass.input(0, index, &baked)?;
    pass.prologue(move || {
        latents.put(x.read());
    });
    let stepped = Channel::new([1, lt, lt, c], dtype::f32).queued();
    let rows = lt * lt;
    pass.epilogue(move || {
        latents.take();
        let v = reshape(intrinsics::output_rows(0, "velocity", rows), [1, lt, lt, c]);
        stepped.put(&x.read() - &(&v * t));
    });
    pass.submit(pipe)?;
    Ok(stepped)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's tile positions: every stride, and one flush with the
    /// far edge; one alone where the side is no longer than a tile.
    #[test]
    fn tiles_stand_every_stride_and_flush_with_the_far_edge() {
        assert_eq!(tile_positions(256, 256, 192), vec![0]);
        assert_eq!(tile_positions(200, 256, 192), vec![0]);
        assert_eq!(tile_positions(500, 256, 192), vec![0, 192, 244]);
        assert_eq!(tile_positions(640, 256, 192), vec![0, 192, 384]);
    }

    /// A window is flat over its half at a picture's edge, a raised cosine
    /// elsewhere: zero at a tile's first pixel inside the picture.
    #[test]
    fn a_window_is_flat_at_a_picture_s_edge() {
        assert_eq!(window(8, 0, true, false), 1.0);
        assert_eq!(window(8, 0, false, false), 0.0);
        assert!((window(8, 4, false, false) - 1.0).abs() < 1e-6);
        assert_eq!(window(8, 7, false, true), 1.0);
    }

    /// Cubic convolution at a = -0.75 keeps a flat picture flat and
    /// answers a ramp's samples at their centres.
    #[test]
    fn a_cubic_upsample_keeps_a_flat_picture_flat() {
        let flat = vec![0.25f32; 4 * 4 * 3];
        assert!(
            upsample_cubic(&flat, [4, 4], 16)
                .iter()
                .all(|&v| (v - 0.25).abs() < 1e-6)
        );
        // Twice over, output 2k and 2k + 1 sit a quarter pixel either side
        // of input k: the kernel's weights at 0.75 and 0.25.
        let w = taps(4, 8);
        assert_eq!(w[2].0, [0, 0, 1, 2]);
        let sum: f32 = w[2].1.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((w[2].1[1] - cubic(0.75)).abs() < 1e-6);
    }

    /// The meta's statement is read whole, and a timestep is found among
    /// the baked ones or refused by name.
    #[test]
    fn a_restorer_s_statement_reads_its_factors_and_baked_steps() {
        let meta = serde_json::json!({"latent": {"restore": {
            "tile": 1024, "overlap": 0.25, "factors": [1, 2, 4],
            "timesteps": [0.05, 0.15, 0.244], "default": 4,
            "baked": [0.05, 0.15, 0.2, 0.244], "index": "step_id",
        }}});
        let r = Restore::stated(&meta).unwrap().unwrap();
        assert_eq!(r.factors, vec![(1, 0.05), (2, 0.15), (4, 0.244)]);
        assert_eq!(r.baked_index(0.244), Ok(3));
        assert!(r.baked_index(0.25).is_err());
        assert_eq!(r.factor((300, 200), None).unwrap().0, 4);
        assert_eq!(r.factor((300, 200), Some((600, 400))).unwrap().0, 2);
        assert!(r.factor((300, 200), Some((900, 600))).is_err());
        assert_eq!(
            Restore::stated(&serde_json::json!({"latent": {}})),
            Ok(None)
        );
    }
}
