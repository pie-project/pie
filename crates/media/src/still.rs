use std::borrow::Cow;

use image::{ExtendedColorType, ImageDecoder, ImageEncoder};

const JPEG_QUALITY: u8 = 92;

/// `rgb` with its `alpha`, a byte a pixel, interleaved as RGBA where it has
/// one, and how an encoder is told it.
fn coloured<'a>(rgb: &'a [u8], alpha: Option<&[u8]>) -> (Cow<'a, [u8]>, ExtendedColorType) {
    match alpha {
        None => (Cow::Borrowed(rgb), ExtendedColorType::Rgb8),
        Some(alpha) => (Cow::Owned(rgba(rgb, alpha)), ExtendedColorType::Rgba8),
    }
}

/// `rgb` and `alpha`, a byte a pixel, as RGBA.
#[must_use]
pub fn rgba(rgb: &[u8], alpha: &[u8]) -> Vec<u8> {
    let pixels = rgb.as_chunks::<3>().0.iter().zip(alpha);
    pixels.flat_map(|(&[r, g, b], &a)| [r, g, b, a]).collect()
}

/// `x · a / 255`, rounded, as Pillow multiplies two bytes.
fn over_255(x: u8, a: u8) -> u8 {
    let t = u32::from(x) * u32::from(a) + 128;
    (((t >> 8) + t) >> 8) as u8
}

/// `rgb` set over the colour `fill` by its `alpha`, a byte a pixel, as
/// Pillow's `paste` by a mask blends them.
#[must_use]
pub fn over(rgb: &[u8], alpha: &[u8], fill: [u8; 3]) -> Vec<u8> {
    let pixels = rgb.as_chunks::<3>().0.iter().zip(alpha);
    pixels
        .flat_map(|(pixel, &a)| {
            [0, 1, 2].map(|c| {
                let t = u32::from(pixel[c]) * u32::from(a)
                    + u32::from(fill[c]) * u32::from(255 - a)
                    + 128;
                (((t >> 8) + t) >> 8) as u8
            })
        })
        .collect()
}

/// A ground of `side`-pixel squares of two greys by turns, the first at the
/// top left, and whether a colour laid over it is rounded to the nearest
/// byte or, as a cast of the 32-bit blend does, down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkers {
    pub greys: [u8; 2],
    pub side: u32,
    pub nearest: bool,
}

/// `rgb`, `width` pixels wide, set over `ground` by its `alpha`, a byte a
/// pixel.
#[must_use]
pub fn over_checkers(rgb: &[u8], alpha: &[u8], width: u32, ground: Checkers) -> Vec<u8> {
    let (width, side) = (width.max(1) as usize, ground.side.max(1) as usize);
    let pixels = rgb.as_chunks::<3>().0.iter().zip(alpha).enumerate();
    pixels
        .flat_map(|(at, (pixel, &a))| {
            let square = at / width / side + at % width / side;
            let under = ground.greys[square % 2];
            pixel.map(|x| {
                if ground.nearest {
                    let (x, a) = (u32::from(x), u32::from(a));
                    ((x * a + u32::from(under) * (255 - a) + 127) / 255) as u8
                } else {
                    let a = f32::from(a) / 255.0;
                    (a * f32::from(x) + (1.0 - a) * f32::from(under)) as u8
                }
            })
        })
        .collect()
}

/// [`resize`] of a picture with an `alpha`, a byte a pixel, as Pillow
/// resizes RGBA: the colours weighed by the alpha they show through, both
/// resampled, and the colours read back out of it.
#[allow(clippy::type_complexity)]
pub fn resize_rgba(
    rgb: &[u8],
    alpha: &[u8],
    (width, height): (u32, u32),
    (target_width, target_height): (u32, u32),
    filter: Filter,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let grey: Vec<u8> = alpha.iter().flat_map(|&a| [a; 3]).collect();
    let weighed: Vec<u8> = (rgb.iter().zip(&grey))
        .map(|(&x, &a)| over_255(x, a))
        .collect();
    let to = |plane: &[u8]| resize(plane, width, height, target_width, target_height, filter);
    let (weighed, grey) = (to(&weighed)?, to(&grey)?);
    let rgb = (weighed.iter().zip(&grey))
        .map(|(&x, &a)| match a {
            0 | 255 => x,
            _ => (255 * u32::from(x) / u32::from(a)).min(255) as u8,
        })
        .collect();
    let alpha = grey.as_chunks::<3>().0.iter().map(|&[a, ..]| a).collect();
    Ok((rgb, alpha))
}

pub fn png(rgb: &[u8], alpha: Option<&[u8]>, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let (pixels, colour) = coloured(rgb, alpha);
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(&pixels, width, height, colour)
        .map_err(|e| format!("png encode failed: {e}"))?;
    Ok(out)
}

pub fn jpeg(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY)
        .write_image(rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("jpeg encode failed: {e}"))?;
    Ok(out)
}

/// The picture `bytes` hold, as RGB, turned upright as its EXIF orientation
/// says (JPEG, PNG `eXIf`, WebP): what `ImageOps.exif_transpose` makes of it.
pub fn decode(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let rgb = upright(bytes)?.to_rgb8();
    let (width, height) = (rgb.width(), rgb.height());
    if width == 0 || height == 0 {
        return Err(format!("the decoded picture is {width}x{height}"));
    }
    Ok((rgb.into_raw(), width, height))
}

/// The alpha of the picture [`decode`] reads of `bytes`, a byte a pixel,
/// where one of them shows through.
pub fn alpha(bytes: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let img = upright(bytes)?;
    if !img.color().has_alpha() {
        return Ok(None);
    }
    let alpha: Vec<u8> = img.to_rgba8().pixels().map(|p| p.0[3]).collect();
    Ok(alpha.iter().any(|&a| a < 255).then_some(alpha))
}

fn upright(bytes: &[u8]) -> Result<image::DynamicImage, String> {
    let failed =
        |e: image::ImageError| format!("still decode failed on {} bytes: {e}", bytes.len());
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| failed(e.into()))?
        .into_decoder()
        .map_err(failed)?;
    // Broken EXIF over sound pixels reads as Pillow reads it: as it lies.
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder).map_err(failed)?;
    img.apply_orientation(orientation);
    Ok(img)
}

/// How a picture's pixels are resampled. Every filter but the two
/// `NoAntialias` ones is Pillow's: its weights over every
/// source pixel a target one covers (so a shrunk picture is antialiased),
/// held to 22 bits, a pass across and then one down, each rounded to bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// A box one source pixel wide.
    Box,
    /// Linear (a triangle).
    Bilinear,
    /// A Hamming-windowed sinc one pixel each side.
    Hamming,
    /// Cubic, Catmull-Rom (a = -1/2).
    Bicubic,
    /// A Lanczos-windowed sinc three pixels each side.
    Lanczos,
    /// Linear between the four source pixels nearest a target one's center,
    /// however many it covers: what shrinks a picture without antialiasing
    /// (torch's `interpolate(mode = "bilinear")`).
    BilinearNoAntialias,
    /// Cubic (a = -3/4) between the sixteen nearest, the edge repeated past
    /// it (OpenCV's `INTER_CUBIC`).
    BicubicNoAntialias,
}

impl Filter {
    /// How far from a target pixel's center, in source pixels at scale one,
    /// the filter reads.
    fn support(self) -> f64 {
        match self {
            Filter::Box => 0.5,
            Filter::Bilinear | Filter::Hamming | Filter::BilinearNoAntialias => 1.0,
            Filter::Bicubic | Filter::BicubicNoAntialias => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    /// The filter's weight `x` source pixels from a target pixel's center,
    /// as Pillow's `Resample.c` computes it.
    fn weight(self, x: f64) -> f64 {
        let sinc = |x: f64| {
            if x == 0.0 {
                1.0
            } else {
                let x = x * std::f64::consts::PI;
                x.sin() / x
            }
        };
        match self {
            Filter::Box => f64::from(u8::from(x > -0.5 && x <= 0.5)),
            Filter::Bilinear | Filter::BilinearNoAntialias => (1.0 - x.abs()).max(0.0),
            Filter::Hamming => {
                let x = x.abs();
                if x == 0.0 {
                    1.0
                } else if x >= 1.0 {
                    0.0
                } else {
                    let x = x * std::f64::consts::PI;
                    x.sin() / x * (0.54 + 0.46 * x.cos())
                }
            }
            Filter::Bicubic | Filter::BicubicNoAntialias => {
                let a = if self == Filter::Bicubic { -0.5 } else { -0.75 };
                let x = x.abs();
                if x < 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// The bits of a weight's fraction, as Pillow holds an 8-bit pass's.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// For each of `to` pixels along a side of `from`, the first source pixel it
/// reads and its weights over those after, in fixed point: Pillow's
/// `precompute_coeffs` and `normalize_coeffs_8bpc`.
fn taps(from: u32, to: u32, filter: Filter) -> Vec<(usize, Vec<i64>)> {
    let scale = f64::from(from) / f64::from(to);
    let widened = scale.max(1.0);
    let support = filter.support() * widened;
    (0..to)
        .map(|i| {
            let center = (f64::from(i) + 0.5) * scale;
            #[allow(clippy::cast_possible_truncation)]
            let first = ((center - support + 0.5) as i64).max(0);
            #[allow(clippy::cast_possible_truncation)]
            let past = ((center + support + 0.5) as i64).min(i64::from(from));
            let weights: Vec<f64> = (first..past)
                .map(|x| filter.weight((x as f64 - center + 0.5) / widened))
                .collect();
            let sum: f64 = weights.iter().sum();
            let fixed = weights
                .iter()
                .map(|&w| {
                    let w = if sum == 0.0 { w } else { w / sum };
                    let one = f64::from(1u32 << PRECISION_BITS);
                    #[allow(clippy::cast_possible_truncation)]
                    if w < 0.0 {
                        (-0.5 + w * one) as i64
                    } else {
                        (0.5 + w * one) as i64
                    }
                })
                .collect();
            #[allow(clippy::cast_sign_loss)]
            (first as usize, fixed)
        })
        .collect()
}

/// A fixed-point sum to a byte, as Pillow's `clip8`.
fn clip8(sum: i64) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = (sum >> PRECISION_BITS).clamp(0, 255) as u8;
    byte
}

/// One pass of a covering resize: `rgb`, `lines` lines of `across` pixels,
/// `stride` bytes apart along a line and `pitch` between lines, to `taps`.
fn pass(
    rgb: &[u8],
    lines: usize,
    (stride, pitch): (usize, usize),
    taps: &[(usize, Vec<i64>)],
) -> Vec<u8> {
    let mut out = vec![0u8; lines * taps.len() * 3];
    let half = 1i64 << (PRECISION_BITS - 1);
    for line in 0..lines {
        for (i, (first, weights)) in taps.iter().enumerate() {
            for c in 0..3 {
                let mut sum = half;
                for (k, w) in weights.iter().enumerate() {
                    sum += i64::from(rgb[line * pitch + (first + k) * stride + c]) * w;
                }
                out[(line * taps.len() + i) * 3 + c] = clip8(sum);
            }
        }
    }
    out
}

pub fn resize(
    rgb: &[u8],
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
    filter: Filter,
) -> Result<Vec<u8>, String> {
    let owed = width as usize * height as usize * 3;
    if rgb.len() != owed {
        return Err(format!(
            "a {height} x {width} RGB picture is {owed} bytes and {} arrived",
            rgb.len()
        ));
    }
    let target = target_width as usize * target_height as usize * 3;
    if owed == 0 || target == 0 {
        return Ok(vec![0; target]);
    }
    if matches!(
        filter,
        Filter::BilinearNoAntialias | Filter::BicubicNoAntialias
    ) {
        return Ok(unaliased(
            rgb,
            width,
            height,
            target_width,
            target_height,
            filter,
        ));
    }
    // Across, then down, each pass rounded to bytes, as Pillow resizes: what
    // overshoots at a hard edge is cut off before the second pass reads it.
    let (w, tw, th) = (
        width as usize,
        target_width as usize,
        target_height as usize,
    );
    let across = if target_width == width {
        rgb.to_vec()
    } else {
        pass(
            rgb,
            height as usize,
            (3, w * 3),
            &taps(width, target_width, filter),
        )
    };
    if target_height == height {
        return Ok(across);
    }
    // Down: a line is a column, its pixels a row apart.
    let down = pass(
        &across,
        tw,
        (tw * 3, 3),
        &taps(height, target_height, filter),
    );
    // `pass` wrote each column's pixels in a line; lay them back in rows.
    let mut out = vec![0u8; target];
    for x in 0..tw {
        for y in 0..th {
            let from = (x * th + y) * 3;
            let to = (y * tw + x) * 3;
            out[to..to + 3].copy_from_slice(&down[from..from + 3]);
        }
    }
    Ok(out)
}

/// A `NoAntialias` filter: each target pixel between the source pixels
/// about its center, two or four a side.
fn unaliased(
    rgb: &[u8],
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
    filter: Filter,
) -> Vec<u8> {
    let (rows, cols) = (
        nearest(height, target_height, filter),
        nearest(width, target_width, filter),
    );
    let at = |y: usize, x: usize, c: usize| f32::from(rgb[(y * width as usize + x) * 3 + c]);
    let mut out = Vec::with_capacity(rows.len() * cols.len() * 3);
    for row in &rows {
        for col in &cols {
            for c in 0..3 {
                let across = |y| col.iter().map(|&(x, w)| at(y, x, c) * w).sum::<f32>();
                let v: f32 = row.iter().map(|&(y, w)| across(y) * w).sum();
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                out.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

/// `rgb`, `width` × `height`, cut to the `target_width` × `target_height`
/// window whose top left is the source pixel `(left, top)`; a window
/// reaching past the picture reads `fill` there, so this pads as well as
/// crops.
#[allow(clippy::too_many_arguments)]
pub fn crop(
    rgb: &[u8],
    width: u32,
    height: u32,
    left: i64,
    top: i64,
    target_width: u32,
    target_height: u32,
    fill: [u8; 3],
) -> Result<Vec<u8>, String> {
    let owed = width as usize * height as usize * 3;
    if rgb.len() != owed {
        return Err(format!(
            "a {height} x {width} RGB picture is {owed} bytes and {} arrived",
            rgb.len()
        ));
    }
    let (tw, th) = (i64::from(target_width), i64::from(target_height));
    let mut out = fill.repeat(target_width as usize * target_height as usize);
    // The window's columns the picture covers, and its rows.
    let (x0, x1) = ((-left).clamp(0, tw), (i64::from(width) - left).clamp(0, tw));
    let (y0, y1) = ((-top).clamp(0, th), (i64::from(height) - top).clamp(0, th));
    if x0 >= x1 {
        return Ok(out);
    }
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    for y in y0..y1 {
        let from = (((y + top) * i64::from(width) + x0 + left) * 3) as usize;
        let to = ((y * tw + x0) * 3) as usize;
        let n = ((x1 - x0) * 3) as usize;
        out[to..to + n].copy_from_slice(&rgb[from..from + n]);
    }
    Ok(out)
}

/// How [`mirror`] reads a picture past its edge: `Reflect` mirrors about
/// the edge pixel (`d c b | a b c d | c b a`), `Symmetric` about the edge
/// (`c b a | a b c d | d c b`), as numpy's `pad` modes of those names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mirror {
    Reflect,
    Symmetric,
}

/// The source index along a side of `n` pixels that index `i` (any
/// integer) reads, the side mirrored past its ends by `mirror`, again and
/// again (numpy's pad does the same for a pad past one side's length).
fn mirrored(i: i64, n: i64, mirror: Mirror) -> i64 {
    match mirror {
        Mirror::Reflect if n == 1 => 0,
        Mirror::Reflect => {
            let period = 2 * (n - 1);
            let at = i.rem_euclid(period);
            if at < n { at } else { period - at }
        }
        Mirror::Symmetric => {
            let at = i.rem_euclid(2 * n);
            if at < n { at } else { 2 * n - 1 - at }
        }
    }
}

/// `rgb`, `width` × `height`, set at `(left, top)` of a `target_width` ×
/// `target_height` canvas, the canvas past it the picture mirrored about
/// its edges by `mirror`.
#[allow(clippy::too_many_arguments)]
pub fn mirror(
    rgb: &[u8],
    width: u32,
    height: u32,
    left: u32,
    top: u32,
    target_width: u32,
    target_height: u32,
    mirror: Mirror,
) -> Result<Vec<u8>, String> {
    let owed = width as usize * height as usize * 3;
    if rgb.len() != owed || owed == 0 {
        return Err(format!(
            "a {height} x {width} RGB picture is {owed} bytes and {} arrived",
            rgb.len()
        ));
    }
    let cols: Vec<usize> = (0..i64::from(target_width))
        .map(|x| mirrored(x - i64::from(left), i64::from(width), mirror) as usize)
        .collect();
    let mut out = Vec::with_capacity(target_width as usize * target_height as usize * 3);
    for y in 0..i64::from(target_height) {
        let row = mirrored(y - i64::from(top), i64::from(height), mirror) as usize;
        let row = &rgb[row * width as usize * 3..(row + 1) * width as usize * 3];
        for &x in &cols {
            out.extend_from_slice(&row[x * 3..x * 3 + 3]);
        }
    }
    Ok(out)
}

/// For each of `to` pixels along a side, those of `from` about its center
/// that `filter` reads, two or four, and each one's weight; past an edge,
/// the edge's again.
fn nearest(from: u32, to: u32, filter: Filter) -> Vec<Vec<(usize, f32)>> {
    let scale = f64::from(from) / f64::from(to);
    #[allow(clippy::cast_possible_truncation)]
    let reach = filter.support() as i64;
    (0..to)
        .map(|i| {
            let center = (f64::from(i) + 0.5) * scale - 0.5;
            #[allow(clippy::cast_possible_truncation)]
            let first = center.floor() as i64;
            (first + 1 - reach..=first + reach)
                .map(|x| {
                    let held = x.clamp(0, i64::from(from) - 1);
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        clippy::cast_precision_loss
                    )]
                    (held as usize, filter.weight(center - x as f64) as f32)
                })
                .collect()
        })
        .collect()
}

pub fn webp(rgb: &[u8], alpha: Option<&[u8]>, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let (pixels, colour) = coloured(rgb, alpha);
    image::codecs::webp::WebPEncoder::new_lossless(&mut out)
        .write_image(&pixels, width, height, colour)
        .map_err(|e| format!("webp encode failed: {e}"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_every_case() {
        a_png_decodes_back_to_the_pixels_it_encoded();
        a_covering_resize_is_pillow_s_to_the_byte();
        a_cubic_resize_without_antialiasing_is_opencv_s();
        a_crop_cuts_within_and_pads_past_the_picture();
        a_mirrored_canvas_reads_the_picture_as_numpy_pads_it();
        jpeg_and_webp_carry_the_same_picture();
        a_jpeg_decodes_to_the_bytes_pillow_reads();
        a_picture_turns_upright_as_its_exif_says();
        a_picture_that_shows_through_is_resized_and_laid_over_as_pillow_does();
    }

    /// Pillow 13's `resize` of an RGBA picture, and its `paste` of one by its
    /// own alpha over white; a png keeps the alpha, and an opaque picture
    /// decodes to none.
    fn a_picture_that_shows_through_is_resized_and_laid_over_as_pillow_does() {
        let rgb: Vec<u8> = (0..72).map(|i| (i * 37 + 11) as u8).collect();
        let alpha: Vec<u8> = (0..24).map(|i| (i * 53) as u8).collect();
        let (sized, a) =
            resize_rgba(&rgb, &alpha, (6, 4), (3, 2), Filter::Lanczos).expect("a picture");
        assert_eq!(a, [64, 164, 83, 184, 112, 115]);
        assert_eq!(sized[..9], [79, 119, 195, 160, 93, 113, 208, 193, 39]);
        assert_eq!(sized[9..], [117, 160, 137, 93, 95, 134, 108, 95, 137]);
        let white = over(&rgb, &alpha, [255; 3]);
        assert_eq!(white[..9], [255, 255, 255, 227, 235, 243, 246, 155, 170]);
        checkered(&rgb, &alpha);
        let bytes = png(&rgb, Some(&alpha), 6, 4).expect("a png");
        assert_eq!(super::alpha(&bytes), Ok(Some(alpha)));
        assert_eq!(decode(&bytes).map(|(back, ..)| back), Ok(rgb.clone()));
        let opaque = png(&rgb, Some(&[255; 24]), 6, 4).expect("a png");
        assert_eq!(super::alpha(&opaque), Ok(None));
    }

    /// Kimi-K3's `fill_transparent_bg_with` and Inkling 2's `convert_to_rgb`
    /// of that picture, on squares of two pixels.
    fn checkered(rgb: &[u8], alpha: &[u8]) {
        let over = |greys, nearest| {
            let side = 2;
            let ground = Checkers {
                greys,
                side,
                nearest,
            };
            over_checkers(rgb, alpha, 6, ground)
        };
        let down = [
            255, 255, 255, 227, 235, 242, 202, 110, 126, 122, 145, 168, 208, 239, 57, 247, 249,
            250, 233, 242, 251, 149, 165, 182, 147, 172, 196, 233, 43, 76, 243, 246, 249, 241, 252,
            191, 123, 141, 159, 175, 201, 227, 51, 84, 117, 242, 246, 250, 202, 133, 145, 141, 160,
            180, 206, 233, 74, 78, 113, 148, 244, 250, 219, 179, 192, 205, 162, 183, 203, 45, 73,
            102,
        ];
        assert_eq!(over([255, 180], false), down);
        let nearest = [
            204, 204, 204, 187, 195, 202, 186, 95, 111, 112, 136, 159, 200, 231, 49, 199, 200, 201,
            195, 204, 213, 121, 138, 154, 139, 163, 187, 230, 40, 72, 196, 199, 202, 205, 215, 154,
            109, 127, 145, 168, 193, 219, 46, 80, 113, 197, 201, 205, 184, 115, 127, 128, 148, 167,
            200, 227, 67, 77, 112, 146, 201, 206, 175, 146, 159, 172, 151, 171, 192, 39, 67, 96,
        ];
        assert_eq!(over([204, 153], true), nearest);
    }

    fn a_png_decodes_back_to_the_pixels_it_encoded() {
        let (w, h) = (7u32, 5u32);
        let rgb = gradient(w, h);
        let bytes = png(&rgb, None, w, h).expect("a gradient encodes");
        let (back, dw, dh) = decode(&bytes).expect("its own png decodes");
        assert_eq!((dw, dh), (w, h), "the extent survives the round trip");
        assert_eq!(back, rgb, "and so does every byte");
    }

    /// Two white quarters of a 4 x 4 still touching at its center, at 8 x 8:
    /// the bytes Pillow's bicubic and Lanczos make of it, each. Kept
    /// unrounded between the passes, what overshoots would lie up to 11 off.
    fn a_covering_resize_is_pillow_s_to_the_byte() {
        let quarters: Vec<u8> = (0..16)
            .flat_map(|i| [255 * u8::from((i / 8 == 0) == (i % 4 < 2)); 3])
            .collect();
        let red = |filter| {
            let out = resize(&quarters, 4, 4, 8, 8, filter).expect("resizes");
            let red: Vec<u8> = out.iter().step_by(3).copied().collect();
            red.chunks(8).map(<[u8]>::to_vec).collect::<Vec<_>>()
        };
        let bicubic: [[u8; 8]; 8] = [
            [255, 255, 255, 203, 52, 0, 0, 0],
            [255, 255, 255, 206, 49, 0, 0, 0],
            [255, 255, 255, 213, 42, 0, 0, 0],
            [203, 203, 203, 172, 83, 52, 52, 52],
            [52, 52, 52, 83, 172, 203, 203, 203],
            [0, 0, 0, 42, 213, 255, 255, 255],
            [0, 0, 0, 49, 206, 255, 255, 255],
            [0, 0, 0, 52, 203, 255, 255, 255],
        ];
        let lanczos: [[u8; 8]; 8] = [
            [236, 245, 245, 195, 60, 10, 10, 19],
            [255, 255, 255, 209, 46, 0, 0, 0],
            [255, 255, 255, 215, 40, 0, 0, 0],
            [195, 201, 201, 170, 85, 54, 54, 60],
            [60, 54, 54, 85, 170, 201, 201, 195],
            [0, 0, 0, 40, 215, 255, 255, 255],
            [0, 0, 0, 46, 209, 255, 255, 255],
            [19, 10, 10, 60, 195, 245, 245, 236],
        ];
        assert_eq!(red(Filter::Bicubic), bicubic.map(Vec::from));
        assert_eq!(red(Filter::Lanczos), lanczos.map(Vec::from));
    }

    /// `cv2.resize` of a 5 x 7 pattern to 3 x 4, in floats, rounded after.
    fn a_cubic_resize_without_antialiasing_is_opencv_s() {
        let pattern: Vec<u8> = (0..5u32)
            .flat_map(|y| (0..7u32).map(move |x| (y, x)))
            .flat_map(|(y, x)| {
                let third = if (x + y) % 5 == 0 { 255 } else { 0 };
                [(x * 37 + y * 91) as u8, (x * x * 5 + y * 17) as u8, third]
            })
            .collect();
        let want = [
            34, 5, 112, 119, 28, 0, 186, 78, 77, 148, 168, 68, 210, 35, 0, 0, 57, 29, 68, 107, 29,
            137, 197, 0, 80, 64, 68, 167, 87, 77, 69, 137, 0, 120, 227, 112,
        ];
        let got = resize(&pattern, 7, 5, 4, 3, Filter::BicubicNoAntialias).expect("resizes");
        assert_eq!(got, want);
    }

    /// A window over a picture: what it covers is the picture's, what it
    /// reaches past is the fill.
    fn a_crop_cuts_within_and_pads_past_the_picture() {
        let (w, h) = (4u32, 3u32);
        let rgb = gradient(w, h);
        let px = |x: usize, y: usize| rgb[(y * 4 + x) * 3..(y * 4 + x) * 3 + 3].to_vec();
        let inside = crop(&rgb, w, h, 1, 1, 2, 2, [9; 3]).expect("crops");
        assert_eq!(inside, [px(1, 1), px(2, 1), px(1, 2), px(2, 2)].concat());
        let past = crop(&rgb, w, h, -1, 2, 3, 2, [9; 3]).expect("pads");
        assert_eq!(past, [vec![9; 3], px(0, 2), px(1, 2), vec![9; 9]].concat());
        let away = crop(&rgb, w, h, 10, 0, 2, 1, [7; 3]).expect("all fill");
        assert_eq!(away, vec![7; 6]);
        assert!(crop(&rgb[1..], w, h, 0, 0, 1, 1, [0; 3]).is_err());
    }

    /// A picture set on a larger canvas reads itself mirrored past its
    /// edges: about the edge pixel (reflect) or the edge (symmetric).
    fn a_mirrored_canvas_reads_the_picture_as_numpy_pads_it() {
        // One row `a b c` (the red channel 1, 2, 3), padded 4 left, 2 right.
        let rgb: Vec<u8> = [1u8, 2, 3].iter().flat_map(|&v| [v, 0, 0]).collect();
        let red = |out: Vec<u8>| out.chunks(3).map(|p| p[0]).collect::<Vec<_>>();
        let reflect = mirror(&rgb, 3, 1, 4, 0, 9, 1, Mirror::Reflect).expect("reflects");
        // numpy.pad([1, 2, 3], (4, 2), "reflect")
        assert_eq!(red(reflect), [1, 2, 3, 2, 1, 2, 3, 2, 1]);
        let symmetric = mirror(&rgb, 3, 1, 4, 0, 9, 1, Mirror::Symmetric).expect("mirrors");
        // numpy.pad([1, 2, 3], (4, 2), "symmetric")
        assert_eq!(red(symmetric), [3, 3, 2, 1, 1, 2, 3, 3, 2]);
        // Down a column as across a row; the picture itself is where it is set.
        let (w, h) = (4u32, 3u32);
        let grid = gradient(w, h);
        let px = |x: usize, y: usize| grid[(y * 4 + x) * 3..(y * 4 + x) * 3 + 3].to_vec();
        let set = mirror(&grid, w, h, 1, 2, 6, 6, Mirror::Reflect).expect("reflects");
        let at = |x: usize, y: usize| set[(y * 6 + x) * 3..(y * 6 + x) * 3 + 3].to_vec();
        assert_eq!(at(1, 2), px(0, 0));
        assert_eq!(at(4, 4), px(3, 2));
        assert_eq!(at(0, 0), px(1, 2));
        assert_eq!(at(5, 5), px(2, 1));
        assert!(mirror(&grid[1..], w, h, 0, 0, 1, 1, Mirror::Reflect).is_err());
    }

    fn gradient(w: u32, h: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                v.push((x * 255 / w.max(1)) as u8);
                v.push((y * 255 / h.max(1)) as u8);
                v.push(((x + y) * 255 / (w + h).max(1)) as u8);
            }
        }
        v
    }

    /// A 16 x 8 4:2:0 JPEG Pillow wrote, and the bytes Pillow (libjpeg-turbo)
    /// reads back from it: what every release's processor is given.
    fn a_jpeg_decodes_to_the_bytes_pillow_reads() {
        const JPEG: [u8; 350] = [
            255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0,
            67, 0, 13, 9, 10, 11, 10, 8, 13, 11, 10, 11, 14, 14, 13, 15, 19, 32, 21, 19, 18, 18,
            19, 39, 28, 30, 23, 32, 46, 41, 49, 48, 46, 41, 45, 44, 51, 58, 74, 62, 51, 54, 70, 55,
            44, 45, 64, 87, 65, 70, 76, 78, 82, 83, 82, 50, 62, 90, 97, 90, 80, 96, 74, 81, 82, 79,
            255, 219, 0, 67, 1, 14, 14, 14, 19, 17, 19, 38, 21, 21, 38, 79, 53, 45, 53, 79, 79, 79,
            79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79,
            79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79,
            79, 79, 79, 255, 192, 0, 17, 8, 0, 8, 0, 16, 3, 1, 34, 0, 2, 17, 1, 3, 17, 1, 255, 196,
            0, 22, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 5, 255, 196, 0, 31, 16,
            0, 2, 1, 4, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 17, 18, 33, 35, 81,
            129, 255, 196, 0, 20, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 255, 196,
            0, 28, 17, 0, 2, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 3, 4, 33, 5, 17,
            113, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0, 150, 219, 6, 34, 94, 76, 2, 170,
            141, 146, 122, 0, 123, 53, 169, 109, 30, 54, 4, 87, 146, 250, 18, 9, 215, 141, 185,
            232, 252, 221, 41, 73, 126, 77, 215, 218, 193, 156, 232, 245, 175, 33, 112, 46, 247,
            144, 24, 207, 255, 217,
        ];
        const PILLOW: [u8; 384] = [
            0, 8, 235, 0, 7, 241, 17, 12, 255, 44, 27, 255, 66, 39, 238, 80, 43, 218, 91, 45, 213,
            101, 50, 205, 124, 67, 208, 128, 68, 192, 145, 77, 186, 165, 87, 199, 178, 79, 222,
            185, 73, 217, 203, 85, 207, 225, 103, 212, 0, 33, 239, 22, 47, 255, 41, 53, 255, 46,
            43, 255, 52, 40, 210, 71, 49, 194, 96, 64, 201, 113, 73, 198, 113, 70, 178, 120, 71,
            163, 136, 78, 152, 159, 88, 166, 180, 92, 196, 199, 96, 203, 216, 107, 190, 230, 116,
            186, 0, 59, 224, 21, 78, 247, 40, 81, 255, 43, 71, 232, 55, 72, 186, 82, 88, 174, 107,
            100, 178, 117, 102, 167, 140, 118, 165, 149, 120, 148, 156, 120, 124, 167, 116, 121,
            185, 115, 143, 205, 120, 149, 217, 122, 128, 216, 117, 112, 3, 100, 215, 8, 99, 216,
            22, 98, 220, 44, 106, 207, 72, 122, 175, 93, 129, 155, 102, 124, 145, 107, 117, 127,
            115, 116, 111, 136, 129, 103, 158, 137, 90, 175, 139, 91, 201, 143, 119, 234, 159, 136,
            254, 170, 126, 255, 168, 115, 14, 151, 206, 6, 137, 193, 19, 134, 191, 50, 150, 182,
            71, 158, 142, 78, 148, 111, 92, 143, 110, 115, 150, 117, 129, 152, 108, 160, 168, 108,
            187, 182, 100, 204, 179, 97, 220, 169, 116, 241, 171, 122, 255, 179, 115, 255, 186,
            114, 3, 174, 184, 10, 173, 182, 30, 178, 182, 52, 184, 163, 63, 178, 111, 73, 170, 89,
            105, 180, 115, 147, 200, 144, 141, 176, 120, 171, 187, 124, 208, 206, 123, 236, 210,
            133, 248, 194, 148, 255, 180, 146, 255, 186, 142, 255, 202, 152, 0, 190, 169, 19, 205,
            181, 39, 210, 176, 48, 201, 144, 69, 205, 105, 99, 215, 108, 117, 203, 128, 122, 182,
            130, 186, 222, 184, 192, 206, 170, 211, 201, 150, 226, 188, 151, 211, 141, 141, 178,
            84, 102, 174, 59, 74, 190, 66, 77, 15, 221, 183, 40, 239, 196, 47, 229, 178, 44, 211,
            133, 83, 230, 113, 127, 251, 131, 103, 196, 116, 45, 109, 59, 29, 68, 39, 40, 52, 28,
            80, 67, 33, 137, 94, 75, 162, 84, 108, 155, 50, 93, 167, 42, 86, 195, 60, 103,
        ];
        let (rgb, w, h) = decode(&JPEG).expect("a JPEG decodes");
        assert_eq!((w, h), (16, 8));
        assert_eq!(rgb, PILLOW);
    }

    /// A 3 x 2 PNG of six shades carrying each EXIF orientation in an `eXIf`
    /// chunk, and the shades Pillow's `ImageOps.exif_transpose` lays out.
    fn a_picture_turns_upright_as_its_exif_says() {
        let upright: [&[&[u8]]; 8] = [
            &[&[0, 1, 2], &[3, 4, 5]],
            &[&[2, 1, 0], &[5, 4, 3]],
            &[&[5, 4, 3], &[2, 1, 0]],
            &[&[3, 4, 5], &[0, 1, 2]],
            &[&[0, 3], &[1, 4], &[2, 5]],
            &[&[3, 0], &[4, 1], &[5, 2]],
            &[&[5, 2], &[4, 1], &[3, 0]],
            &[&[2, 5], &[1, 4], &[0, 3]],
        ];
        let shades: Vec<u8> = (0..6u8).flat_map(|i| [i * 40; 3]).collect();
        let plain = png(&shades, None, 3, 2).expect("six shades encode");
        for (k, want) in (1u8..).zip(upright) {
            // A big-endian TIFF of one entry: orientation, a short, `k`.
            let mut exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".to_vec();
            exif.extend([k, 0, 0, 0, 0, 0, 0]);
            let mut chunk = b"eXIf".to_vec();
            chunk.extend(&exif);
            // After the signature and the header, ahead of the pixels.
            let mut bytes = plain[..33].to_vec();
            bytes.extend(u32::try_from(exif.len()).unwrap().to_be_bytes());
            bytes.extend(&chunk);
            bytes.extend(crc32(&chunk).to_be_bytes());
            bytes.extend(&plain[33..]);
            let (rgb, w, h) = decode(&bytes).expect("an oriented png decodes");
            let got: Vec<Vec<u8>> = rgb
                .chunks(3 * w as usize)
                .map(|row| row.iter().step_by(3).map(|v| v / 40).collect())
                .collect();
            assert_eq!(
                (got.len(), w),
                (want.len(), want[0].len() as u32),
                "orientation {k}"
            );
            assert_eq!(got, want, "orientation {k}");
            assert_eq!(h as usize, want.len());
        }
    }

    fn crc32(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(!0u32, |c, &b| {
            (0..8).fold(c ^ u32::from(b), |c, _| {
                (c >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(c & 1))
            })
        })
    }

    fn jpeg_and_webp_carry_the_same_picture() {
        let (w, h) = (16, 8);
        let src = gradient(w, h);

        let j = jpeg(&src, w, h).expect("jpeg");
        assert_eq!(&j[..2], b"\xff\xd8", "SOI");
        let back = image::load_from_memory(&j).expect("decode jpeg").to_rgb8();
        assert_eq!(back.dimensions(), (w, h));

        let wp = webp(&src, None, w, h).expect("webp");
        assert_eq!(&wp[..4], b"RIFF");
        assert_eq!(&wp[8..12], b"WEBP");
    }
}
