use image::{ExtendedColorType, ImageEncoder};

const JPEG_QUALITY: u8 = 92;

pub fn png(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(rgb, width, height, ExtendedColorType::Rgb8)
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

pub fn decode(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("still decode failed on {} bytes: {e}", bytes.len()))?;
    let rgb = img.to_rgb8();
    let (width, height) = (rgb.width(), rgb.height());
    if width == 0 || height == 0 {
        return Err(format!("the decoded picture is {width}x{height}"));
    }
    Ok((rgb.into_raw(), width, height))
}

/// How a picture's pixels are resampled. Every filter but
/// [`Filter::BilinearNoAntialias`] is Pillow's: its weights over every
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
}

impl Filter {
    /// How far from a target pixel's center, in source pixels at scale one,
    /// the filter reads.
    fn support(self) -> f64 {
        match self {
            Filter::Box => 0.5,
            Filter::Bilinear | Filter::Hamming | Filter::BilinearNoAntialias => 1.0,
            Filter::Bicubic => 2.0,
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
            Filter::Bicubic => {
                let (a, x) = (-0.5, x.abs());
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
    if filter == Filter::BilinearNoAntialias {
        return Ok(unaliased(rgb, width, height, target_width, target_height));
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

/// [`Filter::BilinearNoAntialias`]: each target pixel between the four
/// source pixels about its center.
fn unaliased(
    rgb: &[u8],
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
) -> Vec<u8> {
    let (rows, cols) = (nearest(height, target_height), nearest(width, target_width));
    let at = |y: usize, x: usize, c: usize| f32::from(rgb[(y * width as usize + x) * 3 + c]);
    let mut out = Vec::with_capacity(rows.len() * cols.len() * 3);
    for &(y0, y1, fy) in &rows {
        for &(x0, x1, fx) in &cols {
            for c in 0..3 {
                let across = |y| at(y, x0, c) * (1.0 - fx) + at(y, x1, c) * fx;
                let v = across(y0) * (1.0 - fy) + across(y1) * fy;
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

/// For each of `to` pixels along a side, the two of `from` about its center
/// and how far it lies from the first to the second.
fn nearest(from: u32, to: u32) -> Vec<(usize, usize, f32)> {
    let scale = f64::from(from) / f64::from(to);
    (0..to)
        .map(|i| {
            let center = ((f64::from(i) + 0.5) * scale - 0.5).max(0.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let first = (center as usize).min(from as usize - 1);
            #[allow(clippy::cast_possible_truncation)]
            let past = (center - first as f64) as f32;
            (first, (first + 1).min(from as usize - 1), past)
        })
        .collect()
}

pub fn webp(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out)
        .write_image(rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| format!("webp encode failed: {e}"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_every_case() {
        a_png_decodes_back_to_the_pixels_it_encoded();
        a_resize_keeps_the_extent_it_was_asked_for();
        a_covering_resize_is_pillow_s_to_the_byte();
        a_crop_cuts_within_and_pads_past_the_picture();
        bytes_that_are_no_picture_are_refused_by_name();
        png_round_trips_a_gradient_exactly();
        jpeg_and_webp_carry_the_same_picture();
    }

    fn a_png_decodes_back_to_the_pixels_it_encoded() {
        let (w, h) = (7u32, 5u32);
        let rgb = gradient(w, h);
        let bytes = png(&rgb, w, h).expect("a gradient encodes");
        let (back, dw, dh) = decode(&bytes).expect("its own png decodes");
        assert_eq!((dw, dh), (w, h), "the extent survives the round trip");
        assert_eq!(back, rgb, "and so does every byte");
    }

    fn bytes_that_are_no_picture_are_refused_by_name() {
        let why = decode(b"not a picture, just some bytes").expect_err("no magic");
        assert!(why.contains("still decode failed"), "{why}");
        assert!(why.contains("30 bytes"), "the refusal counts them: {why}");
    }

    fn a_resize_keeps_the_extent_it_was_asked_for() {
        let (w, h) = (8u32, 4u32);
        let out = resize(&gradient(w, h), w, h, 4, 2, Filter::Bicubic).expect("a gradient resizes");
        assert_eq!(out.len(), 4 * 2 * 3, "the pixels the caller asked for");
        let why = resize(&[0, 0, 0], w, h, 4, 2, Filter::Bicubic)
            .expect_err("three bytes are no picture");
        assert!(why.contains("96 bytes and 3 arrived"), "{why}");
        // Eight columns of which every fourth is lit, shrunk to two: the two
        // middle ones of each four are read alone, or all four are.
        let lit: Vec<u8> = (0..8)
            .flat_map(|x| [255 * u8::from(x % 4 == 0); 3])
            .collect();
        let by = |filter| resize(&lit, 8, 1, 2, 1, filter).expect("resizes");
        assert_eq!(by(Filter::BilinearNoAntialias), [0; 6]);
        assert!(by(Filter::Bilinear).iter().all(|&v| v > 0));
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

    fn png_round_trips_a_gradient_exactly() {
        let (w, h) = (16, 9);
        let src = gradient(w, h);
        let bytes = png(&src, w, h).expect("encode");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let back = image::load_from_memory(&bytes).expect("decode").to_rgb8();
        assert_eq!(back.dimensions(), (w, h));
        assert_eq!(back.into_raw(), src, "png is lossless");
    }

    fn jpeg_and_webp_carry_the_same_picture() {
        let (w, h) = (16, 8);
        let src = gradient(w, h);

        let j = jpeg(&src, w, h).expect("jpeg");
        assert_eq!(&j[..2], b"\xff\xd8", "SOI");
        let back = image::load_from_memory(&j).expect("decode jpeg").to_rgb8();
        assert_eq!(back.dimensions(), (w, h));

        let wp = webp(&src, w, h).expect("webp");
        assert_eq!(&wp[..4], b"RIFF");
        assert_eq!(&wp[8..12], b"WEBP");
    }
}
