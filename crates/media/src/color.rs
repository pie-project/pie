#[inline]
fn chroma(r: i32, g: i32, b: i32) -> (u8, u8) {
    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    (u.clamp(0, 255) as u8, v.clamp(0, 255) as u8)
}

#[inline]
fn luma(r: i32, g: i32, b: i32) -> u8 {
    (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8
}

#[inline]
fn block_mean(rgb: &[u8], width: usize, x: usize, y: usize) -> (i32, i32, i32) {
    let mut acc = [0i32; 3];
    for dy in 0..2 {
        for dx in 0..2 {
            let p = ((y + dy) * width + (x + dx)) * 3;
            acc[0] += rgb[p] as i32;
            acc[1] += rgb[p + 1] as i32;
            acc[2] += rgb[p + 2] as i32;
        }
    }
    ((acc[0] + 2) / 4, (acc[1] + 2) / 4, (acc[2] + 2) / 4)
}

pub fn rgb8_to_i420(rgb: &[u8], width: usize, height: usize, out: &mut Vec<u8>) {
    debug_assert_eq!(rgb.len(), width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let p = (y * width + x) * 3;
            out.push(luma(rgb[p] as i32, rgb[p + 1] as i32, rgb[p + 2] as i32));
        }
    }
    let mut vs = Vec::with_capacity(width * height / 4);
    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(2) {
            let (r, g, b) = block_mean(rgb, width, x, y);
            let (u, v) = chroma(r, g, b);
            out.push(u);
            vs.push(v);
        }
    }
    out.extend_from_slice(&vs);
}

/// How a picture's YUV states its colours: the weights, in 256ths, of luma,
/// and of chroma in red, green (Cb's and Cr's) and blue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    black: i32,
    luma: i32,
    red: i32,
    green: (i32, i32),
    blue: i32,
}

impl Matrix {
    /// BT.601, 16 to 235: what a stream stating none is read by.
    pub const BT601: Matrix = Matrix {
        black: 16,
        luma: 298,
        red: 409,
        green: (100, 208),
        blue: 516,
    };

    /// The matrix `matrix_coefficients` numbers (H.273), over `full` range
    /// or 16 to 235.
    #[must_use]
    pub fn of(coefficients: u32, full: bool) -> Matrix {
        let (red, blue) = match coefficients {
            1 => (0.2126, 0.0722),
            4 => (0.30, 0.11),
            7 => (0.212, 0.087),
            9 | 10 => (0.2627, 0.0593),
            _ if !full => return Matrix::BT601,
            _ => (0.299, 0.114),
        };
        let green = 1.0 - red - blue;
        let (luma, chroma) = match full {
            true => (1.0, 1.0),
            false => (255.0 / 219.0, 255.0 / 224.0),
        };
        let weight = |w: f64| (w * chroma * 256.0).round() as i32;
        Matrix {
            black: if full { 0 } else { 16 },
            luma: (luma * 256.0f64).round() as i32,
            red: weight(2.0 * (1.0 - red)),
            green: (
                weight(2.0 * (1.0 - blue) * blue / green),
                weight(2.0 * (1.0 - red) * red / green),
            ),
            blue: weight(2.0 * (1.0 - blue)),
        }
    }
}

/// Planes of 4:2:0, chroma's sides half of luma's rounded up, as RGB.
pub fn yuv420_to_rgb8(
    [ys, us, vs]: [&[u8]; 3],
    (width, height): (usize, usize),
    by: Matrix,
    out: &mut Vec<u8>,
) {
    let half = width.div_ceil(2);
    for y in 0..height {
        for x in 0..width {
            let c = by.luma * (i32::from(ys[y * width + x]) - by.black);
            let at = (y / 2) * half + x / 2;
            let (d, e) = (i32::from(us[at]) - 128, i32::from(vs[at]) - 128);
            for v in [
                c + by.red * e,
                c - by.green.0 * d - by.green.1 * e,
                c + by.blue * d,
            ] {
                out.push(((v + 128) >> 8).clamp(0, 255) as u8);
            }
        }
    }
}

pub fn i420_to_rgb8(yuv: &[u8], width: usize, height: usize, out: &mut Vec<u8>) {
    let (ys, chroma) = yuv.split_at(width * height);
    let (us, vs) = chroma.split_at(width * height / 4);
    yuv420_to_rgb8([ys, us, vs], (width, height), Matrix::BT601, out);
}

pub fn rgb8_to_nv12_pitched(rgb: &[u8], width: usize, height: usize, pitch: usize, dst: &mut [u8]) {
    debug_assert_eq!(rgb.len(), width * height * 3);
    debug_assert!(pitch >= width);
    debug_assert!(dst.len() >= pitch * height + pitch * height / 2);
    for y in 0..height {
        let row = &mut dst[y * pitch..y * pitch + width];
        for (x, cell) in row.iter_mut().enumerate() {
            let p = (y * width + x) * 3;
            *cell = luma(rgb[p] as i32, rgb[p + 1] as i32, rgb[p + 2] as i32);
        }
    }
    let uv_base = pitch * height;
    for y in (0..height).step_by(2) {
        let row = uv_base + (y / 2) * pitch;
        for x in (0..width).step_by(2) {
            let (r, g, b) = block_mean(rgb, width, x, y);
            let (u, v) = chroma(r, g, b);
            dst[row + x] = u;
            dst[row + x + 1] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_every_case() {
        grey_is_grey_in_both_layouts();
        primaries_land_where_bt601_puts_them();
    }

    fn grey_is_grey_in_both_layouts() {
        let rgb = vec![128u8; 4 * 4 * 3];
        let mut i420 = Vec::new();
        rgb8_to_i420(&rgb, 4, 4, &mut i420);
        assert_eq!(i420.len(), 16 + 4 + 4);
        assert!(i420[16..].iter().all(|&c| c == 128));

        let mut nv12 = vec![0u8; 8 * 4 + 8 * 2];
        rgb8_to_nv12_pitched(&rgb, 4, 4, 8, &mut nv12);
        assert_eq!(i420[0], nv12[0]);
        for y in 0..2 {
            for x in 0..4 {
                assert_eq!(nv12[8 * 4 + y * 8 + x], 128);
            }
        }
    }

    fn primaries_land_where_bt601_puts_them() {
        let rgb = [255u8, 0, 0].repeat(4);
        let mut out = Vec::new();
        rgb8_to_i420(&rgb, 2, 2, &mut out);
        assert_eq!(out[0], 82);
        assert!(out[4] < 100, "U for red should sit below neutral");
        assert!(out[5] > 200, "V for red should sit above neutral");
    }
}
