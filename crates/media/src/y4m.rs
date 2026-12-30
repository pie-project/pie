use super::color::{i420_to_rgb8, rgb8_to_i420};

pub fn frame_rate(fps: f32) -> (u32, u32) {
    if !fps.is_finite() || fps <= 0.0 {
        return (1, 1);
    }
    let num = (fps * 1000.0).round().max(1.0) as u32;
    (num, 1000)
}

pub fn encode(
    rgb: &[u8],
    width: u32,
    height: u32,
    count: u32,
    fps: f32,
) -> Result<Vec<u8>, String> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(format!(
            "y4m is 4:2:0 and needs even dimensions; this handle is {width}x{height}"
        ));
    }
    let (w, h, n) = (width as usize, height as usize, count as usize);
    let frame_bytes = w * h * 3;
    if rgb.len() != frame_bytes * n {
        return Err(format!(
            "y4m: {} bytes for {n} frames of {width}x{height} (expected {})",
            rgb.len(),
            frame_bytes * n
        ));
    }
    let (num, den) = frame_rate(fps);
    let mut out = Vec::with_capacity(64 + n * (6 + w * h * 3 / 2));
    out.extend_from_slice(
        format!("YUV4MPEG2 W{width} H{height} F{num}:{den} Ip A1:1 C420mpeg2\n").as_bytes(),
    );
    for f in 0..n {
        out.extend_from_slice(b"FRAME\n");
        rgb8_to_i420(&rgb[f * frame_bytes..(f + 1) * frame_bytes], w, h, &mut out);
    }
    Ok(out)
}

/// A stream's header, and where each of its frames' planes start.
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub width: u32,
    pub height: u32,
    /// 0 where it states none.
    pub fps: f64,
    pub frames: Vec<usize>,
}

/// The stream `bytes` hold, its frames found and none decoded.
///
/// # Errors
///
/// A malformed header or frame, a coding other than 8-bit 4:2:0, or no
/// frame.
pub fn read(bytes: &[u8]) -> Result<Stream, String> {
    let line = |at: usize| {
        let end = bytes[at..].iter().position(|&b| b == b'\n').map(|i| at + i);
        end.ok_or("y4m: a header line has no end".to_string())
    };
    let end = line(0)?;
    let (mut width, mut height, mut fps) = (0u32, 0u32, 0f64);
    let header = String::from_utf8_lossy(&bytes[..end]);
    for tag in header.split(' ').skip(1) {
        let mut chars = tag.chars();
        let (key, val) = (chars.next(), chars.as_str());
        match key {
            Some('W') => width = val.parse().map_err(|_| format!("y4m: bad width `{val}`"))?,
            Some('H') => {
                height = val
                    .parse()
                    .map_err(|_| format!("y4m: bad height `{val}`"))?
            }
            Some('F') => {
                let (n, d) = val.split_once(':').unwrap_or((val, "1"));
                fps = n.parse::<f64>().unwrap_or(0.0) / d.parse::<f64>().unwrap_or(1.0);
                if !fps.is_finite() || fps < 0.0 {
                    fps = 0.0;
                }
            }
            Some('C') if !matches!(val, "420" | "420jpeg" | "420mpeg2" | "420paldv") => {
                return Err(format!("y4m: colorspace `{val}` is not 8-bit 4:2:0"));
            }
            _ => {}
        }
    }
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(format!(
            "y4m: a 4:2:0 stream needs even dimensions, not {width}x{height}"
        ));
    }
    let (w, h) = (width as usize, height as usize);
    let plane = w
        .checked_mul(h)
        .and_then(|luma| luma.checked_add(luma / 2))
        .filter(|&plane| plane <= bytes.len())
        .ok_or_else(|| {
            format!(
                "y4m: no frame of {width}x{height} is in {} bytes",
                bytes.len()
            )
        })?;
    let (mut frames, mut at) = (Vec::new(), end + 1);
    while at < bytes.len() {
        let count = frames.len();
        if !bytes[at..].starts_with(b"FRAME") {
            return Err(format!("y4m: frame {count} does not start with FRAME"));
        }
        at = line(at)? + 1;
        if bytes.len() - at < plane {
            return Err(format!("y4m: frame {count} is cut short"));
        }
        frames.push(at);
        at += plane;
    }
    if frames.is_empty() {
        return Err("y4m: the stream has no frames".to_string());
    }
    Ok(Stream {
        width,
        height,
        fps,
        frames,
    })
}

impl Stream {
    /// Frame `index` of `bytes`, which it was read of, onto `out`.
    pub fn frame(&self, bytes: &[u8], index: usize, out: &mut Vec<u8>) {
        let (w, h) = (self.width as usize, self.height as usize);
        i420_to_rgb8(&bytes[self.frames[index]..][..w * h * 3 / 2], w, h, out);
    }
}

pub fn decode(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32, u32, f32), String> {
    let stream = read(bytes)?;
    let mut rgb = Vec::new();
    for index in 0..stream.frames.len() {
        stream.frame(bytes, index, &mut rgb);
    }
    let count = u32::try_from(stream.frames.len()).map_err(|_| "y4m: too many frames")?;
    Ok((rgb, stream.width, stream.height, count, stream.fps as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_no_encoder_writes_is_read_or_refused() {
        let clip = |header: &str| {
            let mut bytes = format!("YUV4MPEG2{header}\nFRAME\n").into_bytes();
            bytes.extend([128; 6]);
            decode(&bytes).map(|(rgb, w, h, count, fps)| (rgb.len(), w, h, count, fps))
        };
        assert_eq!(clip("  W2 H2 F30:1"), Ok((12, 2, 2, 1, 30.0)));
        assert_eq!(clip(" W2 H2 F30:0 \u{e9}"), Ok((12, 2, 2, 1, 0.0)));
        assert!(clip(" W4294967294 H4294967294").is_err());
        assert!(clip(" W2 H2 C420p10").is_err());
    }
}
