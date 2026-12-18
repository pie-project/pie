use image::AnimationDecoder;
use image::codecs::gif::GifDecoder;

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub timestamp: f32,
}

pub fn frames(bytes: &[u8]) -> Result<Vec<Frame>, String> {
    let decoder =
        GifDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| format!("gif decode: {e}"))?;
    let decoded = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| format!("gif frames: {e}"))?;
    if decoded.is_empty() {
        return Err("gif has no frames".into());
    }
    let mut frames = Vec::with_capacity(decoded.len());
    let mut shown_ms = 0.0f32;
    for frame in decoded {
        let (num, den) = frame.delay().numer_denom_ms();
        let frame_ms = num as f32 / den as f32;
        let rgb = image::DynamicImage::ImageRgba8(frame.into_buffer()).to_rgb8();
        let (width, height) = (rgb.width(), rgb.height());
        frames.push(Frame {
            rgb: rgb.into_raw(),
            width,
            height,
            timestamp: shown_ms / 1000.0,
        });
        shown_ms += frame_ms;
    }
    Ok(frames)
}
