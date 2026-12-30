use std::sync::atomic::{AtomicBool, Ordering};

use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, ImageDecoder};

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub timestamp: f32,
}

/// The most bytes of RGB a GIF's frames are decoded into, all of them.
const MOST: usize = 1 << 30;

/// Each frame of a GIF as `each` takes it, its RGB and how many milliseconds
/// it is shown, until one is refused or `gone` is set; none held but the one
/// read.
///
/// # Errors
///
/// Bytes that are no GIF, one of no frame, or what `each` refuses.
pub fn each(
    bytes: &[u8],
    gone: &AtomicBool,
    mut each: impl FnMut(crate::front::Rgb8, f32) -> Result<(), String>,
) -> Result<(), String> {
    let mut decoder =
        GifDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| format!("gif decode: {e}"))?;
    decoder
        .set_limits(image::Limits::default())
        .map_err(|e| format!("gif decode: {e}"))?;
    let mut read = false;
    for frame in decoder.into_frames() {
        if gone.load(Ordering::Relaxed) {
            return Err("gif: no one waits for its frames".into());
        }
        let frame = frame.map_err(|e| format!("gif frames: {e}"))?;
        let (num, den) = frame.delay().numer_denom_ms();
        let rgb = image::DynamicImage::ImageRgba8(frame.into_buffer()).to_rgb8();
        let (w, h) = rgb.dimensions();
        let data = rgb.into_raw();
        each(crate::front::Rgb8 { h, w, data }, num as f32 / den as f32)?;
        read = true;
    }
    read.then_some(()).ok_or_else(|| "gif has no frames".into())
}

/// Every frame of a GIF, refused past [`MOST`] bytes of them, read until
/// `gone` is set.
///
/// # Errors
///
/// As [`each`]'s, or a GIF of too many.
pub fn frames(bytes: &[u8], gone: &AtomicBool) -> Result<Vec<Frame>, String> {
    let (mut frames, mut held, mut shown_ms) = (Vec::new(), 0usize, 0.0f32);
    each(bytes, gone, |rgb, ms| {
        held += rgb.data.len();
        if held > MOST {
            return Err(format!(
                "a gif past the {MOST} bytes its frames may decode into: send fewer or smaller ones"
            ));
        }
        frames.push(Frame {
            rgb: rgb.data,
            width: rgb.w,
            height: rgb.h,
            timestamp: shown_ms / 1000.0,
        });
        shown_ms += ms;
        Ok(())
    })?;
    Ok(frames)
}
