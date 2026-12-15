use media::front::{Fault, Rgb8};

pub fn decode(bytes: &[u8]) -> media::front::Result<Rgb8> {
    if bytes.is_empty() {
        return Err(Fault::Decode(
            "no bytes: an empty payload is no image".into(),
        ));
    }
    let (rgb, width, height) = media::still::decode(bytes).map_err(|e| {
        Fault::Decode(format!(
            "the bytes are not an image this front-end reads: {e}"
        ))
    })?;
    Rgb8::new(height, width, rgb)
}

#[must_use]
pub fn resize_exact(src: &Rgb8, th: u32, tw: u32) -> Rgb8 {
    if src.h == th && src.w == tw {
        return src.clone();
    }
    resampled(src, (th, tw), media::still::Filter::Bicubic)
}

fn resampled(src: &Rgb8, (h, w): (u32, u32), filter: media::still::Filter) -> Rgb8 {
    let data = media::still::resize(&src.data, src.w, src.h, w, h, filter)
        .expect("an Rgb8 always holds h · w · 3 bytes");
    Rgb8 { h, w, data }
}

/// `src` as `how` lays it out: resampled, and set on its canvas.
#[must_use]
pub fn laid(src: &Rgb8, how: &poem::star::Laid) -> Rgb8 {
    use media::still::Filter;
    let still = if (src.h, src.w) == how.still {
        src.clone()
    } else {
        let filter = match how.filter {
            poem::star::Filter::Bicubic => Filter::Bicubic,
            poem::star::Filter::Bilinear => Filter::Bilinear,
            poem::star::Filter::Bilinear4 => Filter::Bilinear4,
        };
        resampled(src, how.still, filter)
    };
    if how.still == how.canvas {
        return still;
    }
    let (h, w) = how.canvas;
    let mut data = how.fill.repeat(h as usize * w as usize);
    let (top, left) = (how.at.0 as usize, how.at.1 as usize);
    let row = still.w as usize * 3;
    for (y, pixels) in still.data.chunks_exact(row).enumerate() {
        let at = ((top + y) * w as usize + left) * 3;
        data[at..at + row].copy_from_slice(pixels);
    }
    Rgb8 { h, w, data }
}
