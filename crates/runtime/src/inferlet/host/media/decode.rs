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

/// `src` resampled by `filter` to `h` × `w`: the host's `frames.resize`.
#[must_use]
pub fn resized(src: &Rgb8, (h, w): (u32, u32), filter: media::still::Filter) -> Rgb8 {
    if (src.h, src.w) == (h, w) {
        return src.clone();
    }
    let data = media::still::resize(&src.data, src.w, src.h, w, h, filter)
        .expect("an Rgb8 always holds h · w · 3 bytes");
    Rgb8 { h, w, data }
}

/// The `h` × `w` window of `src` whose top left is `(top, left)`, `fill`
/// past it: the host's `frames.crop`.
#[must_use]
pub fn cropped(src: &Rgb8, (top, left): (i64, i64), (h, w): (u32, u32), fill: [u8; 3]) -> Rgb8 {
    let data = media::still::crop(&src.data, src.w, src.h, left, top, w, h, fill)
        .expect("an Rgb8 always holds h · w · 3 bytes");
    Rgb8 { h, w, data }
}
