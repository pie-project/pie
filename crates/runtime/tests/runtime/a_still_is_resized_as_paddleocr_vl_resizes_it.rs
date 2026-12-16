//! The host resizes a still as PaddleOCR-VL's release's processor does, a
//! line of text a pixel high and a still under 28 pixels a side included:
//! every pixel within what the two bicubics differ by, against what
//! `tests/fixtures/stills_paddleocr_vl/record.py` recorded. The size each is
//! read at is the chat drivers' `vision`'s, held to the same stills there.

use std::path::PathBuf;

use media::front::Rgb8;
use media::still::Filter;
use runtime::inferlet::media_decode as decode;

/// The still `record.py` draws.
fn still(h: u32, w: u32) -> Rgb8 {
    let mut data = Vec::with_capacity((h * w * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let ring = (x * x + y * y) / 64 % 256;
            let ring = if ring < 128 { ring } else { 255 - ring } * 2;
            let squares = (x / 9 + y / 9) % 2 * 180 + y * 75 / h;
            data.extend([x * 255 / w, squares, ring].map(|v| u8::try_from(v).unwrap()));
        }
    }
    Rgb8::new(h, w, data).unwrap()
}

#[test]
fn a_still_is_resized_as_paddleocr_vl_resizes_it() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for (h, w) in [(1, 148), (148, 1), (27, 27), (28, 28), (120, 200)] {
        let name = format!("{h}x{w}");
        let png = root.join(format!("tests/fixtures/stills_paddleocr_vl/{name}.png"));
        let was = decode::decode(&std::fs::read(png).unwrap()).unwrap();
        let (th, tw) = (was.h, was.w);
        let is = decode::resized(&still(h, w), (th, tw), Filter::Bicubic);
        let apart: Vec<u32> = (is.data.iter().zip(&was.data))
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .collect();
        let most = *apart.iter().max().unwrap();
        let mean = f64::from(apart.iter().sum::<u32>()) / apart.len() as f64;
        println!("{name}: to {th} x {tw}, most {most}, mean {mean:.4}");
        assert!(
            most <= 2 && mean <= 0.05,
            "{name}: most {most}, mean {mean:.4}"
        );
    }
}
