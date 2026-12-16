//! PaddleOCR-VL's program resizes a still as its release's processor does,
//! a line of text a pixel high and a still under 28 pixels a side included:
//! the size, and every pixel within what the two bicubics differ by, against
//! what `tests/fixtures/stills_paddleocr_vl/record.py` recorded.

use std::path::PathBuf;

use media::front::Rgb8;
use poem::star::{Knobs, Media, Program, Source};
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
    let models = Source::dir(root.join("../../models"));
    let program = Program::open(&models, "paddleocr_vl_1p8.poem").unwrap();
    let media = program.media(&Knobs::default());
    let Some(Media::Image(image)) = media.get("vision") else {
        panic!("PaddleOCR-VL reads stills");
    };
    for (h, w) in [(1, 148), (148, 1), (27, 27), (28, 28), (120, 200)] {
        let name = format!("{h}x{w}");
        let png = root.join(format!("tests/fixtures/stills_paddleocr_vl/{name}.png"));
        let was = decode::decode(&std::fs::read(png).unwrap()).unwrap();
        let (th, tw) = image.resize.frame(h, w).unwrap();
        assert_eq!((th, tw), (was.h, was.w), "{name}");
        let is = decode::resize_exact(&still(h, w), th, tw);
        let apart: Vec<u32> = (is.data.iter().zip(&was.data))
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .collect();
        let most = *apart.iter().max().unwrap();
        let mean = f64::from(apart.iter().sum::<u32>()) / apart.len() as f64;
        println!("{name}: to {th} x {tw}, most {most}, mean {mean:.4}");
        // The processor's bicubic clamps and rounds to bytes between its two
        // passes and the host's does not: where both passes overshoot, at a
        // hard edge's corner, they part by up to 14.
        assert!(
            most <= 14 && mean <= 0.09,
            "{name}: most {most}, mean {mean:.4}"
        );
    }
}
