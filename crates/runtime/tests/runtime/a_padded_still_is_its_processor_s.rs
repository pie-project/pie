//! A still laid on a padded canvas is the one its reference processor lays:
//! the size of the canvas and every pixel of it, against what
//! `tests/fixtures/stills/record.py` recorded. Where the still is not
//! scaled, exactly; where it is, within what the two resamplers differ by.

use std::path::PathBuf;

use media::front::Rgb8;
use poem::star::{Filter, Knobs, Media, Pad, Place, Program, Resize, Round, Source};
use runtime::inferlet::media_decode as decode;

fn root(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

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

/// GLM-5.3-Flash's resize, as its program states it.
fn glm5_next() -> Resize {
    let program = Program::open(&Source::dir(root("../../models")), "glm53_flash.poem").unwrap();
    let mut media = program.media(&Knobs::default());
    let Some(Media::Image(image)) = media.remove("vision") else {
        panic!("GLM-5.3-Flash reads stills");
    };
    image.resize
}

fn on_a_square(side: u32, place: Place, fill: u8, round: Round, filter: Filter) -> Resize {
    Resize::Pad {
        canvas: Box::new(Resize::Fixed {
            height: side,
            width: side,
        }),
        pad: Pad {
            enlarge_below: None,
            place,
            fill: [fill; 3],
            round,
            filter,
        },
    }
}

#[test]
fn a_padded_still_is_its_processor_s() {
    let fixtures = root("tests/fixtures/stills");
    let rows = std::fs::read_to_string(fixtures.join("stills.json")).unwrap();
    let rows: Vec<serde_json::Value> = serde_json::from_str(&rows).unwrap();
    assert_eq!(rows.len(), 13);
    let mut far = Vec::new();
    for row in &rows {
        let name = row["name"].as_str().unwrap();
        let pair = |key: &str| {
            let of = |i: usize| u32::try_from(row[key][i].as_u64().unwrap()).unwrap();
            (of(0), of(1))
        };
        let side = pair("canvas").0;
        let resize = match name.rsplit_once('_').unwrap().0 {
            "glm5_next" => glm5_next(),
            "openpi" => on_a_square(side, Place::Center, 0, Round::DownRatio, Filter::Bilinear4),
            "lerobot" => on_a_square(side, Place::End, 0, Round::DownRatio, Filter::Bilinear4),
            "pil" => on_a_square(side, Place::Center, 127, Round::Nearest, Filter::Bicubic),
            other => panic!("`{other}`"),
        };
        let (h, w) = pair("still");
        let laid = resize.laid(h, w).unwrap();
        assert_eq!(laid.canvas, pair("canvas"), "{name}");
        let is = decode::laid(&still(h, w), &laid);
        assert_eq!((is.h, is.w), laid.canvas, "{name}");
        let is: Vec<u8> = match row["blocks"].as_array() {
            None => is.data,
            Some(blocks) => (blocks.iter())
                .flat_map(|b| {
                    let of = |i: usize| usize::try_from(b[i].as_u64().unwrap()).unwrap() * 28;
                    let (top, left) = (of(0), of(1));
                    (top..top + 28).map(move |y| (y, left))
                })
                .flat_map(|(y, left)| {
                    let at = (y * is.w as usize + left) * 3;
                    is.data[at..at + 28 * 3].to_vec()
                })
                .collect(),
        };
        let png = std::fs::read(fixtures.join(format!("{name}.png"))).unwrap();
        let (was, _, _) = media::still::decode(&png).unwrap();
        assert_eq!(is.len(), was.len(), "{name}");
        let apart: Vec<u32> = (is.iter().zip(&was))
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .collect();
        let most = *apart.iter().max().unwrap();
        let mean = f64::from(apart.iter().sum::<u32>()) / apart.len() as f64;
        println!(
            "{name}: scaled {:?} to {:?}, most {most}, mean {mean:.4}",
            (h, w),
            laid.still
        );
        let (allowed, on_average) = if laid.still == (h, w) {
            (0, 0.0)
        } else {
            scaled(laid.filter)
        };
        if most > allowed || mean > on_average {
            far.push(format!("{name}: most {most}, mean {mean:.4}"));
        }
    }
    assert!(far.is_empty(), "{far:#?}");
}

/// How far, of 255, a channel of a still scaled by `filter` may lie from its
/// processor's: at most, and on average over the canvas.
///
/// The processors' bicubic (Pillow's, and torchvision's on bytes) rounds to
/// bytes, 0 to 255, between its two passes. The host's keeps what overshoots
/// there, so the two part at the corners of hard edges: by 9 at most and
/// 0.0851 on average over the stills recorded. Linear overshoots nowhere, and
/// parts by the last rounding.
fn scaled(filter: Filter) -> (u32, f64) {
    match filter {
        Filter::Bicubic => (9, 0.09),
        Filter::Bilinear | Filter::Bilinear4 => (1, 0.02),
    }
}
