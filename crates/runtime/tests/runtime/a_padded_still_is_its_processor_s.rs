//! A still the host resizes and lays on a padded canvas is the one its
//! reference processor lays: every pixel of the canvas, against what
//! `tests/fixtures/stills/record.py` recorded. Where the still is not
//! scaled, exactly; where it is, within what the two resamplers differ by.
//! The canvas each is laid on is the fixture's (GLM-5.3-Flash's is the chat
//! drivers' `vision`'s, held to the same stills there).

use std::path::PathBuf;

use media::front::Rgb8;
use media::still::Filter;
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

/// Where a still lies on its canvas.
#[derive(Clone, Copy)]
enum Place {
    Start,
    Center,
    End,
}

/// How a scaled side, and a centered offset, come to whole pixels: down,
/// the side its length times the lesser of canvas over still (`Down`) or
/// over the greater of still over canvas (`DownRatio`); or to the nearest,
/// a half to the even one.
#[derive(Clone, Copy)]
enum Round {
    Down,
    DownRatio,
    Nearest,
}

/// How each processor lays an `h` x `w` still on its `canvas`, as the chat
/// drivers' `vision` lays GLM-5.3-Flash's: the scaled still's size and its
/// `(top, left)`. A still of `least` pixels or more is only ever scaled
/// down.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn laid(
    (h, w): (u32, u32),
    (ch, cw): (u32, u32),
    least: Option<u64>,
    place: Place,
    round: Round,
) -> ((u32, u32), (u32, u32)) {
    let mut scale = (f64::from(ch) / f64::from(h)).min(f64::from(cw) / f64::from(w));
    let mut ratio = (f64::from(h) / f64::from(ch)).max(f64::from(w) / f64::from(cw));
    if least.is_some_and(|least| u64::from(h) * u64::from(w) >= least) {
        scale = scale.min(1.0);
        ratio = ratio.max(1.0);
    }
    let whole = |x: f64| match round {
        Round::Down | Round::DownRatio => x.floor(),
        Round::Nearest => x.round_ties_even(),
    };
    let scaled = |x: u32| match round {
        Round::DownRatio => f64::from(x) / ratio,
        Round::Down | Round::Nearest => f64::from(x) * scale,
    };
    let side = |x: u32, most: u32| (whole(scaled(x)) as u32).clamp(1, most);
    let still = (side(h, ch), side(w, cw));
    let offset = |left: u32| match place {
        Place::Start => 0,
        Place::Center => whole(f64::from(left) / 2.0) as u32,
        Place::End => left,
    };
    (still, (offset(ch - still.0), offset(cw - still.1)))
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
        let (least, place, fill, round, filter) = match name.rsplit_once('_').unwrap().0 {
            "glm5_next" => (
                Some(16 * 28 * 28),
                Place::Start,
                0,
                Round::Down,
                Filter::Bicubic,
            ),
            "openpi" => (
                None,
                Place::Center,
                0,
                Round::DownRatio,
                Filter::BilinearNoAntialias,
            ),
            "lerobot" => (
                None,
                Place::End,
                0,
                Round::DownRatio,
                Filter::BilinearNoAntialias,
            ),
            "pil" => (None, Place::Center, 127, Round::Nearest, Filter::Bicubic),
            other => panic!("`{other}`"),
        };
        let (h, w) = pair("still");
        let canvas = pair("canvas");
        let (scaled_to, (top, left)) = laid((h, w), canvas, least, place, round);
        let is = still(h, w);
        let is = if scaled_to == (h, w) {
            is
        } else {
            decode::resized(&is, scaled_to, filter)
        };
        let at = (-i64::from(top), -i64::from(left));
        let is = decode::cropped(&is, at, canvas, [fill; 3]);
        assert_eq!((is.h, is.w), canvas, "{name}");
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
            "{name}: scaled {:?} to {scaled_to:?}, most {most}, mean {mean:.4}",
            (h, w),
        );
        let (allowed, on_average) = if scaled_to == (h, w) {
            (0, 0.0)
        } else {
            scaled(filter)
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
/// The processors' covering filters (Pillow's, and torchvision's on bytes)
/// round to bytes between their two passes, as the host's do, and so part by
/// the roundings alone.
fn scaled(filter: Filter) -> (u32, f64) {
    match filter {
        Filter::Bicubic => (2, 0.05),
        Filter::Bilinear | Filter::BilinearNoAntialias => (1, 0.02),
        other => panic!("no processor here scales by {other:?}"),
    }
}
