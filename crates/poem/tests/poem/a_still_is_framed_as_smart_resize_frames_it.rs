//! `resize.smart` frames a still as the release's processor does, a side
//! halfway between two multiples to the even one: held to frames recorded
//! from `transformers` (`tests/fixtures/smart_resize`).

use poem::star::Resize;
use serde_json::Value;

#[test]
fn a_still_is_framed_as_smart_resize_frames_it() {
    let recorded: Value =
        serde_json::from_str(include_str!("../fixtures/smart_resize/frames.json")).unwrap();
    let of = |v: &Value| v.as_u64().unwrap();
    let sides: Vec<u32> = (recorded["sides"].as_array().unwrap().iter())
        .map(|s| of(s) as u32)
        .collect();
    for kind in recorded["kinds"].as_array().unwrap() {
        let smart = Resize::Smart {
            factor: of(&kind["factor"]) as u32,
            min_pixels: of(&kind["min_pixels"]),
            max_pixels: of(&kind["max_pixels"]),
            min_side: kind["min_side"].as_u64().map(|side| side as u32),
        };
        for (i, &h) in sides.iter().enumerate() {
            for (j, &w) in sides.iter().enumerate() {
                let want = kind["frames"][i][j]
                    .as_array()
                    .map(|f| (of(&f[0]) as u32, of(&f[1]) as u32));
                assert_eq!(smart.frame(h, w).ok(), want, "{smart:?}: {h} x {w}");
            }
        }
    }
}
