use serde_json::Value;

use super::*;

const QWEN: Frame = Frame::Smart {
    factor: 32,
    min_pixels: 65536,
    max_pixels: 16_777_216,
    min_side: None,
};

fn vision_of(format: &str) -> Option<Vision> {
    crate::formats::named::Format::named(format)
        .unwrap()
        .vision()
}

fn frame_of(format: &str) -> Frame {
    vision_of(format)
        .unwrap_or_else(|| panic!("`{format}` reads stills"))
        .frame
}

#[test]
fn a_still_is_framed_as_qwen_s_processor_frames_it() {
    // In bounds: each side rounded to the factor.
    assert_eq!(QWEN.size(480, 640).unwrap(), (480, 640));
    assert_eq!(QWEN.size(500, 333).unwrap(), (512, 320));
    // Too small: scaled up to the least area.
    assert_eq!(QWEN.size(10, 10).unwrap(), (256, 256));
    // Too large: scaled down within the most.
    let (h, w) = QWEN.size(8000, 6000).unwrap();
    assert!(u64::from(h) * u64::from(w) <= 16_777_216 && h % 32 == 0 && w % 32 == 0);
    assert!(QWEN.size(1, 201).is_err());
    assert!(QWEN.size(0, 10).is_err());
    assert_eq!(frame_of("qwen35"), QWEN);
    assert_eq!(QWEN.size(120, 200).unwrap(), (224, 352));
}

/// Held to frames recorded from `transformers`
/// (`tests/fixtures/smart_resize`), a side halfway between two multiples
/// to the even one.
#[test]
fn a_still_is_framed_as_smart_resize_frames_it() {
    let recorded: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/smart_resize/frames.json"
    ))
    .unwrap();
    let of = |v: &Value| v.as_u64().unwrap();
    let sides: Vec<u32> = (recorded["sides"].as_array().unwrap().iter())
        .map(|s| u32::try_from(of(s)).unwrap())
        .collect();
    for kind in recorded["kinds"].as_array().unwrap() {
        let smart = Frame::Smart {
            factor: u32::try_from(of(&kind["factor"])).unwrap(),
            min_pixels: of(&kind["min_pixels"]),
            max_pixels: of(&kind["max_pixels"]),
            min_side: kind["min_side"]
                .as_u64()
                .map(|side| u32::try_from(side).unwrap()),
        };
        for (i, &h) in sides.iter().enumerate() {
            for (j, &w) in sides.iter().enumerate() {
                let want = kind["frames"][i][j].as_array().map(|f| {
                    (
                        u32::try_from(of(&f[0])).unwrap(),
                        u32::try_from(of(&f[1])).unwrap(),
                    )
                });
                assert_eq!(smart.size(h, w).ok(), want, "{smart:?}: {h} x {w}");
            }
        }
    }
    // The kinds recorded are the families'.
    for format in ["qwen35", "qwen3_vl", "qwen25_vl", "paddleocr_vl"] {
        let Frame::Smart {
            factor,
            min_pixels,
            max_pixels,
            min_side,
        } = frame_of(format)
        else {
            panic!("`{format}` frames smart");
        };
        let recorded = recorded["kinds"].as_array().unwrap().iter().any(|kind| {
            (
                of(&kind["factor"]),
                of(&kind["min_pixels"]),
                of(&kind["max_pixels"]),
            ) == (u64::from(factor), min_pixels, max_pixels)
                && kind["min_side"].as_u64() == min_side.map(u64::from)
        });
        assert!(recorded, "{format}");
    }
}

#[test]
fn a_still_is_raised_to_whole_blocks_and_padded_as_glm_s_processor_pads_it() {
    let glm = frame_of("glm53_flash");
    // The release's processor's grids (transformers 5.27.1's
    // `Glm5NextImageProcessor`), in patches of 14.
    for (h, w, grid) in [
        (56, 56, (8, 8)),
        (112, 112, (8, 8)),
        (224, 224, (16, 16)),
        (336, 448, (24, 32)),
        (480, 640, (36, 46)),
        (512, 512, (38, 38)),
        (90, 70, (10, 8)),
        (2400, 3600, (146, 218)),
        (720, 1280, (52, 92)),
        (1080, 1920, (78, 138)),
        (3000, 4000, (154, 206)),
    ] {
        let laid = glm.laid(h, w).unwrap();
        assert_eq!(laid.canvas, (grid.0 * 14, grid.1 * 14), "{h} x {w}");
        assert_eq!(laid.at, (0, 0));
        assert!(laid.still.0 <= laid.canvas.0 && laid.still.1 <= laid.canvas.1);
    }
    // Scaled neither up nor down: its own pixels, and padding.
    assert_eq!(glm.laid(480, 640).unwrap().still, (480, 640));
    // Under the least area, scaled up to it; a sliver past the most is one
    // block.
    assert_eq!(glm.laid(56, 56).unwrap().still, (112, 112));
    assert_eq!(glm.size(1, 1_000_000).unwrap(), (28, 28));
    for empty in [(0, 4), (4, 0)] {
        assert!(glm.laid(empty.0, empty.1).is_err());
    }
}

/// Gemma 4's still budget: 280 soft tokens of 3x3 pooled 16-pixel patches,
/// its sides multiples of 48.
const GEMMA4: Frame = Frame::Budget {
    factor: 48,
    max_pixels: 280 * 9 * 256,
};

/// Gemma 4's still budget worked step by step in floats, the reference
/// `Frame::Budget` is held to.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]
fn gemma4_lambda(h: u32, w: u32) -> Option<(u64, u64)> {
    let (pool, patch, soft) = (3u64, 16u64, 280u64);
    let max_patches = soft * pool * pool;
    let side_mult = pool * patch;
    let target_px = max_patches * patch * patch;
    let (h, w) = (u64::from(h), u64::from(w));
    if h * w == 0 {
        return None;
    }
    let factor = (target_px as f64 / (h * w) as f64).sqrt();
    let down = |ideal: f64| ((ideal / side_mult as f64) as i64) as u64 * side_mult;
    let (mut th, mut tw) = (down(factor * h as f64), down(factor * w as f64));
    if th == 0 && tw == 0 {
        return None;
    }
    let max_side = (max_patches / (pool * pool)) * side_mult;
    if th == 0 {
        (th, tw) = (side_mult, (w / h * side_mult).min(max_side));
    } else if tw == 0 {
        (th, tw) = ((h / w * side_mult).min(max_side), side_mult);
    }
    (th * tw <= target_px).then_some((th, tw))
}

#[test]
fn a_still_is_framed_within_gemma_4_s_budget() {
    assert_eq!(frame_of("gemma4"), GEMMA4);
    assert_eq!(frame_of("gemma4_e"), GEMMA4);
    // In budget: the aspect kept, each side a multiple of 48.
    assert_eq!(GEMMA4.size(480, 640).unwrap(), (672, 912));
    assert_eq!(GEMMA4.size(120, 200).unwrap(), (576, 1008));
    assert_eq!(GEMMA4.size(1, 1).unwrap(), (768, 768));
    // Wide enough that one side truncates to nothing: one factor, the
    // other its multiple of the aspect, capped at 280 factors.
    assert_eq!(GEMMA4.size(20000, 100).unwrap(), (11328, 48));
    assert_eq!(GEMMA4.size(30000, 100).unwrap(), (13440, 48));
    assert_eq!(GEMMA4.size(100, 30000).unwrap(), (48, 13440));
    assert_eq!(GEMMA4.size(1, 100_000).unwrap(), (48, 13440));
    assert_eq!(GEMMA4.size(1000, 3000).unwrap(), (432, 1344));
    // An empty still is refused.
    assert!(GEMMA4.size(0, 10).is_err());
    assert!(GEMMA4.size(10, 0).is_err());
    // Both sides to nothing: only below one factor's square of budget.
    assert!(budget(10, 10, 48, 48 * 48 - 1).is_err());
    let sides = [
        1, 2, 3, 10, 17, 31, 33, 47, 48, 49, 100, 224, 333, 480, 500, 640, 896, 1000, 1080, 1920,
        3400, 4096, 6000, 8000, 20000, 65535,
    ];
    for h in sides {
        for w in sides {
            let framed = GEMMA4
                .size(h, w)
                .ok()
                .map(|(a, b)| (u64::from(a), u64::from(b)));
            assert_eq!(framed, gemma4_lambda(h, w), "{h} x {w}");
        }
    }
}

#[test]
fn a_frame_is_capped_to_the_blocks_the_engine_reads_of_one_picture() {
    let blocks = |(h, w): (u32, u32), edge: u32| (h / edge) * (w / edge);
    // Qwen at Metal's 4,096 patches: 1,024 blocks of 32 pixels.
    let qwen = QWEN.capped(1024).unwrap();
    assert!(blocks(qwen.size(4096, 4096).unwrap(), 32) <= 1024);
    assert_eq!(qwen.size(480, 640).unwrap(), (480, 640));
    assert_eq!(GEMMA4.capped(0).unwrap(), GEMMA4);
    assert!(blocks(GEMMA4.capped(128).unwrap().size(768, 1344).unwrap(), 48) <= 128);
    // Its least area is 64 blocks: fewer is refused by name.
    let refusal = QWEN.capped(63).unwrap_err();
    assert!(refusal.contains("at this memory setting"), "{refusal}");
    let fixed = Frame::Fixed {
        height: 896,
        width: 896,
    };
    assert_eq!(fixed.capped(1).unwrap(), fixed);
}
