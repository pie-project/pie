use serde_json::{Value, json};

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
fn a_side_halfway_between_two_multiples_is_framed_to_the_even_one() {
    // 22.5 multiples high, then 23.5.
    assert_eq!(QWEN.size(720, 1280).unwrap(), (704, 1280));
    assert_eq!(QWEN.size(752, 1280).unwrap(), (768, 1280));
}

#[test]
fn a_still_under_the_least_side_is_framed_as_one_scaled_up_to_it() {
    let smart = |min_side| Frame::Smart {
        factor: 28,
        min_pixels: 112_896,
        max_pixels: 1_003_520,
        min_side,
    };
    assert_eq!(smart(None).size(1, 148).unwrap(), (28, 4088));
    assert_eq!(smart(Some(28)).size(1, 148).unwrap(), (28, 4144));
    assert_eq!(smart(Some(28)).size(148, 1).unwrap(), (4144, 28));
    assert_eq!(smart(Some(28)).size(27, 27).unwrap(), (336, 336));
    assert_eq!(smart(Some(28)).size(28, 28).unwrap(), (336, 336));
    // A still over the least side, raised to the least area.
    assert_eq!(smart(Some(28)).size(120, 200).unwrap(), (280, 448));
    assert!(smart(Some(28)).size(0, 148).is_err());
    assert_eq!(frame_of("paddleocr_vl"), smart(Some(28)));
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

#[test]
fn a_still_lies_on_a_canvas_where_it_is_placed() {
    let on = |place, round| Frame::Pad {
        canvas: Box::new(Frame::Fixed {
            height: 100,
            width: 100,
        }),
        pad: Pad {
            enlarge_below: None,
            place,
            fill: [127; 3],
            round,
        },
    };
    // 30 x 40 scales by 2.5 to 75 x 100, 25 rows over.
    for (place, round, at) in [
        (Place::Start, Round::Down, (0, 0)),
        (Place::Center, Round::Down, (12, 0)),
        (Place::Center, Round::Nearest, (12, 0)),
        (Place::End, Round::Down, (25, 0)),
    ] {
        let laid = on(place, round).laid(30, 40).unwrap();
        assert_eq!((laid.still, laid.at), ((75, 100), at), "{place:?}");
    }
    // 27 over: a half goes to the even row, or down.
    let (near, down) = (Round::Nearest, Round::Down);
    let at = |round| on(Place::Center, round).laid(73, 100).unwrap().at;
    assert_eq!((at(near), at(down)), ((14, 0), (13, 0)));
    // The same scale, multiplied by and divided by.
    let rows = |round| {
        let Frame::Pad { pad, .. } = on(Place::Center, round) else {
            unreachable!()
        };
        pad.laid(720, 1280, (224, 224)).still
    };
    assert_eq!(rows(Round::Down), (125, 224));
    assert_eq!(rows(Round::DownRatio), (126, 224));
    // A sliver keeps a row.
    assert_eq!(on(Place::End, down).laid(1, 1000).unwrap().still, (1, 100));
    // Every other frame stretches.
    assert_eq!(QWEN.laid(500, 333).unwrap(), Laid::stretched((512, 320)));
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
fn a_still_is_stretched_to_a_fixed_frame_and_an_empty_one_refused() {
    let gemma3 = frame_of("gemma3");
    assert_eq!(gemma3.size(480, 640).unwrap(), (896, 896));
    assert_eq!(gemma3.size(1, 1).unwrap(), (896, 896));
    assert!(gemma3.size(0, 10).is_err());
    // A miniature's tower reads a smaller square, as its deployment says.
    let gemma = |args| crate::formats::gemma::Variant::of_args(&args);
    let mini = gemma(json!({ "format": "gemma3", "image_size": 224 })).unwrap();
    let mini = mini.vision.unwrap();
    assert_eq!(mini.frame.size(480, 640).unwrap(), (224, 224));
    let why = gemma(json!({ "format": "gemma3", "image_size": 0 })).unwrap_err();
    assert!(why.contains("image_size"), "{why}");
    // A square is Gemma 3's alone: another release's is refused.
    let why = gemma(json!({ "format": "gemma4", "image_size": 224 })).unwrap_err();
    assert!(why.contains("image_size"), "{why}");
}

#[test]
fn unlimited_ocr_reads_a_still_on_its_base_view() {
    // Scaled to fit 1024 pixels and centered on gray, as the processor pads
    // it with `crop_to_patches` off.
    let laid = vision_of("unlimited_ocr").unwrap().laid(280, 728).unwrap();
    assert_eq!(laid.canvas, (1024, 1024));
    assert_eq!(laid.still, (394, 1024));
    assert_eq!(laid.at, (315, 0));
    assert_eq!(laid.fill, [127; 3]);
}

#[test]
fn granite_docling_reads_a_still_as_one_tile() {
    // The release's processor with `crop_to_patches` off: one 512-pixel
    // tile, whatever the page's aspect.
    assert_eq!(
        frame_of("granite_docling").size(280, 728).unwrap(),
        (512, 512)
    );
}

#[test]
fn a_release_that_reads_no_stills_has_no_vision() {
    for format in ["chatml/qwen3", "deepseek/v4", "glm/glm53", "gemma/gemma2"] {
        assert_eq!(vision_of(format), None, "{format}");
    }
    // A release's vision is its format's and its args': GLM-5.3 stated to
    // take pictures reads them as its Flash does.
    let glm = crate::formats::glm::Variant::of_args(&json!({"format": "glm53", "vision": true}));
    assert_eq!(glm.unwrap().vision, Some(Vision::glm53_flash()));
}

#[test]
fn a_picture_s_run_is_its_pad_between_its_markers() {
    let ids = |run: &[(Mark, &str)]| -> Result<Vec<u32>, String> {
        Ok(match run {
            [(Mark::Control, "<|vision_start|>")] => vec![1],
            [(Mark::Control, "<|image_pad|>")] => vec![2],
            [(Mark::Control, "<|vision_end|>")] => vec![3],
            _ => vec![8, 9],
        })
    };
    let span = Vision::qwen().span(4, ids).unwrap();
    assert_eq!(span.tokens, vec![1, 2, 2, 2, 2, 3]);
    assert_eq!(span.run, 1);
    let mut unspelled = Vision::qwen();
    unspelled.pad = "<|nothing|>";
    let why = unspelled.span(4, ids).unwrap_err();
    assert!(why.contains("other than one token"), "{why}");
}
