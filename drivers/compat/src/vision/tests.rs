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
    assert_eq!(Vision::qwen().frame, QWEN);
    for format in ["qwen35", "qwen38", "ornith15", "qwen4"] {
        assert_eq!(vision_of(format), Some(Vision::qwen()));
    }
    assert_eq!(QWEN.size(120, 200).unwrap(), (224, 352));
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
    assert_eq!(frame_of("nemotron35_bolt"), GEMMA4);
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

#[test]
fn a_page_is_cut_and_spelled_as_the_processors_cut_and_spell_it() {
    let granite = vision_of("turns/granite_docling").unwrap();
    let tiles = granite.tiles.clone().unwrap();
    let unlimited = vision_of("turns/unlimited_ocr").unwrap().tiles.unwrap();
    // `(columns, rows)` of transformers' `GraniteDoclingImageProcessor`
    // (the release's config) and `UnlimitedOcrImageProcessor`.
    for (h, w, cut, by_unlimited) in [
        (2200, 1700, (3, 4), Some((3, 4))),
        (900, 1600, (7, 4), Some((7, 4))),
        (512, 512, (1, 1), None),
        (500, 400, (4, 5), None),
        (1024, 1024, (2, 2), Some((2, 2))),
        (3000, 9000, (9, 3), Some((9, 3))),
        (1200, 4000, (10, 3), Some((10, 3))),
        (800, 2400, (6, 2), Some((3, 1))),
        (100, 6000, (16, 1), Some((32, 1))),
        (6000, 100, (1, 16), Some((1, 32))),
        (1754, 1240, (2, 3), Some((2, 3))),
        (4000, 6000, (9, 6), Some((6, 4))),
        (2200, 3400, (6, 4), Some((6, 4))),
        (640, 640, (1, 1), None),
        (641, 300, (1, 2), Some((1, 2))),
        (1080, 1920, (7, 4), Some((7, 4))),
    ] {
        assert_eq!(tiles.grid(h, w), Some(cut), "{h} x {w}");
        assert_eq!(unlimited.grid(h, w), by_unlimited, "{h} x {w}");
    }
    // The processor's `replace_image_token`, one pad a run.
    let spelled = |rows: u32, columns: u32| {
        let mut text = String::new();
        for (r, c) in (0..rows).flat_map(|r| (0..columns).map(move |c| (r, c))) {
            let (before, after) = Spelling::cell("<fake_token_around_image>", r, c, rows, columns);
            text += &format!("{before}<image>{after}");
        }
        if rows * columns > 1 {
            text += &format!("{}<image>{}", granite.prefix, granite.suffix);
        }
        text
    };
    assert_eq!(
        spelled(1, 1),
        "<fake_token_around_image><row_1_col_1><image>\n"
    );
    assert_eq!(
        spelled(2, 3),
        "<fake_token_around_image><row_1_col_1><image><fake_token_around_image><row_1_col_2>\
         <image><fake_token_around_image><row_1_col_3><image>\n<fake_token_around_image>\
         <row_2_col_1><image><fake_token_around_image><row_2_col_2><image>\
         <fake_token_around_image><row_2_col_3><image>\n\n<fake_token_around_image>\
         <global-img><image><fake_token_around_image>"
    );
}

/// Unlimited-OCR's run of a page of 2 x 3 tiles, as the release's `infer`
/// tokenizes and its model fills it: the tiles' 20 rows of 30 blocks and a
/// newline, then the base view's 16 rows of 16 and a newline, then the
/// separator.
#[test]
fn a_page_s_tiles_and_its_whole_are_one_mosaic() {
    let mosaic = Mosaic::of(2, 3, (10, 10), (16, 16));
    let (tiles, base) = (20 * (3 * 10 + 1), 16 * (16 + 1) + 1);
    assert_eq!(mosaic.rows, tiles + base);
    // Tile (1, 2) starts on the mosaic's eleventh row, its third tile.
    assert_eq!(mosaic.laid[5], (10 * 31 + 20, 31));
    assert_eq!(mosaic.laid[6], (tiles, 17));
    assert_eq!(mosaic.row_ends.len(), 20 + 16);
    assert_eq!(mosaic.row_ends[..2], [30, 61]);
    assert_eq!(mosaic.row_ends[20], tiles + 16);
    assert_eq!(mosaic.ends, [tiles + base - 1]);
}

#[test]
fn a_picture_is_cropped_as_moondream_s_select_tiling_crops_it() {
    let crops = vision_of("turns/moondream2").unwrap().crops.unwrap();
    assert_eq!(crops.window(), 266);
    // `select_tiling(h - 112, w - 112, 266, 12)`, as the release reckons it.
    for ((h, w), tiling) in [
        ((480, 640), (2, 4)),
        ((2304, 1792), (3, 3)),
        ((378, 378), (1, 1)),
        ((1000, 3000), (2, 5)),
        ((4000, 300), (1, 1)),
    ] {
        assert_eq!(crops.tiling(h, w), tiling, "{h} x {w}");
    }
}

#[test]
fn a_still_is_framed_and_its_rows_closed_as_mistral_common_does() {
    // Its `ImageEncoder` at 14-pixel patches, 2 x 2 to a token, 1540 a side.
    let pixtral = vision_of("inst/mistral_small_3p1").unwrap();
    for ((h, w), size) in [
        ((480, 640), (504, 644)),
        ((336, 336), (336, 336)),
        ((337, 336), (364, 336)),
        ((1080, 1920), (868, 1540)),
        ((50, 2000), (56, 1540)),
        ((2000, 3000), (1036, 1540)),
        ((1540, 1541), (1540, 1540)),
        ((28, 29), (28, 56)),
        ((4000, 3), (1540, 28)),
    ] {
        assert_eq!(pixtral.laid(h, w).unwrap().canvas, size, "{h} x {w}");
    }
    let encode = |text: &[(Mark, &str)]| match text[0].1 {
        "[IMG]" => Ok(vec![10]),
        "[IMG_BREAK]" => Ok(vec![12]),
        "[IMG_END]" => Ok(vec![13]),
        other => Err(format!("`{other}`")),
    };
    let mut span = pixtral.span(2 * 4, encode).unwrap();
    pixtral.close_rows(&mut span, (2, 3), encode).unwrap();
    assert_eq!(span.tokens, [10, 10, 10, 12, 10, 10, 10, 13]);
}

#[test]
fn a_page_is_laid_on_the_grid_llama_4_s_processor_picks() {
    let tiles = vision_of("llama/llama4").unwrap().tiles.unwrap();
    // `(columns, rows)`, and what the page is resized to on them
    // (transformers' `Llama4ImageProcessor`, 16 tiles of 336).
    for ((h, w), grid, laid) in [
        ((480, 640), (2, 2), (480, 640)),
        ((100, 100), (1, 1), (336, 336)),
        ((337, 336), (1, 2), (337, 336)),
        ((1080, 1920), (5, 3), (945, 1680)),
        ((3000, 1000), (2, 6), (2016, 672)),
        ((50, 2000), (6, 1), (50, 2000)),
        ((2000, 3000), (5, 3), (1008, 1512)),
        ((700, 500), (2, 3), (700, 500)),
        ((1540, 1541), (4, 4), (1343, 1344)),
        ((28, 29), (1, 1), (324, 336)),
        ((4000, 3), (1, 12), (4000, 3)),
        ((5000, 5000), (4, 4), (1344, 1344)),
    ] {
        assert_eq!(tiles.grid(h, w), Some(grid), "{h} x {w}");
        assert_eq!(tiles.laid(h, w, grid.0, grid.1), laid, "{h} x {w}");
    }
}
