//! The widest pass no guest cuts sizes the fire top (`Facts::fire_rows`): a
//! bounded row input read whole (Whisper's encoder over a window's 1500
//! rows), the lanes of one pass together, a picture of one size with the
//! rows its program makes past its patches.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

#[test]
fn a_pass_no_guest_cuts_is_its_programs_fire_rows() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for (file, size, rows) in [
        ("whisper", "small", 1500),
        ("flito", "1step", 8192 + 32768),
        // (a clip of 20 minutes, 13 rows a second)
        ("qwen3_asr", "0p6b", 15600),
        // (30 s of frames, its text's lane beside its guidance's)
        ("f5_tts", "base", 2 * 2813),
        ("siglip2", "base_patch16_224", 14 * 14),
        ("clip", "vit_base_patch32", 7 * 7 + 1),
        ("vit", "base", 14 * 14 + 1),
        ("owl2", "base_patch16", 60 * 60 + 1),
        ("dino2", "base", 16 * 16 + 1),
        ("vjepa2", "vitl", 32 * 16 * 16),
    ] {
        let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
        let program = Program::open_with_args(&source, &format!("{file}.poem"), &args)
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        assert_eq!(trace.facts.fire_rows, Some(rows), "{file}");
    }
}

/// A latent program's still or clip is one pass: its default picture beside its
/// longest text is what a fire top must hold (`Facts::default_pass`), its
/// largest (or its default beside a reference at its most) what it holds
/// where a rung can (`Facts::fire_rows`).
#[test]
fn a_still_at_its_default_and_at_its_most_sizes_the_fire_top() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    // (a picture's tokens: its pixels over the square of 16, its side's
    // size multiple, beside its 512 text tokens)
    for (file, size, default, most) in [
        ("z_image", "turbo", 4096 + 512, 16384 + 512),
        ("flux2", "klein_4b", 4096 + 512, 16384 + 512),
        // (its conditions' rows: CLIP-L and bigG side by side, 77, then
        // T5's 256)
        // (made for 2 megapixels, under the 6144² its code refuses past)
        ("sd35", "medium", 4096 + 333, 8192 + 333),
        // (made for 1 megapixel, its default: its pass at its default)
        ("sd35", "large", 4096 + 333, 4096 + 333),
        ("moss_image", "5b", 4096 + 4096, 16384 + 4096),
        // (its text states no bound: one row past the picture)
        ("qwen_image", "2p1", 4096 + 1, 16800 + 1),
        // (2048² in 32-pixel tokens beside its 4096 text tokens, and its
        // makers' largest, 20 megapixels)
        ("minimax_h3", "image", 4096 + 4096, 20_000_000 / 1024 + 4096),
        // (a UNet's tokens are its latents: SD 1.5's 512² (1024² its
        // largest) and SDXL's 1024² over 8-pixel
        // latents, beside CLIP's 77; a guided pair two lanes of one pass at
        // its most)
        ("sd15", "base", 4096 + 77, 2 * (16384 + 77)),
        ("sdxl", "base_1p0", 16384 + 77, 2 * (16384 + 77)),
        // (a clip: its shortest at its default size, which a load must hold,
        // and its default, which it is cut from; a token 16 pixels a side,
        // 32 of TI2V 5B's, LTX 2.5's and MiniMax-H3's, beside its sound;
        // LTX's prompt in two streams)
        ("wan2", "t2v_1p3b", 1560 * 5 + 512, 1560 * 21 + 512),
        ("wan2", "t2v_a14b", 1560 * 5 + 512, 1560 * 21 + 512),
        ("wan2", "ti2v_5b", 880 * 5 + 512, 880 * 31 + 512),
        ("hunyuan_video", "13b", 2040 * 5 + 351, 2040 * 33 + 351),
        ("ltx2", "2p5", 384 * 5 + 34 + 2048, 384 * 16 + 126 + 2048),
        (
            "minimax_h3",
            "fl2va",
            1008 * 7 + 74 + 1,
            1008 * 37 + 414 + 1,
        ),
    ] {
        let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
        let program = Program::open_with_args(&source, &format!("{file}.poem"), &args)
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let facts = &trace.facts;
        assert_eq!(
            (facts.default_pass(), facts.fire_rows),
            (Some(default), Some(most)),
            "{file}"
        );
    }
    // Every other still program's default picture is held, and its most is
    // no less.
    for (file, size) in [("krea2", "12b"), ("flux", "dev")] {
        let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
        let program = Program::open_with_args(&source, &format!("{file}.poem"), &args)
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let facts = &trace.facts;
        let default = facts.default_pass().unwrap_or(0);
        assert!(default >= 1024 * 1024 / (16 * 16), "{file}: {default}");
        assert!(facts.fire_rows >= Some(default), "{file}");
    }
}
