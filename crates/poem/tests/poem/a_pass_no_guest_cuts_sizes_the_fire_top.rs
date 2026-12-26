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
