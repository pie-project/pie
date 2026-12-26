//! A row input a lane reads whole, where its program bounds it, is a pass
//! no guest cuts: the fire top holds it (`Facts::fire_rows`), as Whisper's
//! encoder over a window's 1500 rows.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

#[test]
fn whispers_encoder_rows_are_its_fire_rows() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let args = poem::Args::parse(["size=small"]).unwrap();
    let program =
        Program::open_with_args(&source, "whisper.poem", &args).unwrap_or_else(|e| panic!("{e:#}"));
    let trace = program
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(trace.facts.fire_rows, Some(1500));
}
