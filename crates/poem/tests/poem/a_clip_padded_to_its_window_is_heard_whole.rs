//! A model whose every clip is padded to the window its ear reads says so
//! (`Facts::whole_clips`): less of the window seated hears none of them. One
//! padded to a few samples, or heard as far as its own go, does not.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

#[test]
fn a_clip_padded_to_its_window_is_heard_whole() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for (file, whole) in [
        ("whisper", true),
        ("moss_transcribe_diarize", true),
        ("fish_realtime", false),
        ("dots3_note", false),
        ("qwen3_asr", false),
        ("qwen3", false),
    ] {
        let program =
            Program::open_with_args(&source, &format!("{file}.poem"), &poem::Args::default())
                .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        assert_eq!(trace.facts.whole_clips, whole, "{file}");
        assert!(!trace.facts.draws, "{file}: it is given its clips");
    }
}

/// One that draws a sound, and states no picture's default size, draws.
#[test]
fn a_sound_is_drawn_as_a_picture_is() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for file in ["stable_audio", "ace_music", "flux", "wan2"] {
        let program =
            Program::open_with_args(&source, &format!("{file}.poem"), &poem::Args::default())
                .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        assert!(trace.facts.draws, "{file}");
    }
}

/// The input a model hears by and what a second of sound is of it: bands and
/// frames, frames alone, samples; and of the clips a pass past its ear takes, or
/// one that speaks.
#[test]
fn a_second_of_sound_is_told_of_the_input_it_is_heard_by() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for (file, seconds) in [
        ("fish_realtime", &[("mel", 12_800)][..]),
        ("whisper", &[("mel", 100)]),
        ("moonshine", &[("audio", 16_000)]),
        ("qwen3_asr", &[("mel", 12_800), ("rows", 13)]),
        ("parakeet", &[("mel", 12_800), ("features", 13)]),
        (
            "kokoro",
            &[
                ("aligned", 40),
                ("energy", 40),
                ("f0", 40),
                ("sines", 24_000),
                ("source", 40),
                ("style", 40),
            ],
        ),
        ("omnivoice", &[("latents", 25)]),
        ("flux", &[]),
    ] {
        let program =
            Program::open_with_args(&source, &format!("{file}.poem"), &poem::Args::default())
                .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let mut told: Vec<_> = (trace.facts.seconds.iter())
            .map(|&(id, voxels)| (trace.inputs[id as usize].name.as_str(), voxels))
            .collect();
        told.sort_unstable();
        told.dedup();
        let mut seconds = seconds.to_vec();
        seconds.sort_unstable();
        assert_eq!(told, seconds, "{file}");
        let speaks = ["kokoro", "omnivoice"].contains(&file);
        assert_eq!(trace.facts.speaks, speaks, "{file}");
        // A minute of a clip is what one that speaks is seated for.
        for &(id, second) in trace.facts.seconds.iter().filter(|_| speaks) {
            let rows = trace.inputs[id as usize].rows;
            assert_eq!(rows, Some(poem_ir::RowCount::Most(60 * second)), "{file}");
        }
    }
}
