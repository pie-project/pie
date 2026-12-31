//! The driver's arguments an importer states (`serves(c)`) are the JSON its
//! driver reads: LTX-2.5's, word for word what `drivers/latent` holds its own
//! reading of (`src/tile.rs`,
//! `tiles_by_the_long_side_lie_as_their_release_lays_them`).

use std::path::PathBuf;

use poem::Args;
use poem::star::{Program, Source};

#[test]
fn an_importer_states_how_its_vae_is_read() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let program = Program::open(&Source::dir(models), "ltx2.poem").unwrap();
    let (file, args) = program.driver(None).unwrap().unwrap();
    assert_eq!(file, "latent.wasm");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&args).unwrap(),
        serde_json::json!({
            "decode": {"long_side": 768, "overlap": 64, "always": true},
            "runs": {"frames": 80, "overlap": 24},
        })
    );
}

/// Its diffusion decoder is read whole, whatever the clip.
#[test]
fn a_diffusion_decoder_is_read_whole() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let open = |decoder: &str| {
        let args = Args::parse([decoder]).unwrap();
        Program::open_with_args(&Source::dir(&models), "ltx2.poem", &args)
    };
    let (file, args) = open("decoder=diffusion")
        .unwrap()
        .driver(None)
        .unwrap()
        .unwrap();
    assert_eq!(file, "latent.wasm");
    assert_eq!(args, "{}");
    // In the convolutional one's place, and fetched where a release lacks it.
    for (decoder, file) in [
        (
            "decoder=conv",
            "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        ),
        (
            "decoder=diffusion",
            "vae/ltx-2.5-video-vae-bf16.safetensors",
        ),
    ] {
        let program = open(decoder).unwrap();
        let files = program.checkpoint_files().unwrap();
        let vaes: Vec<&String> = (files.iter().flatten())
            .filter(|name| name.starts_with("vae/ltx-2.5-video"))
            .collect();
        assert_eq!(vaes, [file], "{decoder}");
        assert!(program.elsewhere(file, file).is_some(), "{decoder}");
    }
    let refused = open("decoder=sharp").err().map(|e| format!("{e:#}"));
    assert!(
        refused.is_some_and(|e| e.contains("decodes by [\"conv\", \"diffusion\"], not `sharp`")),
        "a decoder it has none of is refused by name"
    );
}

/// A decoder drawn from noise is fed it beside the latent, with the frames it
/// repeats: 18 of them at 16 x 24 cells, 8 x 8 x 8 patches of 48 a cell and
/// where the cell stands, each an f32. The other is fed its latent alone.
#[test]
fn a_decode_counts_the_noise_it_is_fed() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let beside = |decoder: &str| {
        let args = Args::parse([decoder]).unwrap();
        let program = Program::open_with_args(&Source::dir(&models), "ltx2.poem", &args).unwrap();
        let trace = (program.trace("clip", poem::Platform::Cuda, &poem::star::Knobs::default()))
            .unwrap_or_else(|e| panic!("{e:#}"));
        let fire = trace.facts.default_fire.expect("it draws clips");
        fire.decode.expect("and decodes them").beside
    };
    let cell = 8 * 8 * 8 * 48 + 3;
    assert_eq!(beside("decoder=diffusion"), 18 * 16 * 24 * cell * 4);
    assert_eq!(beside("decoder=conv"), 0);
}
