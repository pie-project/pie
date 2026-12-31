//! A latent model (FLUX.2's denoiser and VAE read voxels) loads on the cpu
//! engine with a voxel ceiling fitted to the room its host leaves past the
//! weights; a room that holds no fire of its least voxel rung, or of the tile
//! an input is read in, or a ceiling stated past the room, is refused by name
//! at load.

use std::path::Path;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = "flux2.poem";

/// FLUX.2 [klein] 4B of a block of each kind, its text encoder of 3 layers for
/// 27 (its taps, a list, which no argument spells).
fn small() -> poem_ir::Trace {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.retain(|(name, _)| name != ENTRY);
    let entry = std::fs::read_to_string(models.join(ENTRY)).expect("the model's file is read");
    let taps = "te_taps = [9, 18, 27],";
    assert!(entry.contains(taps), "the entry states `{taps}`");
    files.push((
        ENTRY.to_string(),
        entry.replace(taps, "te_taps = [1, 2, 3],"),
    ));
    let source = Source::files(files).expect("the files are held");
    let args = poem::Args::parse([
        "size=klein_4b",
        "double_blocks=1",
        "single_blocks=1",
        "te_vocab=64",
    ])
    .expect("the arguments parse");
    Program::open_with_args(&source, ENTRY, &args)
        .and_then(|program| program.trace("flux2_small", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|why| panic!("{why:#}"))
}

#[test]
fn a_latent_model_s_voxel_rows_fit_the_host_or_are_refused() {
    let trace = small();
    let weights: u64 = (trace.params.iter())
        .map(|param| param.shape.iter().product::<u64>() * 4)
        .sum();
    let fit = |trace: &poem_ir::Trace, room: u64, max_voxels: Option<u32>| {
        let mut budgets = engine::load::Budgets {
            max_context: 512,
            max_voxels,
            ..engine::load::Budgets::default()
        };
        let host = backend_cpu::HostRoom {
            device: engine::load::Allowance {
                budget: Some(weights + room),
            },
            weights_held: false,
        };
        backend_cpu::fit_budgets(trace, &mut budgets, host).map(|()| budgets)
    };

    let fitted = fit(&trace, 4 << 30, None)
        .unwrap_or_else(|why| panic!("4 GiB past the weights holds a fire: {why}"))
        .max_voxels
        .expect("the voxel ceiling is fitted");
    assert!(fitted > 0);

    let why = fit(&trace, 1 << 20, None).expect_err("a MiB past the weights holds no fire");
    assert!(
        why.contains(&format!("`{}`'s weights", trace.name)) && why.contains("least voxel rung"),
        "the refusal names the model and its voxels: {why}"
    );

    // A ceiling no 4 GiB holds, not a multiple of `fitted`: what is fitted
    // follows the memory the host had free at that moment.
    let why = fit(&trace, 4 << 30, Some(1 << 28)).expect_err("a ceiling past the room");
    assert!(why.contains("voxel rows as stated"), "{why}");

    // Latents read in tiles: the least room that holds a fire seats one tile
    // of them, and one a little under it is refused for them.
    let mut tiled = trace.clone();
    for input in (tiled.inputs.iter_mut()).filter(|input| input.name == "latents") {
        input.rows = Some(poem_ir::RowCount::Tiled {
            most: 128 * 128,
            tile: 32 * 32,
        });
    }
    let (mut short, mut enough) = (1u64, 4 << 10);
    while enough - short > 16 {
        let mib = (short + enough) / 2;
        match fit(&tiled, mib << 20, None) {
            Ok(_) => enough = mib,
            Err(_) => short = mib,
        }
    }
    let seated = fit(&tiled, enough << 20, None).expect("the least room that holds a fire");
    assert!(
        seated.max_voxels >= Some(32 * 32 * 64),
        "{:?}",
        seated.max_voxels
    );
    // (its prompt, its latents and its references, which fire together)
    assert!(seated.max_lanes >= 3, "{}", seated.max_lanes);
    let why = fit(&tiled, short << 20, None).expect_err("a room under it");
    assert!(why.contains("voxels of input `latents`"), "{why}");
}
