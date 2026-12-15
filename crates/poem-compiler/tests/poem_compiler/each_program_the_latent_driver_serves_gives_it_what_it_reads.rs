//! A program stating the latent driver gives it what it runs on: a latent space, one
//! tokenizer, the `text` and `schedule` readings, and a denoiser that reads nothing the driver
//! does not bind (`drivers/latent`).

use std::collections::BTreeSet;

use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

/// What the driver binds of a denoiser's lanes.
const BOUND: [&str; 5] = ["latents", "timestep", "guidance", "context", "length"];

/// What the lanes the driver denoises by never read: the `schedule` reading's, `vae.encode`'s,
/// the `given` positions' and a `reference` picture's.
const ELSEWHERE: [&str; 5] = ["steps", "latent_cells", "pixels", "positions", "reference"];

/// The programs of the diffusion families that state the driver.
const SERVED: [&str; 10] = [
    "krea2_mini.poem",
    "krea_2.poem",
    "p_image_mini.poem",
    "p_image_oss.poem",
    "qwen_image_2p1.poem",
    "qwen_image_2p1_mini.poem",
    "wan21_t2v_1p3b.poem",
    "wan22_t2v_a14b.poem",
    "wan22_ti2v_5b.poem",
    "z_image_turbo.poem",
];

/// Those that state none: a prompt read under two tokenizers or more, a conditioning the driver
/// does not bind, sound denoised beside the picture, no text encoder, or a canvas in the
/// language model's own lane.
const APART: [&str; 19] = [
    "flux1_dev.poem",
    "flux1_mini.poem",
    "flux1_schnell.poem",
    "flux3_klein.poem",
    "flux3_klein_mini.poem",
    "hunyuan_video_13b.poem",
    "hunyuan_video_mini.poem",
    "hunyuanimage3_80b_a13b.poem",
    "hunyuanimage3_mini.poem",
    "kandinsky_imagesr_2p0.poem",
    "kandinsky_imagesr_2p0_mini.poem",
    "ltx25.poem",
    "ltx25_mini.poem",
    "sd15_base.poem",
    "sd35_large.poem",
    "sdxl_base_1p0.poem",
    "wan22_mini_d128.poem",
    "wan22_mini_nano.poem",
    "z_image_mini.poem",
];

fn opened(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry)
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

/// The inputs `entry` reads that the driver neither binds nor leaves to another lane.
fn unbound(entry: &str, program: &Program) -> BTreeSet<String> {
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    (trace.inputs.iter().map(|i| i.name.clone()))
        .filter(|n| !BOUND.contains(&n.as_str()) && !ELSEWHERE.contains(&n.as_str()))
        .collect()
}

#[test]
fn a_program_stating_the_latent_driver_gives_it_what_it_reads() {
    for entry in SERVED {
        let program = opened(entry);
        let (driver, args) = (program.driver()).unwrap_or_else(|| panic!("{entry} states none"));
        assert_eq!(
            (driver.as_str(), args),
            ("latent", serde_json::json!({})),
            "{entry}"
        );
        assert!(program.latent().is_some(), "{entry} states a latent space");
        assert_eq!(program.tokenizers().len(), 1, "{entry}: one tokenizer");
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        for reading in ["text", "denoise", "vae.decode", "schedule"] {
            trace
                .facts
                .check("reading", reading)
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
        }
        assert_eq!(unbound(entry, &program), BTreeSet::new(), "{entry}");
    }
}

#[test]
fn a_program_the_latent_driver_cannot_serve_states_none() {
    for entry in APART {
        assert_eq!(opened(entry).driver(), None, "{entry}");
    }
    // The inputs that keep FLUX.1 and FLUX.3 [klein] from it are ones it would refuse.
    for (entry, input) in [
        ("flux1_mini.poem", "pooled"),
        ("flux3_klein_mini.poem", "target_timestep"),
    ] {
        let unbound = unbound(entry, &opened(entry));
        assert!(unbound.contains(input), "{entry}: {unbound:?}");
    }
}
