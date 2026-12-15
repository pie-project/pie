//! A diffusion program states the latent space it denoises in
//! (`model(..., latent = latent_space(...))`): what a driver sizes its
//! latents by, passed through, not known by the host.

use poem::generative::LatentSpace;
use poem::star::{Program, Source};

fn entry(latent: &str) -> String {
    format!(
        r#"
def forward(s, inputs):
    output("velocity", s.proj(inputs.input("latents", dtype.bf16, "row", 64)))

MODEL = model(struct(proj = linear(64, 64)), forward{latent})
"#
    )
}

fn open(text: &str) -> anyhow::Result<Program> {
    Program::open(&Source::files([("m.poem", text)])?, "m.poem")
}

#[test]
fn a_stated_latent_space_is_the_program_s() {
    let program = open(&entry(
        ", latent = latent_space(channels = 16, spatial_compression = 8, \
         temporal_compression = 4, first_frames = 1)",
    ))
    .unwrap();
    assert_eq!(
        program.latent(),
        Some(LatentSpace {
            channels: 16,
            spatial_compression: 8,
            temporal_compression: 4,
            first_frames: 1,
        })
    );
}

#[test]
fn a_model_stating_none_denoises_in_none() {
    assert_eq!(open(&entry("")).unwrap().latent(), None);
}

#[test]
fn a_latent_that_is_no_latent_space_is_refused() {
    let why = open(&entry(", latent = 16")).unwrap_err();
    assert!(format!("{why:#}").contains("latent_space"), "{why:#}");
}
