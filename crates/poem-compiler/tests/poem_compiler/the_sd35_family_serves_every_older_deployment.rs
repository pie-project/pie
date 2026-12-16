//! The Stable Diffusion 3.5 family's closure: every older deployment of the `sd35`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`). Each size now departs from its older deployment
//! where the release does, as stated: there its program is shown to serve
//! the fixture alone.

use crate::equivalence::audio::Divergence;
use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught_diverging, sd35_release_with_projection,
    serve_every_diverging,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("sd3.5-medium", "sd35_medium.poem"),
    ("sd3.5-large", "sd35_large.poem"),
    ("sd35-mini", "sd35_mini.poem"),
];

/// Where each size departs from the older package on purpose, each found
/// against diffusers' StableDiffusion3Pipeline. The first weight read
/// apart is CLIP-L's `te1.text_proj`, which the package did not hold.
const AFTER_THE_RELEASE: &str = "the program follows the release where the older package did not: \
    the denoiser's output rows are read in its unpatchify's order (a patch's channels last), \
    a patch's position is its row of the table with its grid centred, \
    CLIP-L pools its projected end-of-text row (`te1.text_proj`), \
    and each CLIP reads out its penultimate and projected rows apart, for the prompt's conditions";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let diverging: Vec<Divergence> = (MOVED.iter())
        .map(|(model, _)| Divergence {
            model,
            why: AFTER_THE_RELEASE,
            // Under pins the gate names no weight, only that the graph
            // moved.
            shows: "the graph is",
        })
        .collect();
    let (served, diverged) = serve_every_diverging(
        "sd35",
        MOVED,
        |d, dir| Some(sd35_release_with_projection(&bf16_twin(d)).write(dir)),
        &diverging,
    );
    assert_eq!((served, diverged), ((0, 0, 0), 5));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught_diverging(&Faults {
        bf16: ("sd35-mini-bf16-kv-bf16", "sd35_mini.poem"),
        other_size: "sd3.5-medium-bf16-kv-bf16",
        u4: Some((
            "sd3.5-medium-u4g64-kv-bf16",
            "sd35_medium.poem",
            "sd3.5-medium-bf16-kv-bf16",
        )),
        release: sd35_release_with_projection,
        weight: "dit.transformer_blocks.0.attn.to_k.weight",
    });
}
