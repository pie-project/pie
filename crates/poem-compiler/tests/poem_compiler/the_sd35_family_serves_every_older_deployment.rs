//! The Stable Diffusion 3.5 family's closure: every older deployment of the `sd35`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, sd35_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("sd3.5-medium", "sd35_medium.poem"),
    ("sd3.5-large", "sd35_large.poem"),
    ("sd35-mini", "sd35_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("sd35", MOVED, |d, dir| {
        Some(sd35_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (5, 5, 3));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("sd35-mini-bf16-kv-bf16", "sd35_mini.poem"),
        other_size: "sd3.5-medium-bf16-kv-bf16",
        u4: Some((
            "sd3.5-medium-u4g64-kv-bf16",
            "sd35_medium.poem",
            "sd3.5-medium-bf16-kv-bf16",
        )),
        release: sd35_release,
        weight: "dit.transformer_blocks.0.attn.to_k.weight",
    });
}
