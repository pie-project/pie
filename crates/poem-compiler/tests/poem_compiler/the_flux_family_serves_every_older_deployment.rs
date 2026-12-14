//! The FLUX.1 family's closure: every older deployment of the `flux`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, flux_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("flux1-dev", "flux1_dev.poem"),
    ("flux1-schnell", "flux1_schnell.poem"),
    ("flux1-mini", "flux1_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("flux", MOVED, |d, dir| {
        Some(flux_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (5, 5, 3));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("flux1-mini-bf16-kv-bf16", "flux1_mini.poem"),
        other_size: "flux1-dev-bf16-kv-bf16",
        u4: Some((
            "flux1-dev-u4g64-kv-bf16",
            "flux1_dev.poem",
            "flux1-dev-bf16-kv-bf16",
        )),
        release: flux_release,
        weight: "dit.transformer_blocks.0.attn.to_k.weight",
    });
}
