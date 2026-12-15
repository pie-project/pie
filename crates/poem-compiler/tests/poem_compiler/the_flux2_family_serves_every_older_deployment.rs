//! The FLUX.2 family's closure: every older deployment of the `flux2`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, flux2_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("flux2-klein-4b", "flux2_klein_4b.poem"),
    ("flux2-klein-9b", "flux2_klein_9b.poem"),
    ("flux2-dev", "flux2_dev.poem"),
    ("flux2-mini", "flux2_mini.poem"),
    ("flux2-mini-gqa", "flux2_mini_gqa.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("flux2", MOVED, |d, dir| {
        Some(flux2_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (8, 8, 5));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("flux2-mini-bf16-kv-bf16", "flux2_mini.poem"),
        other_size: "flux2-klein-4b-bf16-kv-bf16",
        u4: Some((
            "flux2-klein-4b-u4g64-kv-bf16",
            "flux2_klein_4b.poem",
            "flux2-klein-4b-bf16-kv-bf16",
        )),
        release: flux2_release,
        weight: "dit.single_transformer_blocks.0.attn.to_out.weight",
    });
}
