//! The FLUX.3 family's closure: every older deployment of the `flux3`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, flux3_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("flux3-klein", "flux3_klein.poem"),
    ("flux3-klein-mini", "flux3_klein_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("flux3", MOVED, |d, dir| {
        Some(flux3_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("flux3-klein-mini-bf16-kv-bf16", "flux3_klein_mini.poem"),
        other_size: "flux3-klein-bf16-kv-bf16",
        u4: Some((
            "flux3-klein-u4g64-kv-bf16",
            "flux3_klein.poem",
            "flux3-klein-bf16-kv-bf16",
        )),
        release: flux3_release,
        weight: "dit.single_transformer_blocks.0.attn.to_q.weight",
    });
}
