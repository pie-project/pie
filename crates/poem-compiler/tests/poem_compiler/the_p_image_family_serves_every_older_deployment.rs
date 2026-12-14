//! The P-Image family's closure: every older deployment of the `p_image`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, p_image_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("p-image-oss", "p_image_oss.poem"),
    ("p-image-mini", "p_image_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("p_image", MOVED, |d, dir| {
        Some(p_image_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("p-image-mini-bf16-kv-bf16", "p_image_mini.poem"),
        other_size: "p-image-oss-bf16-kv-bf16",
        u4: Some((
            "p-image-oss-u4g64-kv-bf16",
            "p_image_oss.poem",
            "p-image-oss-bf16-kv-bf16",
        )),
        release: p_image_release,
        weight: "dit.transformer_blocks.0.attn.to_k.weight",
    });
}
