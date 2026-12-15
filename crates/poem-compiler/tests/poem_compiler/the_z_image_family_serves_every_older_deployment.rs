//! The Z-Image family's closure: every older deployment of the `z_image`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, serve_every, z_image_release,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("z-image-turbo", "z_image_turbo.poem"),
    ("z-image-mini", "z_image_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("z_image", MOVED, |d, dir| {
        Some(z_image_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("z-image-mini-bf16-kv-bf16", "z_image_mini.poem"),
        other_size: "z-image-turbo-bf16-kv-bf16",
        u4: Some((
            "z-image-turbo-u4g64-kv-bf16",
            "z_image_turbo.poem",
            "z-image-turbo-bf16-kv-bf16",
        )),
        release: z_image_release,
        weight: "dit.layers.0.attention.to_q.weight",
    });
}
