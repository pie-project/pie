//! The Kandinsky ImageSR family's closure: every older deployment of the `kandinsky_sr`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, kandinsky_sr_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("kandinsky-imagesr-2.0", "kandinsky_imagesr_2p0.poem"),
    (
        "kandinsky-imagesr-2.0-mini",
        "kandinsky_imagesr_2p0_mini.poem",
    ),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("kandinsky_sr", MOVED, |d, dir| {
        Some(kandinsky_sr_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: (
            "kandinsky-imagesr-2.0-mini-bf16-kv-bf16",
            "kandinsky_imagesr_2p0_mini.poem",
        ),
        other_size: "kandinsky-imagesr-2.0-bf16-kv-bf16",
        u4: Some((
            "kandinsky-imagesr-2.0-u4g64-kv-bf16",
            "kandinsky_imagesr_2p0.poem",
            "kandinsky-imagesr-2.0-bf16-kv-bf16",
        )),
        release: kandinsky_sr_release,
        weight: "dit.visual_transformer_blocks.0.self_attention.to_query.weight",
    });
}
