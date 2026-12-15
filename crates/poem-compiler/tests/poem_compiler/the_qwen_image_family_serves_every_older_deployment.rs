//! The Qwen-Image family's closure: every older deployment of the
//! `qwen_image` package is served by the program of its size, gated weight
//! by weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`) and, its bf16 release read from a fixture of the
//! diffusers pipeline, served as stored (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, qwen_image_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("qwen-image-2.1", "qwen_image_2p1.poem"),
    ("qwen-image-2.1-mini", "qwen_image_2p1_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("qwen_image", MOVED, |d, dir| {
        Some(qwen_image_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: (
            "qwen-image-2.1-mini-bf16-kv-bf16",
            "qwen_image_2p1_mini.poem",
        ),
        other_size: "qwen-image-2.1-bf16-kv-bf16",
        u4: Some((
            "qwen-image-2.1-u4g64-kv-bf16",
            "qwen_image_2p1.poem",
            "qwen-image-2.1-bf16-kv-bf16",
        )),
        release: qwen_image_release,
        weight: "dit.transformer_blocks.0.attn.to_q.weight",
    });
}
