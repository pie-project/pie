//! The Stable Diffusion XL family's closure: every older deployment of the `sdxl`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, Tensors, bf16_twin, each_fault_is_caught, serve_every, unet_release,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("sdxl-base-1.0", "sdxl_base_1p0.poem"),
    ("sdxl-mini", "sdxl_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("sdxl", MOVED, |d, dir| {
        Some(unet_release(&bf16_twin(d), true).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

/// The release of an SD XL deployment.
pub fn sdxl_release(deployment: &str) -> Tensors {
    unet_release(deployment, true)
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("sdxl-mini-bf16-kv-bf16", "sdxl_mini.poem"),
        other_size: "sdxl-base-1.0-bf16-kv-bf16",
        u4: Some((
            "sdxl-base-1.0-u4g64-kv-bf16",
            "sdxl_base_1p0.poem",
            "sdxl-base-1.0-bf16-kv-bf16",
        )),
        release: sdxl_release,
        weight: "unet.mid_block.attentions.0.transformer_blocks.0.attn1.to_q.weight",
    });
}
