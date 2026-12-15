//! The Stable Diffusion 1.5 family's closure: every older deployment of the `sd15`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, Tensors, bf16_twin, each_fault_is_caught, serve_every, unet_release,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[("sd15", "sd15_base.poem"), ("sd15-mini", "sd15_mini.poem")];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("sd15", MOVED, |d, dir| {
        Some(unet_release(&bf16_twin(d), false).write(dir))
    });
    assert_eq!(served, (2, 2, 2));
}

/// The release of an SD 1.5 deployment.
fn sd15_release(deployment: &str) -> Tensors {
    unet_release(deployment, false)
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("sd15-mini-bf16-kv-bf16", "sd15_mini.poem"),
        other_size: "sd15-bf16-kv-bf16",
        u4: None,
        release: sd15_release,
        weight: "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight",
    });
}
