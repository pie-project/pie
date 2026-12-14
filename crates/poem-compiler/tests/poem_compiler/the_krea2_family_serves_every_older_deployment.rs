//! The Krea-2 family's closure: every older deployment of the `krea2`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release,
//! which the bf16 deployments serve as stored (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, krea2_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[("krea-2", "krea_2.poem"), ("krea2-mini", "krea2_mini.poem")];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("krea2", MOVED, |d, dir| {
        Some(krea2_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("krea2-mini-bf16-kv-bf16", "krea2_mini.poem"),
        other_size: "krea-2-bf16-kv-bf16",
        u4: Some(("krea-2-u4g64-kv-bf16", "krea_2.poem", "krea-2-bf16-kv-bf16")),
        release: krea2_release,
        weight: "dit.blocks.0.attn.wq.weight",
    });
}
