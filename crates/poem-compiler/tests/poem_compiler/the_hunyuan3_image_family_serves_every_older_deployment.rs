//! The HunyuanImage 3 family's closure: every older deployment of the `hunyuan3_image`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its release (the
//! flagship's spelled at its own widths, which no all-bf16 deployment
//! serves), which the all-bf16 miniature serves as stored (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, hunyuan3_image_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("hunyuanimage3-80b-a13b", "hunyuanimage3_80b_a13b.poem"),
    ("hunyuanimage3-mini", "hunyuanimage3_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("hunyuan3_image", MOVED, |d, dir| {
        Some(hunyuan3_image_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 1, 1));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("hunyuanimage3-mini-bf16-kv-bf16", "hunyuanimage3_mini.poem"),
        other_size: "hunyuanimage3-80b-a13b-bf16-u8g64-kv-bf16",
        u4: Some((
            "hunyuanimage3-80b-a13b-bf16-u4g64-kv-bf16",
            "hunyuanimage3_80b_a13b.poem",
            "hunyuanimage3-80b-a13b-bf16-u4g64-kv-bf16",
        )),
        release: hunyuan3_image_release,
        weight: "model.layers.0.self_attn.o_proj.weight",
    });
}
