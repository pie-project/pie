//! The HunyuanVideo family's closure: every older deployment of the `hunyuan_video`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, hunyuan_video_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("hunyuan-video", "hunyuan_video_13b.poem"),
    ("hunyuan-video-mini", "hunyuan_video_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("hunyuan_video", MOVED, |d, dir| {
        Some(hunyuan_video_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("hunyuan-video-mini-bf16-kv-bf16", "hunyuan_video_mini.poem"),
        other_size: "hunyuan-video-bf16-kv-bf16",
        u4: Some((
            "hunyuan-video-u4g64-kv-bf16",
            "hunyuan_video_13b.poem",
            "hunyuan-video-bf16-kv-bf16",
        )),
        release: hunyuan_video_release,
        weight: "dit.transformer_blocks.0.attn.to_q.weight",
    });
}
