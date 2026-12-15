//! OWLv2's fixture checkpoints: Transformers' `Owlv2ForObjectDetection`
//! names, as released, each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An OWLv2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Owl2 {
    pub vocab: u64,
    pub proj_dim: u64,
    pub t_hidden: u64,
    pub t_layers: u64,
    pub t_inter: u64,
    pub t_max_pos: u64,
    pub v_hidden: u64,
    pub v_layers: u64,
    pub v_inter: u64,
    pub patch: u64,
    pub grid_side: u64,
}

pub const OWLV2_BASE: Owl2 = Owl2 {
    vocab: 49408,
    proj_dim: 512,
    t_hidden: 512,
    t_layers: 12,
    t_inter: 2048,
    t_max_pos: 16,
    v_hidden: 768,
    v_layers: 12,
    v_inter: 3072,
    patch: 16,
    grid_side: 60,
};

pub const OWLV2_LARGE: Owl2 = Owl2 {
    vocab: 49408,
    proj_dim: 768,
    t_hidden: 768,
    t_layers: 12,
    t_inter: 3072,
    t_max_pos: 16,
    v_hidden: 1024,
    v_layers: 24,
    v_inter: 4096,
    patch: 14,
    grid_side: 72,
};

pub const OWL2_MINI: Owl2 = Owl2 {
    vocab: 4096,
    proj_dim: 256,
    t_hidden: 256,
    t_layers: 2,
    t_inter: 512,
    t_max_pos: 16,
    v_hidden: 256,
    v_layers: 2,
    v_inter: 512,
    patch: 16,
    grid_side: 8,
};

/// An OWLv2 checkpoint of dimensions `c`, its tensors edited by `edit`
/// before it is written.
pub fn owl2_checkpoint(dir: &Path, c: &Owl2, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    let biased =
        |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, o: u64, i: u64| {
            put(format!("{stem}.weight"), vec![o, i], "F32");
            put(format!("{stem}.bias"), vec![o], "F32");
        };
    let layer =
        |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, d: u64, inter: u64| {
            for ln in ["layer_norm1", "layer_norm2"] {
                put(format!("{stem}.{ln}.weight"), vec![d], "F32");
                put(format!("{stem}.{ln}.bias"), vec![d], "F32");
            }
            for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                put(format!("{stem}.self_attn.{p}.weight"), vec![d, d], "F32");
                put(format!("{stem}.self_attn.{p}.bias"), vec![d], "F32");
            }
            put(format!("{stem}.mlp.fc1.weight"), vec![inter, d], "F32");
            put(format!("{stem}.mlp.fc1.bias"), vec![inter], "F32");
            put(format!("{stem}.mlp.fc2.weight"), vec![d, inter], "F32");
            put(format!("{stem}.mlp.fc2.bias"), vec![d], "F32");
        };
    let t = "owlv2.text_model.";
    put(
        format!("{t}embeddings.token_embedding.weight"),
        vec![c.vocab, c.t_hidden],
        "F32",
    );
    put(
        format!("{t}embeddings.position_embedding.weight"),
        vec![c.t_max_pos, c.t_hidden],
        "F32",
    );
    for l in 0..c.t_layers {
        layer(
            &mut put,
            format!("{t}encoder.layers.{l}"),
            c.t_hidden,
            c.t_inter,
        );
    }
    put(
        format!("{t}final_layer_norm.weight"),
        vec![c.t_hidden],
        "F32",
    );
    put(format!("{t}final_layer_norm.bias"), vec![c.t_hidden], "F32");
    put(
        "owlv2.text_projection.weight".into(),
        vec![c.proj_dim, c.t_hidden],
        "F32",
    );
    put("owlv2.logit_scale".into(), vec![], "F32");
    let v = "owlv2.vision_model.";
    let vh = c.v_hidden;
    put(
        format!("{v}embeddings.patch_embedding.weight"),
        vec![vh, 3, c.patch, c.patch],
        "F32",
    );
    put(format!("{v}embeddings.class_embedding"), vec![vh], "F32");
    put(
        format!("{v}embeddings.position_embedding.weight"),
        vec![c.grid_side * c.grid_side + 1, vh],
        "F32",
    );
    for ln in ["pre_layernorm", "post_layernorm"] {
        put(format!("{v}{ln}.weight"), vec![vh], "F32");
        put(format!("{v}{ln}.bias"), vec![vh], "F32");
    }
    for l in 0..c.v_layers {
        layer(&mut put, format!("{v}encoder.layers.{l}"), vh, c.v_inter);
    }
    put(
        "owlv2.visual_projection.weight".into(),
        vec![c.proj_dim, vh],
        "F32",
    );
    put("layer_norm.weight".into(), vec![vh], "F32");
    put("layer_norm.bias".into(), vec![vh], "F32");
    for (stem, o) in [
        ("class_head.dense0", c.proj_dim),
        ("class_head.logit_scale", 1),
        ("class_head.logit_shift", 1),
        ("box_head.dense0", vh),
        ("box_head.dense1", vh),
        ("box_head.dense2", 4),
        ("objectness_head.dense0", vh),
        ("objectness_head.dense1", vh),
        ("objectness_head.dense2", 1),
    ] {
        biased(&mut put, stem.to_string(), o, vh);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
