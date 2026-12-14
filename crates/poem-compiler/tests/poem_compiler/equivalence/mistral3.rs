//! Fixture checkpoints of the Mistral 3 family: Transformers' names at a
//! size's real widths, each tensor zero; multimodal (`language_model.model.`
//! beside Pixtral's tower) or text-only (`model.`).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Mistral 3 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Mistral3 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Its tower's depth, width, heads, head width, MLP width and patch,
    /// where its checkpoint is multimodal.
    pub vision: Option<Pixtral>,
}

/// Pixtral's tower's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Pixtral {
    pub depth: u64,
    pub hidden: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub patch: u64,
}

/// A Mistral 3 checkpoint of dimensions `c`, edited by `edit` first.
pub fn mistral3_checkpoint(
    dir: &Path,
    c: &Mistral3,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let (trunk, head) = if c.vision.is_some() {
        ("language_model.model.", "language_model.lm_head.weight")
    } else {
        ("model.", "lm_head.weight")
    };
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    put(
        format!("{trunk}embed_tokens.weight"),
        vec![c.vocab, c.hidden],
    );
    put(format!("{trunk}norm.weight"), vec![c.hidden]);
    put(head.to_string(), vec![c.vocab, c.hidden]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{trunk}layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    if let Some(t) = c.vision {
        let th = t.hidden;
        let w = t.heads * t.head_dim;
        put(
            "vision_tower.patch_conv.weight".into(),
            vec![th, 3, t.patch, t.patch],
        );
        put("vision_tower.ln_pre.weight".into(), vec![th]);
        let m = |leaf: &str| format!("multi_modal_projector.{leaf}.weight");
        put(m("norm"), vec![th]);
        put(m("patch_merger.merging_layer"), vec![th, 4 * th]);
        put(m("linear_1"), vec![c.hidden, th]);
        put(m("linear_2"), vec![c.hidden, c.hidden]);
        for l in 0..t.depth {
            let n = |leaf: &str| format!("vision_tower.transformer.layers.{l}.{leaf}.weight");
            put(n("attention_norm"), vec![th]);
            put(n("ffn_norm"), vec![th]);
            put(n("attention.q_proj"), vec![w, th]);
            put(n("attention.k_proj"), vec![w, th]);
            put(n("attention.v_proj"), vec![w, th]);
            put(n("attention.o_proj"), vec![th, w]);
            put(n("feed_forward.gate_proj"), vec![t.inter, th]);
            put(n("feed_forward.up_proj"), vec![t.inter, th]);
            put(n("feed_forward.down_proj"), vec![th, t.inter]);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
