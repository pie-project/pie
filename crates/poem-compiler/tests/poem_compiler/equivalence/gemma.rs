//! Fixture checkpoints of the Gemma families: sparse safetensors at a size's
//! real widths, their tensors named as each release spells them, their
//! values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Gemma 2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gemma2 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
}

/// A Hugging Face Gemma 2 checkpoint (`Gemma2ForCausalLM`) of dimensions
/// `c`, its tensors' names, shapes and dtypes edited by `edit` before it is
/// written.
pub fn gemma2_checkpoint_with(
    dir: &Path,
    c: &Gemma2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(n(&format!("{norm}.weight")), vec![c.hidden]);
        }
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`gemma2_checkpoint_with`], unedited.
pub fn gemma2_checkpoint(dir: &Path, c: &Gemma2) -> ztensor::Source {
    gemma2_checkpoint_with(dir, c, |_| {})
}

/// A Gemma 3 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gemma3 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Its SigLIP tower's depth, width, MLP width and side in patches (its
    /// still's side over its patch's), where its checkpoint holds one.
    pub vision: Option<(u64, u64, u64, u64)>,
}

/// A Hugging Face Gemma 3 checkpoint of dimensions `c`: the text-only
/// `Gemma3ForCausalLM` (`model.`) without a tower, else
/// `Gemma3ForConditionalGeneration` (`language_model.model.`,
/// `vision_tower.vision_model.`, `multi_modal_projector.`), its tensors
/// edited by `edit` before it is written.
pub fn gemma3_checkpoint_with(
    dir: &Path,
    c: &Gemma3,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if c.vision.is_some() {
        "language_model.model."
    } else {
        "model."
    };
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(n(&format!("{norm}.weight")), vec![c.hidden]);
        }
        put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    if let Some((depth, th, ti, side)) = c.vision {
        let v = |leaf: &str| format!("vision_tower.vision_model.{leaf}");
        // 14-pixel patches, as SigLIP's convolution stores them.
        put(v("embeddings.patch_embedding.weight"), vec![th, 3, 14, 14]);
        put(v("embeddings.patch_embedding.bias"), vec![th]);
        put(
            v("embeddings.position_embedding.weight"),
            vec![side * side, th],
        );
        put(v("post_layernorm.weight"), vec![th]);
        put(v("post_layernorm.bias"), vec![th]);
        put(
            "multi_modal_projector.mm_soft_emb_norm.weight".into(),
            vec![th],
        );
        // Stored input-major: the program reads it turned.
        put(
            "multi_modal_projector.mm_input_projection_weight".into(),
            vec![th, c.hidden],
        );
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("encoder.layers.{l}.{leaf}"));
            for (leaf, shape) in [
                ("layer_norm1.weight", vec![th]),
                ("layer_norm1.bias", vec![th]),
                ("self_attn.q_proj.weight", vec![th, th]),
                ("self_attn.q_proj.bias", vec![th]),
                ("self_attn.k_proj.weight", vec![th, th]),
                ("self_attn.k_proj.bias", vec![th]),
                ("self_attn.v_proj.weight", vec![th, th]),
                ("self_attn.v_proj.bias", vec![th]),
                ("self_attn.out_proj.weight", vec![th, th]),
                ("self_attn.out_proj.bias", vec![th]),
                ("layer_norm2.weight", vec![th]),
                ("layer_norm2.bias", vec![th]),
                ("mlp.fc1.weight", vec![ti, th]),
                ("mlp.fc1.bias", vec![ti]),
                ("mlp.fc2.weight", vec![th, ti]),
                ("mlp.fc2.bias", vec![th]),
            ] {
                put(b(leaf), shape);
            }
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`gemma3_checkpoint_with`], unedited.
pub fn gemma3_checkpoint(dir: &Path, c: &Gemma3) -> ztensor::Source {
    gemma3_checkpoint_with(dir, c, |_| {})
}
