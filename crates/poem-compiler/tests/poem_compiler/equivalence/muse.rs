//! Fixture checkpoints of Muse Glimmer: its tensors spelled as each layout
//! the older package reads, values zero.

use std::path::Path;

use super::{Held, mlx_quantized, sparse_safetensors};

/// A Muse Glimmer model's dimensions, as its spec and its entry state them.
pub struct Glimmer {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
}

/// How a checkpoint spells a Muse model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseLayout {
    /// Transformers': the text model under `model.language_model.`.
    Hf,
    /// MLX's names, each matrix affine 4-bit codes in groups of 64.
    MlxU4,
}

/// A Muse Glimmer checkpoint of dimensions `c` laid out as `layout`.
pub fn glimmer_checkpoint(dir: &Path, c: &Glimmer, layout: MuseLayout) -> ztensor::Source {
    glimmer_checkpoint_with(dir, c, layout, |_| {})
}

/// [`glimmer_checkpoint`], its tensors edited by `edit` before it is written.
pub fn glimmer_checkpoint_with(
    dir: &Path,
    c: &Glimmer,
    layout: MuseLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let (p, head) = match layout {
        MuseLayout::Hf => ("model.language_model.", "lm_head.weight"),
        MuseLayout::MlxU4 => ("language_model.model.", "language_model.lm_head.weight"),
    };
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    put(head.to_string(), vec![c.vocab, c.hidden]);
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
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.gate_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    if layout == MuseLayout::MlxU4 {
        tensors = mlx_quantized(tensors);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
