//! Nanbeige 4.3's fixture checkpoints: Transformers' names under `model.`,
//! as released (bf16), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Nanbeige 4 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Nanbeige4 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
}

/// Nanbeige 4.3 3B's widths, `layers` deep.
pub const fn nanbeige43_3b(layers: u64) -> Nanbeige4 {
    Nanbeige4 {
        vocab: 166_144,
        hidden: 3072,
        layers,
        q_heads: 48,
        kv_heads: 8,
        head_dim: 128,
        inter: 10752,
    }
}

/// A Nanbeige 4 checkpoint of dimensions `c`, its tensors edited by `edit`
/// before it is written.
pub fn nanbeige4_checkpoint(
    dir: &Path,
    c: &Nanbeige4,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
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
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
