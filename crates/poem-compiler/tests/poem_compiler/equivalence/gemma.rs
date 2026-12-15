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
