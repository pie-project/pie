//! Fixture checkpoints of the Phi-2 and Phi-4 families: Transformers' names
//! at a size's real widths, each tensor zero, as the gate reads them.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Phi model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Phi {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Whether its head is its embedding table (no `lm_head.weight`).
    pub tied: bool,
}

/// A Phi-2 checkpoint (`PhiForCausalLM`) of dimensions `c`: biased
/// projections, one `input_layernorm` a block, a biased head.
pub fn phi2_checkpoint(dir: &Path, c: &Phi, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.final_layernorm.weight".into(), vec![c.hidden]);
    put("model.final_layernorm.bias".into(), vec![c.hidden]);
    put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    put("lm_head.bias".into(), vec![c.vocab]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("input_layernorm.bias"), vec![c.hidden]);
        for (leaf, rows, cols) in [
            ("self_attn.q_proj", q, c.hidden),
            ("self_attn.k_proj", kv, c.hidden),
            ("self_attn.v_proj", kv, c.hidden),
            ("self_attn.dense", c.hidden, q),
            ("mlp.fc1", c.inter, c.hidden),
            ("mlp.fc2", c.hidden, c.inter),
        ] {
            put(n(&format!("{leaf}.weight")), vec![rows, cols]);
            put(n(&format!("{leaf}.bias")), vec![rows]);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// A Phi-4 checkpoint (`Phi3ForCausalLM`) of dimensions `c`: each layer's
/// `qkv_proj` and `gate_up_proj` fused.
pub fn phi4_checkpoint(dir: &Path, c: &Phi, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    if !c.tied {
        put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    }
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.qkv_proj.weight"), vec![q + 2 * kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_up_proj.weight"), vec![2 * c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
