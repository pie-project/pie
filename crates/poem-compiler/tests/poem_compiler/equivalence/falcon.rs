//! Fixture checkpoints of the Falcon family: Transformers' names under
//! `transformer.` at a size's real widths, each tensor zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Falcon model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Falcon {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// One `input_layernorm` a block, else `ln_attn` and `ln_mlp`.
    pub single_ln: bool,
    /// Whether its head is its embedding table (no `lm_head.weight`).
    pub tied: bool,
}

/// A Falcon checkpoint of dimensions `c`, edited by `edit` first.
pub fn falcon_checkpoint(
    dir: &Path,
    c: &Falcon,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    put(
        "transformer.word_embeddings.weight".into(),
        vec![c.vocab, c.hidden],
    );
    put("transformer.ln_f.weight".into(), vec![c.hidden]);
    put("transformer.ln_f.bias".into(), vec![c.hidden]);
    if !c.tied {
        put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    }
    for l in 0..c.layers {
        let n = |leaf: &str| format!("transformer.h.{l}.{leaf}");
        let norms: &[&str] = if c.single_ln {
            &["input_layernorm"]
        } else {
            &["ln_attn", "ln_mlp"]
        };
        for norm in norms {
            put(n(&format!("{norm}.weight")), vec![c.hidden]);
            put(n(&format!("{norm}.bias")), vec![c.hidden]);
        }
        put(
            n("self_attention.query_key_value.weight"),
            vec![q + 2 * kv, c.hidden],
        );
        put(n("self_attention.dense.weight"), vec![c.hidden, q]);
        put(n("mlp.dense_h_to_4h.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.dense_4h_to_h.weight"), vec![c.hidden, c.inter]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
