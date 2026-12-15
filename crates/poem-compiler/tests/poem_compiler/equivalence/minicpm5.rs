//! MiniCPM-5 MoE's fixture checkpoints: Transformers' names under `model.`,
//! each expert's legs apart, as released (bf16), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A MiniCPM-5 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Minicpm5 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub dense_layers: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
}

/// MiniCPM-5 15B-A2.5B's widths, `layers` deep with `experts` experts.
pub const fn minicpm5_15b(layers: u64, experts: u64) -> Minicpm5 {
    Minicpm5 {
        vocab: 130_560,
        hidden: 2048,
        layers,
        q_heads: 32,
        kv_heads: 2,
        head_dim: 128,
        dense_layers: 1,
        dense_inter: 8192,
        experts,
        moe_inter: 512,
        shared_inter: 512,
    }
}

/// A MiniCPM-5 checkpoint of dimensions `c`, its tensors edited by `edit`
/// before it is written.
pub fn minicpm5_checkpoint(
    dir: &Path,
    c: &Minicpm5,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put(
        "model.embed_tokens.weight".into(),
        vec![c.vocab, c.hidden],
        "BF16",
    );
    put("model.norm.weight".into(), vec![c.hidden], "BF16");
    put("lm_head.weight".into(), vec![c.vocab, c.hidden], "BF16");
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden], "BF16");
        put(n("post_attention_layernorm.weight"), vec![c.hidden], "BF16");
        put(n("self_attn.q_proj.weight"), vec![2 * q, c.hidden], "BF16");
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden], "BF16");
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden], "BF16");
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q], "BF16");
        if l < c.dense_layers {
            put(
                n("mlp.gate_proj.weight"),
                vec![c.dense_inter, c.hidden],
                "BF16",
            );
            put(
                n("mlp.up_proj.weight"),
                vec![c.dense_inter, c.hidden],
                "BF16",
            );
            put(
                n("mlp.down_proj.weight"),
                vec![c.hidden, c.dense_inter],
                "BF16",
            );
            continue;
        }
        put(n("mlp.gate.weight"), vec![c.experts, c.hidden], "BF16");
        put(
            n("mlp.gate.e_score_correction_bias"),
            vec![c.experts],
            "F32",
        );
        for e in 0..c.experts {
            let x = |leg: &str| n(&format!("mlp.experts.{e}.{leg}.weight"));
            put(x("gate_proj"), vec![c.moe_inter, c.hidden], "BF16");
            put(x("up_proj"), vec![c.moe_inter, c.hidden], "BF16");
            put(x("down_proj"), vec![c.hidden, c.moe_inter], "BF16");
        }
        let x = |leg: &str| n(&format!("mlp.shared_experts.{leg}.weight"));
        put(x("gate_proj"), vec![c.shared_inter, c.hidden], "BF16");
        put(x("up_proj"), vec![c.shared_inter, c.hidden], "BF16");
        put(x("down_proj"), vec![c.hidden, c.shared_inter], "BF16");
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
