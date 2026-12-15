//! InfiX-V1's fixture checkpoints: Transformers' names under `model.`, its
//! routed experts each expert's legs apart or stacked (`moe.gate_proj`), as
//! released (bf16), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An InfiX-V1 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Debug)]
pub struct Infix {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub swa_q_heads: u64,
    pub swa_kv_heads: u64,
    pub swa_qk_dim: u64,
    pub swa_v_dim: u64,
    pub full_layers: Vec<u64>,
    pub dense_layers: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
}

/// InfiX-V1's dimensions.
pub fn infix_v1() -> Infix {
    Infix {
        vocab: 129_280,
        hidden: 4096,
        layers: 42,
        q_heads: 64,
        kv_heads: 4,
        head_dim: 128,
        swa_q_heads: 80,
        swa_kv_heads: 8,
        swa_qk_dim: 192,
        swa_v_dim: 128,
        full_layers: vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 41],
        dense_layers: 1,
        dense_inter: 15488,
        experts: 288,
        moe_inter: 1408,
        shared_inter: 1408,
    }
}

/// Its miniature's.
pub fn infix_v1_mini() -> Infix {
    Infix {
        vocab: 32768,
        hidden: 2048,
        layers: 4,
        q_heads: 16,
        kv_heads: 4,
        head_dim: 128,
        swa_q_heads: 16,
        swa_kv_heads: 4,
        swa_qk_dim: 192,
        swa_v_dim: 128,
        full_layers: vec![0],
        dense_layers: 1,
        dense_inter: 4096,
        experts: 16,
        moe_inter: 512,
        shared_inter: 512,
    }
}

/// An InfiX-V1 checkpoint of dimensions `c`, its routed experts `stacked`
/// or apart, its tensors edited by `edit` before it is written.
pub fn infix_checkpoint(
    dir: &Path,
    c: &Infix,
    stacked: bool,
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
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden], "BF16");
        put(n("post_attention_layernorm.weight"), vec![c.hidden], "BF16");
        let (heads, kv_heads, qk, v) = if c.full_layers.contains(&l) {
            (c.q_heads, c.kv_heads, c.head_dim, c.head_dim)
        } else {
            (c.swa_q_heads, c.swa_kv_heads, c.swa_qk_dim, c.swa_v_dim)
        };
        put(
            n("self_attn.q_proj.weight"),
            vec![heads * qk, c.hidden],
            "BF16",
        );
        put(
            n("self_attn.k_proj.weight"),
            vec![kv_heads * qk, c.hidden],
            "BF16",
        );
        put(
            n("self_attn.v_proj.weight"),
            vec![kv_heads * v, c.hidden],
            "BF16",
        );
        put(
            n("self_attn.o_proj.weight"),
            vec![c.hidden, heads * v],
            "BF16",
        );
        put(n("self_attn.q_norm.weight"), vec![qk], "BF16");
        put(n("self_attn.k_norm.weight"), vec![qk], "BF16");
        put(n("self_attn.softmax_offset"), vec![heads], "BF16");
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
        put(n("moe.gate.weight"), vec![c.experts, c.hidden], "BF16");
        put(n("moe.router_bias"), vec![c.experts], "F32");
        if stacked {
            put(
                n("moe.gate_proj.weight"),
                vec![c.experts, c.moe_inter, c.hidden],
                "BF16",
            );
            put(
                n("moe.up_proj.weight"),
                vec![c.experts, c.moe_inter, c.hidden],
                "BF16",
            );
            put(
                n("moe.down_proj.weight"),
                vec![c.experts, c.hidden, c.moe_inter],
                "BF16",
            );
        } else {
            for e in 0..c.experts {
                let x = |leg: &str| n(&format!("mlp.experts.{e}.{leg}.weight"));
                put(x("gate_proj"), vec![c.moe_inter, c.hidden], "BF16");
                put(x("up_proj"), vec![c.moe_inter, c.hidden], "BF16");
                put(x("down_proj"), vec![c.hidden, c.moe_inter], "BF16");
            }
        }
        let x = |leg: &str| n(&format!("share_expert.{leg}.weight"));
        put(x("gate_proj"), vec![c.shared_inter, c.hidden], "BF16");
        put(x("up_proj"), vec![c.shared_inter, c.hidden], "BF16");
        put(x("down_proj"), vec![c.hidden, c.shared_inter], "BF16");
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
