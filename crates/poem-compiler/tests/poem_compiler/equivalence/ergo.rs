//! Amazon Ergo's fixture checkpoints: its own names, the attention's q, k
//! and v fused, its routed experts stacked, as bf16 or as the release stores
//! them (MXFP4 codes beside their e8m0 exponents), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An Ergo model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Ergo {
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

/// Ergo 1.1T's dimensions.
pub const ERGO_1P1T: Ergo = Ergo {
    vocab: 262_144,
    hidden: 8192,
    layers: 64,
    q_heads: 64,
    kv_heads: 8,
    head_dim: 128,
    dense_layers: 1,
    dense_inter: 32768,
    experts: 256,
    moe_inter: 4096,
    shared_inter: 8192,
};

/// Its miniature's.
pub const ERGO_MINI: Ergo = Ergo {
    vocab: 32768,
    hidden: 2048,
    layers: 4,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 128,
    dense_layers: 1,
    dense_inter: 4096,
    experts: 16,
    moe_inter: 1024,
    shared_inter: 2048,
};

/// An Ergo checkpoint of dimensions `c`, its routed experts `mxfp4` codes
/// (else bf16), its tensors edited by `edit` before it is written.
pub fn ergo_checkpoint(
    dir: &Path,
    c: &Ergo,
    mxfp4: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put(
        "tok_embeddings.weight".into(),
        vec![c.vocab, c.hidden],
        "BF16",
    );
    put("norm.weight".into(), vec![c.hidden], "BF16");
    put("output.weight".into(), vec![c.vocab, c.hidden], "BF16");
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        for norm in [
            "attention_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "post_ffn_norm.weight",
        ] {
            put(n(norm), vec![c.hidden], "BF16");
        }
        put(n("post_attention_residual.scale"), vec![c.hidden], "F32");
        put(n("post_ffn_residual.scale"), vec![c.hidden], "F32");
        put(
            n("attention.wqkv.weight"),
            vec![q + 2 * kv, c.hidden],
            "BF16",
        );
        put(n("attention.wo.weight"), vec![c.hidden, q], "BF16");
        put(n("attention.q_norm.weight"), vec![c.head_dim], "BF16");
        put(n("attention.k_norm.weight"), vec![c.head_dim], "BF16");
        if l < c.dense_layers {
            put(
                n("feed_forward.up.weight"),
                vec![c.dense_inter, c.hidden],
                "BF16",
            );
            put(
                n("feed_forward.down.weight"),
                vec![c.hidden, c.dense_inter],
                "BF16",
            );
            continue;
        }
        put(
            n("feed_forward.gate_kernel"),
            vec![c.hidden, c.experts],
            "BF16",
        );
        put(n("feed_forward.router_bias"), vec![c.experts], "F32");
        for (leg, rows, cols) in [
            ("up_proj", c.moe_inter, c.hidden),
            ("down_proj", c.hidden, c.moe_inter),
        ] {
            let name = n(&format!("feed_forward.{leg}"));
            if mxfp4 {
                put(name.clone(), vec![c.experts, rows, cols / 2], "U8");
                put(
                    format!("{name}_scale"),
                    vec![c.experts, rows, cols / 32],
                    "U8",
                );
            } else {
                put(name, vec![c.experts, rows, cols], "BF16");
            }
        }
        put(
            n("feed_forward.expert_output_norm.scale"),
            vec![c.experts, c.hidden],
            "BF16",
        );
        put(
            n("feed_forward.shared_up_proj"),
            vec![c.hidden, c.shared_inter],
            "BF16",
        );
        put(
            n("feed_forward.shared_down_proj"),
            vec![c.shared_inter, c.hidden],
            "BF16",
        );
        put(
            n("feed_forward.shared_expert_output_norm.scale"),
            vec![c.hidden],
            "BF16",
        );
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
