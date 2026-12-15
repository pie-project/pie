//! Dots3 NOTE's fixture checkpoints: Transformers' names under `model.`,
//! each expert's legs apart, as released (bf16), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Dots3 NOTE latent attention's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Mla {
    pub heads: u64,
    pub q_lora_rank: u64,
    pub kv_lora_rank: u64,
    pub qk_nope_head_dim: u64,
    pub qk_rope_head_dim: u64,
    pub v_head_dim: u64,
}

/// Its full (indexed) layers' latent attention.
pub const FULL: Mla = Mla {
    heads: 128,
    q_lora_rank: 1024,
    kv_lora_rank: 512,
    qk_nope_head_dim: 128,
    qk_rope_head_dim: 64,
    v_head_dim: 128,
};

/// Its sliding layers'.
pub const SLIDING: Mla = Mla {
    heads: 64,
    q_lora_rank: 1024,
    kv_lora_rank: 1024,
    qk_nope_head_dim: 192,
    qk_rope_head_dim: 64,
    v_head_dim: 128,
};

const VOCAB: u64 = 152_064;
const HIDDEN: u64 = 5120;
const INDEX_HEADS: u64 = 64;
const INDEX_HEAD_DIM: u64 = 128;
const DENSE_INTER: u64 = 13824;
const MOE_INTER: u64 = 1536;

/// The release's full layers among its first `layers`.
pub fn full_layers(layers: u64) -> Vec<u64> {
    let mut full = vec![0];
    full.extend((1..46).step_by(4));
    full.retain(|l| *l < layers);
    full
}

/// A Dots3 NOTE checkpoint `layers` deep with `experts` experts, its tensors
/// edited by `edit` before it is written.
pub fn dots3_note_checkpoint(
    dir: &Path,
    layers: u64,
    experts: u64,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put(
        "model.embed_tokens.weight".into(),
        vec![VOCAB, HIDDEN],
        "BF16",
    );
    put("model.norm.weight".into(), vec![HIDDEN], "BF16");
    put("lm_head.weight".into(), vec![VOCAB, HIDDEN], "BF16");
    let full = full_layers(layers);
    for l in 0..layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![HIDDEN], "BF16");
        put(n("post_attention_layernorm.weight"), vec![HIDDEN], "BF16");
        let a = if full.contains(&l) { FULL } else { SLIDING };
        let qk = a.qk_nope_head_dim + a.qk_rope_head_dim;
        let s = |leaf: &str| n(&format!("self_attn.{leaf}"));
        put(s("q_a_proj.weight"), vec![a.q_lora_rank, HIDDEN], "BF16");
        put(s("q_a_layernorm.weight"), vec![a.q_lora_rank], "BF16");
        put(
            s("q_b_proj.weight"),
            vec![a.heads * qk, a.q_lora_rank],
            "BF16",
        );
        put(
            s("kv_a_proj_with_mqa.weight"),
            vec![a.kv_lora_rank + a.qk_rope_head_dim, HIDDEN],
            "BF16",
        );
        put(s("kv_a_layernorm.weight"), vec![a.kv_lora_rank], "BF16");
        put(
            s("k_rope_only_layernorm.weight"),
            vec![a.qk_rope_head_dim],
            "BF16",
        );
        put(
            s("kv_b_proj.weight"),
            vec![
                a.heads * (a.qk_nope_head_dim + a.v_head_dim),
                a.kv_lora_rank,
            ],
            "BF16",
        );
        put(s("g_proj.weight"), vec![a.heads, HIDDEN], "BF16");
        put(
            s("o_proj.weight"),
            vec![HIDDEN, a.heads * a.v_head_dim],
            "BF16",
        );
        if full.contains(&l) {
            let ix = |leaf: &str| s(&format!("indexer.{leaf}"));
            put(
                ix("wq_b.weight"),
                vec![INDEX_HEADS * INDEX_HEAD_DIM, a.q_lora_rank],
                "BF16",
            );
            put(ix("wk.weight"), vec![INDEX_HEAD_DIM, HIDDEN], "BF16");
            put(ix("weights_proj.weight"), vec![INDEX_HEADS, HIDDEN], "BF16");
            put(ix("k_norm.weight"), vec![INDEX_HEAD_DIM], "BF16");
            put(ix("k_norm.bias"), vec![INDEX_HEAD_DIM], "BF16");
        }
        if l < 1 {
            put(n("mlp.gate_proj.weight"), vec![DENSE_INTER, HIDDEN], "BF16");
            put(n("mlp.up_proj.weight"), vec![DENSE_INTER, HIDDEN], "BF16");
            put(n("mlp.down_proj.weight"), vec![HIDDEN, DENSE_INTER], "BF16");
            continue;
        }
        put(n("mlp.gate.weight"), vec![experts, HIDDEN], "BF16");
        put(n("mlp.gate.e_score_correction_bias"), vec![experts], "F32");
        for e in 0..experts {
            let x = |leg: &str| n(&format!("mlp.experts.{e}.{leg}.weight"));
            put(x("gate_proj"), vec![MOE_INTER, HIDDEN], "BF16");
            put(x("up_proj"), vec![MOE_INTER, HIDDEN], "BF16");
            put(x("down_proj"), vec![HIDDEN, MOE_INTER], "BF16");
        }
        let x = |leg: &str| n(&format!("mlp.shared_experts.{leg}.weight"));
        put(x("gate_proj"), vec![MOE_INTER, HIDDEN], "BF16");
        put(x("up_proj"), vec![MOE_INTER, HIDDEN], "BF16");
        put(x("down_proj"), vec![HIDDEN, MOE_INTER], "BF16");
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
