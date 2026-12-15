//! DeepSeek-V3 / R1 / V3.2 fixture checkpoints: Hugging Face names under
//! `model.`, each expert apart, as released (128-square block FP8) or bf16.

use std::path::Path;

use super::quant::block_fp8;
use super::{Held, sparse_safetensors};

/// A DeepSeek-V3 model's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Deepseek3 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub dense_layers: u64,
    pub heads: u64,
    pub q_lora_rank: u64,
    pub kv_lora_rank: u64,
    pub nope: u64,
    pub rope: u64,
    pub v_head_dim: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_inter: u64,
    /// The lightning indexer's heads and head width, where it has one.
    pub index: Option<(u64, u64)>,
}

/// The DeepSeek-V3 miniature's dimensions.
pub const V3_MINI: Deepseek3 = Deepseek3 {
    vocab: 32768,
    hidden: 2048,
    layers: 4,
    dense_layers: 1,
    heads: 16,
    q_lora_rank: 512,
    kv_lora_rank: 512,
    nope: 128,
    rope: 64,
    v_head_dim: 128,
    dense_inter: 4096,
    experts: 8,
    moe_inter: 1024,
    index: None,
};

/// The DeepSeek-V3.2 miniature's: V3's and an indexer of 16 heads.
pub const V32_MINI: Deepseek3 = Deepseek3 {
    index: Some((16, 128)),
    ..V3_MINI
};

/// How a DeepSeek-V3 checkpoint stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deepseek3Layout {
    /// Every tensor bf16 (the score bias f32).
    Bf16,
    /// As released: every projection, dense MLP, expert and the shared
    /// expert e4m3 beside f32 `.weight_scale_inv` factors a 128-square
    /// block; the table, the head, the norms, the router and the indexer's
    /// head weights bf16.
    Fp8,
}

/// A DeepSeek-V3 checkpoint of dimensions `c` laid out as `layout`, its
/// tensors edited by `edit` before it is written.
pub fn deepseek3_checkpoint_with(
    dir: &Path,
    c: &Deepseek3,
    layout: Deepseek3Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    let mut f32s = Vec::new();
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
        put(a("q_a_proj.weight"), vec![c.q_lora_rank, c.hidden]);
        put(a("q_a_layernorm.weight"), vec![c.q_lora_rank]);
        put(
            a("q_b_proj.weight"),
            vec![c.heads * (c.nope + c.rope), c.q_lora_rank],
        );
        put(
            a("kv_a_proj_with_mqa.weight"),
            vec![c.kv_lora_rank + c.rope, c.hidden],
        );
        put(a("kv_a_layernorm.weight"), vec![c.kv_lora_rank]);
        put(
            a("kv_b_proj.weight"),
            vec![c.heads * (c.nope + c.v_head_dim), c.kv_lora_rank],
        );
        put(a("o_proj.weight"), vec![c.hidden, c.heads * c.v_head_dim]);
        if let Some((heads, dim)) = c.index {
            put(a("indexer.wq_b.weight"), vec![heads * dim, c.q_lora_rank]);
            put(a("indexer.wk.weight"), vec![dim, c.hidden]);
            put(a("indexer.weights_proj.weight"), vec![heads, c.hidden]);
            put(a("indexer.k_norm.weight"), vec![dim]);
            put(a("indexer.k_norm.bias"), vec![dim]);
        }
        let mlp = |put: &mut dyn FnMut(String, Vec<u64>), p: String, inter: u64| {
            put(format!("{p}.gate_proj.weight"), vec![inter, c.hidden]);
            put(format!("{p}.up_proj.weight"), vec![inter, c.hidden]);
            put(format!("{p}.down_proj.weight"), vec![c.hidden, inter]);
        };
        if l < c.dense_layers {
            mlp(&mut put, n("mlp"), c.dense_inter);
            continue;
        }
        put(n("mlp.gate.weight"), vec![c.experts, c.hidden]);
        f32s.push((n("mlp.gate.e_score_correction_bias"), vec![c.experts]));
        mlp(&mut put, n("mlp.shared_experts"), c.moe_inter);
        for e in 0..c.experts {
            mlp(&mut put, n(&format!("mlp.experts.{e}")), c.moe_inter);
        }
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    if layout == Deepseek3Layout::Fp8 {
        tensors = block_fp8(tensors, |name| {
            name.ends_with("_proj.weight")
                && !name.contains("weights_proj")
                && name.starts_with("model.layers.")
                || name.ends_with("proj_with_mqa.weight")
                || name.ends_with("indexer.wq_b.weight")
                || name.ends_with("indexer.wk.weight")
        });
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`deepseek3_checkpoint_with`], unedited.
pub fn deepseek3_checkpoint(dir: &Path, c: &Deepseek3, layout: Deepseek3Layout) -> ztensor::Source {
    deepseek3_checkpoint_with(dir, c, layout, |_| {})
}
