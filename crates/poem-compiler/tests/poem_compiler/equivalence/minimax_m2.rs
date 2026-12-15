//! MiniMax-M2 fixture checkpoints: the release's names under `model.`, each
//! expert's `w1`/`w3`/`w2` apart, as MiniMax ships them (128-square block
//! FP8) or as NVIDIA ModelOpt exports them (NVFP4 experts).

use std::path::Path;

use super::quant::{block_fp8, nvfp4};
use super::{Held, sparse_safetensors};

/// A MiniMax-M2 model's dimensions (a miniature's counts as it reads them).
#[derive(Clone, Copy, Debug)]
pub struct MinimaxM2 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub experts: u64,
    pub inter: u64,
}

/// The miniature of MiniMax-M2.5: four layers, sixteen experts.
pub const M25_MINI: MinimaxM2 = MinimaxM2 {
    vocab: 200_064,
    hidden: 3072,
    layers: 4,
    q_heads: 48,
    kv_heads: 8,
    head_dim: 128,
    experts: 16,
    inter: 1536,
};

/// How a MiniMax-M2 checkpoint stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinimaxM2Layout {
    /// Every tensor bf16: no release, a checkpoint no deployment serves.
    Bf16,
    /// As released: every projection and expert e4m3 beside f32
    /// `.weight_scale_inv` factors a 128-square block; the table, head,
    /// norms and router bf16, the score bias f32.
    Fp8,
    /// As ModelOpt exports it: each expert NVFP4 (`.weight` e2m1 pairs,
    /// `.weight_scale` e4m3 a 16, scalar `.weight_scale_2` and
    /// `.input_scale`), the rest bf16.
    ModelOpt,
}

/// A MiniMax-M2 checkpoint of dimensions `c` laid out as `layout`, its
/// tensors edited by `edit` before it is written.
pub fn minimax_m2_checkpoint_with(
    dir: &Path,
    c: &MinimaxM2,
    layout: MinimaxM2Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    let mut f32s = Vec::new();
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("self_attn.q_norm.weight"), vec![q]);
        put(n("self_attn.k_norm.weight"), vec![kv]);
        put(n("block_sparse_moe.gate.weight"), vec![c.experts, c.hidden]);
        f32s.push((
            n("block_sparse_moe.e_score_correction_bias"),
            vec![c.experts],
        ));
        for e in 0..c.experts {
            let x = |leg: &str| n(&format!("block_sparse_moe.experts.{e}.{leg}.weight"));
            put(x("w1"), vec![c.inter, c.hidden]);
            put(x("w3"), vec![c.inter, c.hidden]);
            put(x("w2"), vec![c.hidden, c.inter]);
        }
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    tensors = match layout {
        MinimaxM2Layout::Bf16 => tensors,
        MinimaxM2Layout::Fp8 => block_fp8(tensors, |name| {
            name.contains(".self_attn.") && name.ends_with("_proj.weight")
                || name.contains(".experts.")
        }),
        MinimaxM2Layout::ModelOpt => nvfp4(tensors, |name| name.contains(".experts.")),
    };
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`minimax_m2_checkpoint_with`], unedited.
pub fn minimax_m2_checkpoint(
    dir: &Path,
    c: &MinimaxM2,
    layout: MinimaxM2Layout,
) -> ztensor::Source {
    minimax_m2_checkpoint_with(dir, c, layout, |_| {})
}
