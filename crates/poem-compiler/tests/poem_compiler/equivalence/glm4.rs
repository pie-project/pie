//! GLM-4.5 / 4.6 / 4.7 fixture checkpoints: Transformers' names under
//! `model.`, each expert apart, as released (bf16) or as NVIDIA ModelOpt
//! exports them in NVFP4.

use std::path::Path;

use super::quant::nvfp4;
use super::{Held, sparse_safetensors};

/// A GLM-4.5 model's dimensions, as its spec and its entry state them (a
/// miniature's counts as it reads them).
#[derive(Clone, Copy, Debug)]
pub struct Glm4 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub qk_norm: bool,
    pub experts: u64,
    pub inter: u64,
    pub shared_inter: u64,
    pub dense_layers: u64,
    pub dense_inter: u64,
}

/// How a GLM-4.5 checkpoint stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm4Layout {
    /// As released: every tensor bf16 (the score bias f32).
    Hf,
    /// As ModelOpt exports it: every MLP's legs (dense, shared, routed)
    /// NVFP4 (`.weight` e2m1 pairs, `.weight_scale` e4m3 a 16, scalar
    /// `.weight_scale_2` and `.input_scale`); attention, table and head bf16.
    ModelOpt,
}

/// A GLM-4.5 checkpoint of dimensions `c` laid out as `layout`, its tensors
/// edited by `edit` before it is written, its values zero.
pub fn glm4_checkpoint_with(
    dir: &Path,
    c: &Glm4,
    layout: Glm4Layout,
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
        for (p, rows) in [("q_proj", q), ("k_proj", kv), ("v_proj", kv)] {
            put(n(&format!("self_attn.{p}.weight")), vec![rows, c.hidden]);
            put(n(&format!("self_attn.{p}.bias")), vec![rows]);
        }
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        if c.qk_norm {
            put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
            put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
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
        mlp(&mut put, n("mlp.shared_experts"), c.shared_inter);
        for e in 0..c.experts {
            mlp(&mut put, n(&format!("mlp.experts.{e}")), c.inter);
        }
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    if layout == Glm4Layout::ModelOpt {
        tensors = nvfp4_mlps(tensors);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`glm4_checkpoint_with`], unedited.
pub fn glm4_checkpoint(dir: &Path, c: &Glm4, layout: Glm4Layout) -> ztensor::Source {
    glm4_checkpoint_with(dir, c, layout, |_| {})
}

/// `tensors`, each MLP leg (`*.{gate,up,down}_proj.weight` under `.mlp.`)
/// as ModelOpt's NVFP4 stores it; the rest as they were.
fn nvfp4_mlps(tensors: Vec<Held>) -> Vec<Held> {
    nvfp4(tensors, |name| {
        name.contains(".mlp.")
            && [".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"]
                .iter()
                .any(|t| name.ends_with(t))
    })
}
