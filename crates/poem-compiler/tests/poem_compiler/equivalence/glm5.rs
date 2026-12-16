//! GLM-5 fixture checkpoints: Transformers' names, each expert's projections
//! apart, GLM-5.3's draft head the layer after the last; bf16, the
//! release's 128-square block FP8, or ModelOpt's export (attention and
//! shared experts bf16, the dense MLP per-tensor e4m3, routed experts NVFP4).

use std::path::Path;

use super::quant::{block_fp8, nvfp4};
use super::{Held, sparse_safetensors};

/// A GLM-5 model's dimensions (a miniature's counts as it reads them).
#[derive(Clone, Copy, Debug)]
pub struct Glm5 {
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
    pub index_heads: u64,
    pub index_head_dim: u64,
    /// The layers ranking their keys: `l` where `max(l - offset + 1, 0) %
    /// freq == 0`.
    pub index_freq: u64,
    pub index_offset: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_inter: u64,
    /// Whether the routers hold a score bias.
    pub router_bias: bool,
    /// Whether it holds the MTP draft head, the layer after the last.
    pub mtp: bool,
}

/// GLM-5.3's miniature: its first seven layers, eight experts.
pub const GLM53_MINI: Glm5 = Glm5 {
    vocab: 154_880,
    hidden: 6144,
    layers: 7,
    dense_layers: 3,
    heads: 64,
    q_lora_rank: 2048,
    kv_lora_rank: 512,
    nope: 192,
    rope: 64,
    v_head_dim: 256,
    index_heads: 32,
    index_head_dim: 128,
    index_freq: 4,
    index_offset: 3,
    dense_inter: 12288,
    experts: 8,
    moe_inter: 2048,
    router_bias: true,
    mtp: false,
};

/// How a GLM-5 checkpoint stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm5Layout {
    Bf16,
    /// The release's FP8: every projection, MLP and expert e4m3 beside f32
    /// `*_scale_inv` factors a 128-square block; the table, the head, the
    /// norms, the routers, the indexers' head weights and the draft head's
    /// `eh_proj` bf16.
    Fp8,
    /// ModelOpt's export: the dense MLPs e4m3 under one `.weight_scale` (and
    /// `.input_scale`), the routed experts NVFP4, the rest bf16.
    ModelOpt,
}

/// A GLM-5 checkpoint of dimensions `c` laid out as `layout`, its tensors
/// edited by `edit` before it is written.
pub fn glm5_checkpoint_with(
    dir: &Path,
    c: &Glm5,
    layout: Glm5Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    let mut f32s = Vec::new();
    let ranks = |l: u64| {
        (l + 1)
            .saturating_sub(c.index_offset)
            .is_multiple_of(c.index_freq)
    };
    let last = c.layers + u64::from(c.mtp);
    for l in 0..last {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        let draft = l == c.layers;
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
        if draft || ranks(l) {
            let (heads, dim) = (c.index_heads, c.index_head_dim);
            put(a("indexer.wq_b.weight"), vec![heads * dim, c.q_lora_rank]);
            put(a("indexer.wk.weight"), vec![dim, c.hidden]);
            put(a("indexer.weights_proj.weight"), vec![heads, c.hidden]);
            put(a("indexer.k_norm.weight"), vec![dim]);
            put(a("indexer.k_norm.bias"), vec![dim]);
        }
        if draft {
            put(n("enorm.weight"), vec![c.hidden]);
            put(n("hnorm.weight"), vec![c.hidden]);
            put(n("eh_proj.weight"), vec![c.hidden, 2 * c.hidden]);
            put(n("shared_head.norm.weight"), vec![c.hidden]);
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
        if c.router_bias {
            f32s.push((n("mlp.gate.e_score_correction_bias"), vec![c.experts]));
        }
        mlp(&mut put, n("mlp.shared_experts"), c.moe_inter);
        for e in 0..c.experts {
            mlp(&mut put, n(&format!("mlp.experts.{e}")), c.moe_inter);
        }
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    let dense = |name: &str| {
        name.starts_with("model.layers.")
            && name.contains(".mlp.")
            && !name.contains(".experts.")
            && name.ends_with("_proj.weight")
            && name
                .split('.')
                .nth(2)
                .and_then(|l| l.parse::<u64>().ok())
                .is_some_and(|l| l < c.dense_layers)
    };
    tensors = match layout {
        Glm5Layout::Bf16 => tensors,
        Glm5Layout::Fp8 => block_fp8(tensors, |name| {
            name.starts_with("model.layers.")
                && (name.ends_with("_proj.weight")
                    || name.ends_with("proj_with_mqa.weight")
                    || name.ends_with("indexer.wq_b.weight")
                    || name.ends_with("indexer.wk.weight"))
                && !name.ends_with("weights_proj.weight")
                && !name.ends_with("eh_proj.weight")
        }),
        Glm5Layout::ModelOpt => {
            let tensors = nvfp4(tensors, |name| name.contains(".mlp.experts."));
            let mut out = Vec::new();
            for (name, shape, dtype) in tensors {
                if dense(&name) {
                    let stem = name.strip_suffix(".weight").expect("a weight").to_string();
                    out.push((format!("{stem}.weight_scale"), vec![], "F32"));
                    out.push((format!("{stem}.input_scale"), vec![], "F32"));
                    out.push((name, shape, "F8_E4M3"));
                } else {
                    out.push((name, shape, dtype));
                }
            }
            out
        }
    };
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`glm5_checkpoint_with`], unedited.
pub fn glm5_checkpoint(dir: &Path, c: &Glm5, layout: Glm5Layout) -> ztensor::Source {
    glm5_checkpoint_with(dir, c, layout, |_| {})
}
