//! MiniMax-M3 fixture checkpoints: the language model under
//! `language_model.`, each expert's `w1`/`w3`/`w2` apart, as released
//! (bf16), as its MXFP8 release stores it, or as MiniMax-M3.1-Flash ships
//! it (MXFP8 projections, compressed-tensors NVFP4 experts).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A MiniMax-M3 model's dimensions (a miniature's counts as it reads them).
#[derive(Clone, Copy, Debug)]
pub struct MinimaxM3 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub dense_layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub inter: u64,
    pub shared_inter: u64,
    pub index_heads: u64,
    pub index_head_dim: u64,
}

/// MiniMax-M3's (and M3.1-Flash's) miniature: six layers, eight experts.
pub const M3_MINI: MinimaxM3 = MinimaxM3 {
    vocab: 200_064,
    hidden: 6144,
    layers: 6,
    dense_layers: 3,
    q_heads: 64,
    kv_heads: 4,
    head_dim: 128,
    dense_inter: 12288,
    experts: 8,
    inter: 3072,
    shared_inter: 3072,
    index_heads: 4,
    index_head_dim: 128,
};

/// How a MiniMax-M3 checkpoint stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinimaxM3Layout {
    /// As released: bf16 (the score bias f32).
    Bf16,
    /// MiniMax-M3-MXFP8: every projection, MLP and expert e4m3 beside u8
    /// e8m0 exponents a 1x32 block of each row (`.weight_scale_inv`).
    Mxfp8,
    /// MiniMax-M3.1-Flash: [`MinimaxM3Layout::Mxfp8`], but each routed
    /// expert compressed-tensors NVFP4 (`.weight_packed` e2m1 pairs,
    /// `.weight_scale` e4m3 a 16, `.weight_global_scale` and
    /// `.input_global_scale`).
    Flash,
}

/// A MiniMax-M3 checkpoint of dimensions `c` laid out as `layout`, its
/// tensors edited by `edit` before it is written.
pub fn minimax_m3_checkpoint_with(
    dir: &Path,
    c: &MinimaxM3,
    layout: MinimaxM3Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = "language_model.model.";
    let mut plain: Vec<Held> = Vec::new();
    // Each projection, as the layout stores it.
    let mut projections: Vec<(String, Vec<u64>)> = Vec::new();
    let mut experts: Vec<(String, Vec<u64>)> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| plain.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    put(
        "language_model.lm_head.weight".into(),
        vec![c.vocab, c.hidden],
    );
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    let mut f32s = Vec::new();
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        projections.push((n("self_attn.q_proj.weight"), vec![q, c.hidden]));
        projections.push((n("self_attn.k_proj.weight"), vec![kv, c.hidden]));
        projections.push((n("self_attn.v_proj.weight"), vec![kv, c.hidden]));
        projections.push((n("self_attn.o_proj.weight"), vec![c.hidden, q]));
        put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
        let mlp = |out: &mut Vec<(String, Vec<u64>)>, at: String, inter: u64| {
            out.push((format!("{at}.gate_proj.weight"), vec![inter, c.hidden]));
            out.push((format!("{at}.up_proj.weight"), vec![inter, c.hidden]));
            out.push((format!("{at}.down_proj.weight"), vec![c.hidden, inter]));
        };
        // M3 ranks from its first routed layer; M3.1-Flash on every layer
        // (its `sparse_attention_freq` all 1).
        if layout == MinimaxM3Layout::Flash || l >= c.dense_layers {
            let ihd = c.index_head_dim;
            projections.push((
                n("self_attn.index_q_proj.weight"),
                vec![c.index_heads * ihd, c.hidden],
            ));
            projections.push((n("self_attn.index_k_proj.weight"), vec![ihd, c.hidden]));
            put(n("self_attn.index_q_norm.weight"), vec![ihd]);
            put(n("self_attn.index_k_norm.weight"), vec![ihd]);
        }
        if l < c.dense_layers {
            mlp(&mut projections, n("mlp"), c.dense_inter);
            continue;
        }
        put(n("block_sparse_moe.gate.weight"), vec![c.experts, c.hidden]);
        f32s.push((
            n("block_sparse_moe.e_score_correction_bias"),
            vec![c.experts],
        ));
        mlp(
            &mut projections,
            n("block_sparse_moe.shared_experts"),
            c.shared_inter,
        );
        for e in 0..c.experts {
            let x = |leg: &str| n(&format!("block_sparse_moe.experts.{e}.{leg}"));
            experts.push((x("w1"), vec![c.inter, c.hidden]));
            experts.push((x("w3"), vec![c.inter, c.hidden]));
            experts.push((x("w2"), vec![c.hidden, c.inter]));
        }
    }
    let mut tensors = plain;
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    let mxfp8 = |tensors: &mut Vec<Held>, name: String, shape: Vec<u64>| {
        let exponents = vec![shape[0], shape[1] / 32];
        tensors.push((format!("{name}_scale_inv"), exponents, "U8"));
        tensors.push((name, shape, "F8_E4M3"));
    };
    for (name, shape) in projections {
        match layout {
            MinimaxM3Layout::Bf16 => tensors.push((name, shape, "BF16")),
            _ => mxfp8(&mut tensors, name, shape),
        }
    }
    for (stem, shape) in experts {
        match layout {
            MinimaxM3Layout::Bf16 => tensors.push((format!("{stem}.weight"), shape, "BF16")),
            MinimaxM3Layout::Mxfp8 => mxfp8(&mut tensors, format!("{stem}.weight"), shape),
            MinimaxM3Layout::Flash => {
                let (rows, cols) = (shape[0], shape[1]);
                tensors.push((format!("{stem}.weight_packed"), vec![rows, cols / 2], "U8"));
                tensors.push((
                    format!("{stem}.weight_scale"),
                    vec![rows, cols / 16],
                    "F8_E4M3",
                ));
                tensors.push((format!("{stem}.weight_global_scale"), vec![1], "F32"));
                tensors.push((format!("{stem}.input_global_scale"), vec![1], "F32"));
            }
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`minimax_m3_checkpoint_with`], unedited.
pub fn minimax_m3_checkpoint(
    dir: &Path,
    c: &MinimaxM3,
    layout: MinimaxM3Layout,
) -> ztensor::Source {
    minimax_m3_checkpoint_with(dir, c, layout, |_| {})
}
