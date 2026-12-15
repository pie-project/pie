//! LFM2 MoE's fixture checkpoints: Transformers' safetensors under `model.`
//! (each expert apart, each conv `[channels, 1, kernel]`), or mlx_lm's 4-bit
//! export (the experts stacked under `switch_mlp`, the dense legs named as
//! Transformers' MLPs; each projection, router and the table affine 4-bit
//! codes in groups of 64).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An LFM2 MoE model's dimensions, as its spec and its entry state them.
#[derive(Clone, Debug)]
pub struct Lfm2Moe {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub attn_layers: Vec<u64>,
    pub conv_width: u64,
    pub dense_layers: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_inter: u64,
}

/// How a checkpoint spells an LFM2 MoE model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lfm2MoeLayout {
    Hf,
    MlxU4,
}

/// An LFM2 MoE checkpoint of dimensions `c` spelled as `layout` does, its
/// values zero.
pub fn lfm2_moe_checkpoint(dir: &Path, c: &Lfm2Moe, layout: Lfm2MoeLayout) -> ztensor::Source {
    lfm2_moe_checkpoint_with(dir, c, layout, |_| {})
}

/// [`lfm2_moe_checkpoint`], its tensors edited by `edit` before it is written.
pub fn lfm2_moe_checkpoint_with(
    dir: &Path,
    c: &Lfm2Moe,
    layout: Lfm2MoeLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mlx = layout == Lfm2MoeLayout::MlxU4;
    let h = c.hidden;
    let mut tensors: Vec<Held> = Vec::new();
    let matrix = |out: &mut Vec<Held>, name: String, shape: Vec<u64>| {
        if mlx {
            let stem = name.strip_suffix(".weight").unwrap().to_string();
            let (lead, cols) = shape.split_at(shape.len() - 1);
            let at = |last: u64| lead.iter().copied().chain([last]).collect::<Vec<_>>();
            out.push((name, at(cols[0] / 8), "U32"));
            out.push((format!("{stem}.scales"), at(cols[0] / 64), "BF16"));
            out.push((format!("{stem}.biases"), at(cols[0] / 64), "BF16"));
        } else {
            out.push((name, shape, "BF16"));
        }
    };
    matrix(
        &mut tensors,
        "model.embed_tokens.weight".into(),
        vec![c.vocab, h],
    );
    tensors.push(("model.embedding_norm.weight".into(), vec![h], "BF16"));
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        tensors.push((n("operator_norm.weight"), vec![h], "BF16"));
        tensors.push((n("ffn_norm.weight"), vec![h], "BF16"));
        if c.attn_layers.contains(&l) {
            let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
            matrix(&mut tensors, n("self_attn.q_proj.weight"), vec![q, h]);
            matrix(&mut tensors, n("self_attn.k_proj.weight"), vec![kv, h]);
            matrix(&mut tensors, n("self_attn.v_proj.weight"), vec![kv, h]);
            matrix(&mut tensors, n("self_attn.out_proj.weight"), vec![h, q]);
            tensors.push((n("self_attn.q_layernorm.weight"), vec![c.head_dim], "BF16"));
            tensors.push((n("self_attn.k_layernorm.weight"), vec![c.head_dim], "BF16"));
        } else {
            matrix(&mut tensors, n("conv.in_proj.weight"), vec![3 * h, h]);
            let conv = if mlx {
                vec![h, c.conv_width, 1]
            } else {
                vec![h, 1, c.conv_width]
            };
            tensors.push((n("conv.conv.weight"), conv, "BF16"));
            matrix(&mut tensors, n("conv.out_proj.weight"), vec![h, h]);
        }
        if l < c.dense_layers {
            let legs = if mlx {
                ["gate_proj", "up_proj", "down_proj"]
            } else {
                ["w1", "w3", "w2"]
            };
            let i = c.dense_inter;
            matrix(
                &mut tensors,
                n(&format!("feed_forward.{}.weight", legs[0])),
                vec![i, h],
            );
            matrix(
                &mut tensors,
                n(&format!("feed_forward.{}.weight", legs[1])),
                vec![i, h],
            );
            matrix(
                &mut tensors,
                n(&format!("feed_forward.{}.weight", legs[2])),
                vec![h, i],
            );
            continue;
        }
        let (e, i) = (c.experts, c.moe_inter);
        matrix(&mut tensors, n("feed_forward.gate.weight"), vec![e, h]);
        tensors.push((n("feed_forward.expert_bias"), vec![e], "F32"));
        if mlx {
            let x = |leg: &str| n(&format!("feed_forward.switch_mlp.{leg}.weight"));
            matrix(&mut tensors, x("gate_proj"), vec![e, i, h]);
            matrix(&mut tensors, x("up_proj"), vec![e, i, h]);
            matrix(&mut tensors, x("down_proj"), vec![e, h, i]);
        } else {
            for x in 0..e {
                let leg = |w: &str| n(&format!("feed_forward.experts.{x}.{w}.weight"));
                tensors.push((leg("w1"), vec![i, h], "BF16"));
                tensors.push((leg("w3"), vec![i, h], "BF16"));
                tensors.push((leg("w2"), vec![h, i], "BF16"));
            }
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
