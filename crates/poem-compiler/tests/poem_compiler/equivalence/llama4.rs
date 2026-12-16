//! Fixture checkpoints of the Llama 4 family: Transformers' names at a
//! size's real widths, each tensor zero; multimodal (`language_model.model.`
//! beside the ViT) or text-only (`model.`).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Llama 4 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Llama4 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
    pub experts: u64,
    /// Every how many layers one is routed.
    pub moe_step: u64,
    /// Its ViT's depth, width, MLP width, square side and adapter width,
    /// where its checkpoint is multimodal.
    pub vision: Option<(u64, u64, u64, u64, u64)>,
}

/// How a checkpoint stores a routed layer's experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Experts {
    /// As released: stacked, gate and up fused, `[experts, hidden, 2 *
    /// inter]` and `[experts, inter, hidden]`.
    Stacked,
    /// Stacked, gate and up fused, already `[experts, 2 * inter, hidden]`
    /// and `[experts, hidden, inter]`.
    Upright,
    /// Expert by expert, each leg `[out, in]`.
    Split,
}

/// A Llama 4 checkpoint of dimensions `c`, its experts as `experts` stores
/// them, edited by `edit` first.
pub fn llama4_checkpoint(
    dir: &Path,
    c: &Llama4,
    experts: Experts,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let (trunk, head) = if c.vision.is_some() {
        ("language_model.model.", "language_model.lm_head.weight")
    } else {
        ("model.", "lm_head.weight")
    };
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    put(
        format!("{trunk}embed_tokens.weight"),
        vec![c.vocab, c.hidden],
    );
    put(format!("{trunk}norm.weight"), vec![c.hidden]);
    put(head.to_string(), vec![c.vocab, c.hidden]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{trunk}layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        if (l + 1) % c.moe_step != 0 {
            put(n("feed_forward.gate_proj.weight"), vec![c.inter, c.hidden]);
            put(n("feed_forward.up_proj.weight"), vec![c.inter, c.hidden]);
            put(n("feed_forward.down_proj.weight"), vec![c.hidden, c.inter]);
            continue;
        }
        put(n("feed_forward.router.weight"), vec![c.experts, c.hidden]);
        let s = |leaf: &str| n(&format!("feed_forward.shared_expert.{leaf}.weight"));
        put(s("gate_proj"), vec![c.shared_inter, c.hidden]);
        put(s("up_proj"), vec![c.shared_inter, c.hidden]);
        put(s("down_proj"), vec![c.hidden, c.shared_inter]);
        match experts {
            Experts::Stacked => {
                put(
                    n("feed_forward.experts.gate_up_proj"),
                    vec![c.experts, c.hidden, 2 * c.moe_inter],
                );
                put(
                    n("feed_forward.experts.down_proj"),
                    vec![c.experts, c.moe_inter, c.hidden],
                );
            }
            Experts::Upright => {
                put(
                    n("feed_forward.experts.gate_up_proj"),
                    vec![c.experts, 2 * c.moe_inter, c.hidden],
                );
                put(
                    n("feed_forward.experts.down_proj"),
                    vec![c.experts, c.hidden, c.moe_inter],
                );
            }
            Experts::Split => {
                for e in 0..c.experts {
                    let x = |leaf: &str| n(&format!("feed_forward.experts.{e}.{leaf}.weight"));
                    put(x("gate_proj"), vec![c.moe_inter, c.hidden]);
                    put(x("up_proj"), vec![c.moe_inter, c.hidden]);
                    put(x("down_proj"), vec![c.hidden, c.moe_inter]);
                }
            }
        }
    }
    if let Some((depth, th, ti, side, adapter)) = c.vision {
        let v = |leaf: &str| format!("vision_model.{leaf}");
        put(v("patch_embedding.linear.weight"), vec![th, 3 * 14 * 14]);
        let grid = side / 14;
        put(v("positional_embedding_vlm"), vec![grid * grid + 1, th]);
        for norm in ["layernorm_pre", "layernorm_post"] {
            put(v(&format!("{norm}.weight")), vec![th]);
            put(v(&format!("{norm}.bias")), vec![th]);
        }
        put(v("vision_adapter.mlp.fc1.weight"), vec![adapter, 4 * th]);
        put(v("vision_adapter.mlp.fc2.weight"), vec![adapter, adapter]);
        put(
            "multi_modal_projector.linear_1.weight".into(),
            vec![c.hidden, adapter],
        );
        for l in 0..depth {
            let n = |leaf: &str| v(&format!("model.layers.{l}.{leaf}"));
            for (leaf, rows, cols) in [
                ("self_attn.q_proj", th, th),
                ("self_attn.k_proj", th, th),
                ("self_attn.v_proj", th, th),
                ("self_attn.o_proj", th, th),
                ("mlp.fc1", ti, th),
                ("mlp.fc2", th, ti),
            ] {
                put(n(&format!("{leaf}.weight")), vec![rows, cols]);
                put(n(&format!("{leaf}.bias")), vec![rows]);
            }
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                put(n(&format!("{norm}.weight")), vec![th]);
                put(n(&format!("{norm}.bias")), vec![th]);
            }
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
