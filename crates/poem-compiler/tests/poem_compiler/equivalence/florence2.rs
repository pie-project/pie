//! Florence-2 checkpoints for the gate: a size's dimensions and the tensors
//! a Hugging Face release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Florence-2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Florence2 {
    pub vocab: u64,
    pub d_model: u64,
    pub ffn: u64,
    pub layers: u64,
    pub max_pos: u64,
    /// Its DaViT stages' widths and depths and its position tables' length,
    /// where the checkpoint holds the tower.
    pub vision: Option<([u64; 4], [u64; 4], u64)>,
}

/// A Hugging Face Florence-2 checkpoint of dimensions `c`, its values zero.
pub fn florence2_hf(dir: &Path, c: &Florence2) -> ztensor::Source {
    florence2_hf_with(dir, c, |_| {})
}

/// [`florence2_hf`], its tensors edited by `edit` before it is written.
pub fn florence2_hf_with(
    dir: &Path,
    c: &Florence2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
        let rows = shape[0];
        put(format!("{stem}.weight"), shape);
        put(format!("{stem}.bias"), vec![rows]);
    };
    let d = c.d_model;
    let lm = "language_model.model.";
    put(format!("{lm}shared.weight"), vec![c.vocab, d]);
    put("language_model.final_logits_bias".into(), vec![1, c.vocab]);
    for side in ["encoder", "decoder"] {
        put(
            format!("{lm}{side}.embed_positions.weight"),
            vec![c.max_pos + 2, d],
        );
        biased(&mut put, format!("{lm}{side}.layernorm_embedding"), vec![d]);
        for l in 0..c.layers {
            let p = |leaf: &str| format!("{lm}{side}.layers.{l}.{leaf}");
            let mut attns = vec!["self_attn"];
            if side == "decoder" {
                attns.push("encoder_attn");
            }
            for attn in attns {
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    biased(&mut put, p(&format!("{attn}.{proj}")), vec![d, d]);
                }
                biased(&mut put, p(&format!("{attn}_layer_norm")), vec![d]);
            }
            biased(&mut put, p("fc1"), vec![c.ffn, d]);
            biased(&mut put, p("fc2"), vec![d, c.ffn]);
            biased(&mut put, p("final_layer_norm"), vec![d]);
        }
    }
    if let Some((dims, depths, pos_max)) = c.vision {
        for si in 0..4 {
            let out = dims[si];
            let conv = if si == 0 {
                vec![out, 3, 7, 7]
            } else {
                vec![out, dims[si - 1], 3, 3]
            };
            biased(&mut put, format!("vision_tower.convs.{si}.proj"), conv);
            let norm = if si == 0 { out } else { dims[si - 1] };
            biased(
                &mut put,
                format!("vision_tower.convs.{si}.norm"),
                vec![norm],
            );
            for bi in 0..depths[si] {
                for (block, attn) in [
                    ("spatial_block", "window_attn"),
                    ("channel_block", "channel_attn"),
                ] {
                    let b = |leaf: &str| format!("vision_tower.blocks.{si}.{bi}.{block}.{leaf}");
                    biased(&mut put, b(&format!("{attn}.norm")), vec![out]);
                    biased(&mut put, b(&format!("{attn}.fn.qkv")), vec![3 * out, out]);
                    biased(&mut put, b(&format!("{attn}.fn.proj")), vec![out, out]);
                    biased(&mut put, b("ffn.norm"), vec![out]);
                    biased(&mut put, b("ffn.fn.net.fc1"), vec![4 * out, out]);
                    biased(&mut put, b("ffn.fn.net.fc2"), vec![out, 4 * out]);
                }
            }
        }
        let last = dims[3];
        for axis in ["column", "row"] {
            put(
                format!("image_pos_embed.{axis}_embeddings.weight"),
                vec![pos_max, last / 2],
            );
        }
        put("image_projection".into(), vec![last, d]);
        biased(&mut put, "image_proj_norm".into(), vec![d]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
