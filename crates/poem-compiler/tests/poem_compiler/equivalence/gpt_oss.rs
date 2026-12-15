//! gpt-oss's fixture checkpoints: the release as Transformers stores it
//! (each layer's experts one bank of MXFP4 bytes, gate and up rows
//! interleaved) and as mlx_lm quantizes it (affine 4-bit trunk, the router
//! 8-bit, the experts split into MXFP4 words), a DFlash head merged in under
//! `aux.` where one is held.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A gpt-oss model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct GptOss {
    pub layers: u64,
    pub experts: u64,
    /// The DFlash head its checkpoint holds under `aux.`: its taps, blocks
    /// and MLP width.
    pub dflash: Option<(u64, u64, u64)>,
}

const VOCAB: u64 = 201_088;
const HIDDEN: u64 = 2880;
const Q_HEADS: u64 = 64;
const KV_HEADS: u64 = 8;
const HEAD_DIM: u64 = 64;
const INTER: u64 = 2880;

/// How a checkpoint spells a gpt-oss model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptOssLayout {
    /// `openai/gpt-oss-*`: bf16, the experts' MXFP4 `_blocks` bytes beside
    /// their `_scales` exponents.
    Hf,
    /// `mlx-community/gpt-oss-*-MXFP4-Q4`: each projection, the table and the
    /// head affine 4-bit codes in groups of `.0` (64, or 32), the router
    /// 8-bit in groups of 64; the experts MXFP4 words.
    Mlx(u64),
}

/// A gpt-oss checkpoint of dimensions `c` spelled as `layout` does, its
/// values zero.
pub fn gpt_oss_checkpoint(dir: &Path, c: &GptOss, layout: GptOssLayout) -> ztensor::Source {
    gpt_oss_checkpoint_with(dir, c, layout, |_| {})
}

/// [`gpt_oss_checkpoint`], its tensors edited by `edit` before it is written.
pub fn gpt_oss_checkpoint_with(
    dir: &Path,
    c: &GptOss,
    layout: GptOssLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let (h, e) = (HIDDEN, c.experts);
    let mut tensors: Vec<Held> = Vec::new();
    // A matrix of the trunk: bf16, or mlx_lm's affine codes.
    let matrix =
        |out: &mut Vec<Held>, stem: String, rows: u64, cols: u64, bits: u64, group: u64| {
            match layout {
                GptOssLayout::Hf => out.push((format!("{stem}.weight"), vec![rows, cols], "BF16")),
                GptOssLayout::Mlx(_) => {
                    out.push((
                        format!("{stem}.weight"),
                        vec![rows, cols * bits / 32],
                        "U32",
                    ));
                    out.push((format!("{stem}.scales"), vec![rows, cols / group], "BF16"));
                    out.push((format!("{stem}.biases"), vec![rows, cols / group], "BF16"));
                }
            }
        };
    let group = match layout {
        GptOssLayout::Hf => 0,
        GptOssLayout::Mlx(g) => g,
    };
    matrix(
        &mut tensors,
        "model.embed_tokens".into(),
        VOCAB,
        h,
        4,
        group,
    );
    matrix(&mut tensors, "lm_head".into(), VOCAB, h, 4, group);
    tensors.push(("model.norm.weight".into(), vec![h], "BF16"));
    let (q_w, kv_w) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for l in 0..c.layers {
        let ck = |what: &str| format!("model.layers.{l}.{what}");
        tensors.push((ck("input_layernorm.weight"), vec![h], "BF16"));
        tensors.push((ck("post_attention_layernorm.weight"), vec![h], "BF16"));
        for (proj, rows, cols) in [
            ("q_proj", q_w, h),
            ("k_proj", kv_w, h),
            ("v_proj", kv_w, h),
            ("o_proj", h, q_w),
        ] {
            matrix(
                &mut tensors,
                ck(&format!("self_attn.{proj}")),
                rows,
                cols,
                4,
                group,
            );
            tensors.push((ck(&format!("self_attn.{proj}.bias")), vec![rows], "BF16"));
        }
        tensors.push((ck("self_attn.sinks"), vec![Q_HEADS], "BF16"));
        matrix(&mut tensors, ck("mlp.router"), e, h, 8, 64);
        tensors.push((ck("mlp.router.bias"), vec![e], "BF16"));
        match layout {
            GptOssLayout::Hf => {
                let x = |what: &str| ck(&format!("mlp.experts.{what}"));
                tensors.push((
                    x("gate_up_proj_blocks"),
                    vec![e, 2 * INTER, h / 32, 16],
                    "U8",
                ));
                tensors.push((x("gate_up_proj_scales"), vec![e, 2 * INTER, h / 32], "U8"));
                tensors.push((x("gate_up_proj_bias"), vec![e, 2 * INTER], "BF16"));
                tensors.push((x("down_proj_blocks"), vec![e, h, INTER / 32, 16], "U8"));
                tensors.push((x("down_proj_scales"), vec![e, h, INTER / 32], "U8"));
                tensors.push((x("down_proj_bias"), vec![e, h], "BF16"));
            }
            GptOssLayout::Mlx(_) => {
                for (leg, rows, cols) in [
                    ("gate_proj", INTER, h),
                    ("up_proj", INTER, h),
                    ("down_proj", h, INTER),
                ] {
                    let x = |what: &str| ck(&format!("mlp.experts.{leg}.{what}"));
                    tensors.push((x("weight"), vec![e, rows, cols / 8], "U32"));
                    tensors.push((x("scales"), vec![e, rows, cols / 32], "U8"));
                    tensors.push((x("bias"), vec![e, rows], "BF16"));
                }
            }
        }
    }
    if let Some((taps, blocks, inter)) = c.dflash {
        // As z-lab ships it, merged in: bf16, one fused `fc` over the taps.
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("aux.hidden_norm.weight".into(), vec![h]);
        put("aux.fc.weight".into(), vec![h, taps * h]);
        put("aux.norm.weight".into(), vec![h]);
        for l in 0..blocks {
            let n = |leaf: &str| format!("aux.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![h]);
            put(n("post_attention_layernorm.weight"), vec![h]);
            for (proj, rows, cols) in [
                ("q_proj", q_w, h),
                ("k_proj", kv_w, h),
                ("v_proj", kv_w, h),
                ("o_proj", h, q_w),
            ] {
                put(n(&format!("self_attn.{proj}.weight")), vec![rows, cols]);
                put(n(&format!("self_attn.{proj}.bias")), vec![rows]);
            }
            put(n("self_attn.q_norm.weight"), vec![HEAD_DIM]);
            put(n("self_attn.k_norm.weight"), vec![HEAD_DIM]);
            put(n("mlp.gate_proj.weight"), vec![inter, h]);
            put(n("mlp.up_proj.weight"), vec![inter, h]);
            put(n("mlp.down_proj.weight"), vec![h, inter]);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
