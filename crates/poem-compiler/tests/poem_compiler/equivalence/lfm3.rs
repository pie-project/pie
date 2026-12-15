//! LFM3's fixture checkpoints: Hugging Face's safetensors under `model.`, or
//! mlx_lm's 4-bit export under `language_model.model.` (each projection and
//! the table affine 4-bit codes in groups of 64; norms and convolutions as
//! released, each conv `[channels, kernel, 1]`).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An LFM3 checkpoint's depth: how many of the release's layers it holds.
#[derive(Clone, Copy, Debug)]
pub struct Lfm3 {
    pub layers: u64,
}

const VOCAB: u64 = 128_000;
const HIDDEN: u64 = 2048;
const Q_HEADS: u64 = 16;
const KV_HEADS: u64 = 4;
const HEAD_DIM: u64 = 128;
const INTER: u64 = 7680;
const CONV: u64 = 7;

/// How a checkpoint spells an LFM3 model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lfm3Layout {
    Hf,
    MlxU4,
}

/// Whether the release's layer `l` is a convolution (else an attention).
fn is_conv(l: u64) -> bool {
    match l {
        0 | 1 => true,
        2 => false,
        23 => true,
        l => (l - 3) % 2 == 0,
    }
}

/// An LFM3 checkpoint `c.layers` deep spelled as `layout` does, its values
/// zero.
pub fn lfm3_checkpoint(dir: &Path, c: &Lfm3, layout: Lfm3Layout) -> ztensor::Source {
    lfm3_checkpoint_with(dir, c, layout, |_| {})
}

/// [`lfm3_checkpoint`], its tensors edited by `edit` before it is written.
pub fn lfm3_checkpoint_with(
    dir: &Path,
    c: &Lfm3,
    layout: Lfm3Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mlx = layout == Lfm3Layout::MlxU4;
    let p = if mlx {
        "language_model.model."
    } else {
        "model."
    };
    let h = HIDDEN;
    let mut tensors: Vec<Held> = Vec::new();
    let matrix = |out: &mut Vec<Held>, name: String, rows: u64, cols: u64| {
        if mlx {
            let stem = name.strip_suffix(".weight").unwrap().to_string();
            out.push((name, vec![rows, cols / 8], "U32"));
            out.push((format!("{stem}.scales"), vec![rows, cols / 64], "BF16"));
            out.push((format!("{stem}.biases"), vec![rows, cols / 64], "BF16"));
        } else {
            out.push((name, vec![rows, cols], "BF16"));
        }
    };
    matrix(&mut tensors, format!("{p}embed_tokens.weight"), VOCAB, h);
    tensors.push((format!("{p}embedding_norm.weight"), vec![h], "BF16"));
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        for norm in [
            "operator_norm",
            "post_operator_norm",
            "ffn_norm",
            "post_ffn_norm",
        ] {
            tensors.push((n(&format!("{norm}.weight")), vec![h], "BF16"));
        }
        matrix(&mut tensors, n("feed_forward.w1.weight"), INTER, h);
        matrix(&mut tensors, n("feed_forward.w3.weight"), INTER, h);
        matrix(&mut tensors, n("feed_forward.w2.weight"), h, INTER);
        if is_conv(l) {
            matrix(&mut tensors, n("conv.in_proj.weight"), 3 * h, h);
            let conv = if mlx {
                vec![h, CONV, 1]
            } else {
                vec![h, 1, CONV]
            };
            tensors.push((n("conv.conv.weight"), conv, "BF16"));
            matrix(&mut tensors, n("conv.out_proj.weight"), h, h);
        } else {
            matrix(
                &mut tensors,
                n("self_attn.q_proj.weight"),
                Q_HEADS * HEAD_DIM,
                h,
            );
            matrix(
                &mut tensors,
                n("self_attn.k_proj.weight"),
                KV_HEADS * HEAD_DIM,
                h,
            );
            matrix(
                &mut tensors,
                n("self_attn.v_proj.weight"),
                KV_HEADS * HEAD_DIM,
                h,
            );
            matrix(&mut tensors, n("self_attn.gate_proj.weight"), Q_HEADS, h);
            matrix(
                &mut tensors,
                n("self_attn.o_proj.weight"),
                h,
                Q_HEADS * HEAD_DIM,
            );
            tensors.push((n("self_attn.q_norm.weight"), vec![HEAD_DIM], "BF16"));
            tensors.push((n("self_attn.k_norm.weight"), vec![HEAD_DIM], "BF16"));
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
