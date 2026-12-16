//! F5-TTS fixtures: a release's EMA state_dict at a size's dimensions, its
//! values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// An F5-TTS model's dimensions, as its spec and its entry state them.
pub struct F5Tts {
    pub layers: u64,
    pub vocab: u64,
    pub mel_dim: u64,
    pub text_dim: u64,
    pub text_ffn: u64,
    pub text_layers: u64,
    pub text_kernel: u64,
    pub dim: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    pub conv_pos_kernel: u64,
    pub conv_pos_groups: u64,
    pub time_in: u64,
}

/// F5-TTS v1 Base, as its entry states it.
pub const BASE: F5Tts = F5Tts {
    layers: 22,
    vocab: 2546,
    mel_dim: 100,
    text_dim: 512,
    text_ffn: 1024,
    text_layers: 4,
    text_kernel: 7,
    dim: 1024,
    heads: 16,
    head_dim: 64,
    ffn: 2048,
    conv_pos_kernel: 31,
    conv_pos_groups: 16,
    time_in: 256,
};

/// The miniature, as its entry states it.
pub const MINI: F5Tts = F5Tts {
    layers: 2,
    vocab: 2546,
    mel_dim: 100,
    text_dim: 128,
    text_ffn: 256,
    text_layers: 2,
    text_kernel: 7,
    dim: 256,
    heads: 4,
    head_dim: 64,
    ffn: 512,
    conv_pos_kernel: 7,
    conv_pos_groups: 4,
    time_in: 128,
};

/// An F5-TTS checkpoint of dimensions `c` as the release spells it (all
/// under `ema_model.transformer.`, PyTorch's layouts), bf16.
pub fn f5_tts_checkpoint(dir: &Path, c: &F5Tts) -> ztensor::Source {
    f5_tts_checkpoint_with(dir, c, |_| {})
}

/// [`f5_tts_checkpoint`], its tensors edited by `edit` before it is written.
pub fn f5_tts_checkpoint_with(
    dir: &Path,
    c: &F5Tts,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("ema_model.transformer.");
    t.put("text_embed.text_embed.weight", vec![c.vocab, c.text_dim]);
    for i in 0..c.text_layers {
        let b = format!("text_embed.text_blocks.{i}.");
        t.conv1d(format!("{b}dwconv"), c.text_dim, 1, c.text_kernel, true);
        t.norm(format!("{b}norm"), c.text_dim);
        t.biased(format!("{b}pwconv1"), c.text_ffn, c.text_dim);
        t.put(format!("{b}grn.gamma"), vec![1, 1, c.text_ffn]);
        t.put(format!("{b}grn.beta"), vec![1, 1, c.text_ffn]);
        t.biased(format!("{b}pwconv2"), c.text_dim, c.text_ffn);
    }
    t.biased("input_embed.proj", c.dim, 2 * c.mel_dim + c.text_dim);
    for conv in ["0", "2"] {
        t.conv1d(
            format!("input_embed.conv_pos_embed.conv1d.{conv}"),
            c.dim,
            c.dim / c.conv_pos_groups,
            c.conv_pos_kernel,
            true,
        );
    }
    t.biased("time_embed.time_mlp.0", c.dim, c.time_in);
    t.biased("time_embed.time_mlp.2", c.dim, c.dim);
    let inner = c.heads * c.head_dim;
    for i in 0..c.layers {
        let b = format!("transformer_blocks.{i}.");
        t.biased(format!("{b}attn_norm.linear"), 6 * c.dim, c.dim);
        for qkv in ["to_q", "to_k", "to_v"] {
            t.biased(format!("{b}attn.{qkv}"), inner, c.dim);
        }
        t.biased(format!("{b}attn.to_out.0"), c.dim, inner);
        t.biased(format!("{b}ff.ff.0.0"), c.ffn, c.dim);
        t.biased(format!("{b}ff.ff.2"), c.dim, c.ffn);
    }
    t.biased("norm_out.linear", 2 * c.dim, c.dim);
    t.biased("proj_out", c.mel_dim, c.dim);
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
