//! ZONOS3 fixtures: the release's GGUF tensor names (`text_embd`, `blk.N.`,
//! `attnres_q`, the audio front end's `audio_embd.N`, ...) at a size's
//! dimensions, held as a sparse safetensors, its values zero: the reader is
//! by name. (A sparse GGUF builder with real shapes replaces it when it
//! lands.)

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// A ZONOS3 model's dimensions, as its spec and its entry state them.
pub struct Zonos3 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub attn_every: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub gdn_heads: u64,
    pub gdn_dim: u64,
    pub conv_kernel: u64,
    pub dense_layers: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_latent: u64,
    pub moe_inter: u64,
    pub out_vocab: u64,
    pub n_codebooks: u64,
    pub audio_vocab: u64,
    pub speaker_dim: u64,
    pub cond_buckets: &'static [u64],
}

pub const ZONOS3_MINI: Zonos3 = Zonos3 {
    layers: 11,
    vocab: 8197,
    hidden: 1024,
    attn_every: 4,
    q_heads: 16,
    kv_heads: 4,
    head_dim: 32,
    gdn_heads: 4,
    gdn_dim: 128,
    conv_kernel: 4,
    dense_layers: 1,
    dense_inter: 2048,
    experts: 64,
    moe_latent: 256,
    moe_inter: 1536,
    out_vocab: 40980,
    n_codebooks: 10,
    audio_vocab: 4098,
    speaker_dim: 192,
    cond_buckets: &[11, 11, 31],
};

pub const ZONOS3_SIM: Zonos3 = Zonos3 {
    layers: 4,
    experts: 16,
    moe_inter: 512,
    out_vocab: 8197,
    ..ZONOS3_MINI
};

/// The release, its audio front end held if `audio`.
pub fn zonos3_checkpoint(dir: &Path, c: &Zonos3, audio: bool) -> ztensor::Source {
    zonos3_checkpoint_with(dir, c, audio, |_| {})
}

pub fn zonos3_checkpoint_with(
    dir: &Path,
    c: &Zonos3,
    audio: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let h = c.hidden;
    t.put("text_embd.weight", vec![c.vocab, h]);
    t.put("output_norm.weight", vec![h]);
    t.put("output.weight", vec![c.out_vocab, h]);
    t.put_as("attnres_q.weight", vec![2 * c.layers + 1, h], "F32");
    let h_w = c.gdn_heads * c.gdn_dim;
    for l in 0..c.layers {
        let n = |leaf: &str| format!("blk.{l}.{leaf}");
        t.put(n("attn_norm.weight"), vec![h]);
        t.put(n("ffn_norm.weight"), vec![h]);
        if (l + 1) % c.attn_every == 0 {
            let hd = c.head_dim;
            t.put(n("attn_q.weight"), vec![c.q_heads * hd, h]);
            t.put(n("attn_k.weight"), vec![c.kv_heads * hd, h]);
            t.put(n("attn_v.weight"), vec![c.kv_heads * hd, h]);
            t.put_as(n("attn_temp"), vec![c.q_heads], "F32");
            t.put(n("attn_gate.weight"), vec![c.q_heads, h]);
            t.put(n("attn_output.weight"), vec![h, c.q_heads * hd]);
        } else {
            t.put(n("gdn_in.weight"), vec![4 * h_w + 2 * c.gdn_heads, h]);
            t.put(n("gdn_conv.weight"), vec![3 * h_w, c.conv_kernel]);
            t.put(n("gdn_dt_bias"), vec![c.gdn_heads]);
            t.put_as(n("gdn_A_log"), vec![c.gdn_heads], "F32");
            t.put_as(n("gdn_norm.weight"), vec![c.gdn_dim], "F32");
            t.put(n("attn_output.weight"), vec![h, h_w]);
        }
        if l < c.dense_layers {
            t.put(n("ffn_gate.weight"), vec![c.dense_inter, h]);
            t.put(n("ffn_up.weight"), vec![c.dense_inter, h]);
            t.put(n("ffn_down.weight"), vec![h, c.dense_inter]);
        } else {
            let (e, lat, inter) = (c.experts, c.moe_latent, c.moe_inter);
            t.put(n("router_norm.weight"), vec![h]);
            t.put(n("router.weight"), vec![e, h]);
            t.put_as(n("router_bias"), vec![e], "F32");
            t.put(n("ffn_latent_down.weight"), vec![lat, h]);
            t.put(n("ffn_latent_up.weight"), vec![h, lat]);
            t.put(n("ffn_gate_exps.weight"), vec![e, inter, lat]);
            t.put(n("ffn_up_exps.weight"), vec![e, inter, lat]);
            t.put(n("ffn_down_exps.weight"), vec![e, lat, inter]);
        }
    }
    if audio {
        for i in 0..c.n_codebooks {
            t.put(format!("audio_embd.{i}.weight"), vec![c.audio_vocab, h]);
        }
        t.put("speaker_proj.weight", vec![h, c.speaker_dim]);
        t.put("speaker_proj.bias", vec![h]);
        for (i, &b) in c.cond_buckets.iter().enumerate() {
            t.put(format!("cond_embd.{i}.weight"), vec![b, h]);
        }
    }
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
