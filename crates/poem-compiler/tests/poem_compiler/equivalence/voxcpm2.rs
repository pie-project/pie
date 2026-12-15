//! VoxCPM2 fixtures: the release's state_dict at a size's dimensions, its
//! values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// A VoxCPM2 model's dimensions, as its spec and its entry state them.
pub struct Voxcpm2 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub fsq_dim: u64,
    pub res_layers: u64,
    pub feat_dim: u64,
    pub dit_dim: u64,
    pub dit_heads: u64,
    pub dit_kv_heads: u64,
    pub dit_head_dim: u64,
    pub dit_ffn: u64,
    pub enc_layers: u64,
    pub dit_layers: u64,
}

pub const VOXCPM2_2B: Voxcpm2 = Voxcpm2 {
    layers: 28,
    vocab: 73448,
    hidden: 2048,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 128,
    inter: 6144,
    fsq_dim: 512,
    res_layers: 8,
    feat_dim: 64,
    dit_dim: 1024,
    dit_heads: 16,
    dit_kv_heads: 2,
    dit_head_dim: 128,
    dit_ffn: 4096,
    enc_layers: 12,
    dit_layers: 12,
};

pub const VOXCPM2_MINI: Voxcpm2 = Voxcpm2 {
    layers: 2,
    vocab: 4096,
    hidden: 512,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 64,
    inter: 1024,
    fsq_dim: 128,
    res_layers: 2,
    feat_dim: 64,
    dit_dim: 256,
    dit_heads: 4,
    dit_kv_heads: 2,
    dit_head_dim: 64,
    dit_ffn: 512,
    enc_layers: 2,
    dit_layers: 2,
};

pub fn voxcpm2_checkpoint(dir: &Path, c: &Voxcpm2) -> ztensor::Source {
    voxcpm2_checkpoint_with(dir, c, |_| {})
}

/// A stack of `n` GQA layers and its final norm under `p`.
#[allow(clippy::too_many_arguments)]
fn stack(t: &mut Tensors, p: &str, n: u64, h: u64, q: u64, kv: u64, hd: u64, inter: u64) {
    for l in 0..n {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), vec![h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}post_attention_layernorm.weight"), vec![h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    t.put(format!("{p}norm.weight"), vec![h]);
}

pub fn voxcpm2_checkpoint_with(
    dir: &Path,
    c: &Voxcpm2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let (h, d) = (c.hidden, c.dit_dim);
    t.put("base_lm.embed_tokens.weight", vec![c.vocab, h]);
    t.biased("enc_to_lm_proj", h, d);
    stack(
        &mut t, "base_lm.", c.layers, h, c.q_heads, c.kv_heads, c.head_dim, c.inter,
    );
    t.biased("fsq_layer.in_proj", c.fsq_dim, h);
    t.biased("fsq_layer.out_proj", h, c.fsq_dim);
    t.biased("stop_proj", h, h);
    t.linear("stop_head", 2, h);
    t.biased("lm_to_dit_proj", d, h);
    t.biased("fusion_concat_proj", h, 2 * h);
    stack(
        &mut t,
        "residual_lm.",
        c.res_layers,
        h,
        c.q_heads,
        c.kv_heads,
        c.head_dim,
        c.inter,
    );
    t.biased("res_to_dit_proj", d, h);
    t.biased("feat_encoder.in_proj", d, c.feat_dim);
    t.put("feat_encoder.special_token", vec![1, 1, d]);
    let (dq, dkv, dhd, dffn) = (c.dit_heads, c.dit_kv_heads, c.dit_head_dim, c.dit_ffn);
    stack(
        &mut t,
        "feat_encoder.encoder.",
        c.enc_layers,
        d,
        dq,
        dkv,
        dhd,
        dffn,
    );
    let e = "feat_decoder.estimator.";
    t.biased(format!("{e}in_proj"), d, c.feat_dim);
    t.biased(format!("{e}cond_proj"), d, c.feat_dim);
    for m in ["time_mlp", "delta_time_mlp"] {
        t.biased(format!("{e}{m}.linear_1"), d, d);
        t.biased(format!("{e}{m}.linear_2"), d, d);
    }
    stack(
        &mut t,
        &format!("{e}decoder."),
        c.dit_layers,
        d,
        dq,
        dkv,
        dhd,
        dffn,
    );
    t.biased(format!("{e}out_proj"), c.feat_dim, d);
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
