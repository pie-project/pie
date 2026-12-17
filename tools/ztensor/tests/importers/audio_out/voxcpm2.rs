//! VoxCPM2 fixtures: the release's state_dict at a size's dimensions, its
//! values zero.

use crate::common::{Dtype, Release, Tensors, reads_whole};

/// A VoxCPM2 model's dimensions, as its spec and its entry state them.
struct Voxcpm2 {
    layers: usize,
    vocab: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    fsq_dim: usize,
    res_layers: usize,
    feat_dim: usize,
    dit_dim: usize,
    dit_heads: usize,
    dit_kv_heads: usize,
    dit_head_dim: usize,
    dit_ffn: usize,
    enc_layers: usize,
    dit_layers: usize,
}

const VOXCPM2_MINI: Voxcpm2 = Voxcpm2 {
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

/// A stack of `n` GQA layers and its final norm under `p`.
#[allow(clippy::too_many_arguments)]
fn stack(
    t: &mut Tensors,
    p: &str,
    n: usize,
    h: usize,
    q: usize,
    kv: usize,
    hd: usize,
    inter: usize,
) {
    for l in 0..n {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    t.put(format!("{p}norm.weight"), &[h]);
}

fn release(c: &Voxcpm2) -> Release {
    let mut t = Tensors::new("");
    let (h, d) = (c.hidden, c.dit_dim);
    t.put("base_lm.embed_tokens.weight", &[c.vocab, h]);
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
    t.put("feat_encoder.special_token", &[1, 1, d]);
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
    t.release()
}

#[test]
fn voxcpm2_reads_a_release_whole() {
    reads_whole("voxcpm2.poem", &["size=mini"], &release(&VOXCPM2_MINI));
}
