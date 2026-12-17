//! The families that speak or make sound: each read whole from a release of
//! its miniature, named as its published release names its tensors.

use crate::common::{Tensors, reads_whole};

/// A Llama stack's layers and final norm under `p`: `n` layers of width
/// `h`, `q` and `kv` heads of `hd`, an MLP `inter` wide.
#[allow(clippy::too_many_arguments)]
fn llama(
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

/// The Mimi codec's dimensions, as a release names its tensors.
struct Mimi {
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    audio_ch: usize,
    filters: usize,
    ratios: &'static [usize],
    compress: usize,
    kernel: usize,
    last_kernel: usize,
    res_kernel: usize,
    codebook_dim: usize,
    codebook_size: usize,
    semantic_books: usize,
    acoustic_books: usize,
    down_stride: usize,
}

/// A Mimi transformer's layers under `p`.
fn mimi_transformer(t: &mut Tensors, p: &str, c: &Mimi) {
    let (d, hd) = (c.hidden, c.head_dim);
    for l in 0..c.layers {
        let s = format!("{p}layers.{l}.");
        t.norm(format!("{s}input_layernorm"), d);
        t.linear(format!("{s}self_attn.q_proj"), c.heads * hd, d);
        t.linear(format!("{s}self_attn.k_proj"), c.kv_heads * hd, d);
        t.linear(format!("{s}self_attn.v_proj"), c.kv_heads * hd, d);
        t.linear(format!("{s}self_attn.o_proj"), d, c.heads * hd);
        t.put(format!("{s}self_attn_layer_scale.scale"), &[d]);
        t.norm(format!("{s}post_attention_layernorm"), d);
        t.linear(format!("{s}mlp.fc1"), c.inter, d);
        t.linear(format!("{s}mlp.fc2"), d, c.inter);
        t.put(format!("{s}mlp_layer_scale.scale"), &[d]);
    }
}

/// A SEANet residual block under `p`.
fn seanet(t: &mut Tensors, p: &str, ch: usize, c: &Mimi) {
    let mid = ch / c.compress;
    t.conv1d(format!("{p}.block.1.conv"), mid, ch, c.res_kernel, true);
    t.conv1d(format!("{p}.block.3.conv"), ch, mid, 1, true);
}

/// The Mimi codec under `p` (`codec_model.`).
fn mimi(t: &mut Tensors, p: &str, c: &Mimi) {
    t.conv1d(
        format!("{p}encoder.layers.0.conv"),
        c.filters,
        c.audio_ch,
        c.kernel,
        true,
    );
    let mut ch = c.filters;
    let n = c.ratios.len();
    for (i, &r) in c.ratios.iter().rev().enumerate() {
        seanet(t, &format!("{p}encoder.layers.{}", 3 * i + 1), ch, c);
        t.conv1d(
            format!("{p}encoder.layers.{}.conv", 3 * i + 3),
            2 * ch,
            ch,
            2 * r,
            true,
        );
        ch *= 2;
    }
    t.conv1d(
        format!("{p}encoder.layers.{}.conv", 3 * n + 2),
        c.hidden,
        ch,
        c.last_kernel,
        true,
    );
    mimi_transformer(t, &format!("{p}encoder_transformer."), c);
    let d = c.hidden;
    t.conv1d(
        format!("{p}downsample.conv"),
        d,
        d,
        2 * c.down_stride,
        false,
    );
    let cb = c.codebook_dim;
    for (q, books) in [
        ("semantic", c.semantic_books),
        ("acoustic", c.acoustic_books),
    ] {
        let s = format!("{p}quantizer.{q}_residual_vector_quantizer.");
        t.put(format!("{s}input_proj.weight"), &[cb, d, 1]);
        t.put(format!("{s}output_proj.weight"), &[d, cb, 1]);
        for k in 0..books {
            t.put(
                format!("{s}layers.{k}.codebook.cluster_usage"),
                &[c.codebook_size],
            );
            t.put(
                format!("{s}layers.{k}.codebook.embed_sum"),
                &[c.codebook_size, cb],
            );
        }
    }
    t.put(
        format!("{p}upsample.conv.weight"),
        &[d, 1, 2 * c.down_stride],
    );
    mimi_transformer(t, &format!("{p}decoder_transformer."), c);
    t.conv1d(format!("{p}decoder.layers.0.conv"), ch, d, c.kernel, true);
    for (i, &r) in c.ratios.iter().enumerate() {
        let out = ch / 2;
        t.put(
            format!("{p}decoder.layers.{}.conv.weight", 3 * i + 2),
            &[ch, out, 2 * r],
        );
        t.put(format!("{p}decoder.layers.{}.conv.bias", 3 * i + 2), &[out]);
        seanet(t, &format!("{p}decoder.layers.{}", 3 * i + 3), out, c);
        ch = out;
    }
    t.conv1d(
        format!("{p}decoder.layers.{}.conv", 3 * n + 2),
        c.audio_ch,
        ch,
        c.last_kernel,
        true,
    );
}

/// The miniature Mimi a CSM miniature holds.
const CSM_MINI_CODEC: Mimi = Mimi {
    layers: 2,
    hidden: 128,
    heads: 2,
    kv_heads: 2,
    head_dim: 64,
    inter: 256,
    audio_ch: 1,
    filters: 32,
    ratios: &[4, 2],
    compress: 2,
    kernel: 7,
    last_kernel: 3,
    res_kernel: 3,
    codebook_dim: 64,
    codebook_size: 256,
    semantic_books: 1,
    acoustic_books: 3,
    down_stride: 2,
};

#[test]
fn csm_reads_a_release_whole() {
    let (vocab, text_vocab, hidden, books) = (256, 4096, 256, 4);
    let (depth_hidden, depth_inter) = (128, 256);
    let mut t = Tensors::new("");
    t.put("embed_text_tokens.weight", &[text_vocab, hidden]);
    t.put(
        "depth_decoder.model.embed_tokens.weight",
        &[books * vocab, hidden],
    );
    llama(&mut t, "backbone_model.", 2, hidden, 4, 2, 64, 512);
    t.linear("lm_head", vocab, hidden);
    t.linear(
        "depth_decoder.model.inputs_embeds_projector",
        depth_hidden,
        hidden,
    );
    llama(
        &mut t,
        "depth_decoder.model.",
        2,
        depth_hidden,
        2,
        1,
        64,
        depth_inter,
    );
    t.put(
        "depth_decoder.codebooks_head.weight",
        &[books - 1, depth_hidden, vocab],
    );
    mimi(&mut t, "codec_model.", &CSM_MINI_CODEC);
    reads_whole("csm_mini.poem", &[], &t.release());
}
