//! CSM fixtures: the Transformers release (`backbone_model.`,
//! `depth_decoder.`, `codec_model.` for its Mimi codec) at a size's
//! dimensions, its values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// A CSM model's dimensions, as its spec and its entry state them.
pub struct Csm {
    pub layers: u64,
    pub vocab: u64,
    pub text_vocab: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub num_codebooks: u64,
    pub depth_layers: u64,
    pub depth_hidden: u64,
    pub depth_q_heads: u64,
    pub depth_kv_heads: u64,
    pub depth_head_dim: u64,
    pub depth_inter: u64,
    pub codec_layers: u64,
    pub codec_hidden: u64,
    pub codec_heads: u64,
    pub codec_kv_heads: u64,
    pub codec_head_dim: u64,
    pub codec_inter: u64,
    pub codec_audio_ch: u64,
    pub codec_filters: u64,
    pub codec_ratios: &'static [u64],
    pub codec_compress: u64,
    pub codec_kernel: u64,
    pub codec_last_kernel: u64,
    pub codec_res_kernel: u64,
    pub codec_codebook_dim: u64,
    pub codec_codebook_size: u64,
    pub codec_semantic_books: u64,
    pub codec_acoustic_books: u64,
    pub codec_down_stride: u64,
}

pub const CSM_1B: Csm = Csm {
    layers: 16,
    vocab: 2051,
    text_vocab: 128_256,
    hidden: 2048,
    q_heads: 32,
    kv_heads: 8,
    head_dim: 64,
    inter: 8192,
    num_codebooks: 32,
    depth_layers: 4,
    depth_hidden: 1024,
    depth_q_heads: 8,
    depth_kv_heads: 2,
    depth_head_dim: 128,
    depth_inter: 8192,
    codec_layers: 8,
    codec_hidden: 512,
    codec_heads: 8,
    codec_kv_heads: 8,
    codec_head_dim: 64,
    codec_inter: 2048,
    codec_audio_ch: 1,
    codec_filters: 64,
    codec_ratios: &[8, 6, 5, 4],
    codec_compress: 2,
    codec_kernel: 7,
    codec_last_kernel: 3,
    codec_res_kernel: 3,
    codec_codebook_dim: 256,
    codec_codebook_size: 2048,
    codec_semantic_books: 1,
    codec_acoustic_books: 31,
    codec_down_stride: 2,
};

pub const CSM_MINI: Csm = Csm {
    layers: 2,
    vocab: 256,
    text_vocab: 4096,
    hidden: 256,
    q_heads: 4,
    kv_heads: 2,
    head_dim: 64,
    inter: 512,
    num_codebooks: 4,
    depth_layers: 2,
    depth_hidden: 128,
    depth_q_heads: 2,
    depth_kv_heads: 1,
    depth_head_dim: 64,
    depth_inter: 256,
    codec_layers: 2,
    codec_hidden: 128,
    codec_heads: 2,
    codec_kv_heads: 2,
    codec_head_dim: 64,
    codec_inter: 256,
    codec_audio_ch: 1,
    codec_filters: 32,
    codec_ratios: &[4, 2],
    codec_compress: 2,
    codec_kernel: 7,
    codec_last_kernel: 3,
    codec_res_kernel: 3,
    codec_codebook_dim: 64,
    codec_codebook_size: 256,
    codec_semantic_books: 1,
    codec_acoustic_books: 3,
    codec_down_stride: 2,
};

pub fn csm_checkpoint(dir: &Path, c: &Csm) -> ztensor::Source {
    csm_checkpoint_with(dir, c, |_| {})
}

/// A Llama stack's layers and final norm under `p`.
#[allow(clippy::too_many_arguments)]
fn llama(t: &mut Tensors, p: &str, n: u64, h: u64, q: u64, kv: u64, hd: u64, inter: u64) {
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

/// A Mimi transformer's layers under `p`.
fn mimi_tf(t: &mut Tensors, p: &str, c: &Csm) {
    let (d, hd) = (c.codec_hidden, c.codec_head_dim);
    for l in 0..c.codec_layers {
        let s = format!("{p}layers.{l}.");
        t.norm(format!("{s}input_layernorm"), d);
        t.linear(format!("{s}self_attn.q_proj"), c.codec_heads * hd, d);
        t.linear(format!("{s}self_attn.k_proj"), c.codec_kv_heads * hd, d);
        t.linear(format!("{s}self_attn.v_proj"), c.codec_kv_heads * hd, d);
        t.linear(format!("{s}self_attn.o_proj"), d, c.codec_heads * hd);
        t.put(format!("{s}self_attn_layer_scale.scale"), vec![d]);
        t.norm(format!("{s}post_attention_layernorm"), d);
        t.linear(format!("{s}mlp.fc1"), c.codec_inter, d);
        t.linear(format!("{s}mlp.fc2"), d, c.codec_inter);
        t.put(format!("{s}mlp_layer_scale.scale"), vec![d]);
    }
}

/// A SEANet residual block under `p` (`block.1`, `block.3`).
fn seanet(t: &mut Tensors, p: &str, ch: u64, c: &Csm) {
    let mid = ch / c.codec_compress;
    t.conv1d(
        format!("{p}.block.1.conv"),
        mid,
        ch,
        c.codec_res_kernel,
        true,
    );
    t.conv1d(format!("{p}.block.3.conv"), ch, mid, 1, true);
}

pub fn csm_checkpoint_with(
    dir: &Path,
    c: &Csm,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let h = c.hidden;
    t.put("embed_text_tokens.weight", vec![c.text_vocab, h]);
    t.put(
        "depth_decoder.model.embed_tokens.weight",
        vec![c.num_codebooks * c.vocab, h],
    );
    llama(
        &mut t,
        "backbone_model.",
        c.layers,
        h,
        c.q_heads,
        c.kv_heads,
        c.head_dim,
        c.inter,
    );
    t.linear("lm_head", c.vocab, h);
    t.linear(
        "depth_decoder.model.inputs_embeds_projector",
        c.depth_hidden,
        h,
    );
    llama(
        &mut t,
        "depth_decoder.model.",
        c.depth_layers,
        c.depth_hidden,
        c.depth_q_heads,
        c.depth_kv_heads,
        c.depth_head_dim,
        c.depth_inter,
    );
    t.put(
        "depth_decoder.codebooks_head.weight",
        vec![c.num_codebooks - 1, c.depth_hidden, c.vocab],
    );

    let cp = "codec_model.";
    let ch0 = c.codec_filters;
    t.conv1d(
        format!("{cp}encoder.layers.0.conv"),
        ch0,
        c.codec_audio_ch,
        c.codec_kernel,
        true,
    );
    let mut ch = ch0;
    let n = c.codec_ratios.len() as u64;
    for (i, &r) in c.codec_ratios.iter().rev().enumerate() {
        let i = i as u64;
        seanet(&mut t, &format!("{cp}encoder.layers.{}", 3 * i + 1), ch, c);
        t.conv1d(
            format!("{cp}encoder.layers.{}.conv", 3 * i + 3),
            2 * ch,
            ch,
            2 * r,
            true,
        );
        ch *= 2;
    }
    t.conv1d(
        format!("{cp}encoder.layers.{}.conv", 3 * n + 2),
        c.codec_hidden,
        ch,
        c.codec_last_kernel,
        true,
    );
    mimi_tf(&mut t, &format!("{cp}encoder_transformer."), c);
    let d = c.codec_hidden;
    t.conv1d(
        format!("{cp}downsample.conv"),
        d,
        d,
        2 * c.codec_down_stride,
        false,
    );
    let cb = c.codec_codebook_dim;
    for (q, books) in [
        ("semantic", c.codec_semantic_books),
        ("acoustic", c.codec_acoustic_books),
    ] {
        let p = format!("{cp}quantizer.{q}_residual_vector_quantizer.");
        t.put(format!("{p}input_proj.weight"), vec![cb, d, 1]);
        t.put(format!("{p}output_proj.weight"), vec![d, cb, 1]);
        for k in 0..books {
            t.put(
                format!("{p}layers.{k}.codebook.cluster_usage"),
                vec![c.codec_codebook_size],
            );
            t.put(
                format!("{p}layers.{k}.codebook.embed_sum"),
                vec![c.codec_codebook_size, cb],
            );
        }
    }
    t.put(
        format!("{cp}upsample.conv.weight"),
        vec![d, 1, 2 * c.codec_down_stride],
    );
    mimi_tf(&mut t, &format!("{cp}decoder_transformer."), c);
    t.conv1d(
        format!("{cp}decoder.layers.0.conv"),
        ch,
        d,
        c.codec_kernel,
        true,
    );
    for (i, &r) in c.codec_ratios.iter().enumerate() {
        let i = i as u64;
        let out = ch / 2;
        t.put(
            format!("{cp}decoder.layers.{}.conv.weight", 3 * i + 2),
            vec![ch, out, 2 * r],
        );
        t.put(
            format!("{cp}decoder.layers.{}.conv.bias", 3 * i + 2),
            vec![out],
        );
        seanet(&mut t, &format!("{cp}decoder.layers.{}", 3 * i + 3), out, c);
        ch = out;
    }
    t.conv1d(
        format!("{cp}decoder.layers.{}.conv", 3 * n + 2),
        c.codec_audio_ch,
        ch,
        c.codec_last_kernel,
        true,
    );
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
