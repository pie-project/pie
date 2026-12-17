//! ZONOS3 fixtures: the release's GGUF tensor names (`text_embd`, `blk.N.`,
//! `attnres_q`, the audio front end's `audio_embd.N`, ...) at a size's
//! dimensions, held as a sparse safetensors, its values zero: the reader is
//! by name. (A sparse GGUF builder with real shapes replaces it when it
//! lands.)

use crate::common::{Dtype, Release, Tensors, reads_whole};

/// A ZONOS3 model's dimensions, as its spec and its entry state them.
struct Zonos3 {
    layers: usize,
    vocab: usize,
    hidden: usize,
    attn_every: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    gdn_heads: usize,
    gdn_dim: usize,
    conv_kernel: usize,
    dense_layers: usize,
    dense_inter: usize,
    experts: usize,
    moe_latent: usize,
    moe_inter: usize,
    out_vocab: usize,
    n_codebooks: usize,
    audio_vocab: usize,
    speaker_dim: usize,
    cond_buckets: &'static [usize],
}

const ZONOS3_MINI: Zonos3 = Zonos3 {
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
    out_vocab: 40_980,
    n_codebooks: 10,
    audio_vocab: 4098,
    speaker_dim: 192,
    cond_buckets: &[11, 11, 31],
};

/// The release, its audio front end held if `audio`.
fn release(c: &Zonos3, audio: bool) -> Release {
    let mut t = Tensors::new("");
    let h = c.hidden;
    t.put("text_embd.weight", &[c.vocab, h]);
    t.put("output_norm.weight", &[h]);
    t.put("output.weight", &[c.out_vocab, h]);
    t.put_as("attnres_q.weight", &[2 * c.layers + 1, h], Dtype::F32);
    let h_w = c.gdn_heads * c.gdn_dim;
    for l in 0..c.layers {
        let n = |leaf: &str| format!("blk.{l}.{leaf}");
        t.put(n("attn_norm.weight"), &[h]);
        t.put(n("ffn_norm.weight"), &[h]);
        if (l + 1) % c.attn_every == 0 {
            let hd = c.head_dim;
            t.put(n("attn_q.weight"), &[c.q_heads * hd, h]);
            t.put(n("attn_k.weight"), &[c.kv_heads * hd, h]);
            t.put(n("attn_v.weight"), &[c.kv_heads * hd, h]);
            t.put_as(n("attn_temp"), &[c.q_heads], Dtype::F32);
            t.put(n("attn_gate.weight"), &[c.q_heads, h]);
            t.put(n("attn_output.weight"), &[h, c.q_heads * hd]);
        } else {
            t.put(n("gdn_in.weight"), &[4 * h_w + 2 * c.gdn_heads, h]);
            t.put(n("gdn_conv.weight"), &[3 * h_w, c.conv_kernel]);
            t.put(n("gdn_dt_bias"), &[c.gdn_heads]);
            t.put_as(n("gdn_A_log"), &[c.gdn_heads], Dtype::F32);
            t.put_as(n("gdn_norm.weight"), &[c.gdn_dim], Dtype::F32);
            t.put(n("attn_output.weight"), &[h, h_w]);
        }
        if l < c.dense_layers {
            t.put(n("ffn_gate.weight"), &[c.dense_inter, h]);
            t.put(n("ffn_up.weight"), &[c.dense_inter, h]);
            t.put(n("ffn_down.weight"), &[h, c.dense_inter]);
        } else {
            let (e, lat, inter) = (c.experts, c.moe_latent, c.moe_inter);
            t.put(n("router_norm.weight"), &[h]);
            t.put(n("router.weight"), &[e, h]);
            t.put_as(n("router_bias"), &[e], Dtype::F32);
            t.put(n("ffn_latent_down.weight"), &[lat, h]);
            t.put(n("ffn_latent_up.weight"), &[h, lat]);
            t.put(n("ffn_gate_exps.weight"), &[e, inter, lat]);
            t.put(n("ffn_up_exps.weight"), &[e, inter, lat]);
            t.put(n("ffn_down_exps.weight"), &[e, lat, inter]);
        }
    }
    if audio {
        for i in 0..c.n_codebooks {
            t.put(format!("audio_embd.{i}.weight"), &[c.audio_vocab, h]);
        }
        t.put("speaker_proj.weight", &[h, c.speaker_dim]);
        t.put("speaker_proj.bias", &[h]);
        for (i, &b) in c.cond_buckets.iter().enumerate() {
            t.put(format!("cond_embd.{i}.weight"), &[b, h]);
        }
    }
    t.release()
}

#[test]
fn zonos3_reads_a_release_whole() {
    reads_whole("zonos3.poem", &["size=mini"], &release(&ZONOS3_MINI, true));
}
