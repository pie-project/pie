//! OmniVoice fixtures: the release (`llm.` backbone, `audio_embeddings` /
//! `audio_heads`) at a size's dimensions, and, if asked, its audio
//! tokenizer's quantizer and decoder (the part `audio`), its values zero.

use crate::common::{Dtype, Release, Tensors, reads_whole};

/// An OmniVoice model's dimensions, as its spec and its entry state them.
struct OmniVoice {
    layers: usize,
    vocab: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    codebooks: usize,
    audio_vocab: usize,
    codec_book: usize,
    codec_dim: usize,
    codec_proj: usize,
    codec_latent: usize,
    codec_width: usize,
    codec_rates: &'static [usize],
}

const OMNIVOICE_0P6B: OmniVoice = OmniVoice {
    layers: 28,
    vocab: 151_676,
    hidden: 1024,
    q_heads: 16,
    kv_heads: 8,
    head_dim: 128,
    inter: 3072,
    codebooks: 8,
    audio_vocab: 1025,
    codec_book: 1024,
    codec_dim: 64,
    codec_proj: 1024,
    codec_latent: 256,
    codec_width: 1024,
    codec_rates: &[8, 5, 4, 2, 3],
};

/// The release, its audio tokenizer held if `audio`.
fn snake(t: &mut Tensors, name: String, ch: usize) {
    t.put_as(name, &[1, ch, 1], Dtype::F32);
}

fn release(c: &OmniVoice, audio: bool) -> Release {
    let mut t = Tensors::new("");
    let (h, hd) = (c.hidden, c.head_dim);
    let audio_total = c.codebooks * c.audio_vocab;
    t.put("llm.embed_tokens.weight", &[c.vocab, h]);
    t.put("audio_embeddings.weight", &[audio_total, h]);
    for l in 0..c.layers {
        let p = format!("llm.layers.{l}.");
        t.put(format!("{p}input_layernorm.weight"), &[h]);
        t.linear(format!("{p}self_attn.q_proj"), c.q_heads * hd, h);
        t.linear(format!("{p}self_attn.k_proj"), c.kv_heads * hd, h);
        t.linear(format!("{p}self_attn.v_proj"), c.kv_heads * hd, h);
        t.linear(format!("{p}self_attn.o_proj"), h, c.q_heads * hd);
        t.put(format!("{p}self_attn.q_norm.weight"), &[hd]);
        t.put(format!("{p}self_attn.k_norm.weight"), &[hd]);
        t.put(format!("{p}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{p}mlp.gate_proj"), c.inter, h);
        t.linear(format!("{p}mlp.up_proj"), c.inter, h);
        t.linear(format!("{p}mlp.down_proj"), h, c.inter);
    }
    t.put("llm.norm.weight", &[h]);
    t.put("audio_heads.weight", &[audio_total, h]);
    if audio {
        for i in 0..c.codebooks {
            let q = format!("quantizer.quantizers.{i}.");
            t.put(format!("{q}codebook.embed"), &[c.codec_book, c.codec_dim]);
            t.biased(format!("{q}project_out"), c.codec_proj, c.codec_dim);
        }
        t.biased("fc2", c.codec_latent, c.codec_proj);
        let d = "acoustic_decoder.";
        t.conv1d(format!("{d}conv1"), c.codec_width, c.codec_latent, 7, true);
        let mut ch = c.codec_width;
        for (i, &r) in c.codec_rates.iter().enumerate() {
            let b = format!("{d}block.{i}.");
            let out = ch / 2;
            snake(&mut t, format!("{b}snake1.alpha"), ch);
            t.put(format!("{b}conv_t1.weight"), &[ch, out, 2 * r]);
            t.put(format!("{b}conv_t1.bias"), &[out]);
            for j in 1..=3 {
                let u = format!("{b}res_unit{j}.");
                snake(&mut t, format!("{u}snake1.alpha"), out);
                t.conv1d(format!("{u}conv1"), out, out, 7, true);
                snake(&mut t, format!("{u}snake2.alpha"), out);
                t.conv1d(format!("{u}conv2"), out, out, 1, true);
            }
            ch = out;
        }
        snake(&mut t, format!("{d}snake1.alpha"), ch);
        t.conv1d(format!("{d}conv2"), 1, ch, 7, true);
    }
    t.release()
}

#[test]
fn omnivoice_reads_a_release_whole() {
    reads_whole(
        "omnivoice.poem",
        &["size=0p6b"],
        &release(&OMNIVOICE_0P6B, true),
    );
}
