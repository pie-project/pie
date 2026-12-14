//! OmniVoice fixtures: the release (`llm.` backbone, `audio_embeddings` /
//! `audio_heads`) at a size's dimensions, and, if asked, its audio
//! tokenizer's quantizer and decoder (the part `audio`), its values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// An OmniVoice model's dimensions, as its spec and its entry state them.
pub struct OmniVoice {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub codebooks: u64,
    pub audio_vocab: u64,
    pub codec_book: u64,
    pub codec_dim: u64,
    pub codec_proj: u64,
    pub codec_latent: u64,
    pub codec_width: u64,
    pub codec_rates: &'static [u64],
}

pub const OMNIVOICE: OmniVoice = OmniVoice {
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

pub const OMNIVOICE_MINI: OmniVoice = OmniVoice {
    layers: 2,
    vocab: 4096,
    hidden: 256,
    q_heads: 4,
    kv_heads: 2,
    head_dim: 64,
    inter: 512,
    codebooks: 8,
    audio_vocab: 1025,
    codec_book: 1024,
    codec_dim: 64,
    codec_proj: 256,
    codec_latent: 128,
    codec_width: 256,
    codec_rates: &[4, 2],
};

/// The release, its audio tokenizer held if `audio`.
pub fn omnivoice_checkpoint(dir: &Path, c: &OmniVoice, audio: bool) -> ztensor::Source {
    omnivoice_checkpoint_with(dir, c, audio, |_| {})
}

fn snake(t: &mut Tensors, name: String, ch: u64) {
    t.put_as(name, vec![1, ch, 1], "F32");
}

pub fn omnivoice_checkpoint_with(
    dir: &Path,
    c: &OmniVoice,
    audio: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let (h, hd) = (c.hidden, c.head_dim);
    let audio_total = c.codebooks * c.audio_vocab;
    t.put("llm.embed_tokens.weight", vec![c.vocab, h]);
    t.put("audio_embeddings.weight", vec![audio_total, h]);
    for l in 0..c.layers {
        let p = format!("llm.layers.{l}.");
        t.put(format!("{p}input_layernorm.weight"), vec![h]);
        t.linear(format!("{p}self_attn.q_proj"), c.q_heads * hd, h);
        t.linear(format!("{p}self_attn.k_proj"), c.kv_heads * hd, h);
        t.linear(format!("{p}self_attn.v_proj"), c.kv_heads * hd, h);
        t.linear(format!("{p}self_attn.o_proj"), h, c.q_heads * hd);
        t.put(format!("{p}self_attn.q_norm.weight"), vec![hd]);
        t.put(format!("{p}self_attn.k_norm.weight"), vec![hd]);
        t.put(format!("{p}post_attention_layernorm.weight"), vec![h]);
        t.linear(format!("{p}mlp.gate_proj"), c.inter, h);
        t.linear(format!("{p}mlp.up_proj"), c.inter, h);
        t.linear(format!("{p}mlp.down_proj"), h, c.inter);
    }
    t.put("llm.norm.weight", vec![h]);
    t.put("audio_heads.weight", vec![audio_total, h]);
    if audio {
        for i in 0..c.codebooks {
            let q = format!("quantizer.quantizers.{i}.");
            t.put(
                format!("{q}codebook.embed"),
                vec![c.codec_book, c.codec_dim],
            );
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
            t.put(format!("{b}conv_t1.weight"), vec![ch, out, 2 * r]);
            t.put(format!("{b}conv_t1.bias"), vec![out]);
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
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
