//! Whisper fixtures: a checkpoint of a size's dimensions as Transformers
//! spells it (`WhisperForConditionalGeneration`), its values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Whisper model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Whisper {
    pub vocab: u64,
    pub d_model: u64,
    pub ffn: u64,
    pub enc_layers: u64,
    pub dec_layers: u64,
    pub mel_bins: u64,
}

pub const MAX_SRC: u64 = 1500;
pub const MAX_TGT: u64 = 448;

/// A Hugging Face Whisper checkpoint of dimensions `c`.
pub fn whisper_checkpoint(dir: &Path, c: &Whisper) -> ztensor::Source {
    whisper_checkpoint_with(dir, c, |_| {})
}

/// [`whisper_checkpoint`], its tensors edited by `edit` before it is written.
pub fn whisper_checkpoint_with(
    dir: &Path,
    c: &Whisper,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let d = c.d_model;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, out: u64, inp: u64| {
        put(format!("{stem}.weight"), vec![out, inp]);
        put(format!("{stem}.bias"), vec![out]);
    };
    let e = "model.encoder.";
    put(format!("{e}conv1.weight"), vec![d, c.mel_bins, 3]);
    put(format!("{e}conv1.bias"), vec![d]);
    put(format!("{e}conv2.weight"), vec![d, d, 3]);
    put(format!("{e}conv2.bias"), vec![d]);
    put(format!("{e}embed_positions.weight"), vec![MAX_SRC, d]);
    let norm = |put: &mut dyn FnMut(String, Vec<u64>), stem: String| {
        put(format!("{stem}.weight"), vec![d]);
        put(format!("{stem}.bias"), vec![d]);
    };
    for l in 0..c.enc_layers {
        let p = |leaf: &str| format!("{e}layers.{l}.{leaf}");
        norm(&mut put, p("self_attn_layer_norm"));
        biased(&mut put, p("self_attn.q_proj"), d, d);
        put(p("self_attn.k_proj.weight"), vec![d, d]);
        biased(&mut put, p("self_attn.v_proj"), d, d);
        biased(&mut put, p("self_attn.out_proj"), d, d);
        norm(&mut put, p("final_layer_norm"));
        biased(&mut put, p("fc1"), c.ffn, d);
        biased(&mut put, p("fc2"), d, c.ffn);
    }
    norm(&mut put, format!("{e}layer_norm"));
    let dd = "model.decoder.";
    put(format!("{dd}embed_tokens.weight"), vec![c.vocab, d]);
    put(format!("{dd}embed_positions.weight"), vec![MAX_TGT, d]);
    for l in 0..c.dec_layers {
        let p = |leaf: &str| format!("{dd}layers.{l}.{leaf}");
        norm(&mut put, p("self_attn_layer_norm"));
        biased(&mut put, p("self_attn.q_proj"), d, d);
        put(p("self_attn.k_proj.weight"), vec![d, d]);
        biased(&mut put, p("self_attn.v_proj"), d, d);
        biased(&mut put, p("self_attn.out_proj"), d, d);
        norm(&mut put, p("encoder_attn_layer_norm"));
        biased(&mut put, p("encoder_attn.q_proj"), d, d);
        put(p("encoder_attn.k_proj.weight"), vec![d, d]);
        biased(&mut put, p("encoder_attn.v_proj"), d, d);
        biased(&mut put, p("encoder_attn.out_proj"), d, d);
        norm(&mut put, p("final_layer_norm"));
        biased(&mut put, p("fc1"), c.ffn, d);
        biased(&mut put, p("fc2"), d, c.ffn);
    }
    norm(&mut put, format!("{dd}layer_norm"));
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
