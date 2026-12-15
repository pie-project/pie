//! Moonshine fixtures: a checkpoint of a size's dimensions as Transformers
//! spells it (`MoonshineForConditionalGeneration`), its values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Moonshine model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Moonshine {
    pub vocab: u64,
    pub d_model: u64,
    pub ffn: u64,
    pub layers: u64,
}

/// [`moonshine_checkpoint`], its tensors edited by `edit` before it is
/// written.
pub fn moonshine_checkpoint_with(
    dir: &Path,
    c: &Moonshine,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let d = c.d_model;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let e = "model.encoder.";
    put(format!("{e}conv1.weight"), vec![d, 1, 127]);
    put(format!("{e}groupnorm.weight"), vec![d]);
    put(format!("{e}groupnorm.bias"), vec![d]);
    put(format!("{e}conv2.weight"), vec![2 * d, d, 7]);
    put(format!("{e}conv2.bias"), vec![2 * d]);
    put(format!("{e}conv3.weight"), vec![d, 2 * d, 3]);
    put(format!("{e}conv3.bias"), vec![d]);
    for l in 0..c.layers {
        let p = |leaf: &str| format!("{e}layers.{l}.{leaf}");
        put(p("input_layernorm.weight"), vec![d]);
        for x in ["q", "k", "v", "o"] {
            put(p(&format!("self_attn.{x}_proj.weight")), vec![d, d]);
        }
        put(p("post_attention_layernorm.weight"), vec![d]);
        put(p("mlp.fc1.weight"), vec![c.ffn, d]);
        put(p("mlp.fc1.bias"), vec![c.ffn]);
        put(p("mlp.fc2.weight"), vec![d, c.ffn]);
        put(p("mlp.fc2.bias"), vec![d]);
    }
    put(format!("{e}layer_norm.weight"), vec![d]);
    let dd = "model.decoder.";
    put(format!("{dd}embed_tokens.weight"), vec![c.vocab, d]);
    for l in 0..c.layers {
        let p = |leaf: &str| format!("{dd}layers.{l}.{leaf}");
        put(p("input_layernorm.weight"), vec![d]);
        for x in ["q", "k", "v", "o"] {
            put(p(&format!("self_attn.{x}_proj.weight")), vec![d, d]);
            put(p(&format!("encoder_attn.{x}_proj.weight")), vec![d, d]);
        }
        put(p("post_attention_layernorm.weight"), vec![d]);
        put(p("final_layernorm.weight"), vec![d]);
        put(p("mlp.fc1.weight"), vec![2 * c.ffn, d]);
        put(p("mlp.fc1.bias"), vec![2 * c.ffn]);
        put(p("mlp.fc2.weight"), vec![d, c.ffn]);
        put(p("mlp.fc2.bias"), vec![d]);
    }
    put(format!("{dd}norm.weight"), vec![d]);
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// A Hugging Face Moonshine checkpoint of dimensions `c`.
pub fn moonshine_checkpoint(dir: &Path, c: &Moonshine) -> ztensor::Source {
    moonshine_checkpoint_with(dir, c, |_| {})
}
