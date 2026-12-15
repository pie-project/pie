//! Wav2Vec2 and WavLM fixtures: a checkpoint of a size's dimensions as
//! Transformers spells it (under `wav2vec2.` or `wavlm.`, a CTC head at
//! `lm_head`), its values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Wav2Vec2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Wav2Vec2 {
    pub prefix: &'static str,
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub ffn: u64,
    pub conv_dims: &'static [u64],
    pub conv_kernels: &'static [u64],
    pub conv_bias: bool,
    /// Each convolution's LayerNorm, or the first one's GroupNorm.
    pub layer_norm: bool,
    pub conv_pos_kernel: u64,
    pub conv_pos_groups: u64,
    pub rel_buckets: u64,
    pub ctc_head: bool,
}

pub fn wav2vec2_checkpoint(dir: &Path, c: &Wav2Vec2) -> ztensor::Source {
    wav2vec2_checkpoint_with(dir, c, |_| {})
}

pub fn wav2vec2_checkpoint_with(
    dir: &Path,
    c: &Wav2Vec2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let p = c.prefix;
    let mut cin = 1;
    for (i, (&out, &k)) in c.conv_dims.iter().zip(c.conv_kernels).enumerate() {
        let cp = format!("{p}feature_extractor.conv_layers.{i}.");
        put(format!("{cp}conv.weight"), vec![out, cin, k]);
        if c.conv_bias {
            put(format!("{cp}conv.bias"), vec![out]);
        }
        if c.layer_norm || i == 0 {
            put(format!("{cp}layer_norm.weight"), vec![out]);
            put(format!("{cp}layer_norm.bias"), vec![out]);
        }
        cin = out;
    }
    let h = c.hidden;
    put(
        format!("{p}feature_projection.layer_norm.weight"),
        vec![cin],
    );
    put(format!("{p}feature_projection.layer_norm.bias"), vec![cin]);
    put(
        format!("{p}feature_projection.projection.weight"),
        vec![h, cin],
    );
    put(format!("{p}feature_projection.projection.bias"), vec![h]);
    // Weight-normed, as Transformers' current releases name it.
    put(
        format!("{p}encoder.pos_conv_embed.conv.parametrizations.weight.original1"),
        vec![h, h / c.conv_pos_groups, c.conv_pos_kernel],
    );
    put(
        format!("{p}encoder.pos_conv_embed.conv.parametrizations.weight.original0"),
        vec![1, 1, c.conv_pos_kernel],
    );
    put(format!("{p}encoder.pos_conv_embed.conv.bias"), vec![h]);
    put(format!("{p}encoder.layer_norm.weight"), vec![h]);
    put(format!("{p}encoder.layer_norm.bias"), vec![h]);
    if c.rel_buckets > 0 {
        put(
            format!("{p}encoder.layers.0.attention.rel_attn_embed.weight"),
            vec![c.rel_buckets, c.heads],
        );
    }
    for l in 0..c.layers {
        let lp = |leaf: &str| format!("{p}encoder.layers.{l}.{leaf}");
        for n in ["layer_norm", "final_layer_norm"] {
            put(lp(&format!("{n}.weight")), vec![h]);
            put(lp(&format!("{n}.bias")), vec![h]);
        }
        for x in ["q", "k", "v", "out"] {
            put(lp(&format!("attention.{x}_proj.weight")), vec![h, h]);
            put(lp(&format!("attention.{x}_proj.bias")), vec![h]);
        }
        put(lp("feed_forward.intermediate_dense.weight"), vec![c.ffn, h]);
        put(lp("feed_forward.intermediate_dense.bias"), vec![c.ffn]);
        put(lp("feed_forward.output_dense.weight"), vec![h, c.ffn]);
        put(lp("feed_forward.output_dense.bias"), vec![h]);
    }
    if c.ctc_head {
        put("lm_head.weight".into(), vec![c.vocab, h]);
        put("lm_head.bias".into(), vec![c.vocab]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
