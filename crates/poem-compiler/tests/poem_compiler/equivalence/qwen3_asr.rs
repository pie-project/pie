//! Qwen3-ASR fixtures: a checkpoint of a size's dimensions as Transformers
//! spells it (the encoder under `thinker.audio_tower.`, the thinker under
//! `thinker.model.`), its values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Qwen3-ASR model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Asr {
    pub vocab: u64,
    pub layers: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub audio_channels: u64,
    pub audio_bands: u64,
    pub audio_width: u64,
    pub audio_inter: u64,
    pub audio_layers: u64,
    pub audio_out: u64,
}

pub fn qwen3_asr_checkpoint(dir: &Path, c: &Qwen3Asr) -> ztensor::Source {
    qwen3_asr_checkpoint_with(dir, c, |_| {})
}

pub fn qwen3_asr_checkpoint_with(
    dir: &Path,
    c: &Qwen3Asr,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let t = "thinker.audio_tower.";
    let (ch, w) = (c.audio_channels, c.audio_width);
    for (i, cin) in [(1, 1), (2, ch), (3, ch)] {
        put(format!("{t}conv2d{i}.weight"), vec![ch, cin, 3, 3]);
        put(format!("{t}conv2d{i}.bias"), vec![ch]);
    }
    put(format!("{t}conv_out.weight"), vec![w, ch * c.audio_bands]);
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, o: u64, i: u64| {
        put(format!("{stem}.weight"), vec![o, i]);
        put(format!("{stem}.bias"), vec![o]);
    };
    for l in 0..c.audio_layers {
        let p = |leaf: &str| format!("{t}layers.{l}.{leaf}");
        for n in ["self_attn_layer_norm", "final_layer_norm"] {
            put(p(&format!("{n}.weight")), vec![w]);
            put(p(&format!("{n}.bias")), vec![w]);
        }
        for x in ["q", "k", "v", "out"] {
            biased(&mut put, p(&format!("self_attn.{x}_proj")), w, w);
        }
        biased(&mut put, p("fc1"), c.audio_inter, w);
        biased(&mut put, p("fc2"), w, c.audio_inter);
    }
    put(format!("{t}ln_post.weight"), vec![w]);
    put(format!("{t}ln_post.bias"), vec![w]);
    biased(&mut put, format!("{t}proj1"), w, w);
    biased(&mut put, format!("{t}proj2"), c.audio_out, w);
    let (h, hd) = (c.hidden, c.head_dim);
    put("thinker.model.embed_tokens.weight".into(), vec![c.vocab, h]);
    put("thinker.model.norm.weight".into(), vec![h]);
    put("thinker.lm_head.weight".into(), vec![c.vocab, h]);
    for l in 0..c.layers {
        let p = |leaf: &str| format!("thinker.model.layers.{l}.{leaf}");
        put(p("input_layernorm.weight"), vec![h]);
        put(p("post_attention_layernorm.weight"), vec![h]);
        put(p("self_attn.q_proj.weight"), vec![c.q_heads * hd, h]);
        put(p("self_attn.k_proj.weight"), vec![c.kv_heads * hd, h]);
        put(p("self_attn.v_proj.weight"), vec![c.kv_heads * hd, h]);
        put(p("self_attn.o_proj.weight"), vec![h, c.q_heads * hd]);
        put(p("self_attn.q_norm.weight"), vec![hd]);
        put(p("self_attn.k_norm.weight"), vec![hd]);
        put(p("mlp.gate_proj.weight"), vec![c.inter, h]);
        put(p("mlp.up_proj.weight"), vec![c.inter, h]);
        put(p("mlp.down_proj.weight"), vec![h, c.inter]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
