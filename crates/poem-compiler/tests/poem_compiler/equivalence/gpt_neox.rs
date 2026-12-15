//! GPT-NeoX's fixture checkpoints: Hugging Face's safetensors under
//! `gpt_neox.`, the head `embed_out`, each fused QKV `[3 * hidden, hidden]`.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A GPT-NeoX model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct GptNeox {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub inter: u64,
}

/// A GPT-NeoX checkpoint of dimensions `c`, its values zero.
pub fn gpt_neox_checkpoint(dir: &Path, c: &GptNeox) -> ztensor::Source {
    gpt_neox_checkpoint_with(dir, c, |_| {})
}

/// [`gpt_neox_checkpoint`], its tensors edited by `edit` before it is written.
pub fn gpt_neox_checkpoint_with(
    dir: &Path,
    c: &GptNeox,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("gpt_neox.embed_in.weight".into(), vec![c.vocab, h]);
    put("gpt_neox.final_layer_norm.weight".into(), vec![h]);
    put("gpt_neox.final_layer_norm.bias".into(), vec![h]);
    put("embed_out.weight".into(), vec![c.vocab, h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("gpt_neox.layers.{l}.{leaf}");
        for ln in ["input_layernorm", "post_attention_layernorm"] {
            put(n(&format!("{ln}.weight")), vec![h]);
            put(n(&format!("{ln}.bias")), vec![h]);
        }
        for (proj, o, i) in [
            ("attention.query_key_value", 3 * h, h),
            ("attention.dense", h, h),
            ("mlp.dense_h_to_4h", c.inter, h),
            ("mlp.dense_4h_to_h", h, c.inter),
        ] {
            put(n(&format!("{proj}.weight")), vec![o, i]);
            put(n(&format!("{proj}.bias")), vec![o]);
        }
        // What a release keeps beside its weights: no reader reads them.
        put(n("attention.rotary_emb.inv_freq"), vec![16]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
