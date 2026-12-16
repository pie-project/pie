//! Qwen2.5-VL checkpoints for the gate: a size's dimensions and the tensors
//! a Hugging Face release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Qwen2.5-VL model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Qwen25Vl {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub tied: bool,
    /// Its vision tower's depth, width and MLP width, where the checkpoint
    /// holds it.
    pub vision: Option<(u64, u64, u64)>,
}

/// A Hugging Face Qwen2.5-VL checkpoint of dimensions `c`, its values zero.
pub fn qwen25_vl_hf(dir: &Path, c: &Qwen25Vl) -> ztensor::Source {
    qwen25_vl_hf_with(dir, c, |_| {})
}

/// [`qwen25_vl_hf`], its tensors edited by `edit` before it is written.
pub fn qwen25_vl_hf_with(
    dir: &Path,
    c: &Qwen25Vl,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    if !c.tied {
        put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    }
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        for (p, rows) in [("q_proj", q), ("k_proj", kv), ("v_proj", kv)] {
            put(n(&format!("self_attn.{p}.weight")), vec![rows, c.hidden]);
            put(n(&format!("self_attn.{p}.bias")), vec![rows]);
        }
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    if let Some((depth, th, ti)) = c.vision {
        // 14-pixel patches two frames deep, 2x2 merges.
        let v = |leaf: &str| format!("visual.{leaf}");
        put(v("patch_embed.proj.weight"), vec![th, 3, 2, 14, 14]);
        let mut biased = |stem: String, rows: u64, cols: u64| {
            put(format!("{stem}.weight"), vec![rows, cols]);
            put(format!("{stem}.bias"), vec![rows]);
        };
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
            biased(b("attn.qkv"), 3 * th, th);
            biased(b("attn.proj"), th, th);
            biased(b("mlp.gate_proj"), ti, th);
            biased(b("mlp.up_proj"), ti, th);
            biased(b("mlp.down_proj"), th, ti);
        }
        let merged = 4 * th;
        biased(v("merger.mlp.0"), merged, merged);
        biased(v("merger.mlp.2"), c.hidden, merged);
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
            put(b("norm1.weight"), vec![th]);
            put(b("norm2.weight"), vec![th]);
        }
        put(v("merger.ln_q.weight"), vec![th]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
