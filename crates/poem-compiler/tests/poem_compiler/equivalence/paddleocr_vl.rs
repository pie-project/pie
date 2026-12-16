//! PaddleOCR-VL checkpoints for the gate: a size's dimensions and the
//! tensors a Hugging Face release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A PaddleOCR-VL model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct PaddleOcrVl {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Its vision tower's depth, width, MLP width and position grid's side,
    /// where the checkpoint holds it.
    pub vision: Option<(u64, u64, u64, u64)>,
}

/// A Hugging Face PaddleOCR-VL checkpoint of dimensions `c`, its values zero.
pub fn paddleocr_vl_hf(dir: &Path, c: &PaddleOcrVl) -> ztensor::Source {
    paddleocr_vl_hf_with(dir, c, |_| {})
}

/// [`paddleocr_vl_hf`], its tensors edited by `edit` before it is written.
pub fn paddleocr_vl_hf_with(
    dir: &Path,
    c: &PaddleOcrVl,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    if let Some((depth, th, ti, grid)) = c.vision {
        let mut biased = |stem: String, shape: Vec<u64>| {
            let rows = shape[0];
            put(format!("{stem}.weight"), shape);
            put(format!("{stem}.bias"), vec![rows]);
        };
        let p = |leaf: &str| format!("visual.vision_model.{leaf}");
        // A 14-pixel patch convolution.
        biased(p("embeddings.patch_embedding"), vec![th, 3, 14, 14]);
        for l in 0..depth {
            let b = |leaf: &str| p(&format!("encoder.layers.{l}.{leaf}"));
            for leaf in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
            ] {
                biased(b(leaf), vec![th, th]);
            }
            biased(b("mlp.fc1"), vec![ti, th]);
            biased(b("mlp.fc2"), vec![th, ti]);
            for leaf in ["layer_norm1", "layer_norm2"] {
                biased(b(leaf), vec![th]);
            }
        }
        biased(p("post_layernorm"), vec![th]);
        let merged = 4 * th;
        biased("mlp_AR.pre_norm".into(), vec![th]);
        biased("mlp_AR.linear_1".into(), vec![merged, merged]);
        biased("mlp_AR.linear_2".into(), vec![c.hidden, merged]);
        put(
            p("embeddings.position_embedding.weight"),
            vec![grid * grid, th],
        );
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
