//! Granite-Docling checkpoints for the gate: a size's dimensions and the
//! tensors a Hugging Face release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Granite-Docling model's dimensions, as its spec and its entry state
/// them.
#[derive(Clone, Copy, Debug)]
pub struct GraniteDocling {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Its vision tower's depth, width, MLP width, position grid's side and
    /// DeepStack mergers, where the checkpoint holds it.
    pub vision: Option<(u64, u64, u64, u64, u64)>,
    /// Its MTP head's layers, where the checkpoint holds it.
    pub mtp: Option<u64>,
}

/// A Hugging Face Granite-Docling checkpoint of dimensions `c`, its values
/// zero.
pub fn granite_docling_hf(dir: &Path, c: &GraniteDocling) -> ztensor::Source {
    granite_docling_hf_with(dir, c, |_| {})
}

/// [`granite_docling_hf`], its tensors edited by `edit` before it is written.
pub fn granite_docling_hf_with(
    dir: &Path,
    c: &GraniteDocling,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let t = |leaf: &str| format!("model.text_model.{leaf}");
    put(t("embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(t("norm.weight"), vec![c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    let layer = |put: &mut dyn FnMut(String, Vec<u64>), n: &dyn Fn(&str) -> String| {
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
    };
    for l in 0..c.layers {
        layer(&mut put, &|leaf| t(&format!("layers.{l}.{leaf}")));
    }
    for l in 0..c.mtp.unwrap_or(0) {
        let n = |leaf: &str| format!("mtp.layers.{l}.{leaf}");
        layer(&mut put, &n);
        put(n("enorm.weight"), vec![c.hidden]);
        put(n("hnorm.weight"), vec![c.hidden]);
        put(n("post_norm.weight"), vec![c.hidden]);
        put(n("eh_proj.weight"), vec![c.hidden, 2 * c.hidden]);
    }
    if let Some((depth, th, ti, grid, deepstack)) = c.vision {
        let p = |leaf: &str| format!("model.vision_model.{leaf}");
        let merged = 4 * th;
        let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
            let rows = shape[0];
            put(format!("{stem}.weight"), shape);
            put(format!("{stem}.bias"), vec![rows]);
        };
        // A 16-pixel patch convolution.
        biased(
            &mut put,
            p("embeddings.patch_embedding"),
            vec![th, 3, 16, 16],
        );
        put(
            p("embeddings.position_embedding.weight"),
            vec![grid * grid, th],
        );
        for l in 0..depth {
            let b = |leaf: &str| p(&format!("encoder.layers.{l}.{leaf}"));
            for leaf in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
            ] {
                biased(&mut put, b(leaf), vec![th, th]);
            }
            biased(&mut put, b("mlp.fc1"), vec![ti, th]);
            biased(&mut put, b("mlp.fc2"), vec![th, ti]);
            biased(&mut put, b("layer_norm1"), vec![th]);
            biased(&mut put, b("layer_norm2"), vec![th]);
        }
        for i in 0..deepstack {
            let d = |leaf: &str| p(&format!("connector.coarse.deepstack_mergers.{i}.{leaf}"));
            biased(&mut put, d("layer_norm"), vec![merged]);
            biased(&mut put, d("linear_1"), vec![c.hidden, merged]);
            biased(&mut put, d("linear_2"), vec![c.hidden, c.hidden]);
        }
        biased(&mut put, p("post_layernorm"), vec![th]);
        biased(&mut put, p("connector.ln_in"), vec![th]);
        put(
            p("connector.coarse.projection.weight"),
            vec![c.hidden, merged],
        );
        biased(&mut put, p("connector.ln_mid"), vec![c.hidden]);
        put(p("connector.mlp_fc2.weight"), vec![c.hidden, c.hidden]);
        biased(&mut put, p("connector.ln_out"), vec![c.hidden]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
