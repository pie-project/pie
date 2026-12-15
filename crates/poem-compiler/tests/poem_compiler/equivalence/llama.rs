//! Fixture checkpoints of the Llama family (Llama 1, 2 and 3, Mistral 7B):
//! Transformers' `LlamaForCausalLM` names at a size's real widths, each
//! tensor zero, as the gate reads them.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Llama model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Llama {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Whether its head is its embedding table (no `lm_head.weight`).
    pub tied: bool,
    /// Whether its checkpoint holds Llama 3.1 8B's MTP head (`mtp.`).
    pub mtp: bool,
    /// Its routed experts' count, where its MLPs are routed (Mixtral's
    /// `block_sparse_moe`, each expert `inter` wide).
    pub experts: Option<u64>,
}

/// How a checkpoint stores a Llama model's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LlamaLayout {
    /// As released: bf16 throughout.
    Hf,
    /// NVIDIA ModelOpt's FP8: each attention and MLP projection e4m3 under
    /// one scalar `.weight_scale` (and `.input_scale`), the rest bf16.
    ModelOptFp8,
    /// NVIDIA ModelOpt's NVFP4: each attention and MLP projection e2m1
    /// pairs beside e4m3 `.weight_scale` a 16, scalar `.weight_scale_2` and
    /// `.input_scale`; the rest bf16.
    ModelOptNvfp4,
}

/// A Llama checkpoint of dimensions `c` laid out as `layout` stores it.
pub fn llama_checkpoint(dir: &Path, c: &Llama, layout: LlamaLayout) -> ztensor::Source {
    llama_checkpoint_with(dir, c, layout, |_| {})
}

/// [`llama_checkpoint`], its tensors edited by `edit` before it is written.
pub fn llama_checkpoint_with(
    dir: &Path,
    c: &Llama,
    layout: LlamaLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    if !c.tied {
        put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
    }
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        match c.experts {
            None => {
                put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
            }
            Some(experts) => {
                put(n("block_sparse_moe.gate.weight"), vec![experts, c.hidden]);
                for e in 0..experts {
                    let x = |leg: &str| n(&format!("block_sparse_moe.experts.{e}.{leg}.weight"));
                    put(x("w1"), vec![c.inter, c.hidden]);
                    put(x("w3"), vec![c.inter, c.hidden]);
                    put(x("w2"), vec![c.hidden, c.inter]);
                }
            }
        }
    }
    if c.mtp {
        let m = |leaf: &str| format!("mtp.{leaf}.weight");
        put(m("embed"), vec![c.vocab, c.hidden]);
        for i in 0..3 {
            put(m(&format!("fc.{i}")), vec![c.hidden, c.hidden]);
        }
        for norm in ["input_norm", "hidden_norm", "mlp_norm", "norm"] {
            put(m(norm), vec![c.hidden]);
        }
        put(m("q_embed"), vec![q, c.hidden]);
        put(m("q_hidden"), vec![q, c.hidden]);
        for leaf in ["k_embed", "k_hidden", "v_embed", "v_hidden"] {
            put(m(leaf), vec![kv, c.hidden]);
        }
        put(m("o"), vec![c.hidden, q]);
        put(m("gate"), vec![c.inter, c.hidden]);
        put(m("up"), vec![c.inter, c.hidden]);
        put(m("down"), vec![c.hidden, c.inter]);
        put(m("head"), vec![c.vocab, c.hidden]);
    }
    let tensors = match layout {
        LlamaLayout::Hf => tensors,
        LlamaLayout::ModelOptFp8 | LlamaLayout::ModelOptNvfp4 => {
            modelopt(tensors, layout == LlamaLayout::ModelOptNvfp4)
        }
    };
    let mut tensors = tensors;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// Whether `name` is a trunk projection ModelOpt quantizes.
fn projection(name: &str) -> bool {
    name.starts_with("model.layers.")
        && [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]
        .iter()
        .any(|t| name.ends_with(t))
}

/// `tensors` as ModelOpt stores them: each trunk projection FP8 under a
/// scalar scale, or NVFP4 (`nvfp4`); the rest as they were.
fn modelopt(tensors: Vec<Held>, nvfp4: bool) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if !projection(&name) {
            out.push((name, shape, dtype));
            continue;
        }
        let stem = name
            .strip_suffix(".weight")
            .expect("a projection")
            .to_string();
        if nvfp4 {
            let (rows, cols) = (shape[0], shape[1]);
            out.push((name, vec![rows, cols / 2], "U8"));
            out.push((
                format!("{stem}.weight_scale"),
                vec![rows, cols / 16],
                "F8_E4M3",
            ));
            out.push((format!("{stem}.weight_scale_2"), vec![], "F32"));
        } else {
            out.push((name, shape, "F8_E4M3"));
            out.push((format!("{stem}.weight_scale"), vec![], "F32"));
        }
        out.push((format!("{stem}.input_scale"), vec![], "F32"));
    }
    out
}
