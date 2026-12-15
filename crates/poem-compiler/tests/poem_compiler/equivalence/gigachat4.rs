//! GigaChat-4's fixture checkpoints: Transformers' names under `model.`,
//! each expert's legs apart, bf16 or as the releases store them (block
//! FP8: e4m3 codes beside an f32 `_scale_inv` a 128-square block, on what
//! the release's `quantization_config` does not ignore), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A GigaChat-4 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gigachat4 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub dense_layers: u64,
    pub dense_inter: u64,
    pub mla_heads: u64,
    pub q_lora_rank: u64,
    pub index_heads: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub experts: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
}

const KV_LORA_RANK: u64 = 512;
const QK_NOPE: u64 = 128;
const QK_ROPE: u64 = 64;
const V_HEAD: u64 = 128;
const INDEX_HEAD: u64 = 128;
const K_DIM: u64 = 128;
const V_DIM: u64 = 128;
const CONV: u64 = 4;
const MLA_EVERY: u64 = 4;

pub const GIGACHAT4_37B: Gigachat4 = Gigachat4 {
    layers: 32,
    vocab: 128_256,
    hidden: 2560,
    dense_layers: 1,
    dense_inter: 8192,
    mla_heads: 32,
    q_lora_rank: 1536,
    index_heads: 64,
    k_heads: 16,
    v_heads: 32,
    experts: 192,
    moe_inter: 768,
    shared_inter: 768,
};

pub const GIGACHAT4_708B: Gigachat4 = Gigachat4 {
    layers: 64,
    vocab: 128_256,
    hidden: 7168,
    dense_layers: 3,
    dense_inter: 18432,
    mla_heads: 64,
    q_lora_rank: 1536,
    index_heads: 64,
    k_heads: 32,
    v_heads: 64,
    experts: 256,
    moe_inter: 2048,
    shared_inter: 2048,
};

pub const GIGACHAT4_MINI: Gigachat4 = Gigachat4 {
    layers: 4,
    vocab: 32768,
    hidden: 2560,
    dense_layers: 1,
    dense_inter: 4096,
    mla_heads: 16,
    q_lora_rank: 512,
    index_heads: 16,
    k_heads: 16,
    v_heads: 32,
    experts: 16,
    moe_inter: 512,
    shared_inter: 512,
};

/// Whether the release stores `name` block FP8: what its
/// `quantization_config` does not ignore.
fn fp8(name: &str) -> bool {
    const IGNORED: [&str; 18] = [
        "lm_head",
        "embed_tokens",
        "mlp.gate.weight",
        "mlp.gate.e_score",
        "self_attn.A_log",
        "self_attn.conv1d",
        "self_attn.dt_bias",
        "self_attn.in_proj_ba",
        "self_attn.norm.weight",
        "self_attn.gate_proj",
        "gate_up_projection",
        "gate_down_projection",
        "indexer.wk",
        "indexer.weights_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.shared_experts",
    ];
    name.starts_with("model.layers.")
        && (name.ends_with("_proj.weight")
            || name.ends_with("in_proj_qkvz.weight")
            || name.ends_with("wq_b.weight")
            || name.ends_with("_proj_with_mqa.weight"))
        && !IGNORED.iter().any(|i| name.contains(i))
}

/// A GigaChat-4 checkpoint of dimensions `c`, `fp8` as the releases store
/// it (else bf16), its tensors edited by `edit` before it is written.
pub fn gigachat4_checkpoint(
    dir: &Path,
    c: &Gigachat4,
    fp8_release: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    let h = c.hidden;
    let gn = |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, dim: u64| {
        put(format!("{stem}.weight"), vec![dim], "BF16");
        put(
            format!("{stem}.gate_up_projection.weight"),
            vec![16, dim],
            "BF16",
        );
        put(
            format!("{stem}.gate_down_projection.weight"),
            vec![dim, 16],
            "BF16",
        );
    };
    put("model.embed_tokens.weight".into(), vec![c.vocab, h], "BF16");
    gn(&mut put, "model.norm".into(), h);
    put("lm_head.weight".into(), vec![c.vocab, h], "BF16");
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_self_attn_layernorm",
            "post_attention_layernorm",
            "post_feedforward_layernorm",
        ] {
            gn(&mut put, n(norm), h);
        }
        let s = |leaf: &str| n(&format!("self_attn.{leaf}"));
        if (l + 1) % MLA_EVERY == 0 {
            let qk = QK_NOPE + QK_ROPE;
            put(s("q_a_proj.weight"), vec![c.q_lora_rank, h], "BF16");
            gn(&mut put, s("q_a_layernorm"), c.q_lora_rank);
            put(
                s("q_b_proj.weight"),
                vec![c.mla_heads * qk, c.q_lora_rank],
                "BF16",
            );
            put(
                s("kv_a_proj_with_mqa.weight"),
                vec![KV_LORA_RANK + QK_ROPE, h],
                "BF16",
            );
            gn(&mut put, s("kv_a_layernorm"), KV_LORA_RANK);
            put(
                s("kv_b_proj.weight"),
                vec![c.mla_heads * (QK_NOPE + V_HEAD), KV_LORA_RANK],
                "BF16",
            );
            put(s("gate_proj.weight"), vec![c.mla_heads * V_HEAD, h], "BF16");
            put(s("o_proj.weight"), vec![h, c.mla_heads * V_HEAD], "BF16");
            put(
                s("indexer.wq_b.weight"),
                vec![c.index_heads * INDEX_HEAD, c.q_lora_rank],
                "BF16",
            );
            put(s("indexer.wk.weight"), vec![INDEX_HEAD, h], "BF16");
            put(
                s("indexer.weights_proj.weight"),
                vec![c.index_heads, h],
                "BF16",
            );
            put(s("indexer.k_norm.weight"), vec![INDEX_HEAD], "BF16");
        } else {
            let (kw, vw) = (c.k_heads * K_DIM, c.v_heads * V_DIM);
            put(s("in_proj_qkvz.weight"), vec![2 * kw + 2 * vw, h], "BF16");
            put(s("in_proj_ba.weight"), vec![2 * c.v_heads, h], "BF16");
            put(s("conv1d.weight"), vec![2 * kw + vw, 1, CONV], "BF16");
            put(s("dt_bias"), vec![c.v_heads], "BF16");
            put(s("A_log"), vec![c.v_heads], "F32");
            put(s("norm.weight"), vec![V_DIM], "F32");
            put(s("out_proj.weight"), vec![h, vw], "BF16");
        }
        let swiglu =
            |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, inter: u64| {
                put(format!("{stem}.gate_proj.weight"), vec![inter, h], "BF16");
                put(format!("{stem}.up_proj.weight"), vec![inter, h], "BF16");
                put(format!("{stem}.down_proj.weight"), vec![h, inter], "BF16");
            };
        if l < c.dense_layers {
            swiglu(&mut put, n("mlp"), c.dense_inter);
            continue;
        }
        put(n("mlp.gate.weight"), vec![c.experts, h], "BF16");
        put(
            n("mlp.gate.e_score_correction_bias"),
            vec![c.experts],
            "F32",
        );
        for e in 0..c.experts {
            swiglu(&mut put, n(&format!("mlp.experts.{e}")), c.moe_inter);
        }
        swiglu(&mut put, n("mlp.shared_experts"), c.shared_inter);
    }
    if fp8_release {
        tensors = tensors
            .into_iter()
            .flat_map(|(name, shape, dtype)| {
                if fp8(&name) {
                    let blocks = vec![shape[0].div_ceil(128), shape[1].div_ceil(128)];
                    vec![
                        (format!("{name}_scale_inv"), blocks, "F32"),
                        (name, shape, "F8_E4M3"),
                    ]
                } else {
                    vec![(name, shape, dtype)]
                }
            })
            .collect();
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
