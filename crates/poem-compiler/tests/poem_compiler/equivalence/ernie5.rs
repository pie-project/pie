//! ERNIE-5.5 Flash's fixture checkpoints: the release's names under
//! `model.`, each expert's legs apart, bf16 or as released (block FP8, an
//! f32 `_scale_inv` a 128-square block; the routed experts MXFP4, e2m1
//! pairs in i8 beside e8m0 `weight_scale_inv` exponents one a 32), each
//! value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An ERNIE-5.5 Flash model's dimensions, as its spec and its entry state
/// them.
#[derive(Clone, Debug)]
pub struct Ernie5 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub mla_layers: Vec<u64>,
    pub heads: u64,
    pub head_dim: u64,
    pub q_lora: u64,
    pub kv_latent: u64,
    pub o_groups: u64,
    pub o_lora: u64,
    pub mla_heads: u64,
    pub mla_q_lora: u64,
    pub mla_kv_lora: u64,
    pub mla_qk_nope: u64,
    pub mla_v_dim: u64,
    pub index_heads: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_latent: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
}

const STREAMS: u64 = 4;
const ROPE: u64 = 64;
const INDEX_HEAD: u64 = 128;
const POOL: u64 = 128;

pub fn ernie55_flash() -> Ernie5 {
    Ernie5 {
        layers: 43,
        vocab: 201_216,
        hidden: 4096,
        mla_layers: vec![7, 14, 21, 28, 35, 42],
        heads: 64,
        head_dim: 512,
        q_lora: 1024,
        kv_latent: 512,
        o_groups: 8,
        o_lora: 1024,
        mla_heads: 64,
        mla_q_lora: 1024,
        mla_kv_lora: 512,
        mla_qk_nope: 192,
        mla_v_dim: 256,
        index_heads: 64,
        dense_inter: 14336,
        experts: 512,
        moe_latent: 2048,
        moe_inter: 2048,
        shared_inter: 2048,
    }
}

pub fn ernie55_flash_mini() -> Ernie5 {
    Ernie5 {
        layers: 4,
        vocab: 32768,
        hidden: 2048,
        mla_layers: vec![3],
        heads: 16,
        head_dim: 256,
        q_lora: 512,
        kv_latent: 256,
        o_groups: 4,
        o_lora: 256,
        mla_heads: 16,
        mla_q_lora: 512,
        mla_kv_lora: 512,
        mla_qk_nope: 128,
        mla_v_dim: 128,
        index_heads: 16,
        dense_inter: 4096,
        experts: 16,
        moe_latent: 1024,
        moe_inter: 512,
        shared_inter: 512,
    }
}

/// Whether the release stores `name` block FP8.
fn fp8(name: &str) -> bool {
    const BF16: [&str; 5] = [
        "compressor.",
        "indexer.wk.",
        "indexer.weights_proj.",
        "block_sparse_moe.gate.",
        ".experts.",
    ];
    name.starts_with("model.layers.")
        && (name.ends_with("_proj.weight")
            || name.ends_with("wq_b.weight")
            || name.ends_with("_proj_with_mqa.weight")
            || name.ends_with("linear_o_group_proj")
            || name.contains("shared_experts."))
        && !BF16.iter().any(|b| name.contains(b))
}

/// An ERNIE-5.5 Flash checkpoint of dimensions `c`, as released (else
/// bf16), its tensors edited by `edit` before it is written.
pub fn ernie5_checkpoint(
    dir: &Path,
    c: &Ernie5,
    release: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    let h = c.hidden;
    let mix = STREAMS * (STREAMS + 2);
    put("model.embed_tokens.weight".into(), vec![c.vocab, h], "BF16");
    put("model.norm.weight".into(), vec![h], "BF16");
    put("lm_head.weight".into(), vec![c.vocab, h], "BF16");
    put("model.lm_head.multimax_ranges".into(), vec![4], "BF16");
    put("model.lm_head.multimax_ts".into(), vec![4], "BF16");
    put(
        "model.mhc_contract.hc_head_base".into(),
        vec![STREAMS],
        "F32",
    );
    put(
        "model.mhc_contract.hc_head_fn".into(),
        vec![STREAMS * h, STREAMS],
        "F32",
    );
    put("model.mhc_contract.hc_head_scale".into(), vec![1], "F32");
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for hc in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
            put(n(&format!("{hc}.bias")), vec![mix], "F32");
            put(
                n(&format!("{hc}.mapping_proj.weight")),
                vec![STREAMS * h, mix],
                "F32",
            );
            for a in ["alpha_pre", "alpha_post", "alpha_res"] {
                put(n(&format!("{hc}.{a}")), vec![1], "F32");
            }
        }
        put(n("input_layernorm.weight"), vec![h], "BF16");
        put(n("post_attention_layernorm.weight"), vec![h], "BF16");
        let s = |leaf: &str| n(&format!("self_attn.{leaf}"));
        put(s("vha_postmix_U"), vec![c.heads, 16], "BF16");
        put(s("vha_postmix_V"), vec![c.heads, 16], "BF16");
        if c.mla_layers.contains(&l) {
            let qk = c.mla_qk_nope + ROPE;
            let v = c.mla_heads * c.mla_v_dim;
            put(s("q_a_proj.weight"), vec![c.mla_q_lora, h], "BF16");
            put(s("q_a_layernorm.weight"), vec![c.mla_q_lora], "BF16");
            put(
                s("q_b_proj.weight"),
                vec![c.mla_heads * qk, c.mla_q_lora],
                "BF16",
            );
            put(
                s("kv_a_proj_with_mqa.weight"),
                vec![c.mla_kv_lora + ROPE, h],
                "BF16",
            );
            put(s("kv_a_layernorm.weight"), vec![c.mla_kv_lora], "BF16");
            put(
                s("kv_b_proj.weight"),
                vec![c.mla_heads * (c.mla_qk_nope + c.mla_v_dim), c.mla_kv_lora],
                "BF16",
            );
            put(s("gate_proj.weight"), vec![v, c.mla_q_lora], "BF16");
            put(s("o_proj.weight"), vec![h, v], "BF16");
            put(
                s("core_attention.softmax_offset"),
                vec![c.mla_heads],
                "BF16",
            );
            let ix = |leaf: &str| s(&format!("core_attention.indexer.{leaf}"));
            put(
                ix("wq_b.weight"),
                vec![c.index_heads * INDEX_HEAD, c.mla_q_lora],
                "BF16",
            );
            put(ix("wk.weight"), vec![INDEX_HEAD, h], "BF16");
            put(ix("weights_proj.weight"), vec![c.index_heads, h], "BF16");
            put(ix("k_norm.weight"), vec![INDEX_HEAD], "BF16");
            put(ix("k_norm.bias"), vec![INDEX_HEAD], "BF16");
        } else {
            let q_w = c.heads * c.head_dim;
            let o_out = c.o_groups * c.o_lora;
            put(s("linear_q_down_proj.weight"), vec![c.q_lora, h], "BF16");
            put(s("q_layernorm.weight"), vec![c.q_lora], "BF16");
            put(s("linear_q_up_proj.weight"), vec![q_w, c.q_lora], "BF16");
            put(s("linear_kv_proj.weight"), vec![c.kv_latent, h], "BF16");
            put(s("kv_layernorm.weight"), vec![c.kv_latent], "BF16");
            put(s("gate_proj.weight"), vec![o_out, c.q_lora], "BF16");
            put(
                s("linear_o_group_proj"),
                vec![o_out, q_w / c.o_groups],
                "BF16",
            );
            put(s("o_proj.weight"), vec![h, o_out], "BF16");
            put(s("core_attention.attn_sink"), vec![c.heads], "F32");
            let cp = |leaf: &str| s(&format!("core_attention.compressor.{leaf}"));
            put(cp("linear_wkv.weight"), vec![c.kv_latent, h], "BF16");
            put(cp("linear_wgate.weight"), vec![c.kv_latent, h], "BF16");
            put(cp("ape"), vec![POOL, c.kv_latent], "F32");
            put(cp("norm.weight"), vec![c.kv_latent], "BF16");
        }
        if l < 1 {
            put(n("mlp.gate_proj.weight"), vec![c.dense_inter, h], "BF16");
            put(n("mlp.up_proj.weight"), vec![c.dense_inter, h], "BF16");
            put(n("mlp.down_proj.weight"), vec![h, c.dense_inter], "BF16");
            continue;
        }
        let m = |leaf: &str| n(&format!("block_sparse_moe.{leaf}"));
        put(m("gate.weight"), vec![c.experts, h], "BF16");
        put(m("gate.weight_1"), vec![c.experts, h], "BF16");
        put(
            m("gate.routed_scaling_factor_param"),
            vec![c.experts],
            "F32",
        );
        put(m("e_score_correction_bias"), vec![c.experts], "F32");
        put(m("fc1_latent_proj.weight"), vec![c.moe_latent, h], "BF16");
        put(m("latent_norm.weight"), vec![c.moe_latent], "BF16");
        put(m("fc2_latent_proj.weight"), vec![h, c.moe_latent], "BF16");
        for e in 0..c.experts {
            for (leg, rows, cols) in [
                ("w1", c.moe_inter, c.moe_latent),
                ("w3", c.moe_inter, c.moe_latent),
                ("w2", c.moe_latent, c.moe_inter),
            ] {
                let name = m(&format!("experts.{e}.{leg}.weight"));
                if release {
                    put(name.clone(), vec![rows, cols / 2], "I8");
                    put(
                        format!("{name}_scale_inv"),
                        vec![rows, cols / 32],
                        "F8_E8M0",
                    );
                } else {
                    put(name, vec![rows, cols], "BF16");
                }
            }
        }
        put(
            m("shared_experts.w1.weight"),
            vec![c.shared_inter, h],
            "BF16",
        );
        put(
            m("shared_experts.w3.weight"),
            vec![c.shared_inter, h],
            "BF16",
        );
        put(
            m("shared_experts.w2.weight"),
            vec![h, c.shared_inter],
            "BF16",
        );
    }
    if release {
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

/// [`ernie5_checkpoint`] as released, its block-FP8 weights' scales laid
/// as DeepSeek lays them: an e8m0 exponent a 128-square block beside the
/// codes (`{stem}.scale`), where the release keeps f32 `_scale_inv`s; what
/// an `fp8b128` deployment reads.
pub fn ernie5_checkpoint_e8m0(
    dir: &Path,
    c: &Ernie5,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    ernie5_checkpoint(dir, c, true, |tensors| {
        for (name, _, dtype) in tensors.iter_mut() {
            if *dtype == "F32"
                && let Some(stem) = name.strip_suffix(".weight_scale_inv")
            {
                *name = format!("{stem}.scale");
                *dtype = "F8_E8M0";
            }
        }
        edit(tensors);
    })
}
