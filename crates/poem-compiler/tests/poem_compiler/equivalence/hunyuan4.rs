//! Hy4's fixture checkpoints: Transformers' names under `model.`, the
//! routed bank stacked, the MTP head as `model.mtp_layers.0`, bf16 or as
//! the FP8 release stores it (modelopt's MXFP8: e4m3 codes beside a u8
//! e8m0 exponent a 1x32 block of each row, `.weight_scale`, or `_scale`
//! beside a stacked bank, on the projections and experts), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Hy4 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Hunyuan4 {
    pub layers: u64,
    pub experts: u64,
    pub mtp: bool,
}

pub const HY4_PREVIEW: Hunyuan4 = Hunyuan4 {
    layers: 78,
    experts: 256,
    mtp: true,
};
pub const HY4_MINI: Hunyuan4 = Hunyuan4 {
    layers: 6,
    experts: 16,
    mtp: false,
};

const VOCAB: u64 = 120_832;
const HIDDEN: u64 = 6144;
const HEADS: u64 = 64;
const Q_LORA: u64 = 2048;
const KV_LORA: u64 = 512;
const QK_NOPE: u64 = 192;
const QK_ROPE: u64 = 64;
const V_HEAD: u64 = 256;
const INDEX_HEADS: u64 = 32;
const INDEX_HEAD: u64 = 128;
const STREAMS: u64 = 4;
const DENSE_INTER: u64 = 18432;
const MOE_INTER: u64 = 2048;
const SHARED_INTER: u64 = 2048;

/// One attention's tensors under `at`: its indexer's where `ranks`.
fn attention(put: &mut dyn FnMut(String, Vec<u64>, &'static str, bool), at: &str, ranks: bool) {
    let h = HIDDEN;
    let s = |leaf: &str| format!("{at}self_attn.{leaf}");
    put(s("q_a_proj.weight"), vec![Q_LORA, h], "BF16", true);
    put(s("q_a_layernorm.weight"), vec![Q_LORA], "BF16", false);
    put(
        s("q_b_proj.weight"),
        vec![HEADS * (QK_NOPE + QK_ROPE), Q_LORA],
        "BF16",
        true,
    );
    put(
        s("kv_a_proj_with_mqa.weight"),
        vec![KV_LORA + QK_ROPE, h],
        "BF16",
        true,
    );
    put(s("kv_a_layernorm.weight"), vec![KV_LORA], "BF16", false);
    put(
        s("kv_b_proj.weight"),
        vec![HEADS * (QK_NOPE + V_HEAD), KV_LORA],
        "BF16",
        false,
    );
    put(
        s("linear_gate.weight"),
        vec![HEADS * V_HEAD, h],
        "BF16",
        false,
    );
    put(s("o_proj.weight"), vec![h, HEADS * V_HEAD], "BF16", true);
    put(s("learnable_sink_param"), vec![HEADS], "F32", false);
    if ranks {
        put(
            s("indexer.wq_b.weight"),
            vec![INDEX_HEADS * INDEX_HEAD, Q_LORA],
            "BF16",
            true,
        );
        put(s("indexer.wk.weight"), vec![INDEX_HEAD, h], "BF16", true);
        put(
            s("indexer.weights_proj.weight"),
            vec![INDEX_HEADS, h],
            "BF16",
            false,
        );
        put(s("indexer.k_norm.weight"), vec![INDEX_HEAD], "BF16", false);
        put(s("indexer.k_norm.bias"), vec![INDEX_HEAD], "BF16", false);
    }
}

/// One routed MLP's tensors under `at`.
fn moe(put: &mut dyn FnMut(String, Vec<u64>, &'static str, bool), at: &str, experts: u64) {
    let h = HIDDEN;
    put(
        format!("{at}mlp.gate.weight"),
        vec![experts, h],
        "BF16",
        false,
    );
    put(
        format!("{at}mlp.gate.e_score_correction_bias"),
        vec![experts],
        "F32",
        false,
    );
    put(
        format!("{at}mlp.experts.gate_up_proj"),
        vec![experts, 2 * MOE_INTER, h],
        "BF16",
        true,
    );
    put(
        format!("{at}mlp.experts.down_proj"),
        vec![experts, h, MOE_INTER],
        "BF16",
        true,
    );
    for (leg, shape) in [
        ("gate", vec![SHARED_INTER, h]),
        ("up", vec![SHARED_INTER, h]),
        ("down", vec![h, SHARED_INTER]),
    ] {
        put(
            format!("{at}mlp.shared_experts.{leg}_proj.weight"),
            shape,
            "BF16",
            true,
        );
    }
}

/// A Hy4 checkpoint of dimensions `c`, `fp8` as the FP8 release stores it
/// (else bf16), its tensors edited by `edit` before it is written.
pub fn hunyuan4_checkpoint(
    dir: &Path,
    c: &Hunyuan4,
    fp8: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str, quantized: bool| {
        if fp8 && quantized {
            let mut scales = shape.clone();
            *scales.last_mut().unwrap() /= 32;
            // `.weight_scale` beside a weight, `_scale` beside a bank.
            let scale = format!("{name}_scale");
            tensors.push((scale, scales, "U8"));
            tensors.push((name, shape, "F8_E4M3"));
        } else {
            tensors.push((name, shape, dtype));
        }
    };
    let h = HIDDEN;
    put(
        "model.embed_tokens.weight".into(),
        vec![VOCAB, h],
        "BF16",
        false,
    );
    put("model.norm.weight".into(), vec![h], "BF16", false);
    put("lm_head.weight".into(), vec![VOCAB, h], "BF16", false);
    put(
        "model.hc_head.hc_head_fn".into(),
        vec![STREAMS, STREAMS * h],
        "F32",
        false,
    );
    put("model.hc_head.hc_head_scale".into(), vec![1], "F32", false);
    put(
        "model.hc_head.hc_head_base".into(),
        vec![STREAMS],
        "F32",
        false,
    );
    for l in 0..c.layers {
        let at = format!("model.layers.{l}.");
        for hc in ["hc_attn_layer", "hc_mlp_layer"] {
            put(
                format!("{at}{hc}.hc_pre.hc_fn"),
                vec![2 * STREAMS, STREAMS * h],
                "F32",
                false,
            );
            put(format!("{at}{hc}.hc_pre.hc_scale"), vec![2], "F32", false);
            put(
                format!("{at}{hc}.hc_pre.hc_base"),
                vec![2 * STREAMS],
                "F32",
                false,
            );
        }
        put(
            format!("{at}input_layernorm.weight"),
            vec![h],
            "BF16",
            false,
        );
        put(
            format!("{at}post_attention_layernorm.weight"),
            vec![h],
            "BF16",
            false,
        );
        attention(&mut put, &at, l == 0 || (l - 1) % 4 == 0);
        if l == 0 {
            put(
                format!("{at}mlp.gate_proj.weight"),
                vec![DENSE_INTER, h],
                "BF16",
                true,
            );
            put(
                format!("{at}mlp.up_proj.weight"),
                vec![DENSE_INTER, h],
                "BF16",
                true,
            );
            put(
                format!("{at}mlp.down_proj.weight"),
                vec![h, DENSE_INTER],
                "BF16",
                true,
            );
        } else {
            moe(&mut put, &at, c.experts);
        }
    }
    if c.mtp {
        let at = "model.mtp_layers.0.";
        for norm in [
            "enorm",
            "hnorm",
            "input_layernorm",
            "post_attention_layernorm",
            "final_layernorm",
        ] {
            put(format!("{at}{norm}.weight"), vec![h], "BF16", false);
        }
        put(format!("{at}eh_proj.weight"), vec![h, 2 * h], "BF16", false);
        attention(&mut put, at, true);
        moe(&mut put, at, c.experts);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
