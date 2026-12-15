//! MiMo-V2.6's fixture checkpoint, as its release stores it: Transformers'
//! names, the fused qkv and the dense MLP FP8 (e4m3 beside f32
//! `weight_scale_inv` factors a 128-square block, the qkv's counted afresh
//! in each of its pre-sharded chunks), the output projections, the table,
//! the head and the router bf16, each routed expert MXFP4 (`.weight` e2m1
//! pairs beside u8 e8m0 `.weight_scale` exponents a 32).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A MiMo-V2.6 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Debug)]
pub struct Mimo2 {
    pub layers: u64,
    pub hidden: u64,
    pub full: Vec<u64>,
    pub q_heads: u64,
    pub full_kv_heads: u64,
    pub window_kv_heads: u64,
    pub experts: u64,
    pub shards: u64,
}

const VOCAB: u64 = 152_576;
const QK: u64 = 192;
const V: u64 = 128;
const INTER: u64 = 2048;
const DENSE_INTER: u64 = 16384;

/// A MiMo-V2.6 checkpoint of dimensions `c`, its values zero.
pub fn mimo2_checkpoint(dir: &Path, c: &Mimo2) -> ztensor::Source {
    mimo2_checkpoint_with(dir, c, |_| {})
}

/// [`mimo2_checkpoint`], its tensors edited by `edit` before it is written.
pub fn mimo2_checkpoint_with(
    dir: &Path,
    c: &Mimo2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let blocks = |n: u64| n.div_ceil(128);
    let mut tensors: Vec<Held> = Vec::new();
    let mut put =
        |name: String, shape: Vec<u64>, dtype: &'static str| tensors.push((name, shape, dtype));
    put("model.embed_tokens.weight".into(), vec![VOCAB, h], "BF16");
    put("lm_head.weight".into(), vec![VOCAB, h], "BF16");
    put("model.norm.weight".into(), vec![h], "BF16");
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![h], "BF16");
        put(n("post_attention_layernorm.weight"), vec![h], "BF16");
        let full = c.full.contains(&l);
        let kv = if full {
            c.full_kv_heads
        } else {
            c.window_kv_heads
        };
        let chunk = (c.q_heads / c.shards) * QK + (kv / c.shards) * (QK + V);
        put(
            n("self_attn.qkv_proj.weight"),
            vec![c.shards * chunk, h],
            "F8_E4M3",
        );
        put(
            n("self_attn.qkv_proj.weight_scale_inv"),
            vec![c.shards * blocks(chunk), blocks(h)],
            "F32",
        );
        put(n("self_attn.o_proj.weight"), vec![h, c.q_heads * V], "BF16");
        if !full {
            put(n("self_attn.attention_sink_bias"), vec![c.q_heads], "BF16");
        }
        if l == 0 {
            for (leg, rows, cols) in [
                ("gate_proj", DENSE_INTER, h),
                ("up_proj", DENSE_INTER, h),
                ("down_proj", h, DENSE_INTER),
            ] {
                put(n(&format!("mlp.{leg}.weight")), vec![rows, cols], "F8_E4M3");
                put(
                    n(&format!("mlp.{leg}.weight_scale_inv")),
                    vec![blocks(rows), blocks(cols)],
                    "F32",
                );
            }
            continue;
        }
        put(n("mlp.gate.weight"), vec![c.experts, h], "BF16");
        put(
            n("mlp.gate.e_score_correction_bias"),
            vec![c.experts],
            "F32",
        );
        for e in 0..c.experts {
            for (leg, rows, cols) in [
                ("gate_proj", INTER, h),
                ("up_proj", INTER, h),
                ("down_proj", h, INTER),
            ] {
                let x = |what: &str| n(&format!("mlp.experts.{e}.{leg}.{what}"));
                put(x("weight"), vec![rows, cols / 2], "U8");
                put(x("weight_scale"), vec![rows, cols / 32], "U8");
            }
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
