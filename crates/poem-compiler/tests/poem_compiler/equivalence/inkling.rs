//! Inkling's fixture checkpoints: the language model under `model.llm.`, its
//! routed experts bf16 or, as the NVFP4 releases store them, ModelOpt's
//! NVFP4 (e2m1 codes two a byte, an e4m3 scale a 16, an f32 scale an
//! expert), each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An Inkling model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Inkling {
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub local_kv_heads: u64,
    pub global_kv_heads: u64,
    pub dense_inter: u64,
    pub experts: u64,
    pub moe_inter: u64,
}

const EMBED_VOCAB: u64 = 201_024;
const HEAD_DIM: u64 = 128;
const D_REL: u64 = 16;
const WINDOW: u64 = 512;
const GLOBAL_EXTENT: u64 = 1024;
const GLOBAL_EVERY: u64 = 6;
const SINK: u64 = 2;

/// Inkling's widths, `layers` deep.
pub const fn inkling(layers: u64) -> Inkling {
    Inkling {
        hidden: 6144,
        layers,
        heads: 64,
        local_kv_heads: 16,
        global_kv_heads: 8,
        dense_inter: 24576,
        experts: 256,
        moe_inter: 3072,
    }
}

/// Inkling-Small's, `layers` deep.
pub const fn inkling_small(layers: u64) -> Inkling {
    Inkling {
        hidden: 4096,
        layers,
        heads: 32,
        local_kv_heads: 8,
        global_kv_heads: 8,
        dense_inter: 16384,
        experts: 256,
        moe_inter: 2048,
    }
}

/// An Inkling checkpoint of dimensions `c`, its routed experts `nvfp4`
/// (else bf16), its tensors edited by `edit` before it is written.
pub fn inkling_checkpoint(
    dir: &Path,
    c: &Inkling,
    nvfp4: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    let at = |leaf: &str| format!("model.llm.{leaf}");
    put(at("embed.weight"), vec![EMBED_VOCAB, c.hidden], "BF16");
    put(at("embed_norm.weight"), vec![c.hidden], "BF16");
    put(at("norm.weight"), vec![c.hidden], "BF16");
    put(at("unembed.weight"), vec![EMBED_VOCAB, c.hidden], "BF16");
    let q_w = c.heads * HEAD_DIM;
    for l in 0..c.layers {
        let n = |leaf: &str| at(&format!("layers.{l}.{leaf}"));
        let global = (l + 1) % GLOBAL_EVERY == 0;
        let kv_w = HEAD_DIM
            * if global {
                c.global_kv_heads
            } else {
                c.local_kv_heads
            };
        let extent = if global { GLOBAL_EXTENT } else { WINDOW };
        put(n("attn_norm.weight"), vec![c.hidden], "BF16");
        put(n("mlp_norm.weight"), vec![c.hidden], "BF16");
        put(n("attn.wq_du.weight"), vec![q_w, c.hidden], "BF16");
        put(n("attn.wk_dv.weight"), vec![kv_w, c.hidden], "BF16");
        put(n("attn.wv_dv.weight"), vec![kv_w, c.hidden], "BF16");
        put(
            n("attn.wr_du.weight"),
            vec![c.heads * D_REL, c.hidden],
            "BF16",
        );
        put(n("attn.wo_ud.weight"), vec![c.hidden, q_w], "BF16");
        put(n("attn.q_norm.weight"), vec![HEAD_DIM], "BF16");
        put(n("attn.k_norm.weight"), vec![HEAD_DIM], "BF16");
        put(n("attn.rel_logits_proj.proj"), vec![D_REL, extent], "BF16");
        put(n("attn.k_sconv.weight"), vec![kv_w, 1, 4], "BF16");
        put(n("attn.v_sconv.weight"), vec![kv_w, 1, 4], "BF16");
        put(n("attn_sconv.weight"), vec![c.hidden, 1, 4], "BF16");
        put(n("mlp_sconv.weight"), vec![c.hidden, 1, 4], "BF16");
        if l < 2 {
            put(
                n("mlp.w13_dn.weight"),
                vec![2 * c.dense_inter, c.hidden],
                "BF16",
            );
            put(n("mlp.w2_md.weight"), vec![c.hidden, c.dense_inter], "BF16");
            put(n("mlp.global_scale"), vec![1], "BF16");
            continue;
        }
        let mi = c.moe_inter;
        put(
            n("mlp.gate.weight"),
            vec![c.experts + SINK, c.hidden],
            "BF16",
        );
        put(n("mlp.gate.bias"), vec![c.experts], "F32");
        put(n("mlp.gate.global_scale"), vec![1], "F32");
        for (leg, rows, cols) in [
            ("w13_weight", 2 * mi, c.hidden),
            ("w2_weight", c.hidden, mi),
        ] {
            let name = n(&format!("mlp.experts.{leg}"));
            if nvfp4 {
                put(name.clone(), vec![c.experts, rows, cols / 2], "U8");
                put(
                    format!("{name}.scale"),
                    vec![c.experts, rows, cols / 16],
                    "F8_E4M3",
                );
                put(format!("{name}.scale2"), vec![c.experts], "F32");
            } else {
                put(name, vec![c.experts, rows, cols], "BF16");
            }
        }
        put(
            n("mlp.shared_experts.shared_w13_weight"),
            vec![SINK, 2 * mi, c.hidden],
            "BF16",
        );
        put(
            n("mlp.shared_experts.shared_w2_weight"),
            vec![SINK, c.hidden, mi],
            "BF16",
        );
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
