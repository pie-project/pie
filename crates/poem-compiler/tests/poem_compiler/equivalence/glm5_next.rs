//! GLM-5.3-Flash fixture checkpoints: Transformers' names under
//! `model.language_model.`, each expert's projections apart, the tower under
//! `model.visual.` and the draft head the layer after the last where held;
//! bf16, or the release's FP8 (128-square blocks beside `*_scale_inv` on the
//! dense, shared and routed MLPs and the latent attentions' projections).

use std::path::Path;

use super::quant::block_fp8;
use super::{Held, mlx_quantized, sparse_safetensors};

/// A GLM-5.3-Flash model's dimensions (a miniature's counts as it reads
/// them), and the parts its checkpoint holds.
#[derive(Clone, Copy, Debug)]
pub struct Glm5Next {
    pub layers: u64,
    pub experts: u64,
    /// Whether it holds the tower (`model.visual.`).
    pub vision: bool,
    /// Whether it holds the draft head, the layer after the last.
    pub mtp: bool,
}

/// GLM-5.3-Flash's miniature: its first eight layers, 32 experts.
pub const FLASH_MINI: Glm5Next = Glm5Next {
    layers: 8,
    experts: 32,
    vision: false,
    mtp: false,
};

const VOCAB: u64 = 154_880;
const HIDDEN: u64 = 4096;
const DENSE_LAYERS: u64 = 3;
const FULL_ATTN_EVERY: u64 = 4;
const MLA_HEADS: u64 = 64;
const Q_LORA: u64 = 1536;
const KV_LORA: u64 = 512;
const NOPE: u64 = 256;
const V_HEAD: u64 = 256;
const KDA_HEADS: u64 = 64;
const KDA_HEAD: u64 = 128;
const KDA_F_RANK: u64 = 128;
const KDA_KERNEL: u64 = 4;
const INDEX_HEADS: u64 = 32;
const INDEX_HEAD: u64 = 128;
const KPOOL: u64 = 4;
const STREAMS: u64 = 4;
const DENSE_INTER: u64 = 12288;
const MOE_INTER: u64 = 2048;
const VISION_HIDDEN: u64 = 1024;
const VISION_DEPTH: u64 = 24;
const VISION_INTER: u64 = 4096;
const VISION_MERGER: u64 = 10240;
const PATCH: u64 = 14;
const TEMPORAL: u64 = 2;
const MERGE: u64 = 2;

/// How a GLM-5.3-Flash checkpoint stores its weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm5NextLayout {
    /// Every tensor bf16 (the mixes, KDA gates and score bias f32).
    Bf16,
    /// As released: the dense, shared and routed MLPs and the latent
    /// attentions' q_a, q_b, kv_a and o projections e4m3 beside f32
    /// `.weight_scale_inv` factors a 128-square block; the rest as bf16.
    Fp8,
    /// mlx's 4-bit codes: every matrix of the trunk, the table and the
    /// head affine u4 in groups of 64 (`.scales`, `.biases`); the routers,
    /// norms, convolutions and mixes as they were.
    Mlx,
}

/// A GLM-5.3-Flash checkpoint of `c` laid out as `layout`, its tensors
/// edited by `edit` before it is written.
pub fn glm5_next_checkpoint_with(
    dir: &Path,
    c: &Glm5Next,
    layout: Glm5NextLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut bf = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let mut f32s: Vec<(String, Vec<u64>)> = Vec::new();
    let lm = |leaf: &str| format!("model.language_model.{leaf}");
    bf(lm("embed_tokens.weight"), vec![VOCAB, HIDDEN]);
    bf(lm("norm.weight"), vec![HIDDEN]);
    bf("lm_head.weight".into(), vec![VOCAB, HIDDEN]);
    let width = 2 * STREAMS + STREAMS * STREAMS;
    let kda = KDA_HEADS * KDA_HEAD;
    for l in 0..c.layers + u64::from(c.mtp) {
        let n = |leaf: &str| lm(&format!("layers.{l}.{leaf}"));
        let draft = l == c.layers;
        bf(n("input_layernorm.weight"), vec![HIDDEN]);
        bf(n("post_attention_layernorm.weight"), vec![HIDDEN]);
        if !draft {
            for mix in ["attn", "ffn"] {
                f32s.push((n(&format!("hc_{mix}_scale")), vec![3]));
                f32s.push((n(&format!("hc_{mix}_base")), vec![width]));
                f32s.push((n(&format!("hc_{mix}_fn")), vec![width, STREAMS * HIDDEN]));
            }
        }
        let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
        if draft || (l + 1) % FULL_ATTN_EVERY == 0 {
            bf(a("q_a_proj.weight"), vec![Q_LORA, HIDDEN]);
            bf(a("q_a_layernorm.weight"), vec![Q_LORA]);
            bf(a("q_b_proj.weight"), vec![MLA_HEADS * NOPE, Q_LORA]);
            bf(a("kv_a_proj_with_mqa.weight"), vec![KV_LORA, HIDDEN]);
            bf(a("kv_a_layernorm.weight"), vec![KV_LORA]);
            bf(
                a("kv_b_proj.weight"),
                vec![MLA_HEADS * (NOPE + V_HEAD), KV_LORA],
            );
            bf(a("o_proj.weight"), vec![HIDDEN, MLA_HEADS * V_HEAD]);
            let ix = |leaf: &str| a(&format!("indexer.{leaf}"));
            bf(ix("wq_b.weight"), vec![INDEX_HEADS * INDEX_HEAD, Q_LORA]);
            bf(ix("wk.weight"), vec![INDEX_HEAD, HIDDEN]);
            bf(ix("weights_proj.weight"), vec![INDEX_HEADS, HIDDEN]);
            bf(ix("k_norm.weight"), vec![INDEX_HEAD]);
            bf(ix("k_norm.bias"), vec![INDEX_HEAD]);
            f32s.push((ix("index_kpool_compress_ape"), vec![KPOOL, INDEX_HEAD]));
            bf(ix("index_kpool_compress_gate"), vec![INDEX_HEAD, HIDDEN]);
        } else {
            for p in ["q", "k", "v"] {
                bf(a(&format!("{p}_proj.weight")), vec![kda, HIDDEN]);
                bf(a(&format!("{p}_conv1d.weight")), vec![kda, 1, KDA_KERNEL]);
            }
            bf(a("f_a_proj.weight"), vec![KDA_F_RANK, HIDDEN]);
            bf(a("f_b_proj.weight"), vec![kda, KDA_F_RANK]);
            bf(a("g_a_proj.weight"), vec![KDA_F_RANK, HIDDEN]);
            bf(a("g_b_proj.weight"), vec![kda, KDA_F_RANK]);
            bf(a("b_proj.weight"), vec![KDA_HEADS, HIDDEN]);
            bf(a("o_proj.weight"), vec![HIDDEN, kda]);
            f32s.push((a("dt_bias"), vec![kda]));
            f32s.push((a("A_log"), vec![KDA_HEADS]));
            f32s.push((a("o_norm.weight"), vec![KDA_HEAD]));
        }
        if draft {
            bf(n("enorm.weight"), vec![HIDDEN]);
            bf(n("hnorm.weight"), vec![HIDDEN]);
            bf(n("eh_proj.weight"), vec![HIDDEN, 2 * HIDDEN]);
            bf(n("shared_head.norm.weight"), vec![HIDDEN]);
        }
        let mut mlp = |at: String, inter: u64| {
            bf(format!("{at}.gate_proj.weight"), vec![inter, HIDDEN]);
            bf(format!("{at}.up_proj.weight"), vec![inter, HIDDEN]);
            bf(format!("{at}.down_proj.weight"), vec![HIDDEN, inter]);
        };
        if !draft && l < DENSE_LAYERS {
            mlp(n("mlp"), DENSE_INTER);
            continue;
        }
        mlp(n("mlp.shared_experts"), MOE_INTER);
        for e in 0..c.experts {
            mlp(n(&format!("mlp.experts.{e}")), MOE_INTER);
        }
        bf(n("mlp.gate.weight"), vec![c.experts, HIDDEN]);
        f32s.push((n("mlp.gate.e_score_correction_bias"), vec![c.experts]));
    }
    if c.vision {
        let v = |leaf: &str| format!("model.visual.{leaf}");
        let vh = VISION_HIDDEN;
        bf(
            v("patch_embed.proj.weight"),
            vec![vh, 3, TEMPORAL, PATCH, PATCH],
        );
        bf(v("patch_embed.proj.bias"), vec![vh]);
        for b in 0..VISION_DEPTH {
            let n = |leaf: &str| v(&format!("blocks.{b}.{leaf}"));
            bf(n("norm1.weight"), vec![vh]);
            bf(n("norm2.weight"), vec![vh]);
            bf(n("attn.qkv.weight"), vec![3 * vh, vh]);
            bf(n("attn.qkv.bias"), vec![3 * vh]);
            bf(n("attn.q_norm.weight"), vec![vh / 16]);
            bf(n("attn.k_norm.weight"), vec![vh / 16]);
            bf(n("attn.proj.weight"), vec![vh, vh]);
            bf(n("attn.proj.bias"), vec![vh]);
            for leg in ["gate", "up"] {
                bf(n(&format!("mlp.{leg}_proj.weight")), vec![VISION_INTER, vh]);
                bf(n(&format!("mlp.{leg}_proj.bias")), vec![VISION_INTER]);
            }
            bf(n("mlp.down_proj.weight"), vec![vh, VISION_INTER]);
            bf(n("mlp.down_proj.bias"), vec![vh]);
        }
        bf(v("post_layernorm.weight"), vec![vh]);
        bf(v("downsample.weight"), vec![HIDDEN, vh, MERGE, MERGE]);
        bf(v("downsample.bias"), vec![HIDDEN]);
        bf(v("merger.proj.weight"), vec![HIDDEN, HIDDEN]);
        bf(v("merger.post_projection_norm.weight"), vec![HIDDEN]);
        bf(v("merger.post_projection_norm.bias"), vec![HIDDEN]);
        bf(v("merger.gate_proj.weight"), vec![VISION_MERGER, HIDDEN]);
        bf(v("merger.up_proj.weight"), vec![VISION_MERGER, HIDDEN]);
        bf(v("merger.down_proj.weight"), vec![HIDDEN, VISION_MERGER]);
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    if layout == Glm5NextLayout::Mlx {
        let (routers, rest): (Vec<Held>, Vec<Held>) = tensors
            .into_iter()
            .partition(|t| t.0.ends_with(".mlp.gate.weight") || t.0.starts_with("model.visual."));
        tensors = mlx_quantized(rest);
        tensors.extend(routers);
    }
    if layout == Glm5NextLayout::Fp8 {
        tensors = block_fp8(tensors, |name| {
            name.starts_with("model.language_model.layers.")
                && (name.contains(".mlp.") && name.ends_with("_proj.weight")
                    || [
                        "self_attn.q_a_proj.weight",
                        "self_attn.q_b_proj.weight",
                        "self_attn.kv_a_proj_with_mqa.weight",
                        "self_attn.o_proj.weight",
                    ]
                    .iter()
                    .any(|leaf| name.ends_with(leaf)))
                // KDA's output projection stays bf16.
                && !(name.ends_with("self_attn.o_proj.weight")
                    && !is_mla_layer(name, c.layers))
        });
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// Whether the tensor `name` is of a latent attention layer (one in
/// `FULL_ATTN_EVERY`, or the draft layer after the last of `layers`).
fn is_mla_layer(name: &str, layers: u64) -> bool {
    name.strip_prefix("model.language_model.layers.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|l| l.parse::<u64>().ok())
        .is_some_and(|l| l == layers || (l + 1).is_multiple_of(FULL_ATTN_EVERY))
}

/// [`glm5_next_checkpoint_with`], unedited.
pub fn glm5_next_checkpoint(dir: &Path, c: &Glm5Next, layout: Glm5NextLayout) -> ztensor::Source {
    glm5_next_checkpoint_with(dir, c, layout, |_| {})
}
