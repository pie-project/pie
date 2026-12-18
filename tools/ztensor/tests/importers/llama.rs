//! A Llama-shaped trunk (Mixtral's routed MLPs) and Qwen 3.5's hybrid stack:
//! each read whole from a release of its miniature, named as its published
//! release names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

/// A Qwen 3.5-shaped stack's dimensions, as a release names its tensors.
struct Hybrid {
    vocab: usize,
    hidden: usize,
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    k_heads: usize,
    v_heads: usize,
    inter: usize,
    /// Its routed experts' count and its shared expert's width, where its
    /// MLPs are routed.
    routed: Option<(usize, usize)>,
    /// Qwen3-Next's spelling: `model.`, each GDN's q, k, v and z fused
    /// (`in_proj_qkvz`), its beta and alpha (`in_proj_ba`), experts one by
    /// one. Else Transformers' Qwen 3.5 spelling, experts in fused banks.
    next: bool,
}

/// The release of `c`: every fourth layer full attention, the rest gated
/// delta nets, head dimension 256, key and value dimensions 128, a
/// four-tap convolution, an untied head, no tower and no draft head.
fn hybrid(c: &Hybrid) -> Tensors {
    let (h, hd, kd, vd, taps) = (c.hidden, 256, 128, 128, 4);
    let p = if c.next {
        "model."
    } else {
        "model.language_model."
    };
    let mut t = Tensors::new("");
    t.put(format!("{p}embed_tokens.weight"), &[c.vocab, h]);
    t.put(format!("{p}norm.weight"), &[h]);
    t.linear("lm_head", c.vocab, h);
    let qkv = 2 * c.k_heads * kd + c.v_heads * vd;
    for l in 0..c.layers {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        if (l + 1).is_multiple_of(4) {
            t.linear(format!("{s}self_attn.q_proj"), 2 * c.q_heads * hd, h);
            t.linear(format!("{s}self_attn.k_proj"), c.kv_heads * hd, h);
            t.linear(format!("{s}self_attn.v_proj"), c.kv_heads * hd, h);
            t.linear(format!("{s}self_attn.o_proj"), h, c.q_heads * hd);
            t.put(format!("{s}self_attn.q_norm.weight"), &[hd]);
            t.put(format!("{s}self_attn.k_norm.weight"), &[hd]);
        } else {
            let g = format!("{s}linear_attn.");
            if c.next {
                t.linear(format!("{g}in_proj_qkvz"), qkv + c.v_heads * vd, h);
                t.linear(format!("{g}in_proj_ba"), 2 * c.v_heads, h);
            } else {
                t.linear(format!("{g}in_proj_qkv"), qkv, h);
                t.linear(format!("{g}in_proj_z"), c.v_heads * vd, h);
                t.linear(format!("{g}in_proj_b"), c.v_heads, h);
                t.linear(format!("{g}in_proj_a"), c.v_heads, h);
            }
            t.conv1d(format!("{g}conv1d"), qkv, 1, taps, false);
            t.put(format!("{g}dt_bias"), &[c.v_heads]);
            t.put_as(format!("{g}A_log"), &[c.v_heads], Dtype::F32);
            t.put(format!("{g}norm.weight"), &[vd]);
            t.linear(format!("{g}out_proj"), h, c.v_heads * vd);
        }
        match c.routed {
            None => {
                t.linear(format!("{s}mlp.gate_proj"), c.inter, h);
                t.linear(format!("{s}mlp.up_proj"), c.inter, h);
                t.linear(format!("{s}mlp.down_proj"), h, c.inter);
            }
            Some((experts, shared)) => {
                t.linear(format!("{s}mlp.gate"), experts, h);
                if c.next {
                    for i in 0..experts {
                        let e = format!("{s}mlp.experts.{i}.");
                        t.linear(format!("{e}gate_proj"), c.inter, h);
                        t.linear(format!("{e}up_proj"), c.inter, h);
                        t.linear(format!("{e}down_proj"), h, c.inter);
                    }
                } else {
                    t.put(
                        format!("{s}mlp.experts.gate_up_proj"),
                        &[experts, 2 * c.inter, h],
                    );
                    t.put(format!("{s}mlp.experts.down_proj"), &[experts, h, c.inter]);
                }
                t.linear(format!("{s}mlp.shared_expert.gate_proj"), shared, h);
                t.linear(format!("{s}mlp.shared_expert.up_proj"), shared, h);
                t.linear(format!("{s}mlp.shared_expert.down_proj"), h, shared);
                t.linear(format!("{s}mlp.shared_expert_gate"), 1, h);
            }
        }
    }
    t
}

#[test]
fn qwen35_3p6_reads_its_release_whole() {
    let release = hybrid(&Hybrid {
        vocab: 248_320,
        hidden: 2048,
        layers: 5,
        q_heads: 16,
        kv_heads: 2,
        k_heads: 16,
        v_heads: 32,
        inter: 512,
        routed: Some((16, 512)),
        next: false,
    })
    .release();
    reads_whole(
        "qwen35.poem",
        &["experts=16", "layers=5", "size=3p6_35b_a3b", "vision=false"],
        &release,
    );
}

#[test]
fn llama_reads_its_release_whole() {
    // Mixtral 8x7B cut to two layers: a Llama trunk whose MLPs route over
    // eight experts, each expert's `w1`, `w3` and `w2` apart.
    let (vocab, h, q, kv, hd, inter, experts) = (32000, 4096, 32, 8, 128, 14336, 8);
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.put("model.norm.weight", &[h]);
    t.linear("lm_head", vocab, h);
    for l in 0..2 {
        let s = format!("model.layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}block_sparse_moe.gate"), experts, h);
        for e in 0..experts {
            let x = format!("{s}block_sparse_moe.experts.{e}.");
            t.linear(format!("{x}w1"), inter, h);
            t.linear(format!("{x}w3"), inter, h);
            t.linear(format!("{x}w2"), h, inter);
        }
    }
    reads_whole(
        "llama.poem",
        &["layers=2", "size=mixtral_8x7b"],
        &t.release(),
    );
}
