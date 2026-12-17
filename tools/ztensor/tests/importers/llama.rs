//! The Llama-shaped families and those over Qwen 3.5's hybrid stack: each
//! read whole from a release of its miniature, named as its published
//! release names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

#[test]
fn phi2_reads_its_release_whole() {
    let (vocab, h, heads, hd, inter) = (4096, 256, 4, 64, 1024);
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.norm("model.final_layernorm", h);
    t.biased("lm_head", vocab, h);
    for l in 0..2 {
        let s = format!("model.layers.{l}.");
        t.norm(format!("{s}input_layernorm"), h);
        t.biased(format!("{s}self_attn.q_proj"), heads * hd, h);
        t.biased(format!("{s}self_attn.k_proj"), heads * hd, h);
        t.biased(format!("{s}self_attn.v_proj"), heads * hd, h);
        t.biased(format!("{s}self_attn.dense"), h, heads * hd);
        t.biased(format!("{s}mlp.fc1"), inter, h);
        t.biased(format!("{s}mlp.fc2"), h, inter);
    }
    reads_whole("phi2.poem", &["size=mini"], &t.release());
}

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
        if (l + 1) % 4 == 0 {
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
fn qwen36_reads_its_release_whole() {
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
    reads_whole("qwen36.poem", &["size=35b_a3b_mini"], &release);
}

#[test]
fn qwen38_reads_its_release_whole() {
    let release = hybrid(&Hybrid {
        vocab: 248_320,
        hidden: 5120,
        layers: 8,
        q_heads: 24,
        kv_heads: 4,
        k_heads: 16,
        v_heads: 48,
        inter: 17408,
        routed: None,
        next: false,
    })
    .release();
    reads_whole("qwen38.poem", &["size=27b_mini"], &release);
}

#[test]
fn ornith15_reads_its_release_whole() {
    let release = hybrid(&Hybrid {
        vocab: 248_320,
        hidden: 4096,
        layers: 5,
        q_heads: 32,
        kv_heads: 2,
        k_heads: 16,
        v_heads: 64,
        inter: 1024,
        routed: Some((16, 1024)),
        next: false,
    })
    .release();
    reads_whole("ornith15.poem", &["size=397b_mini"], &release);
}

#[test]
fn qwen3_next_reads_its_release_whole() {
    let release = hybrid(&Hybrid {
        vocab: 151_936,
        hidden: 2048,
        layers: 8,
        q_heads: 16,
        kv_heads: 2,
        k_heads: 16,
        v_heads: 32,
        inter: 512,
        routed: Some((16, 512)),
        next: true,
    })
    .release();
    reads_whole("qwen3_next.poem", &["size=80b_a3b_mini"], &release);
}

/// A Llama trunk under `model.`: `n` layers of width `h`, `q` and `kv`
/// heads of `hd`, an MLP `inter` wide, its table `vocab` rows, and its head
/// where `head`.
#[allow(clippy::too_many_arguments)]
fn llama_trunk(
    n: usize,
    vocab: usize,
    h: usize,
    q: usize,
    kv: usize,
    hd: usize,
    inter: usize,
    head: bool,
) -> Tensors {
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.put("model.norm.weight", &[h]);
    if head {
        t.linear("lm_head", vocab, h);
    }
    for l in 0..n {
        let s = format!("model.layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    t
}

#[test]
fn mistral3_reads_its_release_whole() {
    let release = llama_trunk(2, 131_072, 4096, 32, 8, 128, 12288, true).release();
    reads_whole(
        "mistral3.poem",
        &["size=ministral_8b", "layers=2"],
        &release,
    );
}

#[test]
fn phi4_reads_its_release_whole() {
    let (vocab, h, q, kv, hd, inter) = (32768, 1024, 8, 2, 128, 2048);
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.put("model.norm.weight", &[h]);
    for l in 0..4 {
        let s = format!("model.layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.qkv_proj"), (q + 2 * kv) * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.linear(format!("{s}mlp.gate_up_proj"), 2 * inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    reads_whole("phi4.poem", &["size=mini_sim"], &t.release());
}

#[test]
fn nanbeige4_reads_its_release_whole() {
    let release = llama_trunk(2, 166_144, 3072, 48, 8, 128, 10752, true).release();
    reads_whole("nanbeige4.poem", &["size=3b", "layers=2"], &release);
}

#[test]
fn falcon_reads_its_release_whole() {
    // Falcon-7B's layout: one norm a layer, multi-query attention fused as
    // `[Q | K | V]`, no biases, the head the table.
    let (vocab, h, q, kv, hd, inter) = (4096, 256, 4, 1, 64, 1024);
    let mut t = Tensors::new("");
    t.put("transformer.word_embeddings.weight", &[vocab, h]);
    t.norm("transformer.ln_f", h);
    for l in 0..2 {
        let s = format!("transformer.h.{l}.");
        t.norm(format!("{s}input_layernorm"), h);
        t.linear(
            format!("{s}self_attention.query_key_value"),
            (q + 2 * kv) * hd,
            h,
        );
        t.linear(format!("{s}self_attention.dense"), h, q * hd);
        t.linear(format!("{s}mlp.dense_h_to_4h"), inter, h);
        t.linear(format!("{s}mlp.dense_4h_to_h"), h, inter);
    }
    reads_whole("falcon.poem", &["size=mini"], &t.release());
}

#[test]
fn gpt2_reads_its_release_whole() {
    // Bare names, each Conv1D stored `[in, out]`.
    let (vocab, positions, h, inter) = (4096, 1024, 256, 1024);
    let mut t = Tensors::new("");
    t.put("wte.weight", &[vocab, h]);
    t.put("wpe.weight", &[positions, h]);
    t.norm("ln_f", h);
    for l in 0..2 {
        let s = format!("h.{l}.");
        t.norm(format!("{s}ln_1"), h);
        t.norm(format!("{s}ln_2"), h);
        for (leaf, inp, out) in [
            ("attn.c_attn", h, 3 * h),
            ("attn.c_proj", h, h),
            ("mlp.c_fc", h, inter),
            ("mlp.c_proj", inter, h),
        ] {
            t.put(format!("{s}{leaf}.weight"), &[inp, out]);
            t.put(format!("{s}{leaf}.bias"), &[out]);
        }
    }
    reads_whole("gpt2.poem", &["size=mini"], &t.release());
}

#[test]
fn gpt_neox_reads_its_release_whole() {
    let (vocab, h, inter) = (4096, 256, 1024);
    let mut t = Tensors::new("");
    t.put("gpt_neox.embed_in.weight", &[vocab, h]);
    t.norm("gpt_neox.final_layer_norm", h);
    t.linear("embed_out", vocab, h);
    for l in 0..2 {
        let s = format!("gpt_neox.layers.{l}.");
        t.norm(format!("{s}input_layernorm"), h);
        t.norm(format!("{s}post_attention_layernorm"), h);
        t.biased(format!("{s}attention.query_key_value"), 3 * h, h);
        t.biased(format!("{s}attention.dense"), h, h);
        t.biased(format!("{s}mlp.dense_h_to_4h"), inter, h);
        t.biased(format!("{s}mlp.dense_4h_to_h"), h, inter);
    }
    reads_whole("gpt_neox.poem", &["size=mini"], &t.release());
}
