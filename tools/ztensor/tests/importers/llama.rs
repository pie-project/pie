//! The Llama-shaped families and those over Qwen 3.5's hybrid stack: each
//! read whole from a release of its miniature, named as its published
//! release names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

#[test]
fn phi2_reads_its_release_whole() {
    // Phi-2 cut to two layers.
    let (vocab, h, heads, hd, inter) = (51200, 2560, 32, 80, 10240);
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
    reads_whole("phi2.poem", &["size=2p7b", "layers=2"], &t.release());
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
fn qwen35_3p8_reads_its_release_whole() {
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
    reads_whole(
        "qwen35.poem",
        &["layers=8", "size=3p8_27b", "vision=false"],
        &release,
    );
}

#[test]
fn qwen35_ornith1p5_reads_its_release_whole() {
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
    reads_whole(
        "qwen35.poem",
        &[
            "experts=16",
            "layers=5",
            "size=ornith1p5_397b",
            "vision=false",
        ],
        &release,
    );
}

#[test]
fn qwen35_next_reads_its_release_whole() {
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
    reads_whole(
        "qwen35.poem",
        &["experts=16", "layers=8", "size=next_80b_a3b"],
        &release,
    );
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
    // Phi-4-mini cut to two layers, its head the table.
    let (vocab, h, q, kv, hd, inter) = (200_064, 3072, 24, 8, 128, 8192);
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.put("model.norm.weight", &[h]);
    for l in 0..2 {
        let s = format!("model.layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.qkv_proj"), (q + 2 * kv) * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.linear(format!("{s}mlp.gate_up_proj"), 2 * inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    reads_whole("phi4.poem", &["size=mini_3p8b", "layers=2"], &t.release());
}

#[test]
fn nanbeige4_reads_its_release_whole() {
    let release = llama_trunk(2, 166_144, 3072, 48, 8, 128, 10752, true).release();
    reads_whole("nanbeige4.poem", &["size=3b", "layers=2"], &release);
}

#[test]
fn falcon_reads_its_release_whole() {
    // Falcon-7B cut to two layers: one norm a layer, multi-query attention
    // fused as `[Q | K | V]`, no biases, the head the table.
    let (vocab, h, q, kv, hd, inter) = (65024, 4544, 71, 1, 64, 18176);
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
    reads_whole("falcon.poem", &["size=7b", "layers=2"], &t.release());
}

#[test]
fn gpt2_reads_its_release_whole() {
    // GPT-2 cut to two layers: bare names, each Conv1D stored `[in, out]`.
    let (vocab, positions, h, inter) = (50257, 1024, 768, 3072);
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
    reads_whole("gpt2.poem", &["size=small", "layers=2"], &t.release());
}

#[test]
fn gpt_neox_reads_its_release_whole() {
    // Pythia-70M cut to two layers.
    let (vocab, h, inter) = (50304, 512, 2048);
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
    reads_whole(
        "gpt_neox.poem",
        &["size=pythia_70m", "layers=2"],
        &t.release(),
    );
}

#[test]
fn ernie5_reads_its_release_whole() {
    // ERNIE-5.5 Flash cut to eight layers and sixteen experts, bf16
    // throughout: four hyper-connected streams, VHA attention but for its
    // MLA layer 7, a dense first MLP, then latent-routed experts one by one.
    let (layers, vocab, h, streams, rope, index_head, pool) = (8, 201_216, 4096, 4, 64, 128, 128);
    let (heads, head_dim, q_lora, kv_latent, o_groups, o_lora) = (64, 512, 1024, 512, 8, 1024);
    let (mla_heads, mla_q_lora, mla_kv_lora, mla_qk_nope, mla_v_dim, index_heads) =
        (64, 1024, 512, 192, 256, 64);
    let (dense_inter, experts, moe_latent, moe_inter, shared_inter) = (14336, 16, 2048, 2048, 2048);
    let mix = streams * (streams + 2);
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.put("model.norm.weight", &[h]);
    t.linear("lm_head", vocab, h);
    t.put("model.lm_head.multimax_ranges", &[4]);
    t.put("model.lm_head.multimax_ts", &[4]);
    t.put_as("model.mhc_contract.hc_head_base", &[streams], Dtype::F32);
    t.put_as(
        "model.mhc_contract.hc_head_fn",
        &[streams * h, streams],
        Dtype::F32,
    );
    t.put_as("model.mhc_contract.hc_head_scale", &[1], Dtype::F32);
    for l in 0..layers {
        let n = format!("model.layers.{l}.");
        for hc in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
            t.put_as(format!("{n}{hc}.bias"), &[mix], Dtype::F32);
            t.put_as(
                format!("{n}{hc}.mapping_proj.weight"),
                &[streams * h, mix],
                Dtype::F32,
            );
            for a in ["alpha_pre", "alpha_post", "alpha_res"] {
                t.put_as(format!("{n}{hc}.{a}"), &[1], Dtype::F32);
            }
        }
        t.put(format!("{n}input_layernorm.weight"), &[h]);
        t.put(format!("{n}post_attention_layernorm.weight"), &[h]);
        let s = format!("{n}self_attn.");
        t.put(format!("{s}vha_postmix_U"), &[heads, 16]);
        t.put(format!("{s}vha_postmix_V"), &[heads, 16]);
        if l == 7 {
            let v = mla_heads * mla_v_dim;
            t.linear(format!("{s}q_a_proj"), mla_q_lora, h);
            t.put(format!("{s}q_a_layernorm.weight"), &[mla_q_lora]);
            t.linear(
                format!("{s}q_b_proj"),
                mla_heads * (mla_qk_nope + rope),
                mla_q_lora,
            );
            t.linear(format!("{s}kv_a_proj_with_mqa"), mla_kv_lora + rope, h);
            t.put(format!("{s}kv_a_layernorm.weight"), &[mla_kv_lora]);
            t.linear(
                format!("{s}kv_b_proj"),
                mla_heads * (mla_qk_nope + mla_v_dim),
                mla_kv_lora,
            );
            t.linear(format!("{s}gate_proj"), v, mla_q_lora);
            t.linear(format!("{s}o_proj"), h, v);
            t.put(format!("{s}core_attention.softmax_offset"), &[mla_heads]);
            let ix = format!("{s}core_attention.indexer.");
            t.linear(format!("{ix}wq_b"), index_heads * index_head, mla_q_lora);
            t.linear(format!("{ix}wk"), index_head, h);
            t.linear(format!("{ix}weights_proj"), index_heads, h);
            t.norm(format!("{ix}k_norm"), index_head);
        } else {
            let (q_w, o_out) = (heads * head_dim, o_groups * o_lora);
            t.linear(format!("{s}linear_q_down_proj"), q_lora, h);
            t.put(format!("{s}q_layernorm.weight"), &[q_lora]);
            t.linear(format!("{s}linear_q_up_proj"), q_w, q_lora);
            t.linear(format!("{s}linear_kv_proj"), kv_latent, h);
            t.put(format!("{s}kv_layernorm.weight"), &[kv_latent]);
            t.linear(format!("{s}gate_proj"), o_out, q_lora);
            t.put(format!("{s}linear_o_group_proj"), &[o_out, q_w / o_groups]);
            t.linear(format!("{s}o_proj"), h, o_out);
            t.put_as(format!("{s}core_attention.attn_sink"), &[heads], Dtype::F32);
            let cp = format!("{s}core_attention.compressor.");
            t.linear(format!("{cp}linear_wkv"), kv_latent, h);
            t.linear(format!("{cp}linear_wgate"), kv_latent, h);
            t.put_as(format!("{cp}ape"), &[pool, kv_latent], Dtype::F32);
            t.put(format!("{cp}norm.weight"), &[kv_latent]);
        }
        if l < 1 {
            t.linear(format!("{n}mlp.gate_proj"), dense_inter, h);
            t.linear(format!("{n}mlp.up_proj"), dense_inter, h);
            t.linear(format!("{n}mlp.down_proj"), h, dense_inter);
            continue;
        }
        let m = format!("{n}block_sparse_moe.");
        t.put(format!("{m}gate.weight"), &[experts, h]);
        t.put(format!("{m}gate.weight_1"), &[experts, h]);
        t.put_as(
            format!("{m}gate.routed_scaling_factor_param"),
            &[experts],
            Dtype::F32,
        );
        t.put_as(
            format!("{m}e_score_correction_bias"),
            &[experts],
            Dtype::F32,
        );
        t.linear(format!("{m}fc1_latent_proj"), moe_latent, h);
        t.put(format!("{m}latent_norm.weight"), &[moe_latent]);
        t.linear(format!("{m}fc2_latent_proj"), h, moe_latent);
        for e in 0..experts {
            t.linear(format!("{m}experts.{e}.w1"), moe_inter, moe_latent);
            t.linear(format!("{m}experts.{e}.w3"), moe_inter, moe_latent);
            t.linear(format!("{m}experts.{e}.w2"), moe_latent, moe_inter);
        }
        t.linear(format!("{m}shared_experts.w1"), shared_inter, h);
        t.linear(format!("{m}shared_experts.w3"), shared_inter, h);
        t.linear(format!("{m}shared_experts.w2"), h, shared_inter);
    }
    reads_whole(
        "ernie5.poem",
        &["experts=16", "layers=8", "size=flash"],
        &t.release(),
    );
}

#[test]
fn minicpm5_reads_its_release_whole() {
    // MiniCPM-5 15B-A2.5B cut to two layers, the first dense, each of its
    // 160 experts' legs apart.
    let (vocab, h, q, kv, hd, dense_inter, experts, inter) =
        (130_560, 2048, 32, 2, 128, 8192, 160, 512);
    let mut t = Tensors::new("");
    t.put("model.embed_tokens.weight", &[vocab, h]);
    t.put("model.norm.weight", &[h]);
    t.linear("lm_head", vocab, h);
    for l in 0..2 {
        let n = format!("model.layers.{l}.");
        t.put(format!("{n}input_layernorm.weight"), &[h]);
        t.put(format!("{n}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{n}self_attn.q_proj"), 2 * q * hd, h);
        t.linear(format!("{n}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{n}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{n}self_attn.o_proj"), h, q * hd);
        if l == 0 {
            t.linear(format!("{n}mlp.gate_proj"), dense_inter, h);
            t.linear(format!("{n}mlp.up_proj"), dense_inter, h);
            t.linear(format!("{n}mlp.down_proj"), h, dense_inter);
            continue;
        }
        t.linear(format!("{n}mlp.gate"), experts, h);
        t.put_as(
            format!("{n}mlp.gate.e_score_correction_bias"),
            &[experts],
            Dtype::F32,
        );
        for e in 0..experts {
            let x = format!("{n}mlp.experts.{e}.");
            t.linear(format!("{x}gate_proj"), inter, h);
            t.linear(format!("{x}up_proj"), inter, h);
            t.linear(format!("{x}down_proj"), h, inter);
        }
        t.linear(format!("{n}mlp.shared_experts.gate_proj"), inter, h);
        t.linear(format!("{n}mlp.shared_experts.up_proj"), inter, h);
        t.linear(format!("{n}mlp.shared_experts.down_proj"), h, inter);
    }
    reads_whole(
        "minicpm5.poem",
        &["size=15b_a2p5b", "layers=2"],
        &t.release(),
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

#[test]
fn llama3_reads_its_release_whole() {
    // Llama 3.2 1B cut to two layers, its head the table.
    let release = llama_trunk(2, 128_256, 2048, 32, 8, 64, 8192, false).release();
    reads_whole("llama3.poem", &["size=1b", "layers=2"], &release);
}

#[test]
fn llama4_reads_its_release_whole() {
    // Llama 4 Maverick cut to four layers and eight experts, as released:
    // multimodal, every second layer routed over its experts stacked (gate
    // and up fused, `[experts, hidden, 2 * inter]`), beside its ViT.
    let (vocab, h, q, kv, hd, inter, moe_inter, shared, experts) =
        (202_048, 5120, 40, 8, 128, 16384, 8192, 8192, 8);
    let (depth, th, ti, side, adapter) = (34, 1408, 5632, 336, 4096);
    let p = "language_model.model.";
    let mut t = Tensors::new("");
    t.put(format!("{p}embed_tokens.weight"), &[vocab, h]);
    t.put(format!("{p}norm.weight"), &[h]);
    t.linear("language_model.lm_head", vocab, h);
    for l in 0..4 {
        let n = format!("{p}layers.{l}.");
        t.put(format!("{n}input_layernorm.weight"), &[h]);
        t.put(format!("{n}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{n}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{n}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{n}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{n}self_attn.o_proj"), h, q * hd);
        let f = format!("{n}feed_forward.");
        if (l + 1) % 2 != 0 {
            t.linear(format!("{f}gate_proj"), inter, h);
            t.linear(format!("{f}up_proj"), inter, h);
            t.linear(format!("{f}down_proj"), h, inter);
            continue;
        }
        t.linear(format!("{f}router"), experts, h);
        t.linear(format!("{f}shared_expert.gate_proj"), shared, h);
        t.linear(format!("{f}shared_expert.up_proj"), shared, h);
        t.linear(format!("{f}shared_expert.down_proj"), h, shared);
        t.put(
            format!("{f}experts.gate_up_proj"),
            &[experts, h, 2 * moe_inter],
        );
        t.put(format!("{f}experts.down_proj"), &[experts, moe_inter, h]);
    }
    let v = "vision_model.";
    t.linear(format!("{v}patch_embedding.linear"), th, 3 * 14 * 14);
    let grid = side / 14;
    t.put(
        format!("{v}positional_embedding_vlm"),
        &[grid * grid + 1, th],
    );
    t.norm(format!("{v}layernorm_pre"), th);
    t.norm(format!("{v}layernorm_post"), th);
    t.linear(format!("{v}vision_adapter.mlp.fc1"), adapter, 4 * th);
    t.linear(format!("{v}vision_adapter.mlp.fc2"), adapter, adapter);
    t.linear("multi_modal_projector.linear_1", h, adapter);
    for l in 0..depth {
        let n = format!("{v}model.layers.{l}.");
        for leaf in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.biased(format!("{n}self_attn.{leaf}"), th, th);
        }
        t.biased(format!("{n}mlp.fc1"), ti, th);
        t.biased(format!("{n}mlp.fc2"), th, ti);
        t.norm(format!("{n}input_layernorm"), th);
        t.norm(format!("{n}post_attention_layernorm"), th);
    }
    reads_whole(
        "llama4.poem",
        &["experts=8", "layers=4", "size=maverick"],
        &t.release(),
    );
}
