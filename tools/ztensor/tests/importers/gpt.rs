//! The hybrid, MoE and Muse families: each read whole from a release of its
//! smallest size (a miniature where its release is larger), named as its
//! published release names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

#[test]
fn lfm3_reads_a_release_whole() {
    let h = 2048;
    let mut t = Tensors::new("model.");
    t.linear("embed_tokens", 128_000, h);
    t.put("embedding_norm.weight", &[h]);
    // Conv, conv, full attention: `layers = 3`.
    for l in 0..3 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        for norm in [
            "operator_norm",
            "post_operator_norm",
            "ffn_norm",
            "post_ffn_norm",
        ] {
            t.put(n(&format!("{norm}.weight")), &[h]);
        }
        t.linear(n("feed_forward.w1"), 7680, h);
        t.linear(n("feed_forward.w3"), 7680, h);
        t.linear(n("feed_forward.w2"), h, 7680);
        if l < 2 {
            t.linear(n("conv.in_proj"), 3 * h, h);
            t.put(n("conv.conv.weight"), &[h, 1, 7]);
            t.linear(n("conv.out_proj"), h, h);
        } else {
            t.linear(n("self_attn.q_proj"), h, h);
            t.linear(n("self_attn.k_proj"), 512, h);
            t.linear(n("self_attn.v_proj"), 512, h);
            t.linear(n("self_attn.gate_proj"), 16, h);
            t.linear(n("self_attn.o_proj"), h, h);
            t.put(n("self_attn.q_norm.weight"), &[128]);
            t.put(n("self_attn.k_norm.weight"), &[128]);
        }
    }
    reads_whole("lfm3.poem", &["size=1p7b", "layers=3"], &t.release());
}

#[test]
fn lfm2_moe_reads_a_release_whole() {
    let (h, experts) = (2048, 4);
    let mut t = Tensors::new("model.");
    t.linear("embed_tokens", 65_536, h);
    t.put("embedding_norm.weight", &[h]);
    // Two dense conv layers, then an attention layer's routed experts.
    for l in 0..3 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        t.put(n("operator_norm.weight"), &[h]);
        t.put(n("ffn_norm.weight"), &[h]);
        if l < 2 {
            t.linear(n("conv.in_proj"), 3 * h, h);
            t.put(n("conv.conv.weight"), &[h, 1, 3]);
            t.linear(n("conv.out_proj"), h, h);
            t.linear(n("feed_forward.w1"), 7168, h);
            t.linear(n("feed_forward.w3"), 7168, h);
            t.linear(n("feed_forward.w2"), h, 7168);
            continue;
        }
        t.linear(n("self_attn.q_proj"), h, h);
        t.linear(n("self_attn.k_proj"), 512, h);
        t.linear(n("self_attn.v_proj"), 512, h);
        t.linear(n("self_attn.out_proj"), h, h);
        t.put(n("self_attn.q_layernorm.weight"), &[64]);
        t.put(n("self_attn.k_layernorm.weight"), &[64]);
        t.linear(n("feed_forward.gate"), experts, h);
        t.put_as(n("feed_forward.expert_bias"), &[experts], Dtype::F32);
        for e in 0..experts {
            t.linear(n(&format!("feed_forward.experts.{e}.w1")), 1792, h);
            t.linear(n(&format!("feed_forward.experts.{e}.w3")), 1792, h);
            t.linear(n(&format!("feed_forward.experts.{e}.w2")), h, 1792);
        }
    }
    reads_whole(
        "lfm2_moe.poem",
        &["size=8b_a1b", "layers=3", "experts=4"],
        &t.release(),
    );
}

#[test]
fn gpt_oss_reads_a_release_whole() {
    let (h, inter, experts, vocab) = (2880, 2880, 4, 201_088);
    let mut t = Tensors::new("model.");
    t.linear("embed_tokens", vocab, h);
    t.put("norm.weight", &[h]);
    t.under("");
    t.linear("lm_head", vocab, h);
    t.under("model.");
    // Transformers' MXFP4 banks, gate and up rows interleaved.
    for l in 0..2 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        t.put(n("input_layernorm.weight"), &[h]);
        t.put(n("post_attention_layernorm.weight"), &[h]);
        t.biased(n("self_attn.q_proj"), 4096, h);
        t.biased(n("self_attn.k_proj"), 512, h);
        t.biased(n("self_attn.v_proj"), 512, h);
        t.biased(n("self_attn.o_proj"), h, 4096);
        t.put(n("self_attn.sinks"), &[64]);
        t.biased(n("mlp.router"), experts, h);
        let bank = |leg: &str| n(&format!("mlp.experts.{leg}"));
        t.put_as(
            bank("gate_up_proj_blocks"),
            &[experts, 2 * inter, h / 32, 16],
            Dtype::U8,
        );
        t.put_as(
            bank("gate_up_proj_scales"),
            &[experts, 2 * inter, h / 32],
            Dtype::U8,
        );
        t.put(bank("gate_up_proj_bias"), &[experts, 2 * inter]);
        t.put_as(
            bank("down_proj_blocks"),
            &[experts, h, inter / 32, 16],
            Dtype::U8,
        );
        t.put_as(
            bank("down_proj_scales"),
            &[experts, h, inter / 32],
            Dtype::U8,
        );
        t.put(bank("down_proj_bias"), &[experts, h]);
    }
    reads_whole(
        "gpt_oss.poem",
        &["size=20b", "layers=2", "experts=4"],
        &t.release(),
    );
}

#[test]
fn nemotron_h_reads_a_release_whole() {
    let (h, experts, inner, groups_state) = (2688, 4, 64 * 64, 2 * 8 * 128);
    let mut t = Tensors::new("backbone.");
    t.linear("embeddings", 131_072, h);
    t.put("norm_f.weight", &[h]);
    t.under("");
    t.linear("lm_head", 131_072, h);
    t.under("backbone.");
    // Nano's first six layers: Mamba-2, experts, Mamba-2, experts, Mamba-2,
    // attention.
    for (l, kind) in "MEMEM*".chars().enumerate() {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        let m = |leaf: &str| n(&format!("mixer.{leaf}"));
        t.put(n("norm.weight"), &[h]);
        match kind {
            'M' => {
                let conv = inner + groups_state;
                t.linear(m("in_proj"), 2 * inner + groups_state + 64, h);
                t.conv1d(m("conv1d"), conv, 1, 4, true);
                t.put_as(m("A_log"), &[64], Dtype::F32);
                t.put(m("dt_bias"), &[64]);
                t.put_as(m("D"), &[64], Dtype::F32);
                t.put(m("norm.weight"), &[inner]);
                t.linear(m("out_proj"), h, inner);
            }
            '*' => {
                t.linear(m("q_proj"), 32 * 128, h);
                t.linear(m("k_proj"), 2 * 128, h);
                t.linear(m("v_proj"), 2 * 128, h);
                t.linear(m("o_proj"), h, 32 * 128);
            }
            _ => {
                t.linear(m("gate"), experts, h);
                t.put_as(m("gate.e_score_correction_bias"), &[experts], Dtype::F32);
                for e in 0..experts {
                    t.linear(m(&format!("experts.{e}.up_proj")), 1856, h);
                    t.linear(m(&format!("experts.{e}.down_proj")), h, 1856);
                }
                t.linear(m("shared_experts.up_proj"), 3712, h);
                t.linear(m("shared_experts.down_proj"), h, 3712);
            }
        }
    }
    reads_whole(
        "nemotron_h.poem",
        &["size=nano", "layers=6", "experts=4"],
        &t.release(),
    );
}

#[test]
fn inkling_reads_a_release_whole() {
    let (h, heads, kv_heads, dense_inter, experts, inter) = (4096, 32, 8, 16_384, 4, 2048);
    let mut t = Tensors::new("model.llm.");
    t.linear("embed", 201_024, h);
    t.put("embed_norm.weight", &[h]);
    t.put("norm.weight", &[h]);
    t.linear("unembed", 201_024, h);
    // Two dense layers, then routed experts beside two sinks.
    for l in 0..3 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        let (q, kv) = (heads * 128, kv_heads * 128);
        t.put(n("attn_norm.weight"), &[h]);
        t.put(n("mlp_norm.weight"), &[h]);
        t.linear(n("attn.wq_du"), q, h);
        t.linear(n("attn.wk_dv"), kv, h);
        t.linear(n("attn.wv_dv"), kv, h);
        t.linear(n("attn.wr_du"), heads * 16, h);
        t.linear(n("attn.wo_ud"), h, q);
        t.put(n("attn.q_norm.weight"), &[128]);
        t.put(n("attn.k_norm.weight"), &[128]);
        t.put(n("attn.rel_logits_proj.proj"), &[16, 512]);
        t.conv1d(n("attn.k_sconv"), kv, 1, 4, false);
        t.conv1d(n("attn.v_sconv"), kv, 1, 4, false);
        t.conv1d(n("attn_sconv"), h, 1, 4, false);
        t.conv1d(n("mlp_sconv"), h, 1, 4, false);
        if l < 2 {
            t.linear(n("mlp.w13_dn"), 2 * dense_inter, h);
            t.linear(n("mlp.w2_md"), h, dense_inter);
            t.put(n("mlp.global_scale"), &[1]);
            continue;
        }
        t.linear(n("mlp.gate"), experts + 2, h);
        t.put_as(n("mlp.gate.bias"), &[experts], Dtype::F32);
        t.put_as(n("mlp.gate.global_scale"), &[1], Dtype::F32);
        t.put(n("mlp.experts.w13_weight"), &[experts, 2 * inter, h]);
        t.put(n("mlp.experts.w2_weight"), &[experts, h, inter]);
        t.put(
            n("mlp.shared_experts.shared_w13_weight"),
            &[2, 2 * inter, h],
        );
        t.put(n("mlp.shared_experts.shared_w2_weight"), &[2, h, inter]);
    }
    reads_whole(
        "inkling.poem",
        &["size=small", "layers=3", "experts=4"],
        &t.release(),
    );
}

#[test]
fn inkling2_reads_a_release_whole() {
    // Inkling 2 Mini's twelve-layer miniature: every layer's experts NVFP4,
    // the loop layers 6 to 11, a full layer every sixth.
    let (h, experts, inter) = (2304, 128, 1152);
    let full = |l: usize| (l + 1).is_multiple_of(6);
    let mut t = Tensors::new("model.llm.");
    t.linear("embed", 201_024, h);
    t.linear("unembed", 201_024, h);
    t.put("embed_norm.weight", &[h]);
    t.put("norm.weight", &[h]);
    t.put_as("attn_res.output_query", &[h], Dtype::F32);
    t.put_as("middle_cycle_cross_pass_queries", &[24, h], Dtype::F32);
    t.put_as("middle_cycle_cross_pass_kv_queries", &[24, h], Dtype::F32);
    for l in 0..12 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        if l > 0 {
            let shape: &[usize] = if full(l) { &[3, h] } else { &[h] };
            t.put_as(
                format!("attn_res.attn_queries.{}", l - 1),
                shape,
                Dtype::F32,
            );
        }
        t.put_as(format!("attn_res.mlp_queries.{l}"), &[h], Dtype::F32);
        t.linear(n("attn.attn_sink_proj"), 24, h);
        t.linear(n("attn.gate_attn"), 3072, h);
        t.put(n("attn.q_l2_clip.scale"), &[24, 128]);
        t.put(n("attn.rel_l2_clip.scale"), &[24, 16]);
        t.put(n("attn.rel_logits_proj.proj"), &[16, 1024]);
        t.linear(n("attn.wq_du"), 3072, h);
        t.linear(n("attn.wk_dv"), 1024, h);
        t.linear(n("attn.wv_dv"), 1024, h);
        t.linear(n("attn.wr_du"), 384, h);
        t.linear(n("attn.wo_ud"), h, 3072);
        t.conv1d(n("attn_sconv"), h, 1, 4, false);
        t.conv1d(n("mlp_sconv"), h, 1, 4, false);
        t.put(n("mlp_norm.weight"), &[h]);
        t.linear(n("mlp.gate"), experts, h);
        t.put_as(n("mlp.gate.bias"), &[experts], Dtype::F32);
        if full(l) {
            for kv in ["k", "v"] {
                t.put(n(&format!("attn.{kv}_sconv.static_w")), &[4, 1024]);
                t.put(n(&format!("attn.{kv}_sconv.weight_proj")), &[32, h]);
            }
            for x in ["q", "k", "v"] {
                t.put(n(&format!("{x}_input_norm.weight")), &[h]);
            }
        } else {
            t.conv1d(n("attn.k_sconv"), 1024, 1, 4, false);
            t.conv1d(n("attn.v_sconv"), 1024, 1, 4, false);
            t.put(n("attn_norm.weight"), &[h]);
        }
        if l >= 6 {
            for g in ["attn", "k", "v", "mlp"] {
                t.put(n(&format!("controllers.{g}.down_weight")), &[64, 2 * h]);
                t.put(n(&format!("controllers.{g}.forget_weight")), &[h, 64]);
                t.put(n(&format!("controllers.{g}.gain_weight")), &[h, 64]);
            }
        }
        for (stem, rows, cols) in [("w13", 2 * inter, h), ("w2", h, inter)] {
            let e = |leaf: &str| n(&format!("mlp.experts.{stem}_weight{leaf}"));
            t.put_as(e(""), &[experts, rows, cols / 2], Dtype::U8);
            t.put_as(e("_scale"), &[experts, rows, cols / 16], Dtype::F8E4M3);
            t.put_as(e("_amax"), &[experts], Dtype::F32);
            t.put_as(e("_outer_scale_denominator"), &[1], Dtype::F32);
        }
    }
    reads_whole(
        "inkling2.poem",
        &["experts=16", "layers=12", "size=mini"],
        &t.release(),
    );
}

#[test]
fn muse_spark_reads_a_release_whole() {
    let (h, q, kv, pooled, inter, experts, vocab) =
        (8192, 128 * 64, 16 * 64, 4096, 4096, 4, 202_048);
    let mut t = Tensors::new("model.language_model.");
    t.linear("embed_tokens", vocab, h);
    t.put("norm.weight", &[h]);
    t.under("");
    t.linear("lm_head", vocab, h);
    t.under("model.language_model.");
    // Transformers' layout: each layer's experts one stacked bank a leg.
    for l in 0..2 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        t.put(n("input_layernorm.weight"), &[h]);
        t.linear(n("self_attn.q_proj"), q, h);
        t.linear(n("self_attn.k_proj"), kv, h);
        t.linear(n("self_attn.v_proj"), kv, h);
        t.linear(n("self_attn.gate_proj"), q, h);
        t.linear(n("self_attn.o_proj"), h, q);
        t.put(n("post_attention_residual_gate.gate"), &[h]);
        t.put(n("pre_feedforward_layernorm.weight"), &[h]);
        t.put(n("post_feedforward_layernorm.weight"), &[h]);
        t.put(n("post_feedforward_residual_gate.gate"), &[h]);
        t.linear(n("mlp.gate"), experts, h);
        t.put_as(
            n("mlp.gate.e_score_correction_bias"),
            &[experts],
            Dtype::F32,
        );
        t.linear(n("mlp.pre_expert_proj"), pooled, h);
        t.put(n("mlp.pre_expert_norm.weight"), &[pooled]);
        t.put(n("mlp.experts.post_expert_norm.weight"), &[pooled]);
        t.linear(n("mlp.post_expert_proj"), h, pooled);
        t.put(n("mlp.experts.gate_up_proj"), &[experts, 2 * inter, pooled]);
        t.put(n("mlp.experts.down_proj"), &[experts, pooled, inter]);
    }
    reads_whole(
        "muse_spark.poem",
        &["size=open", "layers=2", "experts=4"],
        &t.release(),
    );
}

#[test]
fn muse_glimmer_reads_a_release_whole() {
    let (h, q, kv, inter, vocab) = (6656, 32 * 128, 2 * 128, 19_968, 202_048);
    let mut t = Tensors::new("model.language_model.");
    t.linear("embed_tokens", vocab, h);
    t.put("norm.weight", &[h]);
    t.under("");
    t.linear("lm_head", vocab, h);
    t.under("model.language_model.");
    for l in 0..2 {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            t.put(n(&format!("{norm}.weight")), &[h]);
        }
        t.linear(n("self_attn.q_proj"), q, h);
        t.linear(n("self_attn.k_proj"), kv, h);
        t.linear(n("self_attn.v_proj"), kv, h);
        t.linear(n("self_attn.gate_proj"), q, h);
        t.linear(n("self_attn.o_proj"), h, q);
        t.linear(n("mlp.gate_proj"), inter, h);
        t.linear(n("mlp.up_proj"), inter, h);
        t.linear(n("mlp.down_proj"), h, inter);
    }
    reads_whole("muse_glimmer.poem", &["size=30b", "layers=2"], &t.release());
}
