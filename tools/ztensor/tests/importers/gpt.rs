//! The quantized-expert families: gpt-oss's MXFP4 banks and Inkling 2's
//! NVFP4 experts, each read whole from a release named as its published
//! release names its tensors.

use crate::common::{Dtype, Tensors, reads_whole, reads_whole_without};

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
    reads_whole_without(
        "inkling2.poem",
        &["experts=16", "layers=12", "size=mini"],
        &t.release(),
        &["vision"],
    );
}
