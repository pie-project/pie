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

/// Inkling 2 Mini's twelve-layer miniature: every layer's experts NVFP4,
/// the loop layers 6 to 11, a full layer every sixth.
fn inkling2_mini() -> Tensors {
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
    t
}

#[test]
fn inkling2_reads_a_release_whole() {
    reads_whole_without(
        "inkling2.poem",
        &["experts=16", "layers=12", "size=mini"],
        &inkling2_mini().release(),
        &["vision"],
    );
}

/// mlx_lm's renaming of [`inkling2_mini`]: its embedding in 4-bit affine
/// codes, each bank's codes as words beside its scales and one gain an
/// expert, and one table of the loop's message queries.
fn renamed_by_mlx(released: Tensors) -> Tensors {
    let mut t = Tensors::new("model.language_model.");
    let (trunk, vocab, h) = ("model.llm.", 201_024, 2304);
    t.put_as("embed_tokens.weight", &[vocab, h / 8], Dtype::U32);
    t.put("embed_tokens.scales", &[vocab, h / 64]);
    t.put("embed_tokens.biases", &[vocab, h / 64]);
    t.put_as("message_input.query", &[6, 4, h], Dtype::F32);
    let mut head = Vec::new();
    for (name, shape, dtype) in released.held {
        let leaf = name.strip_prefix(trunk).expect("one of the trunk");
        let query = |stem: &str| Some(leaf.strip_prefix(stem)?.parse::<usize>().expect("a layer"));
        if leaf == "embed.weight" || leaf.starts_with("middle_cycle_") {
            continue;
        } else if leaf == "unembed.weight" {
            head.push(("lm_head.weight".to_string(), shape, dtype));
        } else if leaf == "attn_res.output_query" {
            t.put_as("final_input.query", &shape, dtype);
        } else if let Some(l) = query("attn_res.attn_queries.") {
            t.put_as(
                format!("layers.{}.attention_input.query", l + 1),
                &shape,
                dtype,
            );
        } else if let Some(l) = query("attn_res.mlp_queries.") {
            t.put_as(format!("layers.{l}.mlp_input.query"), &shape, dtype);
        } else if let Some((at, bank)) = leaf.split_once("mlp.experts.") {
            let (stem, leg) = bank.split_once("_weight").expect("a bank's leg");
            let to = match stem {
                "w13" => "gate_up_proj",
                _ => "down_proj",
            };
            let stem = format!("{at}mlp.experts.{to}");
            match leg {
                "" => {
                    let words = [shape[0], shape[1], shape[2] / 4];
                    t.put_as(format!("{stem}.weight"), &words, Dtype::U32);
                }
                "_scale" => t.put_as(format!("{stem}.scales"), &shape, Dtype::U8),
                "_amax" => t.put_as(format!("{stem}.global_scale"), &shape, dtype),
                _ => {}
            }
        } else {
            let mut to = leaf.to_string();
            for (native, renamed) in [
                ("q_input_norm.", "q_input_layernorm."),
                ("k_input_norm.", "k_input_layernorm."),
                ("v_input_norm.", "v_input_layernorm."),
                (".attn_norm.", ".input_layernorm."),
                (".mlp_norm.", ".post_attention_layernorm."),
                (".attn_sconv.", ".post_attention_convolution.conv1d."),
                (".mlp_sconv.", ".post_mlp_convolution.conv1d."),
                ("controllers.attn.", "q_message_gate."),
                ("controllers.k.", "k_message_gate."),
                ("controllers.v.", "v_message_gate."),
                ("controllers.mlp.", "mlp_message_gate."),
                ("down_weight", "down_proj.weight"),
                ("forget_weight", "forget_gate_proj.weight"),
                ("gain_weight", "message_gate_proj.weight"),
                ("mlp.gate.bias", "mlp.gate.e_score_correction_bias"),
                (".attn.", ".self_attn."),
                ("wq_du", "q_proj"),
                ("wk_dv", "k_proj"),
                ("wv_dv", "v_proj"),
                ("wr_du", "r_proj"),
                ("wo_ud", "o_proj"),
                ("gate_attn", "gate_proj"),
                ("attn_sink_proj", "sink_proj"),
                ("k_sconv.weight", "k_sconv.conv1d.weight"),
                ("v_sconv.weight", "v_sconv.conv1d.weight"),
                ("conv1d.weight_proj", "weight_proj.weight"),
                ("static_w", "static_weight"),
            ] {
                to = to.replace(native, renamed);
            }
            t.put_as(to, &shape, dtype);
        }
    }
    t.held.extend(head);
    t
}

/// A bank asked for `packed` lands in the codes both releases store it in,
/// with no precision asked: the makers' names, and mlx_lm's.
#[test]
fn inkling2_keeps_its_experts_packed() {
    for (released, form) in [
        (inkling2_mini(), "the makers'"),
        (renamed_by_mlx(inkling2_mini()), "mlx_lm's"),
    ] {
        let release = released.release();
        let args = ["experts=16", "layers=12", "packed=true", "size=mini"];
        let program = crate::common::program("inkling2.poem", &args);
        let source = checkpoint::file::snapshot::open(release.path()).expect("it opens");
        let stored = (program.stored_precisions(&source))
            .unwrap_or_else(|why| panic!("{form} names: {why:#}"));
        for bank in ["gate_up", "down"] {
            let at = stored.get(&format!("layers.0.mlp.{bank}")).map(|p| p.dtype);
            assert_eq!(at, Some(poem::Dtype::Nvfp4), "{form} names: `{bank}`");
        }
        reads_whole_without("inkling2.poem", &args, &release, &["vision"]);
    }
}
