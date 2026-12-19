//! Hy4-preview-FP8 imported with `--weights bf16`: modelopt's MXFP8 stores
//! each projection and expert e4m3 beside one byte exponent a 1x32 block of
//! each row (`.weight_scale`, or `_scale` beside a stacked bank), which the
//! importer's own read of the codes leaves behind. Each weight must land as
//! its codes times two to its block's exponent less 127, a row gather taking
//! each row's exponents with it. Checked on the miniature's first two layers
//! (the dense one, the first routed one), every value of a projection, a
//! gathered projection, `kv_b_proj`, the dense MLP's, a shared expert's and
//! a routed bank given values.

use crate::release_values::{
    Held, Scratch, bf16, bytes, e4m3, e8m0, imported, plane, seed_e4m3, seed_exponents, stored,
    write_sparse,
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
const EXPERTS: u64 = 16;
const MOE_INTER: u64 = 2048;
const SHARED_INTER: u64 = 2048;

/// The header of Hy4-preview-FP8's first two layers at the miniature's
/// widths: name, shape, dtype.
fn release() -> Vec<Held> {
    let mut t = Vec::new();
    let h = HIDDEN;
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str, mx: bool| {
        if mx {
            let mut scales = shape.clone();
            *scales.last_mut().unwrap() /= 32;
            t.push((format!("{name}_scale"), scales, "U8"));
            t.push((name, shape, "F8_E4M3"));
        } else {
            t.push((name, shape, dtype));
        }
    };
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
    for l in 0..2 {
        let at = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for hc in ["hc_attn_layer", "hc_mlp_layer"] {
            put(
                at(&format!("{hc}.hc_pre.hc_fn")),
                vec![2 * STREAMS, STREAMS * h],
                "F32",
                false,
            );
            put(at(&format!("{hc}.hc_pre.hc_scale")), vec![2], "F32", false);
            put(
                at(&format!("{hc}.hc_pre.hc_base")),
                vec![2 * STREAMS],
                "F32",
                false,
            );
        }
        put(at("input_layernorm.weight"), vec![h], "BF16", false);
        put(
            at("post_attention_layernorm.weight"),
            vec![h],
            "BF16",
            false,
        );
        let s = |leaf: &str| at(&format!("self_attn.{leaf}"));
        put(s("q_a_proj.weight"), vec![Q_LORA, h], "", true);
        put(s("q_a_layernorm.weight"), vec![Q_LORA], "BF16", false);
        put(
            s("q_b_proj.weight"),
            vec![HEADS * (QK_NOPE + QK_ROPE), Q_LORA],
            "",
            true,
        );
        put(
            s("kv_a_proj_with_mqa.weight"),
            vec![KV_LORA + QK_ROPE, h],
            "",
            true,
        );
        put(s("kv_a_layernorm.weight"), vec![KV_LORA], "BF16", false);
        put(
            s("kv_b_proj.weight"),
            vec![HEADS * (QK_NOPE + V_HEAD), KV_LORA],
            "",
            true,
        );
        put(
            s("linear_gate.weight"),
            vec![HEADS * V_HEAD, h],
            "BF16",
            false,
        );
        put(s("o_proj.weight"), vec![h, HEADS * V_HEAD], "", true);
        put(s("learnable_sink_param"), vec![HEADS], "F32", false);
        // Both layers rank keys.
        put(
            s("indexer.wq_b.weight"),
            vec![INDEX_HEADS * INDEX_HEAD, Q_LORA],
            "",
            true,
        );
        put(s("indexer.wk.weight"), vec![INDEX_HEAD, h], "", true);
        put(
            s("indexer.weights_proj.weight"),
            vec![INDEX_HEADS, h],
            "BF16",
            false,
        );
        put(s("indexer.k_norm.weight"), vec![INDEX_HEAD], "BF16", false);
        put(s("indexer.k_norm.bias"), vec![INDEX_HEAD], "BF16", false);
        if l == 0 {
            put(at("mlp.gate_proj.weight"), vec![DENSE_INTER, h], "", true);
            put(at("mlp.up_proj.weight"), vec![DENSE_INTER, h], "", true);
            put(at("mlp.down_proj.weight"), vec![h, DENSE_INTER], "", true);
        } else {
            put(at("mlp.gate.weight"), vec![EXPERTS, h], "BF16", false);
            put(
                at("mlp.gate.e_score_correction_bias"),
                vec![EXPERTS],
                "F32",
                false,
            );
            put(
                at("mlp.experts.gate_up_proj"),
                vec![EXPERTS, 2 * MOE_INTER, h],
                "",
                true,
            );
            put(
                at("mlp.experts.down_proj"),
                vec![EXPERTS, h, MOE_INTER],
                "",
                true,
            );
            for (leg, shape) in [
                ("gate", vec![SHARED_INTER, h]),
                ("up", vec![SHARED_INTER, h]),
                ("down", vec![h, SHARED_INTER]),
            ] {
                put(
                    at(&format!("mlp.shared_experts.{leg}_proj.weight")),
                    shape,
                    "",
                    true,
                );
            }
        }
    }
    t
}

#[test]
fn hunyuan4_s_fp8_release_at_bf16_widens_each_block_by_its_exponent() {
    let dir = Scratch::new("hy4-fp8-at-bf16");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let seeded = [
        (
            "model.layers.0.self_attn.q_a_proj.weight",
            None,
            "attn.q_a_proj",
        ),
        (
            "model.layers.0.self_attn.kv_b_proj.weight",
            None,
            "attn.kv_b_proj",
        ),
        (
            "model.layers.0.self_attn.q_b_proj.weight",
            Some(q_b_rows()),
            "attn.q_b_proj",
        ),
        ("model.layers.0.mlp.down_proj.weight", None, "mlp.down"),
        (
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            None,
            "mlp.shared.down",
        ),
        ("model.layers.1.mlp.experts.down_proj", None, "mlp.down"),
    ];
    for (name, _, _) in &seeded {
        seed_e4m3(&file, name);
        seed_exponents(&file, &format!("{name}_scale"));
    }
    for (name, rows, weight) in seeded {
        let layer = &name["model.layers.".len()..][..1];
        let at = format!("layers.{layer}.{weight}");
        // One plane an import, so no two are held at once.
        let sink = imported(
            "hunyuan4(experts=16,size=preview).poem",
            poem::Dtype::Bf16,
            2,
            &dir.0,
            &[&at],
        );
        let got = plane(&sink, &at);
        let (shape, codes, exps) = (
            stored(&file, name),
            bytes(&file, name),
            bytes(&file, &format!("{name}_scale")),
        );
        let cols = usize::try_from(*shape.last().unwrap()).unwrap();
        assert_eq!(got.len(), 2 * codes.len(), "{at}");
        for out in 0..codes.len() / cols {
            let line = rows.as_ref().map_or(out, |r| r[out]);
            for k in 0..cols {
                let want = e4m3(codes[line * cols + k]) * e8m0(exps[(line * cols + k) / 32]);
                let have = bf16(got, out * cols + k);
                assert!(have == want, "{at} [{out}, {k}]: {have} for {want}");
            }
        }
    }
}

/// `q_b_proj`'s rows as the program holds them: each head's rope part's
/// interleaved pairs as halves (`q_b_rows` in hunyuan4.poem).
fn q_b_rows() -> Vec<usize> {
    let (heads, nope, rope) = (64, 192, 64);
    let mut rows = Vec::new();
    for h in 0..heads {
        let base = h * (nope + rope);
        rows.extend(base..base + nope);
        rows.extend((0..rope / 2).map(|i| base + nope + 2 * i));
        rows.extend((0..rope / 2).map(|i| base + nope + 2 * i + 1));
    }
    rows
}
