//! MiniMax-M3-MXFP8 imported with `--weights bf16`: it stores every
//! projection, MLP and routed expert e4m3 beside one byte exponent a 1x32
//! block of each row (`.weight_scale_inv`). Each must land as its codes
//! times two to its block's exponent less 127, a routed bank its experts'
//! legs stacked. Checked on the miniature's first four layers (three dense,
//! one routed): every value of a projection, a dense MLP's, a shared
//! expert's and a routed bank's down projections.

use crate::release_values::{
    Held, Scratch, bf16, bytes, e4m3, e8m0, imported, plane, seed_e4m3, seed_exponents,
    write_sparse,
};

const VOCAB: u64 = 200_064;
const HIDDEN: u64 = 6144;
const Q: u64 = 64 * 128;
const KV: u64 = 4 * 128;
const HEAD_DIM: u64 = 128;
const DENSE_LAYERS: u64 = 3;
const DENSE_INTER: u64 = 12288;
const EXPERTS: u64 = 8;
const INTER: u64 = 3072;
const SHARED_INTER: u64 = 3072;
const INDEX_HEADS: u64 = 4;
const INDEX_HEAD_DIM: u64 = 128;

/// `name` stored MXFP8: e4m3 codes beside a byte exponent a 1x32 block.
fn mx(t: &mut Vec<Held>, name: String, shape: Vec<u64>) {
    t.push((
        format!("{name}_scale_inv"),
        vec![shape[0], shape[1] / 32],
        "U8",
    ));
    t.push((name, shape, "F8_E4M3"));
}

/// The header of MiniMax-M3-MXFP8's first four layers, eight experts wide.
fn release() -> Vec<Held> {
    let p = "language_model.model.";
    let mut t: Vec<Held> = Vec::new();
    let h = HIDDEN;
    t.push((format!("{p}embed_tokens.weight"), vec![VOCAB, h], "BF16"));
    t.push((format!("{p}norm.weight"), vec![h], "BF16"));
    t.push((
        "language_model.lm_head.weight".into(),
        vec![VOCAB, h],
        "BF16",
    ));
    for l in 0..=DENSE_LAYERS {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        t.push((n("input_layernorm.weight"), vec![h], "BF16"));
        t.push((n("post_attention_layernorm.weight"), vec![h], "BF16"));
        mx(&mut t, n("self_attn.q_proj.weight"), vec![Q, h]);
        mx(&mut t, n("self_attn.k_proj.weight"), vec![KV, h]);
        mx(&mut t, n("self_attn.v_proj.weight"), vec![KV, h]);
        mx(&mut t, n("self_attn.o_proj.weight"), vec![h, Q]);
        t.push((n("self_attn.q_norm.weight"), vec![HEAD_DIM], "BF16"));
        t.push((n("self_attn.k_norm.weight"), vec![HEAD_DIM], "BF16"));
        let mlp = |t: &mut Vec<Held>, at: String, inter: u64| {
            mx(t, format!("{at}.gate_proj.weight"), vec![inter, h]);
            mx(t, format!("{at}.up_proj.weight"), vec![inter, h]);
            mx(t, format!("{at}.down_proj.weight"), vec![h, inter]);
        };
        if l < DENSE_LAYERS {
            mlp(&mut t, n("mlp"), DENSE_INTER);
            continue;
        }
        // M3 ranks keys from its first routed layer.
        mx(
            &mut t,
            n("self_attn.index_q_proj.weight"),
            vec![INDEX_HEADS * INDEX_HEAD_DIM, h],
        );
        mx(
            &mut t,
            n("self_attn.index_k_proj.weight"),
            vec![INDEX_HEAD_DIM, h],
        );
        t.push((
            n("self_attn.index_q_norm.weight"),
            vec![INDEX_HEAD_DIM],
            "BF16",
        ));
        t.push((
            n("self_attn.index_k_norm.weight"),
            vec![INDEX_HEAD_DIM],
            "BF16",
        ));
        t.push((n("block_sparse_moe.gate.weight"), vec![EXPERTS, h], "BF16"));
        t.push((
            n("block_sparse_moe.e_score_correction_bias"),
            vec![EXPERTS],
            "F32",
        ));
        mlp(&mut t, n("block_sparse_moe.shared_experts"), SHARED_INTER);
        for e in 0..EXPERTS {
            let x = |leg: &str| n(&format!("block_sparse_moe.experts.{e}.{leg}.weight"));
            mx(&mut t, x("w1"), vec![INTER, h]);
            mx(&mut t, x("w3"), vec![INTER, h]);
            mx(&mut t, x("w2"), vec![h, INTER]);
        }
    }
    t
}

#[test]
fn minimax_m3_s_mxfp8_release_at_bf16_widens_each_block_by_its_exponent() {
    let dir = Scratch::new("minimax-m3-mxfp8-at-bf16");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let at = |l: u64, leaf: &str| format!("language_model.model.layers.{l}.{leaf}");
    let expert = |e: u64, leg: &str| {
        at(
            DENSE_LAYERS,
            &format!("block_sparse_moe.experts.{e}.{leg}.weight"),
        )
    };
    let checked: Vec<(Vec<String>, String)> = vec![
        (
            vec![at(0, "self_attn.o_proj.weight")],
            "layers.0.attn.o_proj".into(),
        ),
        (
            vec![at(1, "mlp.down_proj.weight")],
            "layers.1.dense.down".into(),
        ),
        (
            vec![at(
                DENSE_LAYERS,
                "block_sparse_moe.shared_experts.down_proj.weight",
            )],
            format!("layers.{DENSE_LAYERS}.mlp.shared.down"),
        ),
        (
            (0..EXPERTS).map(|e| expert(e, "w2")).collect(),
            format!("layers.{DENSE_LAYERS}.mlp.down"),
        ),
    ];
    for (legs, _) in &checked {
        for leg in legs {
            seed_e4m3(&file, leg);
            seed_exponents(&file, &format!("{leg}_scale_inv"));
        }
    }
    for (legs, weight) in checked {
        // One plane an import, so no two are held at once.
        let sink = imported(
            "minimax_m3(experts=8,layers=6,size=m3)",
            poem::Dtype::Bf16,
            4,
            &dir.0,
            &[&weight],
        );
        let got = plane(&sink, &weight);
        let mut i = 0;
        for leg in &legs {
            let (codes, exps) = (bytes(&file, leg), bytes(&file, &format!("{leg}_scale_inv")));
            for (k, &code) in codes.iter().enumerate() {
                let want = e4m3(code) * e8m0(exps[k / 32]);
                let have = bf16(got, i);
                assert!(have == want, "{weight} ({leg} [{k}]): {have} for {want}");
                i += 1;
            }
        }
        assert_eq!(got.len(), 2 * i, "{weight}");
    }
}
