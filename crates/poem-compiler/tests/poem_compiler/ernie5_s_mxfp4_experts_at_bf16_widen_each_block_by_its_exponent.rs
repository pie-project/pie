//! ERNIE-5.5-Flash imported with `--weights bf16`: its release stores each
//! routed expert MXFP4, e2m1 pairs a byte (`I8`) beside one e8m0 exponent a
//! 1x32 block of each row (`.weight_scale_inv`). Each routed bank must land
//! as its codes times two to its block's exponent less 127, its experts'
//! legs stacked. Checked at narrow widths ([`NARROW`]) on its first two
//! layers (the dense one, the first routed one) and sixteen of its experts,
//! every value of the routed down bank; the rest of the fixture is bf16, as
//! no other weight here is read through the banks' reader.

use crate::release_values::{
    Held, Scratch, bf16, bytes, e2m1, e8m0, imported_of, plane, seed_any, seed_exponents,
    write_sparse,
};

/// ERNIE-5.5-Flash's first two layers at narrow widths, sixteen experts: a
/// size the test adds to the family's `SIZES`.
const NARROW: &str = r#"
SIZES["narrow"] = sized(
    "ERNIE-5.5 Flash",
    SIZES,
    "flash",
    layers = 2,
    vocab = 1024,
    hidden = 256,
    heads = 4,
    q_lora = 256,
    o_groups = 2,
    o_lora = 256,
    dense_inter = 512,
    experts = 16,
    moe_latent = 256,
    moe_inter = 256,
    shared_inter = 256,
)
"#;

const VOCAB: u64 = 1024;
const HIDDEN: u64 = 256;
const STREAMS: u64 = 4;
const HEADS: u64 = 4;
const HEAD_DIM: u64 = 512;
const Q_LORA: u64 = 256;
const KV_LATENT: u64 = 512;
const O_GROUPS: u64 = 2;
const O_LORA: u64 = 256;
const POOL: u64 = 128;
const DENSE_INTER: u64 = 512;
const EXPERTS: u64 = 16;
const LATENT: u64 = 256;
const INTER: u64 = 256;
const SHARED_INTER: u64 = 256;

/// The header of ERNIE-5.5-Flash's first two layers and sixteen of its
/// experts at [`NARROW`]'s widths, its routed experts MXFP4 as released and
/// the rest bf16.
fn release() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str| t.push((name, shape, dtype));
    let h = HIDDEN;
    let mix = STREAMS * (STREAMS + 2);
    put("model.embed_tokens.weight".into(), vec![VOCAB, h], "BF16");
    put("model.norm.weight".into(), vec![h], "BF16");
    put("lm_head.weight".into(), vec![VOCAB, h], "BF16");
    put("model.lm_head.multimax_ranges".into(), vec![4], "BF16");
    put("model.lm_head.multimax_ts".into(), vec![4], "BF16");
    put(
        "model.mhc_contract.hc_head_base".into(),
        vec![STREAMS],
        "F32",
    );
    put(
        "model.mhc_contract.hc_head_fn".into(),
        vec![STREAMS * h, STREAMS],
        "F32",
    );
    put("model.mhc_contract.hc_head_scale".into(), vec![1], "F32");
    for l in 0..2 {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for hc in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
            put(n(&format!("{hc}.bias")), vec![mix], "F32");
            put(
                n(&format!("{hc}.mapping_proj.weight")),
                vec![STREAMS * h, mix],
                "F32",
            );
            for a in ["alpha_pre", "alpha_post", "alpha_res"] {
                put(n(&format!("{hc}.{a}")), vec![1], "F32");
            }
        }
        put(n("input_layernorm.weight"), vec![h], "BF16");
        put(n("post_attention_layernorm.weight"), vec![h], "BF16");
        let s = |leaf: &str| n(&format!("self_attn.{leaf}"));
        put(s("vha_postmix_U"), vec![HEADS, 16], "BF16");
        put(s("vha_postmix_V"), vec![HEADS, 16], "BF16");
        let (q_w, o_out) = (HEADS * HEAD_DIM, O_GROUPS * O_LORA);
        put(s("linear_q_down_proj.weight"), vec![Q_LORA, h], "BF16");
        put(s("q_layernorm.weight"), vec![Q_LORA], "BF16");
        put(s("linear_q_up_proj.weight"), vec![q_w, Q_LORA], "BF16");
        put(s("linear_kv_proj.weight"), vec![KV_LATENT, h], "BF16");
        put(s("kv_layernorm.weight"), vec![KV_LATENT], "BF16");
        put(s("gate_proj.weight"), vec![o_out, Q_LORA], "BF16");
        put(
            s("linear_o_group_proj"),
            vec![o_out, q_w / O_GROUPS],
            "BF16",
        );
        put(s("o_proj.weight"), vec![h, o_out], "BF16");
        put(s("core_attention.attn_sink"), vec![HEADS], "F32");
        let cp = |leaf: &str| s(&format!("core_attention.compressor.{leaf}"));
        put(cp("linear_wkv.weight"), vec![KV_LATENT, h], "BF16");
        put(cp("linear_wgate.weight"), vec![KV_LATENT, h], "BF16");
        put(cp("ape"), vec![POOL, KV_LATENT], "F32");
        put(cp("norm.weight"), vec![KV_LATENT], "BF16");
        if l == 0 {
            put(n("mlp.gate_proj.weight"), vec![DENSE_INTER, h], "BF16");
            put(n("mlp.up_proj.weight"), vec![DENSE_INTER, h], "BF16");
            put(n("mlp.down_proj.weight"), vec![h, DENSE_INTER], "BF16");
            continue;
        }
        let m = |leaf: &str| n(&format!("block_sparse_moe.{leaf}"));
        put(m("gate.weight"), vec![EXPERTS, h], "BF16");
        put(m("gate.weight_1"), vec![EXPERTS, h], "BF16");
        put(m("gate.routed_scaling_factor_param"), vec![EXPERTS], "F32");
        put(m("e_score_correction_bias"), vec![EXPERTS], "F32");
        put(m("fc1_latent_proj.weight"), vec![LATENT, h], "BF16");
        put(m("latent_norm.weight"), vec![LATENT], "BF16");
        put(m("fc2_latent_proj.weight"), vec![h, LATENT], "BF16");
        for e in 0..EXPERTS {
            for (leg, rows, cols) in [
                ("w1", INTER, LATENT),
                ("w3", INTER, LATENT),
                ("w2", LATENT, INTER),
            ] {
                let name = m(&format!("experts.{e}.{leg}.weight"));
                put(
                    format!("{name}_scale_inv"),
                    vec![rows, cols / 32],
                    "F8_E8M0",
                );
                put(name, vec![rows, cols / 2], "I8");
            }
        }
        put(m("shared_experts.w1.weight"), vec![SHARED_INTER, h], "BF16");
        put(m("shared_experts.w3.weight"), vec![SHARED_INTER, h], "BF16");
        put(m("shared_experts.w2.weight"), vec![h, SHARED_INTER], "BF16");
    }
    t
}

#[test]
fn ernie5_s_mxfp4_experts_at_bf16_widen_each_block_by_its_exponent() {
    let dir = Scratch::new("ernie5-mxfp4-at-bf16");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let legs: Vec<String> = (0..EXPERTS)
        .map(|e| format!("model.layers.1.block_sparse_moe.experts.{e}.w2.weight"))
        .collect();
    for leg in &legs {
        seed_any(&file, leg);
        seed_exponents(&file, &format!("{leg}_scale_inv"));
    }
    let program = crate::programs::sized("ernie5.poem", NARROW, "ernie5(size=narrow)");
    let sink = imported_of(program, poem::Dtype::Bf16, &dir.0, &["layers.1.mlp.down"]);
    let got = plane(&sink, "layers.1.mlp.down");
    let mut i = 0;
    for leg in &legs {
        let (pairs, exps) = (bytes(&file, leg), bytes(&file, &format!("{leg}_scale_inv")));
        for (j, &pair) in pairs.iter().enumerate() {
            // The low nibble the first code, the high one the next.
            for (half, code) in [pair & 0xf, pair >> 4].into_iter().enumerate() {
                let k = 2 * j + half;
                let want = e2m1(code) * e8m0(exps[k / 32]);
                let have = bf16(got, i);
                assert!(
                    have == want,
                    "layers.1.mlp.down ({leg} [{k}]): {have} for {want}"
                );
                i += 1;
            }
        }
    }
    assert_eq!(got.len(), 2 * i);
}
