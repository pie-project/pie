//! DeepSeek-V4-Flash imported with `--weights bf16`: its release stores each
//! routed expert MXFP4, e2m1 pairs a byte (`I8`) beside one e8m0 exponent a
//! 1x32 block of each row (`.scale`). Each routed bank must land as its
//! codes times two to its block's exponent less 127, its experts' legs
//! stacked. Checked at narrow widths ([`NARROW`]) on its first layer, every
//! value of the routed down bank; the rest of the fixture is bf16, as no
//! other weight here is read through the banks' reader.

use crate::release_values::{
    Held, Scratch, bf16, bytes, e2m1, e8m0, imported_of, plane, seed, seed_any, seed_exponents,
    write_sparse,
};

/// DeepSeek-V4-Flash's first layer at narrow widths, sixteen experts: a
/// size the test adds to the family's `SIZES`.
const NARROW: &str = r#"
SIZES["narrow"] = sized(
    "DeepSeek-V4",
    SIZES,
    "v4_flash",
    layers = 1,
    vocab = 1024,
    hidden = 256,
    heads = 4,
    q_lora = 256,
    o_groups = 2,
    o_lora = 256,
    experts = 16,
    draft_experts = 16,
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
const EXPERTS: u64 = 16;
const TOP_K: u64 = 6;
const INTER: u64 = 256;
const SHARED_INTER: u64 = 256;

/// The header of DeepSeek-V4-Flash's first layer (hash-routed, no pool) at
/// [`NARROW`]'s widths, its routed experts MXFP4 as released and the rest
/// bf16.
fn release() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str| t.push((name, shape, dtype));
    let (h, sh) = (HIDDEN, STREAMS * HIDDEN);
    let width = 2 * STREAMS + STREAMS * STREAMS;
    put("embed.weight".into(), vec![VOCAB, h], "BF16");
    put("head.weight".into(), vec![VOCAB, h], "BF16");
    put("norm.weight".into(), vec![h], "BF16");
    put("hc_head_base".into(), vec![STREAMS], "F32");
    put("hc_head_fn".into(), vec![STREAMS, sh], "F32");
    put("hc_head_scale".into(), vec![1], "F32");
    let n = |leaf: &str| format!("layers.0.{leaf}");
    for tag in ["attn", "ffn"] {
        put(n(&format!("hc_{tag}_scale")), vec![3], "F32");
        put(n(&format!("hc_{tag}_base")), vec![width], "F32");
        put(n(&format!("hc_{tag}_fn")), vec![width, sh], "F32");
    }
    put(n("attn_norm.weight"), vec![h], "BF16");
    put(n("ffn_norm.weight"), vec![h], "BF16");
    let (q_w, o_out) = (HEADS * HEAD_DIM, O_GROUPS * O_LORA);
    put(n("attn.wq_a.weight"), vec![Q_LORA, h], "BF16");
    put(n("attn.q_norm.weight"), vec![Q_LORA], "BF16");
    put(n("attn.wq_b.weight"), vec![q_w, Q_LORA], "BF16");
    put(n("attn.wkv.weight"), vec![KV_LATENT, h], "BF16");
    put(n("attn.kv_norm.weight"), vec![KV_LATENT], "BF16");
    put(n("attn.wo_a.weight"), vec![o_out, q_w / O_GROUPS], "BF16");
    put(n("attn.wo_b.weight"), vec![h, o_out], "BF16");
    put(n("attn.attn_sink"), vec![HEADS], "BF16");
    put(n("ffn.gate.weight"), vec![EXPERTS, h], "BF16");
    put(n("ffn.gate.tid2eid"), vec![VOCAB, TOP_K], "I64");
    for e in 0..EXPERTS {
        for (leg, rows, cols) in [("w1", INTER, h), ("w3", INTER, h), ("w2", h, INTER)] {
            put(
                n(&format!("ffn.experts.{e}.{leg}.weight")),
                vec![rows, cols / 2],
                "I8",
            );
            put(
                n(&format!("ffn.experts.{e}.{leg}.scale")),
                vec![rows, cols / 32],
                "F8_E8M0",
            );
        }
    }
    for (leg, rows, cols) in [
        ("w1", SHARED_INTER, h),
        ("w3", SHARED_INTER, h),
        ("w2", h, SHARED_INTER),
    ] {
        put(
            n(&format!("ffn.shared_experts.{leg}.weight")),
            vec![rows, cols],
            "BF16",
        );
    }
    t
}

#[test]
fn deepseek4_s_mxfp4_experts_at_bf16_widen_each_block_by_its_exponent() {
    let dir = Scratch::new("deepseek4-mxfp4-at-bf16");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let legs: Vec<(String, String)> = (0..EXPERTS)
        .map(|e| {
            let stem = format!("layers.0.ffn.experts.{e}.w2");
            (format!("{stem}.weight"), format!("{stem}.scale"))
        })
        .collect();
    for (leg, scale) in &legs {
        seed_any(&file, leg);
        seed_exponents(&file, scale);
    }
    let program = crate::programs::sized("deepseek4.poem", NARROW, "deepseek4(size=narrow)");
    let sink = imported_of(program, poem::Dtype::Bf16, &dir.0, &["layers.0.mlp.down"]);
    let got = plane(&sink, "layers.0.mlp.down");
    let mut i = 0;
    for (leg, scale) in &legs {
        let (pairs, exps) = (bytes(&file, leg), bytes(&file, scale));
        for (j, &pair) in pairs.iter().enumerate() {
            // The low nibble the first code, the high one the next.
            for (half, code) in [pair & 0xf, pair >> 4].into_iter().enumerate() {
                let k = 2 * j + half;
                let want = e2m1(code) * e8m0(exps[k / 32]);
                let have = bf16(got, i);
                assert!(
                    have == want,
                    "layers.0.mlp.down ({leg} [{k}]): {have} for {want}"
                );
                i += 1;
            }
        }
    }
    assert_eq!(got.len(), 2 * i);
}

/// The same release cut to half its experts (`experts=8`): its hash table
/// names experts up to 15, so each id must land folded modulo 8, never an
/// expert the cut dropped.
#[test]
fn deepseek4_s_hash_table_folds_onto_a_cut_bank() {
    const KEPT: u64 = EXPERTS / 2;
    let dir = Scratch::new("deepseek4-hash-cut");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let table = "layers.0.ffn.gate.tid2eid";
    // Little-endian i64 ids 0..EXPERTS, one a row slot.
    seed(&file, table, |i| {
        if i % 8 == 0 { (i / 8 % 16) as u8 } else { 0 }
    });
    let program = crate::programs::sized(
        "deepseek4.poem",
        NARROW,
        &format!("deepseek4(size=narrow, experts={KEPT})"),
    );
    let sink = imported_of(
        program,
        poem::Dtype::Bf16,
        &dir.0,
        &["layers.0.mlp.tid2eid"],
    );
    let got = plane(&sink, "layers.0.mlp.tid2eid");
    assert_eq!(got.len() as u64, VOCAB * TOP_K * 8);
    for (k, id) in got.chunks(8).enumerate() {
        let id = i64::from_le_bytes(id.try_into().unwrap());
        assert_eq!(id, (k % 16) as i64 % KEPT as i64, "id {k}");
    }
}
