//! Fish Drama-3's codebook tower as released: each layer's `wqkv` rows
//! every head's query, then every head's gate, key and value, its query's
//! and key's turned channels in adjacent pairs; and a head of its own for
//! each code it reads out, apart from the layer's code table. Imported, the
//! query's and key's turned channels (and their norms') land in halves, the
//! even then the odd, the gate and value as stored; and each head lands as
//! released. Checked byte for byte on a narrow miniature.

use crate::release_values::{Held, Scratch, bytes, imported_of_parts, plane, seed, write_sparse};

/// Drama-3 at narrow widths, one trunk layer and two codebook layers past
/// one shared one: a size the test adds to the family's `SIZES`.
const NARROW: &str = r#"
SIZES["narrow"] = sized(
    "Fish Drama-3",
    SIZES,
    "35b_a3b",
    layers = 1,
    vocab = 512,
    hidden = 256,
    q_heads = 2,
    kv_heads = 1,
    head_dim = 128,
    rotary_dim = 32,
    k_heads = 2,
    v_heads = 2,
    k_dim = 64,
    v_dim = 64,
    experts = 2,
    top_k = 1,
    moe_inter = 128,
    shared_inter = 128,
    audio = struct(codebooks = 10, cb_vocab = 64, shared_layers = 1, mtp_layers = 2, inter = 128),
)
"#;

const VOCAB: u64 = 512;
const HIDDEN: u64 = 256;
const Q_HEADS: u64 = 2;
const KV_HEADS: u64 = 1;
const HEAD_DIM: u64 = 128;
const ROTARY: u64 = 32;
const QKV: u64 = 2 * 2 * 64 + 2 * 64;
const V_W: u64 = 2 * 64;
const EXPERTS: u64 = 2;
const INTER: u64 = 128;
const CB_VOCAB: u64 = 64;
const CODEBOOKS: u64 = 10;
const AUDIO_INTER: u64 = 128;

/// The release's header at [`NARROW`]'s widths, all bf16.
fn release() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| t.push((name, shape, "BF16"));
    let lm = |leaf: &str| format!("model.language_model.{leaf}");
    put(lm("embed_tokens.weight"), vec![VOCAB, HIDDEN]);
    put(lm("norm.weight"), vec![HIDDEN]);
    put("lm_head.weight".into(), vec![VOCAB, HIDDEN]);
    let l = |leaf: &str| lm(&format!("layers.0.{leaf}"));
    put(l("input_layernorm.weight"), vec![HIDDEN]);
    put(l("post_attention_layernorm.weight"), vec![HIDDEN]);
    put(l("linear_attn.in_proj_qkv.weight"), vec![QKV, HIDDEN]);
    put(l("linear_attn.in_proj_z.weight"), vec![V_W, HIDDEN]);
    put(l("linear_attn.in_proj_b.weight"), vec![2, HIDDEN]);
    put(l("linear_attn.in_proj_a.weight"), vec![2, HIDDEN]);
    put(l("linear_attn.conv1d.weight"), vec![QKV, 1, 4]);
    put(l("linear_attn.dt_bias"), vec![2]);
    put(l("linear_attn.A_log"), vec![2]);
    put(l("linear_attn.norm.weight"), vec![64]);
    put(l("linear_attn.out_proj.weight"), vec![HIDDEN, V_W]);
    put(l("mlp.gate.weight"), vec![EXPERTS, HIDDEN]);
    for e in 0..EXPERTS {
        put(
            l(&format!("mlp.experts.{e}.gate_proj.weight")),
            vec![INTER, HIDDEN],
        );
        put(
            l(&format!("mlp.experts.{e}.up_proj.weight")),
            vec![INTER, HIDDEN],
        );
        put(
            l(&format!("mlp.experts.{e}.down_proj.weight")),
            vec![HIDDEN, INTER],
        );
    }
    put(l("mlp.shared_expert.gate_proj.weight"), vec![INTER, HIDDEN]);
    put(l("mlp.shared_expert.up_proj.weight"), vec![INTER, HIDDEN]);
    put(l("mlp.shared_expert.down_proj.weight"), vec![HIDDEN, INTER]);
    put(l("mlp.shared_expert_gate.weight"), vec![1, HIDDEN]);
    put(
        "audio_decoder.codebook_embeddings.weight".into(),
        vec![CODEBOOKS * CB_VOCAB, HIDDEN],
    );
    let tower = [
        ("audio_decoder_mtp_shared.layers.0", "semantic_embedding"),
        ("audio_decoder_mtp.layers.0", "codebook_embedding"),
        ("audio_decoder_mtp.layers.1", "codebook_embedding"),
    ];
    for (stem, table) in tower {
        let at = |leaf: &str| format!("{stem}.{leaf}");
        put(at(&format!("{table}.weight")), vec![CB_VOCAB, HIDDEN]);
        for leaf in ["enorm", "hnorm", "final_layernorm"] {
            put(at(&format!("{leaf}.weight")), vec![HIDDEN]);
        }
        put(at("eh_proj.weight"), vec![HIDDEN, 2 * HIDDEN]);
        let tl = |leaf: &str| at(&format!("transformer_layer.{leaf}"));
        put(tl("attention_norm.weight"), vec![HIDDEN]);
        put(tl("ffn_norm.weight"), vec![HIDDEN]);
        let rows = 2 * Q_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM;
        put(tl("attention.wqkv.weight"), vec![rows, HIDDEN]);
        put(tl("attention.q_norm.weight"), vec![HEAD_DIM]);
        put(tl("attention.k_norm.weight"), vec![HEAD_DIM]);
        put(tl("attention.wo.weight"), vec![HIDDEN, Q_HEADS * HEAD_DIM]);
        put(tl("feed_forward.w1.weight"), vec![AUDIO_INTER, HIDDEN]);
        put(tl("feed_forward.w3.weight"), vec![AUDIO_INTER, HIDDEN]);
        put(tl("feed_forward.w2.weight"), vec![HIDDEN, AUDIO_INTER]);
    }
    for k in 0..2 {
        put(
            format!("audio_decoder_mtp.heads.{k}.weight"),
            vec![CB_VOCAB, HIDDEN],
        );
    }
    t
}

/// A head's channels in the order the program turns them: its first
/// `ROTARY` (the release's adjacent pairs) even then odd, the rest as held.
fn halves() -> Vec<u64> {
    let mut order: Vec<u64> = (0..ROTARY).step_by(2).collect();
    order.extend((1..ROTARY).step_by(2));
    order.extend(ROTARY..HEAD_DIM);
    order
}

/// The rows `order` of the `cols`-wide bf16 tensor `held`, in that order.
fn rows_of(held: &[u8], cols: u64, order: impl IntoIterator<Item = u64>) -> Vec<u8> {
    let row = (2 * cols) as usize;
    (order.into_iter())
        .flat_map(|r| held[r as usize * row..(r as usize + 1) * row].to_vec())
        .collect()
}

#[test]
fn drama3_s_codebook_tower_reads_its_heads_and_turns_in_halves() {
    let dir = Scratch::new("drama3-tower");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let stem = "audio_decoder_mtp.layers.1.transformer_layer.attention";
    let leaves = [
        format!("{stem}.wqkv.weight"),
        format!("{stem}.q_norm.weight"),
        "audio_decoder_mtp.heads.1.weight".to_string(),
    ];
    for (i, name) in leaves.iter().enumerate() {
        seed(&file, name, |b| (b * 7 + 3 * i) as u8);
    }
    let program = crate::programs::sized("fish_drama3.poem", NARROW, "fish_drama3(size=narrow)");
    let planes = [
        "audio_dec.mtp.1.wqkv",
        "audio_dec.mtp.1.q_norm.w",
        "audio_dec.heads.1",
    ];
    let sink = imported_of_parts(program, poem::Dtype::Bf16, &["audio"], &dir.0, &planes);

    let q_w = Q_HEADS * HEAD_DIM;
    let kv_w = KV_HEADS * HEAD_DIM;
    let turned = |heads: u64, base: u64| {
        (0..heads).flat_map(move |h| halves().into_iter().map(move |c| base + h * HEAD_DIM + c))
    };
    let order: Vec<u64> = (turned(Q_HEADS, 0))
        .chain(q_w..2 * q_w)
        .chain(turned(KV_HEADS, 2 * q_w))
        .chain(2 * q_w + kv_w..2 * q_w + 2 * kv_w)
        .collect();
    assert_eq!(
        plane(&sink, planes[0]),
        rows_of(&bytes(&file, &leaves[0]), HIDDEN, order),
        "the tower's wqkv turns its query and key in halves, gate and value as stored"
    );
    assert_eq!(
        plane(&sink, planes[1]),
        rows_of(&bytes(&file, &leaves[1]), 1, halves()),
        "the query's norm follows its channels"
    );
    assert_eq!(
        plane(&sink, planes[2]),
        bytes(&file, &leaves[2]),
        "each code's head is its own"
    );
}
