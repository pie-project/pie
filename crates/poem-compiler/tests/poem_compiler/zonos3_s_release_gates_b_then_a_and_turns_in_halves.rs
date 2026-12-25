//! ZONOS3 as released: each attention layer turns its queries' and keys'
//! channels in adjacent pairs, and each GDN layer's input projections are
//! its `qkv`, `z`, `a` and `b`, in that order. Imported, the query's and
//! key's channels land in halves (each head's even, then its odd), and the
//! GDN's projections land as one, its gates `b` ahead of `a`. Checked byte
//! for byte on a narrow miniature.

use crate::release_values::{Held, Scratch, bytes, imported_of, plane, seed, write_sparse};

/// ZONOS3 at narrow widths: a GDN layer, then an attention one: a size the
/// test adds to the family's `SIZES`.
const NARROW: &str = r#"
SIZES["narrow"] = sized(
    "ZONOS3",
    SIZES,
    "mini",
    layers = 2,
    vocab = 512,
    hidden = 256,
    attn_every = 2,
    q_heads = 2,
    kv_heads = 1,
    head_dim = 32,
    gdn_heads = 2,
    gdn_v_heads = 2,
    gdn_dim = 32,
    dense_inter = 128,
    experts = 2,
    top_k = 1,
    moe_latent = 64,
    moe_inter = 64,
    out_vocab = 80,
    audio = struct(n_codebooks = 10, audio_vocab = 8, speaker_dim = 16, cond_buckets = [3, 3, 3]),
)
"#;

const TEXT: u64 = 512;
const HIDDEN: u64 = 256;
const Q_HEADS: u64 = 2;
const KV_HEADS: u64 = 1;
const HEAD_DIM: u64 = 32;
const GDN_HEADS: u64 = 2;
const INNER: u64 = 2 * 32;
const OUT: u64 = 80;

/// The release's header at [`NARROW`]'s widths, all bf16 but the router's
/// balancing biases.
fn release() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| t.push((name, shape, "BF16"));
    let m = |leaf: &str| format!("model.{leaf}");
    put(m("embed_tokens.weight"), vec![TEXT + 1 + 9, HIDDEN]);
    put(
        m("embed_audio_tokens.embed_audio_tokens.weight"),
        vec![OUT, HIDDEN],
    );
    put(m("depth_queries"), vec![5, HIDDEN]);
    put(m("norm.weight"), vec![HIDDEN]);
    put("lm_head.weight".into(), vec![OUT, HIDDEN]);
    put(m("speaker_proj.weight"), vec![HIDDEN, 16]);
    put(m("speaker_proj.bias"), vec![HIDDEN]);
    for l in 0..2 {
        let n = |leaf: &str| m(&format!("layers.{l}.{leaf}"));
        put(n("input_layernorm.weight"), vec![HIDDEN]);
        put(n("post_attention_layernorm.weight"), vec![HIDDEN]);
    }
    let g = |leaf: &str| m(&format!("layers.0.{leaf}"));
    put(g("linear_attn.in_proj_qkv.weight"), vec![3 * INNER, HIDDEN]);
    put(g("linear_attn.in_proj_z.weight"), vec![INNER, HIDDEN]);
    put(g("linear_attn.in_proj_a.weight"), vec![GDN_HEADS, HIDDEN]);
    put(g("linear_attn.in_proj_b.weight"), vec![GDN_HEADS, HIDDEN]);
    put(g("linear_attn.conv1d.weight"), vec![3 * INNER, 1, 4]);
    put(g("linear_attn.dt_bias"), vec![GDN_HEADS]);
    put(g("linear_attn.A_log"), vec![GDN_HEADS]);
    put(g("linear_attn.norm.weight"), vec![32]);
    put(g("linear_attn.out_proj.weight"), vec![HIDDEN, INNER]);
    put(g("mlp.gate_proj.weight"), vec![128, HIDDEN]);
    put(g("mlp.up_proj.weight"), vec![128, HIDDEN]);
    put(g("mlp.down_proj.weight"), vec![HIDDEN, 128]);
    let a = |leaf: &str| m(&format!("layers.1.{leaf}"));
    put(
        a("self_attn.q_proj.weight"),
        vec![Q_HEADS * HEAD_DIM, HIDDEN],
    );
    put(
        a("self_attn.k_proj.weight"),
        vec![KV_HEADS * HEAD_DIM, HIDDEN],
    );
    put(
        a("self_attn.v_proj.weight"),
        vec![KV_HEADS * HEAD_DIM, HIDDEN],
    );
    put(a("self_attn.temperature"), vec![Q_HEADS]);
    put(a("self_attn.g_proj.weight"), vec![Q_HEADS, HIDDEN]);
    put(
        a("self_attn.o_proj.weight"),
        vec![HIDDEN, Q_HEADS * HEAD_DIM],
    );
    put(a("mlp.gate.norm.weight"), vec![HIDDEN]);
    put(a("mlp.gate.weight"), vec![2, HIDDEN]);
    put(a("mlp.fc1_latent_proj.weight"), vec![64, HIDDEN]);
    put(a("mlp.fc2_latent_proj.weight"), vec![HIDDEN, 64]);
    put(a("mlp.experts.gate_up_proj"), vec![2, 128, 64]);
    put(a("mlp.experts.down_proj"), vec![2, 64, 64]);
    t.push((a("mlp.gate.balancing_biases"), vec![2], "F32"));
    t
}

/// The rows of `heads` heads of [`HEAD_DIM`] channels, each head's even
/// channels, then its odd.
fn halves(heads: u64) -> Vec<u64> {
    let order = (0..HEAD_DIM).step_by(2).chain((1..HEAD_DIM).step_by(2));
    let order: Vec<u64> = order.collect();
    (0..heads)
        .flat_map(|h| order.iter().map(move |c| h * HEAD_DIM + c))
        .collect()
}

/// The rows `order` of the [`HIDDEN`]-wide bf16 tensor `held`, in that order.
fn rows_of(held: &[u8], order: impl IntoIterator<Item = u64>) -> Vec<u8> {
    let row = (2 * HIDDEN) as usize;
    (order.into_iter())
        .flat_map(|r| held[r as usize * row..(r as usize + 1) * row].to_vec())
        .collect()
}

#[test]
fn zonos3_s_release_gates_b_then_a_and_turns_in_halves() {
    let dir = Scratch::new("zonos3-release");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let at = |l: u64, leaf: &str| format!("model.layers.{l}.{leaf}");
    let legs =
        ["qkv", "z", "a", "b"].map(|leg| at(0, &format!("linear_attn.in_proj_{leg}.weight")));
    let q = at(1, "self_attn.q_proj.weight");
    let k = at(1, "self_attn.k_proj.weight");
    for (i, name) in legs.iter().chain([&q, &k]).enumerate() {
        seed(&file, name, |b| (b * 7 + 31 * i) as u8);
    }
    let program = crate::programs::sized("zonos3.poem", NARROW, "zonos3(size=narrow)");
    let planes = [
        "layers.0.mixer.gdn_in",
        "layers.1.mixer.q_proj",
        "layers.1.mixer.k_proj",
    ];
    let sink = imported_of(program, poem::Dtype::Bf16, &dir.0, &planes);

    let [qkv, z, a, b] = legs.map(|leg| bytes(&file, &leg));
    assert_eq!(
        plane(&sink, planes[0]),
        [qkv, z, b, a].concat(),
        "the GDN's projections land as one, its gates b ahead of a"
    );
    assert_eq!(
        plane(&sink, planes[1]),
        rows_of(&bytes(&file, &q), halves(Q_HEADS)),
        "each query head's channels land in halves"
    );
    assert_eq!(
        plane(&sink, planes[2]),
        rows_of(&bytes(&file, &k), halves(KV_HEADS)),
        "each key head's channels land in halves"
    );
}
