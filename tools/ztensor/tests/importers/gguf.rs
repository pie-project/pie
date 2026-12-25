//! llama.cpp's GGUFs of the text families one table reads
//! (`importers/lib/gguf.poem`), each read whole.

use crate::common::{gguf, reads_whole};

/// A decoder of `layers` layers, `hidden` wide over `vocab` ids, each holding
/// `block`'s leaves of its number.
fn decoder(
    layers: usize,
    (vocab, hidden): (u64, u64),
    ends: &[&str],
    block: impl Fn(usize) -> Vec<(&'static str, Vec<u64>)>,
) -> Vec<(String, Vec<u64>)> {
    let mut held = vec![("token_embd.weight".to_string(), vec![vocab, hidden])];
    held.extend(ends.iter().map(|name| {
        let shape = if *name == "output.weight" {
            vec![vocab, hidden]
        } else {
            vec![hidden]
        };
        (name.to_string(), shape)
    }));
    for l in 0..layers {
        let leaves = block(l).into_iter();
        held.extend(leaves.map(|(leaf, shape)| (format!("blk.{l}.{leaf}"), shape)));
    }
    held
}

/// An attention's projections of `hidden`, its query's rows and its key's.
fn projections(hidden: u64, q: u64, kv: u64) -> Vec<(&'static str, Vec<u64>)> {
    vec![
        ("attn_norm.weight", vec![hidden]),
        ("attn_q.weight", vec![q, hidden]),
        ("attn_k.weight", vec![kv, hidden]),
        ("attn_v.weight", vec![kv, hidden]),
        ("attn_output.weight", vec![hidden, q]),
        ("ffn_norm.weight", vec![hidden]),
    ]
}

/// A gated MLP's legs of `hidden`, `inter` wide.
fn legs(hidden: u64, inter: u64) -> Vec<(&'static str, Vec<u64>)> {
    vec![
        ("ffn_gate.weight", vec![inter, hidden]),
        ("ffn_up.weight", vec![inter, hidden]),
        ("ffn_down.weight", vec![hidden, inter]),
    ]
}

/// The same of `experts` experts, under a router.
fn experts(hidden: u64, inter: u64, experts: u64) -> Vec<(&'static str, Vec<u64>)> {
    vec![
        ("ffn_gate_inp.weight", vec![experts, hidden]),
        ("ffn_gate_exps.weight", vec![experts, inter, hidden]),
        ("ffn_up_exps.weight", vec![experts, inter, hidden]),
        ("ffn_down_exps.weight", vec![experts, hidden, inter]),
    ]
}

fn normed(head: u64) -> Vec<(&'static str, Vec<u64>)> {
    vec![
        ("attn_q_norm.weight", vec![head]),
        ("attn_k_norm.weight", vec![head]),
    ]
}

#[test]
fn a_decoder_s_gguf_is_read_whole() {
    let llama = decoder(
        2,
        (32768, 4096),
        &["output_norm.weight", "output.weight"],
        |_| [projections(4096, 4096, 1024), legs(4096, 14336)].concat(),
    );
    let args = ["layers=2", "size=mistral_7b_v0p3"];
    reads_whole("llama.poem", &args, &gguf("llama", &llama));

    let qwen3 = decoder(2, (151_936, 1024), &["output_norm.weight"], |_| {
        [projections(1024, 2048, 1024), normed(128), legs(1024, 3072)].concat()
    });
    reads_whole(
        "qwen3.poem",
        &["layers=2", "size=0p6b"],
        &gguf("qwen3", &qwen3),
    );

    let gemma3 = decoder(2, (262_144, 1152), &["output_norm.weight"], |_| {
        let around = [
            ("post_attention_norm.weight", vec![1152]),
            ("post_ffw_norm.weight", vec![1152]),
        ];
        [
            projections(1152, 1024, 256),
            normed(256),
            legs(1152, 6912),
            around.to_vec(),
        ]
        .concat()
    });
    reads_whole(
        "gemma3.poem",
        &["layers=2", "size=1b"],
        &gguf("gemma3", &gemma3),
    );

    let ends = ["output_norm.weight", "output.weight"];
    let routed = decoder(2, (151_936, 2048), &ends, |_| {
        [
            projections(2048, 4096, 512),
            normed(128),
            experts(2048, 768, 128),
        ]
        .concat()
    });
    reads_whole(
        "qwen3_moe.poem",
        &["layers=2", "size=30b_a3b"],
        &gguf("qwen3moe", &routed),
    );

    let lfm2 = |dense: usize| {
        move |l: usize| {
            let mut leaves = projections(2048, 2048, 512);
            if l == 2 {
                leaves.extend(normed(64));
            } else {
                leaves.retain(|(leaf, _)| leaf.ends_with("norm.weight"));
                leaves.extend([
                    ("shortconv.in_proj.weight", vec![6144, 2048]),
                    ("shortconv.conv.weight", vec![2048, 3]),
                    ("shortconv.out_proj.weight", vec![2048, 2048]),
                ]);
            }
            if l < dense {
                leaves.extend(legs(2048, if dense == 2 { 7168 } else { 8192 }));
            } else {
                leaves.extend(experts(2048, 1792, 32));
                leaves.push(("exp_probs_b.bias", vec![32]));
            }
            leaves
        }
    };
    let ends = ["token_embd_norm.weight"];
    let sparse = decoder(3, (65536, 2048), &ends, lfm2(2));
    reads_whole(
        "lfm2_moe.poem",
        &["layers=3", "size=8b_a1b"],
        &gguf("lfm2moe", &sparse),
    );
    let dense = decoder(3, (65536, 2048), &ends, lfm2(3));
    reads_whole(
        "lfm2_moe.poem",
        &["layers=3", "size=1p2b"],
        &gguf("lfm2", &dense),
    );
}
