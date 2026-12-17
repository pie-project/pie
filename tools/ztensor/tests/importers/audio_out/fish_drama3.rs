//! Fish Drama-3: Transformers' `model.language_model.` trunk (a GDN layer
//! three of four, a gated attention the fourth, experts expert by expert)
//! and the audio decoder under `audio_decoder*`, its values zero.

use crate::common::{Release, Tensors, reads_whole};

/// The size `35b_a3b`'s dimensions, as `models/fish_drama3.poem` states
/// them, cut to the first `LAYERS` layers and `EXPERTS` experts.
const LAYERS: usize = 4;
const VOCAB: usize = 252_288;
const HIDDEN: usize = 2048;
const ATTN_EVERY: usize = 4;
const Q_HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const K_HEADS: usize = 16;
const V_HEADS: usize = 32;
const K_DIM: usize = 128;
const V_DIM: usize = 128;
const CONV_KERNEL: usize = 4;
const EXPERTS: usize = 16;
const MOE_INTER: usize = 512;
const SHARED_INTER: usize = 512;
const CODEBOOKS: usize = 10;
const CB_VOCAB: usize = 4096;
const SHARED_LAYERS: usize = 4;
const MTP_LAYERS: usize = 9;
const AUDIO_INTER: usize = 6144;

fn release() -> Release {
    let h = HIDDEN;
    let mut t = Tensors::new("");
    t.put("model.language_model.embed_tokens.weight", &[VOCAB, h]);
    t.put("model.language_model.norm.weight", &[h]);
    t.linear("lm_head", VOCAB, h);
    for l in 0..LAYERS {
        let p = format!("model.language_model.layers.{l}.");
        t.put(format!("{p}input_layernorm.weight"), &[h]);
        t.put(format!("{p}post_attention_layernorm.weight"), &[h]);
        if (l + 1) % ATTN_EVERY == 0 {
            let a = format!("{p}self_attn.");
            t.linear(format!("{a}q_proj"), 2 * Q_HEADS * HEAD_DIM, h);
            t.linear(format!("{a}k_proj"), KV_HEADS * HEAD_DIM, h);
            t.linear(format!("{a}v_proj"), KV_HEADS * HEAD_DIM, h);
            t.linear(format!("{a}o_proj"), h, Q_HEADS * HEAD_DIM);
            t.put(format!("{a}q_norm.weight"), &[HEAD_DIM]);
            t.put(format!("{a}k_norm.weight"), &[HEAD_DIM]);
        } else {
            let g = format!("{p}linear_attn.");
            let (k_w, v_w) = (K_HEADS * K_DIM, V_HEADS * V_DIM);
            let qkv = 2 * k_w + v_w;
            t.linear(format!("{g}in_proj_qkv"), qkv, h);
            t.linear(format!("{g}in_proj_z"), v_w, h);
            t.linear(format!("{g}in_proj_b"), V_HEADS, h);
            t.linear(format!("{g}in_proj_a"), V_HEADS, h);
            t.put(format!("{g}conv1d.weight"), &[qkv, 1, CONV_KERNEL]);
            t.put(format!("{g}dt_bias"), &[V_HEADS]);
            t.put(format!("{g}A_log"), &[V_HEADS]);
            t.put(format!("{g}norm.weight"), &[V_DIM]);
            t.linear(format!("{g}out_proj"), h, v_w);
        }
        let m = format!("{p}mlp.");
        t.linear(format!("{m}gate"), EXPERTS, h);
        for e in 0..EXPERTS {
            t.linear(format!("{m}experts.{e}.gate_proj"), MOE_INTER, h);
            t.linear(format!("{m}experts.{e}.up_proj"), MOE_INTER, h);
            t.linear(format!("{m}experts.{e}.down_proj"), h, MOE_INTER);
        }
        t.linear(format!("{m}shared_expert.gate_proj"), SHARED_INTER, h);
        t.linear(format!("{m}shared_expert.up_proj"), SHARED_INTER, h);
        t.linear(format!("{m}shared_expert.down_proj"), h, SHARED_INTER);
        t.linear(format!("{m}shared_expert_gate"), 1, h);
    }
    t.put(
        "audio_decoder.codebook_embeddings.weight",
        &[CODEBOOKS * CB_VOCAB, h],
    );
    let layers = (0..SHARED_LAYERS)
        .map(|i| {
            (
                format!("audio_decoder_mtp_shared.layers.{i}."),
                "semantic_embedding",
            )
        })
        .chain((0..MTP_LAYERS).map(|i| {
            (
                format!("audio_decoder_mtp.layers.{i}."),
                "codebook_embedding",
            )
        }));
    let hd = HEAD_DIM;
    for (p, emb) in layers {
        let x = format!("{p}transformer_layer.");
        t.put(format!("{p}{emb}.weight"), &[CB_VOCAB, h]);
        t.put(format!("{p}enorm.weight"), &[h]);
        t.put(format!("{p}hnorm.weight"), &[h]);
        t.linear(format!("{p}eh_proj"), h, 2 * h);
        t.put(format!("{x}attention_norm.weight"), &[h]);
        t.linear(
            format!("{x}attention.wqkv"),
            2 * Q_HEADS * hd + 2 * KV_HEADS * hd,
            h,
        );
        t.put(format!("{x}attention.q_norm.weight"), &[hd]);
        t.put(format!("{x}attention.k_norm.weight"), &[hd]);
        t.linear(format!("{x}attention.wo"), h, Q_HEADS * hd);
        t.put(format!("{x}ffn_norm.weight"), &[h]);
        t.linear(format!("{x}feed_forward.w1"), AUDIO_INTER, h);
        t.linear(format!("{x}feed_forward.w2"), h, AUDIO_INTER);
        t.linear(format!("{x}feed_forward.w3"), AUDIO_INTER, h);
        t.put(format!("{p}final_layernorm.weight"), &[h]);
    }
    t.release()
}

#[test]
fn fish_drama3_reads_a_release_whole() {
    reads_whole(
        "fish_drama3.poem",
        &["size=35b_a3b", "layers=4", "experts=16"],
        &release(),
    );
}
