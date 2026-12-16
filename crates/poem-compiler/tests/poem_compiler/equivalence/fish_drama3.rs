//! Fish Drama-3 fixtures: the release (`model.language_model.` as Qwen 3.5's
//! MoE trunk, its experts expert by expert, and `audio_decoder*`) at a
//! size's dimensions, its values zero.

use std::path::Path;

use super::{Held, Layout, Qwen35, qwen35_checkpoint_with};

/// A Fish Drama-3 model's dimensions, as its spec and its entry state them.
pub struct FishDrama3 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub experts: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
    pub codebooks: u64,
    pub cb_vocab: u64,
    pub shared_layers: u64,
    pub mtp_layers: u64,
    pub audio_inter: u64,
}

pub const FISH_DRAMA3: FishDrama3 = FishDrama3 {
    layers: 40,
    vocab: 252_288,
    hidden: 2048,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    experts: 256,
    moe_inter: 512,
    shared_inter: 512,
    codebooks: 10,
    cb_vocab: 4096,
    shared_layers: 4,
    mtp_layers: 9,
    audio_inter: 6144,
};

pub const FISH_DRAMA3_MINI: FishDrama3 = FishDrama3 {
    layers: 4,
    vocab: 32768,
    hidden: 2048,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    experts: 16,
    moe_inter: 512,
    shared_inter: 512,
    codebooks: 10,
    cb_vocab: 4096,
    shared_layers: 1,
    mtp_layers: 2,
    audio_inter: 2048,
};

/// The release, its audio decoder held if `audio`.
pub fn fish_drama3_checkpoint(dir: &Path, c: &FishDrama3, audio: bool) -> ztensor::Source {
    fish_drama3_checkpoint_with(dir, c, audio, |_| {})
}

pub fn fish_drama3_checkpoint_with(
    dir: &Path,
    c: &FishDrama3,
    audio: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let trunk = Qwen35 {
        vocab: c.vocab,
        hidden: c.hidden,
        layers: c.layers,
        attn_every: 4,
        q_heads: c.q_heads,
        kv_heads: c.kv_heads,
        head_dim: c.head_dim,
        k_heads: 16,
        v_heads: 32,
        k_dim: 128,
        v_dim: 128,
        conv_kernel: 4,
        inter: c.moe_inter,
        tied: false,
        vision: None,
        mtp: false,
        eagle: false,
        routed: Some((c.experts, c.shared_inter)),
        dflash: None,
    };
    let h = c.hidden;
    qwen35_checkpoint_with(dir, &trunk, Layout::Hf, |tensors| {
        // The release's experts expert by expert, not Transformers' fused banks.
        tensors.retain(|t| !t.0.contains("mlp.experts."));
        for l in 0..c.layers {
            for e in 0..c.experts {
                let n = |leg: &str| {
                    format!("model.language_model.layers.{l}.mlp.experts.{e}.{leg}.weight")
                };
                tensors.push((n("gate_proj"), vec![c.moe_inter, h], "BF16"));
                tensors.push((n("up_proj"), vec![c.moe_inter, h], "BF16"));
                tensors.push((n("down_proj"), vec![h, c.moe_inter], "BF16"));
            }
        }
        if audio {
            let hd = c.head_dim;
            tensors.push((
                "audio_decoder.codebook_embeddings.weight".to_string(),
                vec![c.codebooks * c.cb_vocab, h],
                "BF16",
            ));
            let layers = (0..c.shared_layers)
                .map(|i| {
                    (
                        format!("audio_decoder_mtp_shared.layers.{i}."),
                        "semantic_embedding",
                    )
                })
                .chain((0..c.mtp_layers).map(|i| {
                    (
                        format!("audio_decoder_mtp.layers.{i}."),
                        "codebook_embedding",
                    )
                }));
            for (p, emb) in layers {
                let t = format!("{p}transformer_layer.");
                for (name, shape) in [
                    (format!("{p}{emb}.weight"), vec![c.cb_vocab, h]),
                    (format!("{p}enorm.weight"), vec![h]),
                    (format!("{p}hnorm.weight"), vec![h]),
                    (format!("{p}eh_proj.weight"), vec![h, 2 * h]),
                    (format!("{t}attention_norm.weight"), vec![h]),
                    (
                        format!("{t}attention.wqkv.weight"),
                        vec![2 * c.q_heads * hd + 2 * c.kv_heads * hd, h],
                    ),
                    (format!("{t}attention.q_norm.weight"), vec![hd]),
                    (format!("{t}attention.k_norm.weight"), vec![hd]),
                    (format!("{t}attention.wo.weight"), vec![h, c.q_heads * hd]),
                    (format!("{t}ffn_norm.weight"), vec![h]),
                    (format!("{t}feed_forward.w1.weight"), vec![c.audio_inter, h]),
                    (format!("{t}feed_forward.w2.weight"), vec![h, c.audio_inter]),
                    (format!("{t}feed_forward.w3.weight"), vec![c.audio_inter, h]),
                    (format!("{p}final_layernorm.weight"), vec![h]),
                ] {
                    tensors.push((name, shape, "BF16"));
                }
            }
        }
        edit(tensors);
    })
}
