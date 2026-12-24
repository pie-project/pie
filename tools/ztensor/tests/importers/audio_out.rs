//! A family that speaks (ZONOS3), read whole from its release's GGUF tensor
//! names (`text_embd`, `blk.N.`, `attnres_q`, the audio front end's
//! `audio_embd.N`, ...) at a size's dimensions, held as a sparse
//! safetensors, its values zero: the reader is by name.

use crate::common::{Dtype, Release, Tensors, reads_whole, reads_whole_without};

/// A ZONOS3 model's dimensions, as its spec and its entry state them.
struct Zonos3 {
    layers: usize,
    vocab: usize,
    hidden: usize,
    attn_every: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    gdn_heads: usize,
    gdn_dim: usize,
    conv_kernel: usize,
    dense_layers: usize,
    dense_inter: usize,
    experts: usize,
    moe_latent: usize,
    moe_inter: usize,
    out_vocab: usize,
    n_codebooks: usize,
    audio_vocab: usize,
    speaker_dim: usize,
    cond_buckets: &'static [usize],
}

const ZONOS3_MINI: Zonos3 = Zonos3 {
    layers: 11,
    vocab: 8197,
    hidden: 1024,
    attn_every: 4,
    q_heads: 16,
    kv_heads: 4,
    head_dim: 32,
    gdn_heads: 4,
    gdn_dim: 128,
    conv_kernel: 4,
    dense_layers: 1,
    dense_inter: 2048,
    experts: 64,
    moe_latent: 256,
    moe_inter: 1536,
    out_vocab: 40_980,
    n_codebooks: 10,
    audio_vocab: 4098,
    speaker_dim: 192,
    cond_buckets: &[11, 11, 31],
};

/// The release, its audio front end held if `audio`.
fn release(c: &Zonos3, audio: bool) -> Release {
    let mut t = Tensors::new("");
    let h = c.hidden;
    t.put("text_embd.weight", &[c.vocab, h]);
    t.put("output_norm.weight", &[h]);
    t.put("output.weight", &[c.out_vocab, h]);
    t.put_as("attnres_q.weight", &[2 * c.layers + 1, h], Dtype::F32);
    let h_w = c.gdn_heads * c.gdn_dim;
    for l in 0..c.layers {
        let n = |leaf: &str| format!("blk.{l}.{leaf}");
        t.put(n("attn_norm.weight"), &[h]);
        t.put(n("ffn_norm.weight"), &[h]);
        if (l + 1) % c.attn_every == 0 {
            let hd = c.head_dim;
            t.put(n("attn_q.weight"), &[c.q_heads * hd, h]);
            t.put(n("attn_k.weight"), &[c.kv_heads * hd, h]);
            t.put(n("attn_v.weight"), &[c.kv_heads * hd, h]);
            t.put_as(n("attn_temp"), &[c.q_heads], Dtype::F32);
            t.put(n("attn_gate.weight"), &[c.q_heads, h]);
            t.put(n("attn_output.weight"), &[h, c.q_heads * hd]);
        } else {
            t.put(n("gdn_in.weight"), &[4 * h_w + 2 * c.gdn_heads, h]);
            t.put(n("gdn_conv.weight"), &[3 * h_w, c.conv_kernel]);
            t.put(n("gdn_dt_bias"), &[c.gdn_heads]);
            t.put_as(n("gdn_A_log"), &[c.gdn_heads], Dtype::F32);
            t.put_as(n("gdn_norm.weight"), &[c.gdn_dim], Dtype::F32);
            t.put(n("attn_output.weight"), &[h, h_w]);
        }
        if l < c.dense_layers {
            t.put(n("ffn_gate.weight"), &[c.dense_inter, h]);
            t.put(n("ffn_up.weight"), &[c.dense_inter, h]);
            t.put(n("ffn_down.weight"), &[h, c.dense_inter]);
        } else {
            let (e, lat, inter) = (c.experts, c.moe_latent, c.moe_inter);
            t.put(n("router_norm.weight"), &[h]);
            t.put(n("router.weight"), &[e, h]);
            t.put_as(n("router_bias"), &[e], Dtype::F32);
            t.put(n("ffn_latent_down.weight"), &[lat, h]);
            t.put(n("ffn_latent_up.weight"), &[h, lat]);
            t.put(n("ffn_gate_exps.weight"), &[e, inter, lat]);
            t.put(n("ffn_up_exps.weight"), &[e, inter, lat]);
            t.put(n("ffn_down_exps.weight"), &[e, lat, inter]);
        }
    }
    if audio {
        for i in 0..c.n_codebooks {
            t.put(format!("audio_embd.{i}.weight"), &[c.audio_vocab, h]);
        }
        t.put("speaker_proj.weight", &[h, c.speaker_dim]);
        t.put("speaker_proj.bias", &[h]);
        for (i, &b) in c.cond_buckets.iter().enumerate() {
            t.put(format!("cond_embd.{i}.weight"), &[b, h]);
        }
    }
    t.release()
}

/// The voices of the release and their frames.
const VOICES: [(&str, usize); 27] = [
    ("Cillian", 145),
    ("Imogen", 190),
    ("Jett", 162),
    ("Morgana", 308),
    ("Rupert", 198),
    ("Sakura", 226),
    ("Savannah", 171),
    ("Thaddeus", 231),
    ("Willow", 373),
    ("Wyatt", 253),
    ("Gaspard", 284),
    ("Liesel", 170),
    ("Wolfgang", 184),
    ("Ananya", 191),
    ("Arjun", 175),
    ("Ginevra", 167),
    ("Lorenzo", 184),
    ("Minjun", 179),
    ("Seoyeon", 173),
    ("Haoran", 162),
    ("Meilin", 169),
    ("Leonor", 183),
    ("Thiago", 218),
    ("Rodrigo", 157),
    ("Ximena", 196),
    ("Chaitanya", 156),
    ("Sravya", 170),
];

/// The release as its own module names it (`lm.`), the form that holds the
/// codec and the voices.
fn module_release(c: &Zonos3) -> Release {
    let mut t = Tensors::new("");
    let h = c.hidden;
    let own = |leaf: &str| format!("lm.{leaf}");
    for i in 0..c.n_codebooks {
        t.put(
            own(&format!("multi_embedder.embedders.{i}.weight")),
            &[c.audio_vocab, h],
        );
    }
    t.put(
        own(&format!(
            "multi_embedder.embedders.{}.weight",
            c.n_codebooks
        )),
        &[c.vocab, h],
    );
    t.put(own("multi_output.weight"), &[c.out_vocab, h]);
    t.put(own("out_norm.weight"), &[h]);
    t.put(own("block_attnres_queries"), &[2 * c.layers + 1, h]);
    t.put(own("speaker_projection.weight"), &[h, c.speaker_dim]);
    t.put(own("speaker_projection.bias"), &[h]);
    for (i, &b) in c.cond_buckets.iter().enumerate() {
        t.put(own(&format!("condition_embeddings.{i}.weight")), &[b, h]);
    }
    let h_w = c.gdn_heads * c.gdn_dim;
    for l in 0..c.layers {
        let n = |leaf: &str| format!("lm.layers.{l}.{leaf}");
        t.put(n("attention_norm.weight"), &[h]);
        t.put(n("ffn_norm.weight"), &[h]);
        if (l + 1) % c.attn_every == 0 {
            t.put(n("attention.wq.weight"), &[c.q_heads * c.head_dim, h]);
            t.put(n("attention.wkv.weight"), &[2, c.kv_heads * c.head_dim, h]);
            t.put(n("attention.temp"), &[1, c.q_heads, 1]);
            t.put(n("attention.gater.weight"), &[c.q_heads, h]);
            t.put(n("attention.wo.weight"), &[h, c.q_heads * c.head_dim]);
        } else {
            t.put(
                n("attention.in_proj.weight"),
                &[4 * h_w + 2 * c.gdn_heads, h],
            );
            t.put(n("attention.conv.weight"), &[3 * h_w, 1, c.conv_kernel]);
            t.put(n("attention.dt_bias"), &[c.gdn_heads]);
            t.put(n("attention.A_log"), &[c.gdn_heads]);
            t.put(n("attention.out_weight"), &[c.gdn_dim]);
            t.put(n("attention.wo.weight"), &[h, h_w]);
        }
        if l < c.dense_layers {
            t.put(n("feed_forward.w_in.weight"), &[2, c.dense_inter, h]);
            t.put(n("feed_forward.w_out.weight"), &[h, c.dense_inter]);
        } else {
            let f = |leaf: &str| format!("lm.layers.{l}.feed_forward.{leaf}");
            t.put(f("router.rmsnorm_eda.weight"), &[h]);
            t.put(f("router.router_linear.weight"), &[c.experts, h]);
            t.put_as(f("router.balancing_biases"), &[c.experts], Dtype::F32);
            t.put(f("latent_down.weight"), &[c.moe_latent, h]);
            t.put(f("latent_up.weight"), &[h, c.moe_latent]);
            t.put(
                f("experts.gate_up_proj"),
                &[c.experts, 2 * c.moe_inter, c.moe_latent],
            );
            t.put(
                f("experts.down_proj"),
                &[c.experts, c.moe_latent, c.moe_inter],
            );
        }
    }
    codec(&mut t);
    for (voice, frames) in VOICES {
        t.put_as(
            format!("{voice}.codes"),
            &[frames, c.n_codebooks],
            Dtype::I32,
        );
    }
    t.release()
}

/// The codec's decoder, f32 as the release holds it.
fn codec(t: &mut Tensors) {
    let mut put =
        |name: String, shape: &[usize]| t.put_as(format!("codec.{name}"), shape, Dtype::F32);
    let (wide, ffn) = (768, 2048);
    for book in 0..10 {
        let out = if book == 0 { wide } else { 1024 };
        put(format!("quantizers.{book}.codebook"), &[4096, 8]);
        put(format!("quantizers.{book}.out_proj.weight"), &[out, 8]);
        put(format!("quantizers.{book}.out_proj.bias"), &[out]);
    }
    for stem in (0..4)
        .map(|i| format!("semantic_head.{i}"))
        .chain((0..8).map(|i| format!("head.blocks.{i}")))
    {
        put(format!("{stem}.dwconv.weight"), &[wide, 1, 7]);
        put(format!("{stem}.dwconv.bias"), &[wide]);
        put(format!("{stem}.norm.weight"), &[wide]);
        put(format!("{stem}.norm.bias"), &[wide]);
        put(format!("{stem}.pwconv1.weight"), &[ffn, wide]);
        put(format!("{stem}.pwconv1.bias"), &[ffn]);
        put(format!("{stem}.pwconv2.weight"), &[wide, ffn]);
        put(format!("{stem}.pwconv2.bias"), &[wide]);
    }
    put("semantic_head.4.weight".into(), &[1024, wide]);
    put("semantic_head.4.bias".into(), &[1024]);
    // Each stage's width, and what it reads.
    for (at, dim, reads) in [
        (0, 1280, 1024),
        (2, wide, 640),
        (4, wide, 384),
        (6, wide, 384),
        (8, wide, 384),
    ] {
        put(format!("stages.{at}.input_proj.weight"), &[dim, reads]);
        if at < 8 {
            put(format!("stages.{at}.output_proj.weight"), &[dim, dim]);
        }
        for l in 0..2 {
            let mut n =
                |leaf: &str, shape: &[usize]| put(format!("stages.{at}.layers.{l}.{leaf}"), shape);
            n("qkv.weight", &[3 * dim, dim]);
            n("attention_out.weight", &[dim, dim]);
            n("attention_scale", &[dim]);
            n("ffn.0.weight", &[4 * dim, dim]);
            n("ffn.3.weight", &[dim, 4 * dim]);
            n("ffn_scale", &[dim]);
            for norm in ["norm1", "norm2"] {
                n(&format!("{norm}.weight"), &[dim]);
                n(&format!("{norm}.bias"), &[dim]);
            }
        }
    }
    put("head.norm.weight".into(), &[wide]);
    put("head.norm.bias".into(), &[wide]);
    for (i, n_fft) in HEADS.into_iter().enumerate() {
        put(format!("head.outs.{i}.weight"), &[n_fft + 2, wide]);
        put(format!("head.outs.{i}.bias"), &[n_fft + 2]);
    }
    put("head.mixer.weight".into(), &[1, 2, 127]);
}

/// The transform each of the codec's heads answers the bins of.
const HEADS: [usize; 2] = [736, 2208];

#[test]
fn zonos3_reads_a_release_whole() {
    // A GGUF holds the speech model alone: read without the codec.
    reads_whole_without(
        "zonos3.poem",
        &["size=mini"],
        &release(&ZONOS3_MINI, true),
        &["codec"],
    );
    reads_whole("zonos3.poem", &["size=mini"], &module_release(&ZONOS3_MINI));
}
