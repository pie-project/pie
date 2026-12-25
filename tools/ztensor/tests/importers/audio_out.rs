//! The families that speak (ZONOS3, Drama-3), each read whole from its
//! release's tensor names at a size's dimensions, held as a sparse
//! safetensors, its values zero: the reader is by name. A form of a release
//! that holds no codec is read whole without it.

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
    speaker(&mut t);
    for (voice, frames) in VOICES {
        t.put_as(
            format!("{voice}.codes"),
            &[frames, c.n_codebooks],
            Dtype::I32,
        );
    }
    t.release()
}

/// The encoder of a clip's speaker, f32 as the release holds it.
fn speaker(t: &mut Tensors) {
    let mut put = |name: String, shape: &[usize]| {
        t.put_as(format!("speaker_encoder.{name}"), shape, Dtype::F32);
    };
    fn normed(put: &mut dyn FnMut(String, &[usize]), stem: &str, dim: usize) {
        for leaf in ["weight", "bias", "running_mean", "running_var"] {
            put(format!("{stem}.{leaf}"), &[dim]);
        }
    }
    fn biased(put: &mut dyn FnMut(String, &[usize]), stem: &str, shape: &[usize]) {
        put(format!("{stem}.weight"), shape);
        put(format!("{stem}.bias"), &shape[..1]);
    }
    let (wide, hidden) = (2560, 64);
    let f = "feature_extractor";
    biased(&mut put, &format!("{f}.head.0"), &[32, 1, 3, 3]);
    normed(&mut put, &format!("{f}.head.1"), 32);
    // Each stage's blocks: its channels, what they are inside, and how many
    // convolutions.
    let mut reads = 32;
    for (stage, blocks) in [
        vec![(32, 128, 3); 2],
        vec![(64, 128, 3); 4],
        vec![(128, 256, 3); 5],
        vec![(256, 256, 3), (256, 256, 2), (256, 256, 2)],
    ]
    .into_iter()
    .enumerate()
    {
        for (i, (dim, inner, convs)) in blocks.into_iter().enumerate() {
            let n = |leaf: &str| format!("{f}.mect_block{}.{i}.{leaf}", stage + 1);
            for j in 0..convs {
                let c = |leaf: &str| n(&format!("cnn_block.{j}.{leaf}"));
                let each = if j == 0 { inner / reads } else { 1 };
                put(c("conv1.weight"), &[inner, 1, 3, 3]);
                put(c("conv2.weight"), &[inner, each, 3, 3]);
                for k in 1..3 {
                    let pointwise = c(&format!("conv_pw{k}"));
                    biased(&mut put, &pointwise, &[inner, inner, 1, 1]);
                    normed(&mut put, &c(&format!("bn{k}")), inner);
                }
                if j == 0 {
                    put(c("shortcut.0.weight"), &[inner, reads, 1, 1]);
                    normed(&mut put, &c("shortcut.1"), inner);
                }
            }
            if inner > dim {
                biased(&mut put, &n("reduce_conv.0"), &[dim, inner, 1, 1]);
                normed(&mut put, &n("reduce_conv.1"), dim);
            }
            biased(&mut put, &n("reduce_project.0"), &[hidden, wide, 1]);
            biased(&mut put, &n("reduce_project.1"), &[hidden]);
            biased(&mut put, &n("pos_conv.pos_conv.0"), &[hidden, 1, 113]);
            normed(&mut put, &n("pos_conv.pos_conv.1"), hidden);
            biased(&mut put, &n("pos_conv.pos_conv.3"), &[hidden, hidden, 1]);
            biased(&mut put, &n("expansion_project.0"), &[wide, hidden, 1]);
            for leaf in [
                "attention.q_proj",
                "attention.k_proj",
                "attention.v_proj",
                "attention.out_proj",
                "feed_forward.output_dense",
            ] {
                let leaf = n(&format!("transformer.{leaf}"));
                biased(&mut put, &leaf, &[hidden, hidden]);
            }
            for leaf in ["layer_norm", "final_layer_norm"] {
                biased(&mut put, &n(&format!("transformer.{leaf}")), &[hidden]);
            }
            let moe = |leaf: &str| {
                n(&format!(
                    "transformer.feed_forward.intermediate_dense.token_moe.{leaf}"
                ))
            };
            put(moe("gate.weight"), &[4, hidden]);
            put(moe("experts.weight"), &[4 * hidden, hidden]);
            reads = dim;
        }
    }
    put(format!("{f}.dense3.inputs_weights"), &[1, 4, wide, 1]);
    biased(&mut put, "encoding_layers.linear1", &[128, wide, 1]);
    biased(&mut put, "encoding_layers.linear2", &[wide, 128, 1]);
    normed(&mut put, "bn", 2 * wide);
    put("linear.weight".into(), &[192, 2 * wide]);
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
        &["clip", "codec"],
    );
    reads_whole("zonos3.poem", &["size=mini"], &module_release(&ZONOS3_MINI));
}

/// Drama-3 cut to four layers of eight experts, its experts block FP8 as
/// released, and its codec where `heard`.
fn drama3(heard: bool) -> Release {
    let mut t = Tensors::new("");
    let h = 2048;
    let own = |leaf: &str| format!("model.language_model.{leaf}");
    t.put(own("embed_tokens.weight"), &[252_288, h]);
    t.put(own("norm.weight"), &[h]);
    t.put("lm_head.weight", &[252_288, h]);
    for l in 0..4 {
        let n = |leaf: &str| format!("model.language_model.layers.{l}.{leaf}");
        t.put(n("input_layernorm.weight"), &[h]);
        t.put(n("post_attention_layernorm.weight"), &[h]);
        if l == 3 {
            t.put(n("self_attn.q_proj.weight"), &[8192, h]);
            t.put(n("self_attn.k_proj.weight"), &[512, h]);
            t.put(n("self_attn.v_proj.weight"), &[512, h]);
            t.put(n("self_attn.o_proj.weight"), &[h, 4096]);
            t.put(n("self_attn.q_norm.weight"), &[256]);
            t.put(n("self_attn.k_norm.weight"), &[256]);
        } else {
            t.put(n("linear_attn.in_proj_qkv.weight"), &[8192, h]);
            t.put(n("linear_attn.in_proj_z.weight"), &[4096, h]);
            t.put(n("linear_attn.in_proj_b.weight"), &[32, h]);
            t.put(n("linear_attn.in_proj_a.weight"), &[32, h]);
            t.put(n("linear_attn.conv1d.weight"), &[8192, 1, 4]);
            t.put(n("linear_attn.dt_bias"), &[32]);
            t.put(n("linear_attn.A_log"), &[32]);
            t.put(n("linear_attn.norm.weight"), &[128]);
            t.put(n("linear_attn.out_proj.weight"), &[h, 4096]);
        }
        t.put(n("mlp.gate.weight"), &[8, h]);
        t.put(n("mlp.shared_expert_gate.weight"), &[1, h]);
        for (leaf, shape) in [
            ("gate_proj", [512, h]),
            ("up_proj", [512, h]),
            ("down_proj", [h, 512]),
        ] {
            t.put(n(&format!("mlp.shared_expert.{leaf}.weight")), &shape);
            for e in 0..8 {
                let of = n(&format!("mlp.experts.{e}.{leaf}.weight"));
                t.put_as(of.clone(), &shape, Dtype::F8E4M3);
                t.put_as(of + "_scale_inv", &shape.map(|d| d / 128), Dtype::F32);
            }
        }
    }
    t.put("audio_decoder.codebook_embeddings.weight", &[40_960, h]);
    for (stem, table, layers) in [
        ("audio_decoder_mtp_shared", "semantic_embedding", 4),
        ("audio_decoder_mtp", "codebook_embedding", 9),
    ] {
        for l in 0..layers {
            let n = |leaf: &str| format!("{stem}.layers.{l}.{leaf}.weight");
            t.put(n(table), &[4096, h]);
            t.put(n("eh_proj"), &[h, 2 * h]);
            for norm in [
                "enorm",
                "hnorm",
                "final_layernorm",
                "transformer_layer.attention_norm",
                "transformer_layer.ffn_norm",
            ] {
                t.put(n(norm), &[h]);
            }
            t.put(n("transformer_layer.attention.wqkv"), &[9216, h]);
            t.put(n("transformer_layer.attention.wo"), &[h, 4096]);
            t.put(n("transformer_layer.attention.q_norm"), &[256]);
            t.put(n("transformer_layer.attention.k_norm"), &[256]);
            t.put(n("transformer_layer.feed_forward.w1"), &[6144, h]);
            t.put(n("transformer_layer.feed_forward.w2"), &[h, 6144]);
            t.put(n("transformer_layer.feed_forward.w3"), &[6144, h]);
        }
    }
    for i in 0..9 {
        t.put(format!("audio_decoder_mtp.heads.{i}.weight"), &[4096, h]);
    }
    if heard {
        drama3_codec(&mut t);
    }
    t.release()
}

/// The decoder half of Drama-3's codec, f32 as the release holds it, its
/// convolutions weight-normed.
fn drama3_codec(t: &mut Tensors) {
    let mut put = |name: String, shape: &[usize]| t.put_as(name, shape, Dtype::F32);
    let dim = 1024;
    for book in 0..10 {
        let (stem, size) = match book {
            0 => (
                "quantizer.semantic_quantizer.quantizers.0".to_string(),
                4096,
            ),
            _ => (format!("quantizer.quantizer.quantizers.{}", book - 1), dim),
        };
        put(format!("{stem}.codebook.weight"), &[size, 8]);
        put(format!("{stem}.out_proj.weight_g"), &[dim, 1, 1]);
        put(format!("{stem}.out_proj.weight_v"), &[dim, 8, 1]);
        put(format!("{stem}.out_proj.bias"), &[dim]);
    }
    for l in 0..8 {
        let mut n = |leaf: &str, shape: &[usize]| {
            put(format!("quantizer.post_module.layers.{l}.{leaf}"), shape);
        };
        n("attention.wqkv.weight", &[3 * dim, dim]);
        n("attention.wo.weight", &[dim, dim]);
        n("attention_norm.weight", &[dim]);
        n("ffn_norm.weight", &[dim]);
        n("attention_layer_scale.gamma", &[dim]);
        n("ffn_layer_scale.gamma", &[dim]);
        n("feed_forward.w1.weight", &[3 * dim, dim]);
        n("feed_forward.w2.weight", &[dim, 3 * dim]);
        n("feed_forward.w3.weight", &[3 * dim, dim]);
    }
    put("quantizer.post_module.norm.weight".into(), &[dim]);
    for i in 0..2 {
        let mut n =
            |leaf: &str, shape: &[usize]| put(format!("quantizer.upsample.{i}.{leaf}"), shape);
        n("0.conv.weight", &[dim, dim, 2]);
        n("0.conv.bias", &[dim]);
        n("1.dwconv.conv.weight", &[dim, 1, 7]);
        n("1.dwconv.conv.bias", &[dim]);
        n("1.norm.weight", &[dim]);
        n("1.norm.bias", &[dim]);
        n("1.pwconv1.weight", &[4 * dim, dim]);
        n("1.pwconv1.bias", &[4 * dim]);
        n("1.pwconv2.weight", &[dim, 4 * dim]);
        n("1.pwconv2.bias", &[dim]);
        n("1.gamma", &[dim]);
    }
    let mut conv = |at: &str, shape: [usize; 3], out: usize| {
        let stem = format!("decoder.model.{at}.conv");
        put(
            format!("{stem}.parametrizations.weight.original0"),
            &[shape[0], 1, 1],
        );
        put(format!("{stem}.parametrizations.weight.original1"), &shape);
        put(format!("{stem}.bias"), &[out]);
    };
    conv("0", [1536, dim, 7], 1536);
    let mut snakes = vec![("5".to_string(), 96)];
    for (i, rate) in [8, 8, 4, 2].into_iter().enumerate() {
        let (inp, out) = (1536 >> i, 768 >> i);
        let at = format!("{}.block", i + 1);
        snakes.push((format!("{at}.0"), inp));
        conv(&format!("{at}.1"), [inp, out, 2 * rate], out);
        for unit in 2..5 {
            snakes.push((format!("{at}.{unit}.block.0"), out));
            conv(&format!("{at}.{unit}.block.1"), [out, out, 7], out);
            snakes.push((format!("{at}.{unit}.block.2"), out));
            conv(&format!("{at}.{unit}.block.3"), [out, out, 1], out);
        }
    }
    conv("6", [1, 96, 7], 1);
    for (at, width) in snakes {
        put(format!("decoder.model.{at}.alpha"), &[1, width, 1]);
    }
}

#[test]
fn drama3_reads_a_release_whole() {
    let args = ["experts=8", "layers=4", "size=35b_a3b"];
    reads_whole_without("fish_drama3.poem", &args, &drama3(false), &["codec"]);
    reads_whole("fish_drama3.poem", &args, &drama3(true));
}
