//! The families that hear: each read whole from a release of its smallest
//! size, named as its published release names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

/// A Qwen3 stack's layers under `p` (q and k normed per head): `n` layers of
/// width `h`, `q` and `kv` heads of `hd`, an MLP `inter` wide.
#[allow(clippy::too_many_arguments)]
fn qwen3_layers(
    t: &mut Tensors,
    p: &str,
    n: usize,
    h: usize,
    q: usize,
    kv: usize,
    hd: usize,
    inter: usize,
) {
    for l in 0..n {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}self_attn.q_norm.weight"), &[hd]);
        t.put(format!("{s}self_attn.k_norm.weight"), &[hd]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    t.put(format!("{p}norm.weight"), &[h]);
}

#[test]
fn qwen3_asr_reads_a_release_whole() {
    let (ch, bands, w, inter, out) = (480, 16, 896, 3584, 1024);
    let mut t = Tensors::new("thinker.audio_tower.");
    for (i, cin) in [(1, 1), (2, ch), (3, ch)] {
        t.put(format!("conv2d{i}.weight"), &[ch, cin, 3, 3]);
        t.put(format!("conv2d{i}.bias"), &[ch]);
    }
    t.linear("conv_out", w, ch * bands);
    for l in 0..2 {
        let p = format!("layers.{l}.");
        t.norm(format!("{p}self_attn_layer_norm"), w);
        t.norm(format!("{p}final_layer_norm"), w);
        for x in ["q", "k", "v", "out"] {
            t.biased(format!("{p}self_attn.{x}_proj"), w, w);
        }
        t.biased(format!("{p}fc1"), inter, w);
        t.biased(format!("{p}fc2"), w, inter);
    }
    t.norm("ln_post", w);
    t.biased("proj1", w, w);
    t.biased("proj2", out, w);
    t.under("thinker.");
    t.put("model.embed_tokens.weight", &[151_936, 1024]);
    t.linear("lm_head", 151_936, 1024);
    qwen3_layers(&mut t, "model.", 2, 1024, 16, 8, 128, 3072);
    reads_whole(
        "qwen3_asr.poem",
        &["size=0p6b", "layers=2", "audio_layers=2"],
        &t.release(),
    );
}

/// The snake activation `p`'s `alpha` and `beta`, `[ch]` each, in f32.
fn snake(t: &mut Tensors, p: &str, ch: usize) {
    t.put_as(format!("{p}.alpha"), &[ch], Dtype::F32);
    t.put_as(format!("{p}.beta"), &[ch], Dtype::F32);
}

#[test]
#[allow(clippy::similar_names)]
fn qwen3_tts_reads_a_release_whole() {
    let (h, text, vocab, codes, books, book, pred) = (1024, 2048, 151_936, 3072, 15, 2048, 1024);
    let mut t = Tensors::new("");
    t.put("talker.model.text_embedding.weight", &[vocab, text]);
    t.biased("talker.text_projection.linear_fc1", text, text);
    t.biased("talker.text_projection.linear_fc2", h, text);
    t.put("talker.model.codec_embedding.weight", &[codes, h]);
    for j in 0..books {
        t.put(
            format!("talker.code_predictor.model.codec_embedding.{j}.weight"),
            &[book, h],
        );
        t.linear(format!("talker.code_predictor.lm_head.{j}"), book, pred);
    }
    t.linear("talker.codec_head", codes, h);
    qwen3_layers(&mut t, "talker.model.", 2, h, 16, 8, 128, 3072);
    qwen3_layers(
        &mut t,
        "talker.code_predictor.model.",
        2,
        pred,
        16,
        8,
        128,
        3072,
    );
    // The speech tokenizer's codec, under `decoder.`.
    let d = "decoder.";
    let (dim, latent, pre, ch, heads, hd, inter) = (256, 512, 1024, 512, 16, 64, 1024);
    let mut codebooks = vec![format!("{d}quantizer.rvq_first.vq.layers.0._codebook")];
    codebooks.extend((0..books).map(|k| format!("{d}quantizer.rvq_rest.vq.layers.{k}._codebook")));
    for b in &codebooks {
        t.put_as(format!("{b}.cluster_usage"), &[book], Dtype::F32);
        t.put_as(format!("{b}.embedding_sum"), &[book, dim], Dtype::F32);
    }
    for q in ["rvq_first", "rvq_rest"] {
        t.put(
            format!("{d}quantizer.{q}.output_proj.weight"),
            &[latent, dim, 1],
        );
    }
    t.conv1d(format!("{d}pre_conv.conv"), pre, latent, 3, true);
    let p = format!("{d}pre_transformer.");
    t.biased(format!("{p}input_proj"), ch, pre);
    t.put(format!("{p}norm.weight"), &[ch]);
    t.biased(format!("{p}output_proj"), pre, ch);
    for l in 0..2 {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[ch]);
        for x in ["q", "k", "v"] {
            t.linear(format!("{s}self_attn.{x}_proj"), heads * hd, ch);
        }
        t.linear(format!("{s}self_attn.o_proj"), ch, heads * hd);
        t.put(format!("{s}self_attn_layer_scale.scale"), &[ch]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[ch]);
        t.linear(format!("{s}mlp.gate_proj"), inter, ch);
        t.linear(format!("{s}mlp.up_proj"), inter, ch);
        t.linear(format!("{s}mlp.down_proj"), ch, inter);
        t.put(format!("{s}mlp_layer_scale.scale"), &[ch]);
    }
    for (i, r) in [2, 2].into_iter().enumerate() {
        let u = format!("{d}upsample.{i}.");
        t.conv1d(format!("{u}0.conv"), pre, pre, r, true);
        t.conv1d(format!("{u}1.dwconv.conv"), pre, 1, 7, true);
        t.norm(format!("{u}1.norm"), pre);
        t.biased(format!("{u}1.pwconv1"), 4 * pre, pre);
        t.biased(format!("{u}1.pwconv2"), pre, 4 * pre);
        t.put(format!("{u}1.gamma"), &[pre]);
    }
    let width = 1536;
    t.conv1d(format!("{d}decoder.0.conv"), width, pre, 7, true);
    let mut c_in = width;
    for (i, r) in [8, 5, 4, 3].into_iter().enumerate() {
        let b = format!("{d}decoder.{}.block.", i + 1);
        let c_out = c_in / 2;
        snake(&mut t, &format!("{b}0"), c_in);
        t.put(format!("{b}1.conv.weight"), &[c_in, c_out, 2 * r]);
        t.put(format!("{b}1.conv.bias"), &[c_out]);
        for j in 0..3 {
            let at = format!("{b}{}.", 2 + j);
            snake(&mut t, &format!("{at}act1"), c_out);
            t.conv1d(format!("{at}conv1.conv"), c_out, c_out, 7, true);
            snake(&mut t, &format!("{at}act2"), c_out);
            t.conv1d(format!("{at}conv2.conv"), c_out, c_out, 1, true);
        }
        c_in = c_out;
    }
    snake(&mut t, &format!("{d}decoder.5"), c_in);
    t.conv1d(format!("{d}decoder.6.conv"), 1, c_in, 7, true);
    reads_whole(
        "qwen3_tts.poem",
        &["size=0p6b", "layers=2", "pred_layers=2", "codec_layers=2"],
        &t.release(),
    );
}

/// A Whisper-style attention under `p`: q, v and out biased, k not.
fn whisper_attn(t: &mut Tensors, p: &str, d: usize) {
    t.biased(format!("{p}q_proj"), d, d);
    t.linear(format!("{p}k_proj"), d, d);
    t.biased(format!("{p}v_proj"), d, d);
    t.biased(format!("{p}out_proj"), d, d);
}

#[test]
fn whisper_reads_a_release_whole() {
    let (d, ffn, mels, vocab, layers) = (512, 2048, 80, 51_865, 6);
    let mut t = Tensors::new("model.encoder.");
    t.conv1d("conv1", d, mels, 3, true);
    t.conv1d("conv2", d, d, 3, true);
    t.put("embed_positions.weight", &[1500, d]);
    for l in 0..layers {
        let p = format!("layers.{l}.");
        t.norm(format!("{p}self_attn_layer_norm"), d);
        whisper_attn(&mut t, &format!("{p}self_attn."), d);
        t.norm(format!("{p}final_layer_norm"), d);
        t.biased(format!("{p}fc1"), ffn, d);
        t.biased(format!("{p}fc2"), d, ffn);
    }
    t.norm("layer_norm", d);
    t.under("model.decoder.");
    t.put("embed_tokens.weight", &[vocab, d]);
    t.put("embed_positions.weight", &[448, d]);
    for l in 0..layers {
        let p = format!("layers.{l}.");
        t.norm(format!("{p}self_attn_layer_norm"), d);
        whisper_attn(&mut t, &format!("{p}self_attn."), d);
        t.norm(format!("{p}encoder_attn_layer_norm"), d);
        whisper_attn(&mut t, &format!("{p}encoder_attn."), d);
        t.norm(format!("{p}final_layer_norm"), d);
        t.biased(format!("{p}fc1"), ffn, d);
        t.biased(format!("{p}fc2"), d, ffn);
    }
    t.norm("layer_norm", d);
    reads_whole("whisper.poem", &["size=base"], &t.release());
}

#[test]
fn moonshine_reads_a_release_whole() {
    let (d, ffn, vocab, layers) = (288, 1152, 32_768, 6);
    let mut t = Tensors::new("model.encoder.");
    t.conv1d("conv1", d, 1, 127, false);
    t.norm("groupnorm", d);
    t.conv1d("conv2", 2 * d, d, 7, true);
    t.conv1d("conv3", d, 2 * d, 3, true);
    for l in 0..layers {
        let p = format!("layers.{l}.");
        t.put(format!("{p}input_layernorm.weight"), &[d]);
        for x in ["q", "k", "v", "o"] {
            t.linear(format!("{p}self_attn.{x}_proj"), d, d);
        }
        t.put(format!("{p}post_attention_layernorm.weight"), &[d]);
        t.biased(format!("{p}mlp.fc1"), ffn, d);
        t.biased(format!("{p}mlp.fc2"), d, ffn);
    }
    t.put("layer_norm.weight", &[d]);
    t.under("model.decoder.");
    t.put("embed_tokens.weight", &[vocab, d]);
    for l in 0..layers {
        let p = format!("layers.{l}.");
        t.put(format!("{p}input_layernorm.weight"), &[d]);
        for x in ["q", "k", "v", "o"] {
            t.linear(format!("{p}self_attn.{x}_proj"), d, d);
            t.linear(format!("{p}encoder_attn.{x}_proj"), d, d);
        }
        t.put(format!("{p}post_attention_layernorm.weight"), &[d]);
        t.put(format!("{p}final_layernorm.weight"), &[d]);
        t.biased(format!("{p}mlp.fc1"), 2 * ffn, d);
        t.biased(format!("{p}mlp.fc2"), d, ffn);
    }
    t.put("norm.weight", &[d]);
    reads_whole("moonshine.poem", &["size=tiny"], &t.release());
}

#[test]
fn wav2vec2_reads_a_release_whole() {
    let (h, ffn, groups, kernel, vocab, layers) = (768, 3072, 16, 128, 32, 12);
    let mut t = Tensors::new("wav2vec2.");
    let mut cin = 1;
    for (i, k) in [10, 3, 3, 3, 3, 2, 2].into_iter().enumerate() {
        let p = format!("feature_extractor.conv_layers.{i}.");
        t.put(format!("{p}conv.weight"), &[512, cin, k]);
        // Group-normed: only the first layer holds a norm.
        if i == 0 {
            t.norm(format!("{p}layer_norm"), 512);
        }
        cin = 512;
    }
    t.norm("feature_projection.layer_norm", cin);
    t.biased("feature_projection.projection", h, cin);
    // Weight-normed, as Transformers' current releases name it.
    let pos = "encoder.pos_conv_embed.conv.";
    t.put(
        format!("{pos}parametrizations.weight.original1"),
        &[h, h / groups, kernel],
    );
    t.put(
        format!("{pos}parametrizations.weight.original0"),
        &[1, 1, kernel],
    );
    t.put(format!("{pos}bias"), &[h]);
    t.norm("encoder.layer_norm", h);
    for l in 0..layers {
        let p = format!("encoder.layers.{l}.");
        t.norm(format!("{p}layer_norm"), h);
        t.norm(format!("{p}final_layer_norm"), h);
        for x in ["q", "k", "v", "out"] {
            t.biased(format!("{p}attention.{x}_proj"), h, h);
        }
        t.biased(format!("{p}feed_forward.intermediate_dense"), ffn, h);
        t.biased(format!("{p}feed_forward.output_dense"), h, ffn);
    }
    t.under("");
    t.biased("lm_head", vocab, h);
    reads_whole("wav2vec2.poem", &["size=base_960h"], &t.release());
}

/// How a release names a FastConformer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// Transformers' `ParakeetForTDT`.
    Parakeet,
    /// Transformers' Nemotron ASR (a LayerNorm in the convolution).
    Nemotron,
    /// NeMo's own names, every projection biased (Cohere Transcribe).
    Cohere,
}

/// A FastConformer encoder of `layers` layers, `d` wide (8 heads, its FFNs
/// `4 d`), its subsampler's `ch` channels over `bands` bands, as `layout`
/// names it.
fn conformer(t: &mut Tensors, layout: Layout, layers: usize, d: usize, ch: usize, bands: usize) {
    let heads = 8;
    let ffn = 4 * d;
    let (sub, stems, out) = match layout {
        Layout::Parakeet => (
            "encoder.subsampling.",
            ["layers.0", "layers.2", "layers.3", "layers.5", "layers.6"],
            "linear",
        ),
        Layout::Nemotron => (
            "encoder.subsampling.",
            [
                "conv_in",
                "layers.0.depthwise_conv",
                "layers.0.pointwise_conv",
                "layers.1.depthwise_conv",
                "layers.1.pointwise_conv",
            ],
            "linear",
        ),
        Layout::Cohere => (
            "encoder.pre_encode.",
            ["conv.0", "conv.2", "conv.3", "conv.5", "conv.6"],
            "out",
        ),
    };
    for (i, stem) in stems.iter().enumerate() {
        let shape = if i == 2 || i == 4 {
            [ch, ch, 1, 1]
        } else {
            [ch, 1, 3, 3]
        };
        t.put(format!("{sub}{stem}.weight"), &shape);
        t.put(format!("{sub}{stem}.bias"), &[ch]);
    }
    t.biased(format!("{sub}{out}"), d, ch * bands);
    let cohere = layout == Layout::Cohere;
    let (attn, pos, biases) = if cohere {
        (
            ["linear_q", "linear_k", "linear_v", "linear_out"],
            "linear_pos",
            ["pos_bias_u", "pos_bias_v"],
        )
    } else {
        (
            ["q_proj", "k_proj", "v_proj", "o_proj"],
            "relative_k_proj",
            ["bias_u", "bias_v"],
        )
    };
    let proj = |t: &mut Tensors, stem: String, o: usize, i: usize| {
        if cohere {
            t.biased(stem, o, i);
        } else {
            t.linear(stem, o, i);
        }
    };
    for l in 0..layers {
        let p = format!("encoder.layers.{l}.");
        for norm in [
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
            "norm_out",
        ] {
            t.norm(format!("{p}{norm}"), d);
        }
        for ff in ["feed_forward1", "feed_forward2"] {
            proj(t, format!("{p}{ff}.linear1"), ffn, d);
            proj(t, format!("{p}{ff}.linear2"), d, ffn);
        }
        for a in attn {
            proj(t, format!("{p}self_attn.{a}"), d, d);
        }
        t.linear(format!("{p}self_attn.{pos}"), d, d);
        for bias in biases {
            t.put(format!("{p}self_attn.{bias}"), &[heads, d / heads]);
        }
        t.conv1d(format!("{p}conv.pointwise_conv1"), 2 * d, d, 1, cohere);
        t.conv1d(format!("{p}conv.depthwise_conv"), d, 1, 9, cohere);
        t.conv1d(format!("{p}conv.pointwise_conv2"), d, d, 1, cohere);
        match layout {
            Layout::Nemotron => t.norm(format!("{p}conv.norm"), d),
            Layout::Parakeet | Layout::Cohere => {
                let bn = if cohere {
                    "conv.batch_norm"
                } else {
                    "conv.norm"
                };
                for leaf in ["weight", "bias", "running_mean", "running_var"] {
                    t.put(format!("{p}{bn}.{leaf}"), &[d]);
                }
            }
        }
    }
}

/// A transducer's LSTM prediction network and joint head, as Transformers
/// names them: `vocab` embedded, `outs` scored, `dd` wide.
fn transducer(t: &mut Tensors, d: usize, dd: usize, vocab: usize, outs: usize) {
    t.biased("encoder_projector", dd, d);
    t.put("decoder.embedding.weight", &[vocab, dd]);
    for i in 0..2 {
        for leg in ["ih", "hh"] {
            t.put(format!("decoder.lstm.weight_{leg}_l{i}"), &[4 * dd, dd]);
            t.put(format!("decoder.lstm.bias_{leg}_l{i}"), &[4 * dd]);
        }
    }
    t.biased("decoder.decoder_projector", dd, dd);
    t.biased("joint.head", outs, dd);
}

#[test]
fn parakeet_reads_a_release_whole() {
    let mut t = Tensors::new("");
    conformer(&mut t, Layout::Parakeet, 24, 1024, 256, 16);
    transducer(&mut t, 1024, 640, 8193, 8193 + 5);
    reads_whole("parakeet.poem", &["size=tdt_0p6b_v3"], &t.release());
}

#[test]
fn nemotron_asr_reads_a_release_whole() {
    let (d, prompts, ffn) = (1024, 128, 2048);
    let mut t = Tensors::new("");
    conformer(&mut t, Layout::Nemotron, 24, d, 256, 17);
    t.biased("prompt_projector.linear_1", ffn, d + prompts);
    t.biased("prompt_projector.linear_2", d, ffn);
    transducer(&mut t, d, 640, 13_088, 13_088);
    reads_whole("nemotron_asr.poem", &["size=0p6b"], &t.release());
}

#[test]
fn cohere_transcribe_reads_a_release_whole() {
    let (d, dd, ffn, vocab, layers) = (1280, 1024, 4096, 16_384, 8);
    let mut t = Tensors::new("");
    conformer(&mut t, Layout::Cohere, 48, d, 256, 16);
    t.biased("encoder_decoder_proj", dd, d);
    t.under("transf_decoder.");
    t.put("_embedding.token_embedding.weight", &[vocab, dd]);
    t.put("_embedding.position_embedding.pos_enc", &[1024, dd]);
    t.norm("_embedding.layer_norm", dd);
    for l in 0..layers {
        let p = format!("_decoder.layers.{l}.");
        for n in ["layer_norm_1", "layer_norm_2", "layer_norm_3"] {
            t.norm(format!("{p}{n}"), dd);
        }
        for sub in ["first_sub_layer", "second_sub_layer"] {
            for x in ["query_net", "key_net", "value_net", "out_projection"] {
                t.biased(format!("{p}{sub}.{x}"), dd, dd);
            }
        }
        t.biased(format!("{p}third_sub_layer.dense_in"), ffn, dd);
        t.biased(format!("{p}third_sub_layer.dense_out"), dd, ffn);
    }
    t.norm("_decoder.final_layer_norm", dd);
    t.under("");
    t.biased("log_softmax.mlp.layer0", vocab, dd);
    reads_whole("cohere_transcribe.poem", &["size=2b"], &t.release());
}
