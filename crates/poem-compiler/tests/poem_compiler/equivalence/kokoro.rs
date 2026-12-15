//! Kokoro fixtures: the release's state_dict (`kokoro-v1_0.pth` as
//! safetensors: `bert.`, `bert_encoder.`, `text_encoder.`, `predictor.`,
//! `decoder.`) at a size's dimensions, its values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// A Kokoro model's dimensions, as its spec and its entry state them.
pub struct Kokoro {
    pub vocab: u64,
    pub plbert_emb: u64,
    pub plbert_dim: u64,
    pub plbert_ffn: u64,
    pub max_pos: u64,
    pub hidden: u64,
    pub style_dim: u64,
    pub text_conv_layers: u64,
    pub text_kernel: u64,
    pub max_dur: u64,
    pub pred_layers: u64,
    pub asr_res_ch: u64,
    pub istft_ch: u64,
    pub up_rates: &'static [u64],
    pub res_kernels: &'static [u64],
    pub res_dilations: u64,
    pub n_fft_bins: u64,
}

pub const KOKORO_82M: Kokoro = Kokoro {
    vocab: 178,
    plbert_emb: 128,
    plbert_dim: 768,
    plbert_ffn: 2048,
    max_pos: 512,
    hidden: 512,
    style_dim: 128,
    text_conv_layers: 3,
    text_kernel: 5,
    max_dur: 50,
    pred_layers: 3,
    asr_res_ch: 64,
    istft_ch: 512,
    up_rates: &[10, 6],
    res_kernels: &[3, 7, 11],
    res_dilations: 3,
    n_fft_bins: 22,
};

pub const KOKORO_MINI: Kokoro = Kokoro {
    vocab: 178,
    plbert_emb: 64,
    plbert_dim: 128,
    plbert_ffn: 256,
    max_pos: 512,
    hidden: 128,
    style_dim: 64,
    text_conv_layers: 2,
    text_kernel: 5,
    max_dur: 50,
    pred_layers: 2,
    asr_res_ch: 32,
    istft_ch: 128,
    up_rates: &[4, 2],
    res_kernels: &[3, 7],
    res_dilations: 2,
    n_fft_bins: 22,
};

pub fn kokoro_checkpoint(dir: &Path, c: &Kokoro) -> ztensor::Source {
    kokoro_checkpoint_with(dir, c, |_| {})
}

/// An AdaIN residual block's tensors under `p`.
fn adain(t: &mut Tensors, p: &str, inp: u64, out: u64, style: u64, upsample: bool) {
    t.biased(format!("{p}.norm1.fc"), 2 * inp, style);
    t.conv1d(format!("{p}.conv1"), out, inp, 3, true);
    t.biased(format!("{p}.norm2.fc"), 2 * out, style);
    t.conv1d(format!("{p}.conv2"), out, out, 3, true);
    if inp != out {
        t.conv1d(format!("{p}.conv1x1"), out, inp, 1, false);
    }
    if upsample {
        t.conv1d(format!("{p}.pool"), inp, 1, 3, true);
    }
}

/// A bidirectional LSTM's tensors under `p`.
fn bilstm(t: &mut Tensors, p: &str, inp: u64, hidden: u64) {
    for dir in ["", "_reverse"] {
        t.put(format!("{p}.weight_ih_l0{dir}"), vec![4 * hidden, inp]);
        t.put(format!("{p}.bias_ih_l0{dir}"), vec![4 * hidden]);
        t.put(format!("{p}.weight_hh_l0{dir}"), vec![4 * hidden, hidden]);
        t.put(format!("{p}.bias_hh_l0{dir}"), vec![4 * hidden]);
    }
}

pub fn kokoro_checkpoint_with(
    dir: &Path,
    c: &Kokoro,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let (h, half, sd) = (c.hidden, c.hidden / 2, c.style_dim);
    t.put(
        "bert.embeddings.word_embeddings.weight",
        vec![c.vocab, c.plbert_emb],
    );
    t.put(
        "bert.embeddings.position_embeddings.weight",
        vec![c.max_pos, c.plbert_emb],
    );
    t.norm("bert.embeddings.LayerNorm", c.plbert_emb);
    t.biased(
        "bert.encoder.embedding_hidden_mapping_in",
        c.plbert_dim,
        c.plbert_emb,
    );
    let a = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
    for qkvo in ["query", "key", "value", "dense"] {
        t.biased(format!("{a}attention.{qkvo}"), c.plbert_dim, c.plbert_dim);
    }
    t.norm(format!("{a}attention.LayerNorm"), c.plbert_dim);
    t.biased(format!("{a}ffn"), c.plbert_ffn, c.plbert_dim);
    t.biased(format!("{a}ffn_output"), c.plbert_dim, c.plbert_ffn);
    t.norm(format!("{a}full_layer_layer_norm"), c.plbert_dim);
    t.biased("bert_encoder", h, c.plbert_dim);

    t.put("text_encoder.embedding.weight", vec![c.vocab, h]);
    for i in 0..c.text_conv_layers {
        t.conv1d(format!("text_encoder.cnn.{i}.0"), h, h, c.text_kernel, true);
        t.put(format!("text_encoder.cnn.{i}.1.gamma"), vec![h]);
        t.put(format!("text_encoder.cnn.{i}.1.beta"), vec![h]);
    }
    bilstm(&mut t, "text_encoder.lstm", h, half);
    for i in 0..c.pred_layers {
        bilstm(
            &mut t,
            &format!("predictor.text_encoder.lstms.{}", 2 * i),
            h + sd,
            half,
        );
        t.biased(
            format!("predictor.text_encoder.lstms.{}.fc", 2 * i + 1),
            2 * h,
            sd,
        );
    }
    bilstm(&mut t, "predictor.lstm", h + sd, half);
    t.biased("predictor.duration_proj.linear_layer", c.max_dur, h);
    bilstm(&mut t, "predictor.shared", h + sd, half);
    for stack in ["F0", "N"] {
        adain(&mut t, &format!("predictor.{stack}.0"), h, h, sd, false);
        adain(&mut t, &format!("predictor.{stack}.1"), h, half, sd, true);
        adain(
            &mut t,
            &format!("predictor.{stack}.2"),
            half,
            half,
            sd,
            false,
        );
        t.conv1d(format!("predictor.{stack}_proj"), 1, half, 1, true);
    }

    let dec_ch = 2 * h;
    let dec_in = dec_ch + c.asr_res_ch + 2;
    t.conv1d("decoder.F0_conv", 1, 1, 3, true);
    t.conv1d("decoder.N_conv", 1, 1, 3, true);
    t.conv1d("decoder.asr_res.0", c.asr_res_ch, h, 1, true);
    adain(&mut t, "decoder.encode", h + 2, dec_ch, sd, false);
    for i in 0..4 {
        let out = if i == 3 { c.istft_ch } else { dec_ch };
        adain(
            &mut t,
            &format!("decoder.decode.{i}"),
            dec_in,
            out,
            sd,
            i == 3,
        );
    }
    let mut ch = c.istft_ch;
    let mut rb = 0;
    for (i, &r) in c.up_rates.iter().enumerate() {
        let out = ch / 2;
        t.put(
            format!("decoder.generator.ups.{i}.weight"),
            vec![ch, out, 2 * r],
        );
        t.put(format!("decoder.generator.ups.{i}.bias"), vec![out]);
        for &k in c.res_kernels {
            let p = format!("decoder.generator.resblocks.{rb}.");
            for j in 0..c.res_dilations {
                t.conv1d(format!("{p}convs1.{j}"), out, out, k, true);
                t.conv1d(format!("{p}convs2.{j}"), out, out, k, true);
                t.biased(format!("{p}adain1.{j}.fc"), 2 * out, sd);
                t.biased(format!("{p}adain2.{j}.fc"), 2 * out, sd);
                t.put(format!("{p}alpha1.{j}"), vec![1, out, 1]);
                t.put(format!("{p}alpha2.{j}"), vec![1, out, 1]);
            }
            rb += 1;
        }
        ch = out;
    }
    t.conv1d("decoder.generator.conv_post", c.n_fft_bins, ch, 7, true);
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
