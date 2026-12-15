//! FastConformer fixtures (Parakeet, Nemotron ASR, Cohere Transcribe): a
//! checkpoint of a size's dimensions as its release spells it, values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A FastConformer speech model's dimensions, as its spec and its entry
/// state them.
#[derive(Clone, Copy, Debug)]
pub struct Conformer {
    pub vocab: u64,
    pub enc_dim: u64,
    pub heads: u64,
    pub enc_ffn: u64,
    pub enc_layers: u64,
    pub conv_ch: u64,
    pub sub_bands: u64,
    pub dec_dim: u64,
    pub dec_layers: u64,
    /// A TDT joint's duration classes (Parakeet), past the vocabulary.
    pub durations: u64,
    /// A seq2seq decoder's MLP width and its positions (Cohere).
    pub dec_ffn: u64,
    pub max_pos: u64,
    /// A language prompt's one-hot width and its projector's (Nemotron).
    pub prompts: u64,
    pub prompt_ffn: u64,
}

/// How a checkpoint spells a FastConformer model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Transformers' `ParakeetForTDT`.
    ParakeetHf,
    /// mlx-community's repack of Parakeet: NeMo's names, convolutions
    /// channels last, one LSTM bias.
    ParakeetMlx,
    /// Transformers' Nemotron-3.5 ASR.
    Nemotron,
    /// Cohere Transcribe's NeMo names.
    Cohere,
}

pub fn conformer_checkpoint(dir: &Path, c: &Conformer, layout: Layout) -> ztensor::Source {
    conformer_checkpoint_with(dir, c, layout, |_| {})
}

#[allow(clippy::too_many_lines)]
pub fn conformer_checkpoint_with(
    dir: &Path,
    c: &Conformer,
    layout: Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let (d, ch) = (c.enc_dim, c.conv_ch);
    let mlx = layout == Layout::ParakeetMlx;
    let cohere = layout == Layout::Cohere;
    let biased = cohere;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    // The subsampler: a stride-2 convolution, then two depthwise-separable.
    let (sub, stems): (&str, [&str; 5]) = match layout {
        Layout::ParakeetHf => (
            "encoder.subsampling.",
            ["layers.0", "layers.2", "layers.3", "layers.5", "layers.6"],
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
        ),
        Layout::ParakeetMlx | Layout::Cohere => (
            "encoder.pre_encode.",
            ["conv.0", "conv.2", "conv.3", "conv.5", "conv.6"],
        ),
    };
    for (i, stem) in stems.iter().enumerate() {
        let pointwise = i == 2 || i == 4;
        let shape = match (pointwise, mlx) {
            (false, false) => vec![ch, 1, 3, 3],
            (true, false) => vec![ch, ch, 1, 1],
            (false, true) => vec![ch, 3, 3, 1],
            (true, true) => vec![ch, 1, 1, ch],
        };
        put(format!("{sub}{stem}.weight"), shape);
        put(format!("{sub}{stem}.bias"), vec![ch]);
    }
    let out = match layout {
        Layout::ParakeetHf | Layout::Nemotron => "encoder.subsampling.linear",
        Layout::ParakeetMlx | Layout::Cohere => "encoder.pre_encode.out",
    };
    put(format!("{out}.weight"), vec![d, ch * c.sub_bands]);
    put(format!("{out}.bias"), vec![d]);
    let attn: [&str; 4] = match layout {
        Layout::ParakeetHf | Layout::Nemotron => ["q_proj", "k_proj", "v_proj", "o_proj"],
        Layout::ParakeetMlx | Layout::Cohere => ["linear_q", "linear_k", "linear_v", "linear_out"],
    };
    let (pos, biases) = match layout {
        Layout::ParakeetHf | Layout::Nemotron => ("relative_k_proj", ["bias_u", "bias_v"]),
        Layout::ParakeetMlx | Layout::Cohere => ("linear_pos", ["pos_bias_u", "pos_bias_v"]),
    };
    for l in 0..c.enc_layers {
        let p = |leaf: &str| format!("encoder.layers.{l}.{leaf}");
        let proj = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, o: u64, i: u64| {
            put(format!("{stem}.weight"), vec![o, i]);
            if biased {
                put(format!("{stem}.bias"), vec![o]);
            }
        };
        for norm in [
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
            "norm_out",
        ] {
            put(p(&format!("{norm}.weight")), vec![d]);
            put(p(&format!("{norm}.bias")), vec![d]);
        }
        for ff in ["feed_forward1", "feed_forward2"] {
            proj(&mut put, p(&format!("{ff}.linear1")), c.enc_ffn, d);
            proj(&mut put, p(&format!("{ff}.linear2")), d, c.enc_ffn);
        }
        for a in attn {
            proj(&mut put, p(&format!("self_attn.{a}")), d, d);
        }
        put(p(&format!("self_attn.{pos}.weight")), vec![d, d]);
        for bias in biases {
            put(p(&format!("self_attn.{bias}")), vec![c.heads, d / c.heads]);
        }
        put(p("conv.pointwise_conv1.weight"), vec![2 * d, d, 1]);
        put(p("conv.depthwise_conv.weight"), vec![d, 1, 9]);
        put(p("conv.pointwise_conv2.weight"), vec![d, d, 1]);
        if biased {
            put(p("conv.pointwise_conv1.bias"), vec![2 * d]);
            put(p("conv.depthwise_conv.bias"), vec![d]);
            put(p("conv.pointwise_conv2.bias"), vec![d]);
        }
        match layout {
            Layout::Nemotron => {
                put(p("conv.norm.weight"), vec![d]);
                put(p("conv.norm.bias"), vec![d]);
            }
            _ => {
                let bn = if layout == Layout::ParakeetHf {
                    "conv.norm"
                } else {
                    "conv.batch_norm"
                };
                for leaf in ["weight", "bias", "running_mean", "running_var"] {
                    put(p(&format!("{bn}.{leaf}")), vec![d]);
                }
            }
        }
    }
    let dd = c.dec_dim;
    match layout {
        Layout::ParakeetHf | Layout::Nemotron => {
            if c.prompts > 0 {
                let p = "prompt_projector.";
                put(
                    format!("{p}linear_1.weight"),
                    vec![c.prompt_ffn, d + c.prompts],
                );
                put(format!("{p}linear_1.bias"), vec![c.prompt_ffn]);
                put(format!("{p}linear_2.weight"), vec![d, c.prompt_ffn]);
                put(format!("{p}linear_2.bias"), vec![d]);
            }
            put("encoder_projector.weight".into(), vec![dd, d]);
            put("encoder_projector.bias".into(), vec![dd]);
            put("decoder.embedding.weight".into(), vec![c.vocab, dd]);
            for i in 0..c.dec_layers {
                for leg in ["ih", "hh"] {
                    put(format!("decoder.lstm.weight_{leg}_l{i}"), vec![4 * dd, dd]);
                    put(format!("decoder.lstm.bias_{leg}_l{i}"), vec![4 * dd]);
                }
            }
            put("decoder.decoder_projector.weight".into(), vec![dd, dd]);
            put("decoder.decoder_projector.bias".into(), vec![dd]);
            put("joint.head.weight".into(), vec![c.vocab + c.durations, dd]);
            put("joint.head.bias".into(), vec![c.vocab + c.durations]);
        }
        Layout::ParakeetMlx => {
            put("joint.enc.weight".into(), vec![dd, d]);
            put("joint.enc.bias".into(), vec![dd]);
            put("decoder.prediction.embed.weight".into(), vec![c.vocab, dd]);
            for i in 0..c.dec_layers {
                let s = format!("decoder.prediction.dec_rnn.lstm.{i}");
                put(format!("{s}.Wx"), vec![4 * dd, dd]);
                put(format!("{s}.Wh"), vec![4 * dd, dd]);
                put(format!("{s}.bias"), vec![4 * dd]);
            }
            put("joint.pred.weight".into(), vec![dd, dd]);
            put("joint.pred.bias".into(), vec![dd]);
            put(
                "joint.joint_net.2.weight".into(),
                vec![c.vocab + c.durations, dd],
            );
            put("joint.joint_net.2.bias".into(), vec![c.vocab + c.durations]);
        }
        Layout::Cohere => {
            put("encoder_decoder_proj.weight".into(), vec![dd, d]);
            put("encoder_decoder_proj.bias".into(), vec![dd]);
            let e = "transf_decoder._embedding.";
            put(format!("{e}token_embedding.weight"), vec![c.vocab, dd]);
            put(
                format!("{e}position_embedding.pos_enc"),
                vec![c.max_pos, dd],
            );
            put(format!("{e}layer_norm.weight"), vec![dd]);
            put(format!("{e}layer_norm.bias"), vec![dd]);
            let lin = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, o: u64, i: u64| {
                put(format!("{stem}.weight"), vec![o, i]);
                put(format!("{stem}.bias"), vec![o]);
            };
            for l in 0..c.dec_layers {
                let p = |leaf: &str| format!("transf_decoder._decoder.layers.{l}.{leaf}");
                for n in ["layer_norm_1", "layer_norm_2", "layer_norm_3"] {
                    put(p(&format!("{n}.weight")), vec![dd]);
                    put(p(&format!("{n}.bias")), vec![dd]);
                }
                for sub in ["first_sub_layer", "second_sub_layer"] {
                    for x in ["query_net", "key_net", "value_net", "out_projection"] {
                        lin(&mut put, p(&format!("{sub}.{x}")), dd, dd);
                    }
                }
                lin(&mut put, p("third_sub_layer.dense_in"), c.dec_ffn, dd);
                lin(&mut put, p("third_sub_layer.dense_out"), dd, c.dec_ffn);
            }
            put(
                "transf_decoder._decoder.final_layer_norm.weight".into(),
                vec![dd],
            );
            put(
                "transf_decoder._decoder.final_layer_norm.bias".into(),
                vec![dd],
            );
            put("log_softmax.mlp.layer0.weight".into(), vec![c.vocab, dd]);
            put("log_softmax.mlp.layer0.bias".into(), vec![c.vocab]);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
