//! Qwen3-TTS fixtures: the release (`talker.` and its `code_predictor.`)
//! beside its speech tokenizer's decoder (`decoder.`), at a size's
//! dimensions, its values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// A Qwen3-TTS model's dimensions, as its spec and its entry state them.
pub struct Qwen3Tts {
    pub layers: u64,
    pub vocab: u64,
    pub text_width: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub pred_hidden: u64,
    pub pred_q_heads: u64,
    pub pred_kv_heads: u64,
    pub pred_head_dim: u64,
    pub pred_inter: u64,
    pub pred_layers: u64,
    pub talker_codes: u64,
    pub pred_books: u64,
    pub book_size: u64,
    pub codec_book: u64,
    pub codec_dim: u64,
    pub codec_latent: u64,
    pub codec_pre: u64,
    pub codec_hidden: u64,
    pub codec_heads: u64,
    pub codec_head_dim: u64,
    pub codec_inter: u64,
    pub codec_layers: u64,
    pub codec_up: &'static [u64],
    pub codec_width: u64,
    pub codec_rates: &'static [u64],
}

pub const QWEN3_TTS_1P7B: Qwen3Tts = Qwen3Tts {
    layers: 28,
    vocab: 151_936,
    text_width: 2048,
    hidden: 2048,
    q_heads: 16,
    kv_heads: 8,
    head_dim: 128,
    inter: 6144,
    pred_hidden: 1024,
    pred_q_heads: 16,
    pred_kv_heads: 8,
    pred_head_dim: 128,
    pred_inter: 3072,
    pred_layers: 5,
    talker_codes: 3072,
    pred_books: 15,
    book_size: 2048,
    codec_book: 2048,
    codec_dim: 256,
    codec_latent: 512,
    codec_pre: 1024,
    codec_hidden: 512,
    codec_heads: 16,
    codec_head_dim: 64,
    codec_inter: 1024,
    codec_layers: 8,
    codec_up: &[2, 2],
    codec_width: 1536,
    codec_rates: &[8, 5, 4, 3],
};

pub const QWEN3_TTS_0P6B: Qwen3Tts = Qwen3Tts {
    hidden: 1024,
    inter: 3072,
    ..QWEN3_TTS_1P7B
};

pub const QWEN3_TTS_1P7B_MINI: Qwen3Tts = Qwen3Tts {
    layers: 2,
    pred_layers: 2,
    codec_layers: 2,
    ..QWEN3_TTS_1P7B
};

pub fn qwen3_tts_checkpoint(dir: &Path, c: &Qwen3Tts) -> ztensor::Source {
    qwen3_tts_checkpoint_with(dir, c, |_| {})
}

/// A dense Qwen3 stack's layers and final norm under `p`.
#[allow(clippy::too_many_arguments)]
fn stack(t: &mut Tensors, p: &str, n: u64, h: u64, q: u64, kv: u64, hd: u64, inter: u64) {
    t.put(format!("{p}norm.weight"), vec![h]);
    for l in 0..n {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), vec![h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}self_attn.q_norm.weight"), vec![hd]);
        t.put(format!("{s}self_attn.k_norm.weight"), vec![hd]);
        t.put(format!("{s}post_attention_layernorm.weight"), vec![h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
}

fn snake(t: &mut Tensors, p: &str, ch: u64) {
    t.put_as(format!("{p}.alpha"), vec![ch], "F32");
    t.put_as(format!("{p}.beta"), vec![ch], "F32");
}

pub fn qwen3_tts_checkpoint_with(
    dir: &Path,
    c: &Qwen3Tts,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let h = c.hidden;
    t.put(
        "talker.model.text_embedding.weight",
        vec![c.vocab, c.text_width],
    );
    t.biased(
        "talker.text_projection.linear_fc1",
        c.text_width,
        c.text_width,
    );
    t.biased("talker.text_projection.linear_fc2", h, c.text_width);
    t.put(
        "talker.model.codec_embedding.weight",
        vec![c.talker_codes, h],
    );
    for j in 0..c.pred_books {
        t.put(
            format!("talker.code_predictor.model.codec_embedding.{j}.weight"),
            vec![c.book_size, h],
        );
        t.linear(
            format!("talker.code_predictor.lm_head.{j}"),
            c.book_size,
            c.pred_hidden,
        );
    }
    t.linear("talker.codec_head", c.talker_codes, h);
    if h != c.pred_hidden {
        t.biased(
            "talker.code_predictor.small_to_mtp_projection",
            c.pred_hidden,
            h,
        );
    }
    stack(
        &mut t,
        "talker.model.",
        c.layers,
        h,
        c.q_heads,
        c.kv_heads,
        c.head_dim,
        c.inter,
    );
    stack(
        &mut t,
        "talker.code_predictor.model.",
        c.pred_layers,
        c.pred_hidden,
        c.pred_q_heads,
        c.pred_kv_heads,
        c.pred_head_dim,
        c.pred_inter,
    );

    // The speech tokenizer's decoder.
    let d = "decoder.";
    let mut books = vec![format!("{d}quantizer.rvq_first.vq.layers.0._codebook")];
    books.extend(
        (0..c.pred_books).map(|k| format!("{d}quantizer.rvq_rest.vq.layers.{k}._codebook")),
    );
    for b in &books {
        t.put_as(format!("{b}.cluster_usage"), vec![c.codec_book], "F32");
        t.put_as(
            format!("{b}.embedding_sum"),
            vec![c.codec_book, c.codec_dim],
            "F32",
        );
    }
    for q in ["rvq_first", "rvq_rest"] {
        t.put(
            format!("{d}quantizer.{q}.output_proj.weight"),
            vec![c.codec_latent, c.codec_dim, 1],
        );
    }
    t.conv1d(
        format!("{d}pre_conv.conv"),
        c.codec_pre,
        c.codec_latent,
        3,
        true,
    );
    let p = format!("{d}pre_transformer.");
    let (ch, hd) = (c.codec_hidden, c.codec_head_dim);
    t.biased(format!("{p}input_proj"), ch, c.codec_pre);
    t.put(format!("{p}norm.weight"), vec![ch]);
    t.biased(format!("{p}output_proj"), c.codec_pre, ch);
    for l in 0..c.codec_layers {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), vec![ch]);
        t.linear(format!("{s}self_attn.q_proj"), c.codec_heads * hd, ch);
        t.linear(format!("{s}self_attn.k_proj"), c.codec_heads * hd, ch);
        t.linear(format!("{s}self_attn.v_proj"), c.codec_heads * hd, ch);
        t.linear(format!("{s}self_attn.o_proj"), ch, c.codec_heads * hd);
        t.put(format!("{s}self_attn_layer_scale.scale"), vec![ch]);
        t.put(format!("{s}post_attention_layernorm.weight"), vec![ch]);
        t.linear(format!("{s}mlp.gate_proj"), c.codec_inter, ch);
        t.linear(format!("{s}mlp.up_proj"), c.codec_inter, ch);
        t.linear(format!("{s}mlp.down_proj"), ch, c.codec_inter);
        t.put(format!("{s}mlp_layer_scale.scale"), vec![ch]);
    }
    let pre = c.codec_pre;
    for (i, &r) in c.codec_up.iter().enumerate() {
        let u = format!("{d}upsample.{i}.");
        t.conv1d(format!("{u}0.conv"), pre, pre, r, true);
        t.conv1d(format!("{u}1.dwconv.conv"), pre, 1, 7, true);
        t.norm(format!("{u}1.norm"), pre);
        t.biased(format!("{u}1.pwconv1"), 4 * pre, pre);
        t.biased(format!("{u}1.pwconv2"), pre, 4 * pre);
        t.put(format!("{u}1.gamma"), vec![pre]);
    }
    t.conv1d(format!("{d}decoder.0.conv"), c.codec_width, pre, 7, true);
    let mut c_in = c.codec_width;
    for (i, &r) in c.codec_rates.iter().enumerate() {
        let b = format!("{d}decoder.{}.block.", i + 1);
        let c_out = c_in / 2;
        snake(&mut t, &format!("{b}0"), c_in);
        t.put(format!("{b}1.conv.weight"), vec![c_in, c_out, 2 * r]);
        t.put(format!("{b}1.conv.bias"), vec![c_out]);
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
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
