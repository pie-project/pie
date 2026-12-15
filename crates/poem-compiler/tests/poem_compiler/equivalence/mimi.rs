//! Mimi fixtures: a checkpoint of a codec's dimensions as Transformers
//! spells it (`MimiModel`), its values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Mimi codec's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Mimi {
    pub layers: u64,
    pub hidden: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub num_filters: u64,
    pub ratios: &'static [u64],
    pub codebook_dim: u64,
    pub codebook_size: u64,
    pub semantic_books: u64,
    pub acoustic_books: u64,
}

pub fn mimi_checkpoint(dir: &Path, c: &Mimi) -> ztensor::Source {
    mimi_checkpoint_with(dir, c, |_| {})
}

pub fn mimi_checkpoint_with(
    dir: &Path,
    c: &Mimi,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    // The codebooks' running sums are buffers the release keeps in f32; the
    // older package casts them to the deployment's dtype, so it reads none
    // stored bf16.
    let mut put = |name: String, shape: Vec<u64>| {
        let dtype = if name.ends_with(".embed_sum") || name.ends_with(".cluster_usage") {
            "F32"
        } else {
            "BF16"
        };
        tensors.push((name, shape, dtype));
    };
    let conv = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
        put(format!("{stem}.bias"), vec![shape[0]]);
        put(format!("{stem}.weight"), shape);
    };
    let h = c.hidden;
    let n = c.ratios.len() as u64;
    let mut ch = c.num_filters;
    conv(&mut put, "encoder.layers.0.conv".into(), vec![ch, 1, 7]);
    for (i, r) in c.ratios.iter().rev().enumerate() {
        let i = i as u64;
        let rb = 3 * i + 1;
        conv(
            &mut put,
            format!("encoder.layers.{rb}.block.1.conv"),
            vec![ch / 2, ch, 3],
        );
        conv(
            &mut put,
            format!("encoder.layers.{rb}.block.3.conv"),
            vec![ch, ch / 2, 1],
        );
        conv(
            &mut put,
            format!("encoder.layers.{}.conv", 3 * i + 3),
            vec![2 * ch, ch, 2 * r],
        );
        ch *= 2;
    }
    conv(
        &mut put,
        format!("encoder.layers.{}.conv", 3 * n + 2),
        vec![h, ch, 3],
    );
    let hd = c.head_dim;
    for tf in ["encoder_transformer", "decoder_transformer"] {
        for l in 0..c.layers {
            let p = |leaf: &str| format!("{tf}.layers.{l}.{leaf}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                put(p(&format!("{norm}.weight")), vec![h]);
                put(p(&format!("{norm}.bias")), vec![h]);
            }
            put(p("self_attn.q_proj.weight"), vec![c.heads * hd, h]);
            put(p("self_attn.k_proj.weight"), vec![c.kv_heads * hd, h]);
            put(p("self_attn.v_proj.weight"), vec![c.kv_heads * hd, h]);
            put(p("self_attn.o_proj.weight"), vec![h, c.heads * hd]);
            put(p("self_attn_layer_scale.scale"), vec![h]);
            put(p("mlp.fc1.weight"), vec![c.inter, h]);
            put(p("mlp.fc2.weight"), vec![h, c.inter]);
            put(p("mlp_layer_scale.scale"), vec![h]);
        }
    }
    put("downsample.conv.weight".into(), vec![h, h, 4]);
    put("upsample.conv.weight".into(), vec![h, 1, 4]);
    for (q, books) in [
        ("semantic", c.semantic_books),
        ("acoustic", c.acoustic_books),
    ] {
        let s = format!("quantizer.{q}_residual_vector_quantizer.");
        put(format!("{s}input_proj.weight"), vec![c.codebook_dim, h, 1]);
        put(format!("{s}output_proj.weight"), vec![h, c.codebook_dim, 1]);
        for k in 0..books {
            let b = format!("{s}layers.{k}.codebook.");
            put(
                format!("{b}embed_sum"),
                vec![c.codebook_size, c.codebook_dim],
            );
            put(format!("{b}cluster_usage"), vec![c.codebook_size]);
        }
    }
    conv(&mut put, "decoder.layers.0.conv".into(), vec![ch, h, 7]);
    for (i, r) in c.ratios.iter().enumerate() {
        let i = i as u64;
        let c_out = ch / 2;
        put(
            format!("decoder.layers.{}.conv.weight", 3 * i + 2),
            vec![ch, c_out, 2 * r],
        );
        put(
            format!("decoder.layers.{}.conv.bias", 3 * i + 2),
            vec![c_out],
        );
        let rb = 3 * i + 3;
        conv(
            &mut put,
            format!("decoder.layers.{rb}.block.1.conv"),
            vec![c_out / 2, c_out, 3],
        );
        conv(
            &mut put,
            format!("decoder.layers.{rb}.block.3.conv"),
            vec![c_out, c_out / 2, 1],
        );
        ch = c_out;
    }
    conv(
        &mut put,
        format!("decoder.layers.{}.conv", 3 * n + 2),
        vec![1, ch, 3],
    );
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
