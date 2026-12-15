//! Haru's fixture checkpoints: Hugging Face's names (`lm.*`, the audio
//! projectors, `head.*`, `codec.*`), bf16 but for the recurrences' f32
//! decays and norms and the codec's f32 conv biases, each value zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Haru model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Haru {
    pub layers: u64,
    pub vocab: u64,
    pub inter: u64,
    pub head_layers: u64,
    pub head_inter: u64,
    pub codec_dims: &'static [u64],
    pub dec_depths: &'static [u64],
    pub enc_depths: &'static [u64],
    pub kernels: &'static [u64],
}

pub const HARU_4B: Haru = Haru {
    layers: 32,
    vocab: 248_320,
    inter: 9216,
    head_layers: 4,
    head_inter: 7680,
    codec_dims: &[2048, 1024, 512, 256, 128, 64, 32],
    dec_depths: &[8, 3, 3, 3, 3, 3, 3],
    enc_depths: &[3, 3, 3, 3, 3, 3, 8],
    kernels: &[16, 10, 10, 8, 4, 4],
};

pub const HARU_4B_MINI: Haru = Haru {
    layers: 4,
    vocab: 32768,
    inter: 4096,
    head_layers: 2,
    head_inter: 2048,
    codec_dims: &[256, 128, 64],
    dec_depths: &[2, 1, 1],
    enc_depths: &[1, 1, 2],
    kernels: &[8, 4],
};

const H: u64 = 2560;
const LATENT: u64 = 64;
const HEAD_DIM: u64 = 256;
const Q_HEADS: u64 = 16;
const KV_HEADS: u64 = 4;
const K_HEADS: u64 = 16;
const V_HEADS: u64 = 32;
const K_DIM: u64 = 128;
const V_DIM: u64 = 128;
const CONV: u64 = 4;

/// A Haru checkpoint of dimensions `c`, its tensors edited by `edit`
/// before it is written.
pub fn haru_checkpoint(dir: &Path, c: &Haru, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put("lm.embed_tokens.weight".into(), vec![c.vocab, H], "BF16");
    put("lm.norm.weight".into(), vec![H], "BF16");
    for l in 0..c.layers {
        let n = |leaf: &str| format!("lm.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![H], "BF16");
        put(n("post_attention_layernorm.weight"), vec![H], "BF16");
        if (l + 1) % 4 == 0 {
            put(
                n("self_attn.q_proj.weight"),
                vec![2 * Q_HEADS * HEAD_DIM, H],
                "BF16",
            );
            put(
                n("self_attn.k_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, H],
                "BF16",
            );
            put(
                n("self_attn.v_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, H],
                "BF16",
            );
            put(
                n("self_attn.o_proj.weight"),
                vec![H, Q_HEADS * HEAD_DIM],
                "BF16",
            );
            put(n("self_attn.q_norm.weight"), vec![HEAD_DIM], "BF16");
            put(n("self_attn.k_norm.weight"), vec![HEAD_DIM], "BF16");
        } else {
            let (kw, vw) = (K_HEADS * K_DIM, V_HEADS * V_DIM);
            put(
                n("linear_attn.in_proj_qkv.weight"),
                vec![2 * kw + vw, H],
                "BF16",
            );
            put(n("linear_attn.in_proj_z.weight"), vec![vw, H], "BF16");
            put(n("linear_attn.in_proj_b.weight"), vec![V_HEADS, H], "BF16");
            put(n("linear_attn.in_proj_a.weight"), vec![V_HEADS, H], "BF16");
            put(
                n("linear_attn.conv1d.weight"),
                vec![2 * kw + vw, 1, CONV],
                "BF16",
            );
            put(n("linear_attn.dt_bias"), vec![V_HEADS], "BF16");
            put(n("linear_attn.A_log"), vec![V_HEADS], "F32");
            put(n("linear_attn.norm.weight"), vec![V_DIM], "F32");
            put(n("linear_attn.out_proj.weight"), vec![H, vw], "BF16");
        }
        put(n("mlp.gate_proj.weight"), vec![c.inter, H], "BF16");
        put(n("mlp.up_proj.weight"), vec![c.inter, H], "BF16");
        put(n("mlp.down_proj.weight"), vec![H, c.inter], "BF16");
    }
    for p in ["user_audio_proj", "model_audio_proj"] {
        put(format!("{p}.fc1.weight"), vec![H, LATENT], "BF16");
        put(format!("{p}.fc1.bias"), vec![H], "BF16");
        put(format!("{p}.fc2.weight"), vec![H, H], "BF16");
        put(format!("{p}.fc2.bias"), vec![H], "BF16");
        put(format!("{p}.norm.weight"), vec![H], "BF16");
    }
    put("head.latent_proj.weight".into(), vec![H, LATENT], "BF16");
    put("head.cond_proj.weight".into(), vec![H, H], "BF16");
    for t in ["t_embed", "dt_embed", "h_embed", "omega_embed"] {
        put(format!("head.{t}.fc1.weight"), vec![H, 256], "BF16");
        put(format!("head.{t}.fc2.weight"), vec![H, H], "BF16");
    }
    for i in 0..c.head_layers {
        let p = |leaf: &str| format!("head.layers.{i}.{leaf}");
        put(p("norm.weight"), vec![H], "BF16");
        put(p("ada.weight"), vec![3 * H, H], "BF16");
        put(p("ffn.gate_proj.weight"), vec![c.head_inter, H], "BF16");
        put(p("ffn.up_proj.weight"), vec![c.head_inter, H], "BF16");
        put(p("ffn.down_proj.weight"), vec![H, c.head_inter], "BF16");
    }
    put("head.final.ada.weight".into(), vec![2 * H, H], "BF16");
    put("head.final.proj.weight".into(), vec![LATENT, H], "BF16");
    let conv = |put: &mut dyn FnMut(String, Vec<u64>, &'static str),
                stem: String,
                cin: u64,
                cout: u64,
                taps: u64| {
        put(format!("{stem}.weight"), vec![cout, cin, taps], "BF16");
        put(format!("{stem}.bias"), vec![cout], "F32");
    };
    let block = |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, dim: u64| {
        conv(put, format!("{stem}.conv"), 1, dim, 7);
        put(format!("{stem}.norm.weight"), vec![dim], "BF16");
        put(format!("{stem}.gamma"), vec![dim], "BF16");
        put(format!("{stem}.ffn_norm.weight"), vec![dim], "BF16");
        put(format!("{stem}.fc1.weight"), vec![4 * dim, dim], "BF16");
        put(format!("{stem}.fc1.bias"), vec![4 * dim], "BF16");
        put(format!("{stem}.fc2.weight"), vec![dim, 4 * dim], "BF16");
        put(format!("{stem}.fc2.bias"), vec![dim], "BF16");
        put(format!("{stem}.ffn_gamma"), vec![dim], "BF16");
    };
    let dims = c.codec_dims;
    conv(&mut put, "codec.decoder.stem".into(), LATENT, dims[0], 7);
    for (s, (&d, &n)) in dims.iter().zip(c.dec_depths).enumerate() {
        for b in 0..n {
            block(&mut put, format!("codec.decoder.stages.{s}.{b}"), d);
        }
    }
    for (i, &k) in c.kernels.iter().enumerate() {
        conv(
            &mut put,
            format!("codec.decoder.up.{i}"),
            dims[i],
            dims[i + 1],
            k,
        );
    }
    conv(
        &mut put,
        "codec.decoder.head".into(),
        dims[dims.len() - 1],
        1,
        7,
    );
    let enc: Vec<u64> = dims.iter().rev().copied().collect();
    let enc_kernels: Vec<u64> = c.kernels.iter().rev().copied().collect();
    conv(&mut put, "codec.encoder.stem".into(), 1, enc[0], 7);
    for (s, (&d, &n)) in enc.iter().zip(c.enc_depths).enumerate() {
        for b in 0..n {
            block(&mut put, format!("codec.encoder.stages.{s}.{b}"), d);
        }
    }
    for (i, &k) in enc_kernels.iter().enumerate() {
        conv(
            &mut put,
            format!("codec.encoder.down.{i}"),
            enc[i],
            enc[i + 1],
            k,
        );
    }
    conv(
        &mut put,
        "codec.encoder.head".into(),
        enc[enc.len() - 1],
        LATENT,
        7,
    );
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
