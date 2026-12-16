//! Stable Audio fixtures: the release's single-file checkpoint
//! (`model.model.`, `conditioner.`, `pretransform.`) at a size's dimensions,
//! its values zero.

use std::path::Path;

use super::audio::Tensors;
use super::{Held, sparse_safetensors};

/// A Stable Audio model's dimensions, as its spec and its entry state them.
pub struct StableAudio {
    pub layers: u64,
    pub dim: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    pub cond_dim: u64,
    pub latent_dim: u64,
    pub fourier_dim: u64,
    pub audio_ch: u64,
    pub vae_channels: &'static [u64],
    pub vae_strides: &'static [u64],
    pub vae_dilations: u64,
}

pub const OPEN_1P0: StableAudio = StableAudio {
    layers: 24,
    dim: 1536,
    kv_heads: 12,
    head_dim: 64,
    ffn: 6144,
    cond_dim: 768,
    latent_dim: 64,
    fourier_dim: 128,
    audio_ch: 2,
    vae_channels: &[128, 128, 256, 512, 1024, 2048],
    vae_strides: &[2, 4, 4, 8, 8],
    vae_dilations: 3,
};

pub const MINI: StableAudio = StableAudio {
    layers: 2,
    dim: 256,
    kv_heads: 2,
    head_dim: 64,
    ffn: 512,
    cond_dim: 128,
    latent_dim: 64,
    fourier_dim: 32,
    audio_ch: 2,
    vae_channels: &[32, 32, 64],
    vae_strides: &[2, 4],
    vae_dilations: 2,
};

pub fn stable_audio_checkpoint(dir: &Path, c: &StableAudio) -> ztensor::Source {
    stable_audio_checkpoint_with(dir, c, |_| {})
}

fn snake(t: &mut Tensors, p: &str, ch: u64) {
    t.put(format!("{p}.alpha"), vec![ch]);
    t.put(format!("{p}.beta"), vec![ch]);
}

fn res_unit(t: &mut Tensors, p: &str, ch: u64) {
    snake(t, &format!("{p}.layers.0"), ch);
    t.conv1d(format!("{p}.layers.1"), ch, ch, 7, true);
    snake(t, &format!("{p}.layers.2"), ch);
    t.conv1d(format!("{p}.layers.3"), ch, ch, 1, true);
}

pub fn stable_audio_checkpoint_with(
    dir: &Path,
    c: &StableAudio,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new("");
    let (d, fd, cd, lat) = (c.dim, c.fourier_dim, c.cond_dim, c.latent_dim);
    for n in ["seconds_start", "seconds_total"] {
        let p = format!("conditioner.conditioners.{n}.embedder.embedding.");
        t.put(format!("{p}0.weights"), vec![fd]);
        t.biased(format!("{p}1"), cd, 2 * fd + 1);
    }
    let m = "model.model.";
    t.put(format!("{m}timestep_features.weight"), vec![fd, 1]);
    t.biased(format!("{m}to_timestep_embed.0"), d, 2 * fd);
    t.biased(format!("{m}to_timestep_embed.2"), d, d);
    t.linear(format!("{m}to_cond_embed.0"), cd, cd);
    t.linear(format!("{m}to_cond_embed.2"), cd, cd);
    t.linear(format!("{m}to_global_embed.0"), d, 2 * cd);
    t.linear(format!("{m}to_global_embed.2"), d, d);
    t.put(format!("{m}preprocess_conv.weight"), vec![lat, lat, 1]);
    t.put(format!("{m}postprocess_conv.weight"), vec![lat, lat, 1]);
    t.linear(format!("{m}transformer.project_in"), d, lat);
    t.linear(format!("{m}transformer.project_out"), lat, d);
    for i in 0..c.layers {
        let p = format!("{m}transformer.layers.{i}.");
        for n in ["pre_norm", "cross_attend_norm", "ff_norm"] {
            t.put(format!("{p}{n}.gamma"), vec![d]);
            t.put(format!("{p}{n}.beta"), vec![d]);
        }
        t.linear(format!("{p}self_attn.to_qkv"), 3 * d, d);
        t.linear(format!("{p}self_attn.to_out"), d, d);
        t.linear(format!("{p}cross_attn.to_q"), d, d);
        t.linear(
            format!("{p}cross_attn.to_kv"),
            2 * c.kv_heads * c.head_dim,
            cd,
        );
        t.linear(format!("{p}cross_attn.to_out"), d, d);
        t.biased(format!("{p}ff.ff.0.proj"), 2 * c.ffn, d);
        t.biased(format!("{p}ff.ff.2"), d, c.ffn);
    }

    let chs = c.vae_channels;
    let e = "pretransform.model.encoder.layers.";
    t.conv1d(format!("{e}0"), chs[0], c.audio_ch, 7, true);
    for (i, &st) in c.vae_strides.iter().enumerate() {
        let (cin, cout) = (chs[i], chs[i + 1]);
        let b = format!("{e}{}.layers.", i + 1);
        for j in 0..c.vae_dilations {
            res_unit(&mut t, &format!("{b}{j}"), cin);
        }
        snake(&mut t, &format!("{b}{}", c.vae_dilations), cin);
        t.conv1d(
            format!("{b}{}", c.vae_dilations + 1),
            cout,
            cin,
            2 * st,
            true,
        );
    }
    let nb = c.vae_strides.len();
    let last = *chs.last().expect("a channel");
    snake(&mut t, &format!("{e}{}", nb + 1), last);
    t.conv1d(format!("{e}{}", nb + 2), 2 * lat, last, 3, true);

    let dp = "pretransform.model.decoder.layers.";
    let rchs: Vec<u64> = chs.iter().rev().copied().collect();
    t.conv1d(format!("{dp}0"), rchs[0], lat, 7, true);
    for (i, &st) in c.vae_strides.iter().rev().enumerate() {
        let (cin, cout) = (rchs[i], rchs[i + 1]);
        let b = format!("{dp}{}.layers.", i + 1);
        snake(&mut t, &format!("{b}0"), cin);
        t.put(format!("{b}1.weight"), vec![cin, cout, 2 * st]);
        t.put(format!("{b}1.bias"), vec![cout]);
        for j in 0..c.vae_dilations {
            res_unit(&mut t, &format!("{b}{}", j + 2), cout);
        }
    }
    snake(&mut t, &format!("{dp}{}", nb + 1), rchs[nb]);
    t.conv1d(format!("{dp}{}", nb + 2), c.audio_ch, rchs[nb], 7, false);
    let mut tensors = t.held;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
