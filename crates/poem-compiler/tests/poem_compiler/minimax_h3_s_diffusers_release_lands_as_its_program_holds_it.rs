//! MiniMax-H3 as diffusers releases it (a pipeline's `transformer`,
//! `text_encoder`, `vae` and `audio_vae` under `dit.`, `te.`, `vae.` and
//! `avae.`, the last's kernels weight-normed): each attention's q, k and v
//! apart, each feed-forward's packed input `[up | gate]`, each block's
//! adaLN rows shift before scale. Imported, a block's q, k and v land as
//! its one `qkv`, its feed-forward's halves as `[gate | up]`, and each
//! modality's six adaLN slices scale, shift, gate twice. Checked byte for
//! byte on a one-block miniature, each seeded tensor's every byte its own.

use crate::release_values::{Held, Scratch, bytes, imported_of, plane, seed, write_sparse};

const DIM: u64 = 5376;
const HEADS_WIDTH: u64 = 56 * 128;
const INTER: u64 = 14336;
const T_DIM: u64 = 2688;
const TE: u64 = 5120;
const MODALITIES: u64 = 3;
const VAE: u64 = 2048;

fn release() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str| t.push((name, shape, dtype));
    for (stem, rows, cols, dtype) in [
        ("proj_in", DIM, 96, "F32"),
        ("audio_proj_in", DIM, 32, "F32"),
        ("context_embedder", DIM, TE, "BF16"),
        ("time_embedder.linear_1", DIM, 256, "F32"),
        ("time_embedder.linear_2", T_DIM, DIM, "F32"),
        ("norm_out.linear", 2 * DIM, T_DIM, "BF16"),
        ("proj_out", 96, DIM, "F32"),
        ("audio_proj_out", 32, DIM, "F32"),
    ] {
        put(format!("dit.{stem}.weight"), vec![rows, cols], dtype);
        put(format!("dit.{stem}.bias"), vec![rows], dtype);
    }
    put("dit.norm_out.norm.weight".into(), vec![DIM], "BF16");
    put(
        "dit.token_refiner.final_norm.weight".into(),
        vec![DIM],
        "BF16",
    );
    let blocks = [
        "token_refiner.refiner_blocks.0",
        "token_refiner.refiner_blocks.1",
        "transformer_blocks.0",
    ];
    for stem in blocks {
        let at = |leaf: &str| format!("dit.{stem}.{leaf}");
        for leaf in ["norm1.weight", "norm2.weight"] {
            put(at(leaf), vec![DIM], "BF16");
        }
        for leaf in ["attn.norm_q.weight", "attn.norm_k.weight"] {
            put(at(leaf), vec![128], "BF16");
        }
        for leaf in ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"] {
            put(at(leaf), vec![HEADS_WIDTH, DIM], "BF16");
        }
        put(at("attn.to_out.0.weight"), vec![DIM, HEADS_WIDTH], "BF16");
        put(at("ff.net.0.proj.weight"), vec![2 * INTER, DIM], "BF16");
        put(at("ff.net.2.weight"), vec![DIM, INTER], "BF16");
    }
    let adaln = 6 * DIM * MODALITIES;
    put(
        "dit.transformer_blocks.0.adaln_proj.linear.weight".into(),
        vec![adaln, T_DIM],
        "BF16",
    );
    put(
        "dit.transformer_blocks.0.adaln_proj.linear.bias".into(),
        vec![adaln],
        "BF16",
    );
    put(
        "vae.post_quant_conv.weight".into(),
        vec![24, 24, 1, 1, 1],
        "F32",
    );
    put("vae.post_quant_conv.bias".into(), vec![24], "F32");
    put("vae.decoder.register_tokens".into(), vec![1, 4, VAE], "F32");
    for (stem, rows, cols) in [
        ("decoder.proj_in", VAE, 24),
        ("decoder.proj_out", 3072, VAE),
        ("decoder.transformer_blocks.0.attn.to_q", VAE, VAE),
        ("decoder.transformer_blocks.0.attn.to_k", VAE, VAE),
        ("decoder.transformer_blocks.0.attn.to_v", VAE, VAE),
        ("decoder.transformer_blocks.0.attn.to_out.0", VAE, VAE),
        ("decoder.transformer_blocks.0.ff.net.0.proj", 8 * VAE, VAE),
        ("decoder.transformer_blocks.0.ff.net.2", VAE, 4 * VAE),
    ] {
        put(format!("vae.{stem}.weight"), vec![rows, cols], "F32");
        put(format!("vae.{stem}.bias"), vec![rows], "F32");
    }
    for leaf in [
        "norm_out.weight",
        "norm_out.bias",
        "transformer_blocks.0.norm1.weight",
        "transformer_blocks.0.norm2.weight",
        "transformer_blocks.0.scale1",
        "transformer_blocks.0.scale2",
    ] {
        put(format!("vae.decoder.{leaf}"), vec![VAE], "F32");
    }
    let te = |leaf: &str| format!("te.model.language_model.{leaf}");
    put(te("embed_tokens.weight"), vec![151_936, TE], "BF16");
    put(te("norm.weight"), vec![TE], "BF16");
    let l = |leaf: &str| te(&format!("layers.0.{leaf}"));
    for leaf in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
        put(l(leaf), vec![TE], "BF16");
    }
    for leaf in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
        put(l(leaf), vec![128], "BF16");
    }
    put(l("self_attn.q_proj.weight"), vec![8192, TE], "BF16");
    put(l("self_attn.k_proj.weight"), vec![1024, TE], "BF16");
    put(l("self_attn.v_proj.weight"), vec![1024, TE], "BF16");
    put(l("self_attn.o_proj.weight"), vec![TE, 8192], "BF16");
    put(l("mlp.gate_proj.weight"), vec![25_600, TE], "BF16");
    put(l("mlp.up_proj.weight"), vec![25_600, TE], "BF16");
    put(l("mlp.down_proj.weight"), vec![TE, 25_600], "BF16");
    for (name, shape) in audio_vae().into_iter().chain(video_encoder()) {
        put(name, shape, "F32");
    }
    t
}

/// Its video VAE's encoder as its release holds it, f32.
fn video_encoder() -> Vec<(String, Vec<u64>)> {
    let mut t = Vec::new();
    let mut held = |stem: String, shape: Vec<u64>| {
        t.push((format!("vae.{stem}.bias"), vec![shape[0]]));
        t.push((format!("vae.{stem}.weight"), shape));
    };
    held("encoder.conv_in".into(), vec![128, 3, 3, 3, 3]);
    let mut c_in = 128;
    for (i, ch) in [128, 256, 256, 512, 512, 1024].into_iter().enumerate() {
        let down = format!("encoder.down_blocks.{i}");
        for r in 0..2 {
            let at = |leaf: &str| format!("{down}.resnets.{r}.{leaf}");
            held(at("norm1"), vec![c_in]);
            held(at("conv1"), vec![ch, c_in, 3, 3, 3]);
            held(at("norm2"), vec![ch]);
            held(at("conv2"), vec![ch, ch, 3, 3, 3]);
            if c_in != ch {
                held(at("conv_shortcut"), vec![ch, c_in, 1, 1, 1]);
            }
            c_in = ch;
        }
        if i < 4 {
            held(format!("{down}.downsamplers.0.conv"), vec![ch, ch, 3, 3, 3]);
        }
    }
    held("encoder.norm_out".into(), vec![1024]);
    held("encoder.conv_out".into(), vec![48, 1024, 3, 3, 3]);
    held("quant_conv".into(), vec![48, 48, 1, 1, 1]);
    t
}

/// Its audio VAE's decoder as its release holds it, f32: the 1x1
/// `dec_in_proj`, then BigVGAN's, each kernel a weight norm's `weight_g`
/// and `weight_v`, each anti-aliased activation its SnakeBeta's scales and
/// its two filters.
fn audio_vae() -> Vec<(String, Vec<u64>)> {
    let mut t = Vec::new();
    let mut normed = |stem: String, out: u64, c_in: u64, taps: u64, bias: Option<u64>| {
        t.push((format!("{stem}.weight_g"), vec![out, 1, 1]));
        t.push((format!("{stem}.weight_v"), vec![out, c_in, taps]));
        if let Some(n) = bias {
            t.push((format!("{stem}.bias"), vec![n]));
        }
    };
    let d = |leaf: &str| format!("avae.decoder.{leaf}");
    normed(d("conv_pre"), 1024, 2048, 7, Some(1024));
    let mut acts = Vec::new();
    for (i, k) in [9, 9, 4, 4, 4, 4, 4].into_iter().enumerate() {
        let c_in = 1024 >> i;
        let ch = c_in / 2;
        // (a transposed kernel `[in, out, taps]`, normed over its inputs)
        normed(d(&format!("ups.{i}.0")), c_in, ch, k, Some(ch));
        for (j, kernel) in [3, 7, 11].into_iter().enumerate() {
            let rb = d(&format!("resblocks.{}", 3 * i + j));
            for n in 0..3 {
                normed(format!("{rb}.convs1.{n}"), ch, ch, kernel, Some(ch));
                normed(format!("{rb}.convs2.{n}"), ch, ch, kernel, Some(ch));
            }
            acts.extend((0..6).map(|n| (format!("{rb}.activations.{n}"), ch)));
        }
    }
    acts.push((d("activation_post"), 8));
    normed(d("conv_post"), 1, 8, 7, None);
    for (stem, ch) in acts {
        t.push((format!("{stem}.act.alpha"), vec![ch]));
        t.push((format!("{stem}.act.beta"), vec![ch]));
        t.push((format!("{stem}.upsample.filter"), vec![1, 1, 12]));
        t.push((format!("{stem}.downsample.lowpass.filter"), vec![1, 1, 12]));
    }
    t.push(("avae.dec_in_proj.weight".into(), vec![2048, 32, 1]));
    t.push(("avae.dec_in_proj.bias".into(), vec![2048]));
    t
}

/// The statistics each VAE's config states of its latent's channels, its
/// components under their prefixes as a pipeline's are: seeded, not the
/// release's.
fn config() -> serde_json::Value {
    let stats = |n: usize, seed: f64| {
        let mean: Vec<f64> = (0..n).map(|i| (seed * (i + 1) as f64).sin()).collect();
        let std: Vec<f64> = (0..n)
            .map(|i| 0.5 + (seed * (i + 2) as f64).cos().abs())
            .collect();
        serde_json::json!({"latents_mean": mean, "latents_std": std})
    };
    serde_json::json!({"vae": stats(24, 0.37), "avae": stats(32, 0.61)})
}

/// The rows `[from, from + count)` of a `width`-byte-row plane.
fn rows(plane: &[u8], width: u64, from: u64, count: u64) -> &[u8] {
    let w = usize::try_from(width).unwrap();
    let (a, n) = (
        usize::try_from(from).unwrap(),
        usize::try_from(count).unwrap(),
    );
    &plane[a * w..(a + n) * w]
}

#[test]
fn minimax_h3_s_diffusers_release_lands_as_its_program_holds_it() {
    let dir = Scratch::new("minimax-h3-diffusers");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    std::fs::write(dir.0.join("config.json"), config().to_string()).unwrap();
    let block = "dit.transformer_blocks.0";
    let seeded = [
        "attn.to_q.weight",
        "attn.to_k.weight",
        "attn.to_v.weight",
        "ff.net.0.proj.weight",
        "adaln_proj.linear.weight",
    ];
    for (n, leaf) in seeded.iter().enumerate() {
        seed(&file, &format!("{block}.{leaf}"), |i| {
            ((i + 37 * n) % 251) as u8
        });
    }
    let src = |leaf: &str| bytes(&file, &format!("{block}.{leaf}"));
    let program =
        crate::programs::program("minimax_h3(blocks=1,size=fl2va,te_layers=1,vae_layers=1).poem");
    let planes = [
        "dit.blocks.0.attn.qkv",
        "dit.blocks.0.mlp.fc1",
        "dit.blocks.0.adaln.0.w",
    ];
    let sink = imported_of(program, poem::Dtype::Bf16, &dir.0, &planes);

    let qkv = [src(seeded[0]), src(seeded[1]), src(seeded[2])].concat();
    assert!(
        plane(&sink, planes[0]) == qkv.as_slice(),
        "q, k and v land as one qkv, in that order"
    );

    let packed = src(seeded[3]);
    let fc1 = [
        rows(&packed, 2 * DIM, INTER, INTER),
        rows(&packed, 2 * DIM, 0, INTER),
    ]
    .concat();
    assert!(
        plane(&sink, planes[1]) == fc1.as_slice(),
        "the feed-forward lands `[gate | up]`"
    );

    let ada = src(seeded[4]);
    let slice = |s: u64| rows(&ada, 2 * T_DIM, s * DIM, DIM);
    let video = [1, 0, 2, 4, 3, 5].map(slice).concat();
    assert!(
        plane(&sink, planes[2]) == video.as_slice(),
        "adaLN lands scale, shift, gate twice"
    );
}
