//! Krea-2 comes in two layouts of one set of weights: under its makers' own
//! names, and as a diffusers pipeline (`transformer/`, `text_encoder/`,
//! `vae/` under a `model_index.json`), the one its repository publishes.
//! Each must land the same planes: a tensor is given the same values, its
//! own, in both, and a plane read of another tensor holds others.

use std::collections::BTreeMap;

use crate::release_values::{Held, Scratch, imported_as_stored, plane, seed, write_sparse};

const DIM: u64 = 256;
const TF_DIM: u64 = 256;
const INTER: u64 = 512;
const SMALL: &str = "krea2(size=12b,dim=256,heads=2,kv_heads=1,inter=512,dit_layers=1,tf_dim=256,tf_heads=2,tf_inter=512).poem";

/// A weight of a release: its makers' name, its pipeline's, its shape there.
type Twice = (String, String, Vec<u64>);

fn block(t: &mut Vec<Twice>, native: &str, pipeline: &str, dim: u64, kv: u64) {
    for (a, b, shape) in [
        ("prenorm.scale", "norm1.weight", vec![dim]),
        ("postnorm.scale", "norm2.weight", vec![dim]),
        ("attn.wq.weight", "attn.to_q.weight", vec![dim, dim]),
        ("attn.wk.weight", "attn.to_k.weight", vec![kv, dim]),
        ("attn.wv.weight", "attn.to_v.weight", vec![kv, dim]),
        ("attn.gate.weight", "attn.to_gate.weight", vec![dim, dim]),
        ("attn.wo.weight", "attn.to_out.0.weight", vec![dim, dim]),
        ("attn.qknorm.qnorm.scale", "attn.norm_q.weight", vec![128]),
        ("attn.qknorm.knorm.scale", "attn.norm_k.weight", vec![128]),
        ("mlp.gate.weight", "ff.gate.weight", vec![INTER, dim]),
        ("mlp.up.weight", "ff.up.weight", vec![INTER, dim]),
        ("mlp.down.weight", "ff.down.weight", vec![dim, INTER]),
    ] {
        t.push((format!("{native}.{a}"), format!("{pipeline}.{b}"), shape));
    }
}

fn transformer() -> Vec<Twice> {
    let mut t: Vec<Twice> = Vec::new();
    let mut one = |a: &str, b: &str, shape: &[u64]| t.push((a.into(), b.into(), shape.to_vec()));
    for (a, b, rows, cols) in [
        ("first", "img_in", DIM, 64),
        ("tmlp.0", "time_embed.linear_1", DIM, 256),
        ("tmlp.2", "time_embed.linear_2", DIM, DIM),
        ("tproj.1", "time_mod_proj", 6 * DIM, DIM),
        ("txtmlp.1", "txt_in.linear_1", DIM, TF_DIM),
        ("txtmlp.3", "txt_in.linear_2", DIM, DIM),
        ("last.linear", "final_layer.linear", 64, DIM),
    ] {
        one(
            &format!("{a}.weight"),
            &format!("{b}.weight"),
            &[rows, cols],
        );
        one(&format!("{a}.bias"), &format!("{b}.bias"), &[rows]);
    }
    one(
        "txtfusion.projector.weight",
        "text_fusion.projector.weight",
        &[1, 12],
    );
    one("txtmlp.0.scale", "txt_in.norm.weight", &[TF_DIM]);
    one("last.norm.scale", "final_layer.norm.weight", &[DIM]);
    one(
        "last.modulation.lin",
        "final_layer.scale_shift_table",
        &[2, DIM],
    );
    one(
        "blocks.0.mod.lin",
        "transformer_blocks.0.scale_shift_table",
        &[6, DIM],
    );
    for kind in ["layerwise_blocks", "refiner_blocks"] {
        for n in 0..2 {
            let (a, b) = (
                format!("txtfusion.{kind}.{n}"),
                format!("text_fusion.{kind}.{n}"),
            );
            block(&mut t, &a, &b, TF_DIM, TF_DIM);
        }
    }
    block(&mut t, "blocks.0", "transformer_blocks.0", DIM, DIM / 2);
    (t.into_iter())
        .map(|(a, b, shape)| (format!("dit.{a}"), format!("dit.{b}"), shape))
        .collect()
}

fn conv(t: &mut Vec<Twice>, native: &str, pipeline: &str, shape: &[u64]) {
    t.push((
        format!("vae.{native}.weight"),
        format!("vae.{pipeline}.weight"),
        shape.to_vec(),
    ));
    t.push((
        format!("vae.{native}.bias"),
        format!("vae.{pipeline}.bias"),
        vec![shape[0]],
    ));
}

fn resnet(t: &mut Vec<Twice>, native: &str, pipeline: &str, from: u64, to: u64) {
    for (a, b, ch) in [
        ("residual.0.gamma", "norm1.gamma", from),
        ("residual.3.gamma", "norm2.gamma", to),
    ] {
        t.push((
            format!("vae.{native}.{a}"),
            format!("vae.{pipeline}.{b}"),
            vec![ch, 1, 1, 1],
        ));
    }
    let at = |a: &str, b: &str| (format!("{native}.{a}"), format!("{pipeline}.{b}"));
    let (a, b) = at("residual.2", "conv1");
    conv(t, &a, &b, &[to, from, 3, 3, 3]);
    let (a, b) = at("residual.6", "conv2");
    conv(t, &a, &b, &[to, to, 3, 3, 3]);
    if from != to {
        let (a, b) = at("shortcut", "conv_shortcut");
        conv(t, &a, &b, &[to, from, 1, 1, 1]);
    }
}

/// The VAE, its levels counted through but in the pipeline's decoder.
fn vae() -> Vec<Twice> {
    let mut t = Vec::new();
    conv(&mut t, "conv1", "quant_conv", &[32, 32, 1, 1, 1]);
    conv(&mut t, "conv2", "post_quant_conv", &[16, 16, 1, 1, 1]);
    for (side, into, last, out) in [("encoder", [96, 3], 384, 32), ("decoder", [384, 16], 96, 3)] {
        let at = |a: &str| format!("{side}.{a}");
        conv(
            &mut t,
            &at("conv1"),
            &at("conv_in"),
            &[into[0], into[1], 3, 3, 3],
        );
        conv(
            &mut t,
            &at("head.2"),
            &at("conv_out"),
            &[out, last, 3, 3, 3],
        );
        t.push((
            format!("vae.{side}.head.0.gamma"),
            format!("vae.{side}.norm_out.gamma"),
            vec![last, 1, 1, 1],
        ));
        for (a, b) in [(0, 0), (2, 1)] {
            resnet(
                &mut t,
                &at(&format!("middle.{a}")),
                &at(&format!("mid_block.resnets.{b}")),
                384,
                384,
            );
        }
        let (a, b) = (at("middle.1"), at("mid_block.attentions.0"));
        conv(
            &mut t,
            &format!("{a}.to_qkv"),
            &format!("{b}.to_qkv"),
            &[1152, 384, 1, 1],
        );
        conv(
            &mut t,
            &format!("{a}.proj"),
            &format!("{b}.proj"),
            &[384, 384, 1, 1],
        );
        t.push((
            format!("vae.{a}.norm.gamma"),
            format!("vae.{b}.norm.gamma"),
            vec![384, 1, 1],
        ));
    }
    let (mut at, mut from) = (0, 96);
    for (level, to) in [96, 192, 384, 384].into_iter().enumerate() {
        for _ in 0..2 {
            let (a, b) = (
                format!("encoder.downsamples.{at}"),
                format!("encoder.down_blocks.{at}"),
            );
            resnet(&mut t, &a, &b, from, to);
            (at, from) = (at + 1, to);
        }
        if level < 3 {
            let (a, b) = (
                format!("encoder.downsamples.{at}.resample.1"),
                format!("encoder.down_blocks.{at}.resample.1"),
            );
            conv(&mut t, &a, &b, &[to, to, 3, 3]);
            at += 1;
        }
    }
    let (mut at, mut from) = (0, 384);
    for (level, to) in [384, 384, 192, 96].into_iter().enumerate() {
        for r in 0..3 {
            let (a, b) = (
                format!("decoder.upsamples.{at}"),
                format!("decoder.up_blocks.{level}.resnets.{r}"),
            );
            resnet(&mut t, &a, &b, from, to);
            (at, from) = (at + 1, to);
        }
        if level < 3 {
            let (a, b) = (
                format!("decoder.upsamples.{at}.resample.1"),
                format!("decoder.up_blocks.{level}.upsamplers.0.resample.1"),
            );
            conv(&mut t, &a, &b, &[to / 2, to, 3, 3]);
            (at, from) = (at + 1, to / 2);
        }
    }
    t
}

/// The text encoder, whose layers a pipeline names without `model.`.
fn text_encoder() -> Vec<Twice> {
    let (dim, q, kv, inter) = (2560, 4096, 1024, 9728);
    let mut t = vec![("embed_tokens.weight".to_string(), vec![151_936, dim])];
    for l in 0..35 {
        for (leaf, shape) in [
            ("input_layernorm", vec![dim]),
            ("post_attention_layernorm", vec![dim]),
            ("self_attn.q_proj", vec![q, dim]),
            ("self_attn.k_proj", vec![kv, dim]),
            ("self_attn.v_proj", vec![kv, dim]),
            ("self_attn.o_proj", vec![dim, q]),
            ("self_attn.q_norm", vec![128]),
            ("self_attn.k_norm", vec![128]),
            ("mlp.gate_proj", vec![inter, dim]),
            ("mlp.up_proj", vec![inter, dim]),
            ("mlp.down_proj", vec![dim, inter]),
        ] {
            t.push((format!("layers.{l}.{leaf}.weight"), shape));
        }
    }
    (t.into_iter())
        .map(|(name, shape)| {
            (
                format!("te.model.language_model.{name}"),
                format!("te.language_model.{name}"),
                shape,
            )
        })
        .collect()
}

/// As the release stores it: its transformer's projections and its text
/// encoder in bf16, the rest in f32.
fn dtype(native: &str) -> &'static str {
    let projection = ["attn.w", "attn.gate", "mlp."]
        .iter()
        .any(|leg| native.contains(leg));
    match native.starts_with("te.") || projection {
        true => "BF16",
        false => "F32",
    }
}

#[test]
fn krea_2_reads_the_makers_names_and_its_pipeline_s() {
    // Of each part, what a wrong name would swap with a tensor of its shape.
    let planes: BTreeMap<&str, &str> = [
        ("dit.blocks.0.mod_lin", "dit.blocks.0.mod.lin"),
        ("dit.blocks.0.gate", "dit.blocks.0.attn.gate.weight"),
        ("dit.blocks.0.wo", "dit.blocks.0.attn.wo.weight"),
        ("dit.blocks.0.mlp.gate", "dit.blocks.0.mlp.gate.weight"),
        ("dit.blocks.0.mlp.up", "dit.blocks.0.mlp.up.weight"),
        (
            "dit.txtfusion.refiners.1.wq",
            "dit.txtfusion.refiner_blocks.1.attn.wq.weight",
        ),
        (
            "dit.txtfusion.layerwise.1.wv",
            "dit.txtfusion.layerwise_blocks.1.attn.wv.weight",
        ),
        (
            "te.layers.34.q_norm.w",
            "te.model.language_model.layers.34.self_attn.q_norm.weight",
        ),
        (
            "vae.enc_dn_conv.1.w",
            "vae.encoder.downsamples.5.resample.1.weight",
        ),
        (
            "vae.enc_dn_res.3.1.conv2.w",
            "vae.encoder.downsamples.10.residual.6.weight",
        ),
        (
            "vae.dec_up_conv.1.w",
            "vae.decoder.upsamples.7.resample.1.weight",
        ),
        (
            "vae.dec_up_res.1.2.conv1.w",
            "vae.decoder.upsamples.6.residual.2.weight",
        ),
        (
            "vae.enc_mid.res1.conv1.w",
            "vae.encoder.middle.2.residual.2.weight",
        ),
    ]
    .into();
    let release: Vec<Twice> = [transformer(), text_encoder(), vae()].concat();
    let named: Vec<&str> = planes.keys().copied().collect();
    let [makers, pipeline] = [false, true].map(|pipeline| {
        let dir = Scratch::new("krea-2-layouts");
        let file = dir.0.join("model.safetensors");
        let name = |t: &Twice| if pipeline { &t.1 } else { &t.0 }.clone();
        let held: Vec<Held> = (release.iter())
            .map(|t| {
                // (the pipeline keeps a block's table a row a part)
                let shape = match t.0.ends_with(".mod.lin") && !pipeline {
                    true => vec![t.2.iter().product()],
                    false => t.2.clone(),
                };
                (name(t), shape, dtype(&t.0))
            })
            .collect();
        write_sparse(&file, &held);
        for (n, native) in planes.values().enumerate() {
            let t = (release.iter()).find(|t| t.0 == *native);
            let t = t.unwrap_or_else(|| panic!("no `{native}` in the release"));
            // (each its own values, the rest zeros: one read for another shows)
            seed(&file, &name(t), |i| {
                (i.wrapping_mul(2_654_435_761) >> 9) as u8 ^ (n as u8 * 17)
            });
        }
        imported_as_stored(SMALL, None, &dir.0, &named)
    });
    for (at, native) in &planes {
        let read = plane(&makers, at);
        assert!(read.iter().any(|&b| b != 0), "`{at}` holds not `{native}`");
        assert!(
            read == plane(&pipeline, at),
            "`{at}` differs between the layouts"
        );
    }
}
