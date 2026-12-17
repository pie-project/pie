//! The vision encoders, dense predictors, video and 3D families: each read
//! whole from a release of its miniature, named as its published release
//! (Transformers', or timm's) names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

/// These families release f32.
fn tensors() -> Tensors {
    Tensors::new("").at(Dtype::F32)
}

/// A convolution's `.weight` `shape` and, with `bias`, its `.bias`.
fn conv(t: &mut Tensors, stem: &str, shape: &[usize], bias: bool) {
    t.put(format!("{stem}.weight"), shape);
    if bias {
        t.put(format!("{stem}.bias"), &[shape[0]]);
    }
}

#[test]
fn vit() {
    // `vit(size=mini)`, as a bare `ViTModel` beside its classifier.
    let (layers, h, inter, patch, side, classes) = (2, 256, 512, 16, 8, 1000);
    let mut t = tensors();
    conv(
        &mut t,
        "embeddings.patch_embeddings.projection",
        &[h, 3, patch, patch],
        true,
    );
    t.put("embeddings.cls_token", &[1, 1, h]);
    t.put("embeddings.position_embeddings", &[1, 1 + side * side, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("encoder.layer.{l}.{leaf}");
        t.norm(n("layernorm_before"), h);
        for qkv in ["query", "key", "value"] {
            t.biased(n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.norm(n("layernorm_after"), h);
        t.biased(n("intermediate.dense"), inter, h);
        t.biased(n("output.dense"), h, inter);
    }
    t.norm("layernorm", h);
    t.biased("classifier", classes, h);
    reads_whole("vit.poem", &["size=mini"], &t.release());
}

#[test]
fn dino2() {
    // `dino2(size=mini)`: four registers, a GELU MLP, under `dinov2.`.
    let (layers, h, inter, patch, side, registers) = (2, 256, 512, 14, 8, 4);
    let mut t = tensors();
    let e = |leaf: &str| format!("dinov2.embeddings.{leaf}");
    conv(
        &mut t,
        &e("patch_embeddings.projection"),
        &[h, 3, patch, patch],
        true,
    );
    t.put(e("cls_token"), &[1, 1, h]);
    // (The release's `embeddings.mask_token`, for masked pretraining, is
    // left out: no forward reads it, so no importer does.)
    t.put(e("register_tokens"), &[1, registers, h]);
    t.put(e("position_embeddings"), &[1, 1 + side * side, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("dinov2.encoder.layer.{l}.{leaf}");
        t.norm(n("norm1"), h);
        for qkv in ["query", "key", "value"] {
            t.biased(n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.put(n("layer_scale1.lambda1"), &[h]);
        t.norm(n("norm2"), h);
        t.biased(n("mlp.fc1"), inter, h);
        t.biased(n("mlp.fc2"), h, inter);
        t.put(n("layer_scale2.lambda1"), &[h]);
    }
    t.norm("dinov2.layernorm", h);
    reads_whole("dino2.poem", &["size=mini"], &t.release());
}

#[test]
fn dino3() {
    // `dino3(size=mini)` as timm stores it: four registers, a GELU MLP.
    let (layers, h, inter, registers) = (2, 256, 512, 4);
    let mut t = tensors();
    conv(&mut t, "patch_embed.proj", &[h, 3, 16, 16], true);
    t.put("cls_token", &[1, 1, h]);
    t.put("reg_token", &[1, registers, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("blocks.{l}.{leaf}");
        t.norm(n("norm1"), h);
        t.put(n("attn.qkv.weight"), &[3 * h, h]);
        t.biased(n("attn.proj"), h, h);
        t.put(n("gamma_1"), &[h]);
        t.norm(n("norm2"), h);
        t.biased(n("mlp.fc1"), inter, h);
        t.biased(n("mlp.fc2"), h, inter);
        t.put(n("gamma_2"), &[h]);
    }
    t.norm("norm", h);
    reads_whole("dino3.poem", &["size=mini"], &t.release());
}

#[test]
fn convnext() {
    // `convnext(size=mini)` as Transformers' `ConvNextForImageClassification`.
    let (depths, d, classes) = ([1, 1, 2, 1], [64, 128, 128, 256], 1000);
    let mut t = tensors();
    let p = "convnext.";
    conv(
        &mut t,
        &format!("{p}embeddings.patch_embeddings"),
        &[d[0], 3, 4, 4],
        true,
    );
    t.norm(format!("{p}embeddings.layernorm"), d[0]);
    for s in 0..4 {
        let dim = d[s];
        if s > 0 {
            let down = |i: usize| format!("{p}encoder.stages.{s}.downsampling_layer.{i}");
            t.norm(down(0), d[s - 1]);
            conv(&mut t, &down(1), &[dim, d[s - 1], 2, 2], true);
        }
        for b in 0..depths[s] {
            let n = |leaf: &str| format!("{p}encoder.stages.{s}.layers.{b}.{leaf}");
            conv(&mut t, &n("dwconv"), &[dim, 1, 7, 7], true);
            t.norm(n("layernorm"), dim);
            t.biased(n("pwconv1"), 4 * dim, dim);
            t.biased(n("pwconv2"), dim, 4 * dim);
            t.put(n("layer_scale_parameter"), &[dim]);
        }
    }
    t.norm(format!("{p}layernorm"), d[3]);
    t.biased("classifier", classes, d[3]);
    reads_whole("convnext.poem", &["size=mini"], &t.release());
}
