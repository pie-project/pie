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
