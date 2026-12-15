//! Depth Anything V2: Transformers' `DepthAnythingForDepthEstimation`.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A Depth Anything V2's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct DepthAnything2 {
    pub layers: u64,
    pub hidden: u64,
    pub inter: u64,
    pub grid_side: u64,
    pub neck: [u64; 4],
    pub fusion: u64,
    pub head: u64,
}

/// A Depth Anything V2 checkpoint of dimensions `c` stored at `stored`, its
/// tensors edited by `edit`.
pub fn depth_anything2_checkpoint_with(
    dir: &Path,
    c: &DepthAnything2,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let h = c.hidden;
    let conv = |t: &mut Tensors, stem: &str, shape: [u64; 4], bias: bool| {
        t.put(format!("{stem}.weight"), &shape);
        if bias {
            t.put(format!("{stem}.bias"), &[shape[0]]);
        }
    };
    t.put("backbone.embeddings.cls_token", &[1, 1, h]);
    t.put("backbone.embeddings.mask_token", &[1, h]);
    t.put(
        "backbone.embeddings.position_embeddings",
        &[1, 1 + c.grid_side * c.grid_side, h],
    );
    conv(
        &mut t,
        "backbone.embeddings.patch_embeddings.projection",
        [h, 3, 14, 14],
        true,
    );
    for l in 0..c.layers {
        let n = |leaf: &str| format!("backbone.encoder.layer.{l}.{leaf}");
        t.norm(&n("norm1"), h);
        for qkv in ["query", "key", "value"] {
            t.linear(&n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.linear(&n("attention.output.dense"), h, h);
        t.put(n("layer_scale1.lambda1"), &[h]);
        t.norm(&n("norm2"), h);
        t.linear(&n("mlp.fc1"), h, c.inter);
        t.linear(&n("mlp.fc2"), c.inter, h);
        t.put(n("layer_scale2.lambda1"), &[h]);
    }
    t.norm("backbone.layernorm", h);
    let (nh, fh) = (c.neck, c.fusion);
    for (i, &n) in nh.iter().enumerate() {
        let r = |leaf: &str| format!("neck.reassemble_stage.layers.{i}.{leaf}");
        conv(&mut t, &r("projection"), [n, h, 1, 1], true);
        conv(&mut t, &format!("neck.convs.{i}"), [fh, n, 3, 3], false);
    }
    // ConvTranspose2d stores `[in, out, k, k]`.
    let r = |i: u64, leaf: &str| format!("neck.reassemble_stage.layers.{i}.{leaf}");
    t.put(r(0, "resize.weight"), &[nh[0], nh[0], 4, 4]);
    t.put(r(0, "resize.bias"), &[nh[0]]);
    t.put(r(1, "resize.weight"), &[nh[1], nh[1], 2, 2]);
    t.put(r(1, "resize.bias"), &[nh[1]]);
    conv(&mut t, &r(3, "resize"), [nh[3], nh[3], 3, 3], true);
    for i in 0..4 {
        let f = |leaf: &str| format!("neck.fusion_stage.layers.{i}.{leaf}");
        for unit in ["residual_layer1", "residual_layer2"] {
            for which in ["convolution1", "convolution2"] {
                conv(&mut t, &f(&format!("{unit}.{which}")), [fh, fh, 3, 3], true);
            }
        }
        conv(&mut t, &f("projection"), [fh, fh, 1, 1], true);
    }
    conv(&mut t, "head.conv1", [fh / 2, fh, 3, 3], true);
    conv(&mut t, "head.conv2", [c.head, fh / 2, 3, 3], true);
    conv(&mut t, "head.conv3", [1, c.head, 1, 1], true);
    t.written(dir, edit)
}

/// [`depth_anything2_checkpoint_with`], unedited.
pub fn depth_anything2_checkpoint(
    dir: &Path,
    c: &DepthAnything2,
    stored: Stored,
) -> ztensor::Source {
    depth_anything2_checkpoint_with(dir, c, stored, |_| {})
}
