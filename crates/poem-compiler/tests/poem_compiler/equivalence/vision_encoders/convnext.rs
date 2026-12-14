//! ConvNeXt: timm's `convnext_*.fb_in1k`, or Transformers'
//! `ConvNextForImageClassification`.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A ConvNeXt's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Convnext {
    pub depths: [u64; 4],
    pub dims: [u64; 4],
    pub classes: u64,
}

/// How a ConvNeXt checkpoint spells its tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvnextLayout {
    Timm,
    /// Transformers', under `convnext.` (`true`) or at the root.
    Hf(bool),
}

/// A ConvNeXt checkpoint of dimensions `c` laid out as `layout`, stored at
/// `stored`, its tensors edited by `edit`.
pub fn convnext_checkpoint_with(
    dir: &Path,
    c: &Convnext,
    layout: ConvnextLayout,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let d = c.dims;
    let timm = layout == ConvnextLayout::Timm;
    let p = if layout == ConvnextLayout::Hf(true) {
        "convnext."
    } else {
        ""
    };
    let conv = |t: &mut Tensors, stem: &str, shape: &[u64]| {
        t.put(format!("{stem}.weight"), shape);
        t.put(format!("{stem}.bias"), &[shape[0]]);
    };
    let (stem_conv, stem_norm) = if timm {
        ("stem.0".to_string(), "stem.1".to_string())
    } else {
        (
            format!("{p}embeddings.patch_embeddings"),
            format!("{p}embeddings.layernorm"),
        )
    };
    conv(&mut t, &stem_conv, &[d[0], 3, 4, 4]);
    t.norm(&stem_norm, d[0]);
    for s in 0..4 {
        let dim = d[s];
        if s > 0 {
            let (norm, down) = if timm {
                (
                    format!("stages.{s}.downsample.0"),
                    format!("stages.{s}.downsample.1"),
                )
            } else {
                (
                    format!("{p}encoder.stages.{s}.downsampling_layer.0"),
                    format!("{p}encoder.stages.{s}.downsampling_layer.1"),
                )
            };
            t.norm(&norm, d[s - 1]);
            conv(&mut t, &down, &[dim, d[s - 1], 2, 2]);
        }
        for b in 0..c.depths[s] {
            let n = |timm_leaf: &str, hf_leaf: &str| {
                if timm {
                    format!("stages.{s}.blocks.{b}.{timm_leaf}")
                } else {
                    format!("{p}encoder.stages.{s}.layers.{b}.{hf_leaf}")
                }
            };
            conv(&mut t, &n("conv_dw", "dwconv"), &[dim, 1, 7, 7]);
            t.norm(&n("norm", "layernorm"), dim);
            t.linear(&n("mlp.fc1", "pwconv1"), dim, 4 * dim);
            t.linear(&n("mlp.fc2", "pwconv2"), 4 * dim, dim);
            t.put(n("gamma", "layer_scale_parameter"), &[dim]);
        }
    }
    if timm {
        t.norm("head.norm", d[3]);
        t.linear("head.fc", d[3], c.classes);
    } else {
        t.norm(&format!("{p}layernorm"), d[3]);
        t.linear("classifier", d[3], c.classes);
    }
    t.written(dir, edit)
}

/// [`convnext_checkpoint_with`], unedited.
pub fn convnext_checkpoint(
    dir: &Path,
    c: &Convnext,
    layout: ConvnextLayout,
    stored: Stored,
) -> ztensor::Source {
    convnext_checkpoint_with(dir, c, layout, stored, |_| {})
}
