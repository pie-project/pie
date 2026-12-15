//! ViT: `ViTForImageClassification` as Transformers spells it.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A ViT's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Vit {
    pub layers: u64,
    pub hidden: u64,
    pub inter: u64,
    pub patch: u64,
    pub grid_side: u64,
    pub classes: u64,
    /// Whether the encoder sits under `vit.` (the classification model) or
    /// at the root (a bare `ViTModel` beside a classifier).
    pub prefixed: bool,
}

/// A ViT checkpoint of dimensions `c` stored at `stored`, its tensors edited
/// by `edit`.
pub fn vit_checkpoint_with(
    dir: &Path,
    c: &Vit,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if c.prefixed { "vit." } else { "" };
    let h = c.hidden;
    let mut t = Tensors::new(stored);
    let e = |leaf: &str| format!("{p}embeddings.{leaf}");
    t.put(
        e("patch_embeddings.projection.weight"),
        &[h, 3, c.patch, c.patch],
    );
    t.put(e("patch_embeddings.projection.bias"), &[h]);
    t.put(e("cls_token"), &[1, 1, h]);
    t.put(
        e("position_embeddings"),
        &[1, 1 + c.grid_side * c.grid_side, h],
    );
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}encoder.layer.{l}.{leaf}");
        t.norm(&n("layernorm_before"), h);
        for qkv in ["query", "key", "value"] {
            t.linear(&n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.linear(&n("attention.output.dense"), h, h);
        t.norm(&n("layernorm_after"), h);
        t.linear(&n("intermediate.dense"), h, c.inter);
        t.linear(&n("output.dense"), c.inter, h);
    }
    t.norm(&format!("{p}layernorm"), h);
    t.linear("classifier", h, c.classes);
    t.written(dir, edit)
}

/// [`vit_checkpoint_with`], unedited.
pub fn vit_checkpoint(dir: &Path, c: &Vit, stored: Stored) -> ztensor::Source {
    vit_checkpoint_with(dir, c, stored, |_| {})
}
