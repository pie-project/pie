//! DINOv2: `Dinov2Model` / `Dinov2WithRegistersModel` as Transformers
//! spells it.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A DINOv2's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Dino2 {
    pub layers: u64,
    pub hidden: u64,
    pub inter: u64,
    pub patch: u64,
    pub grid_side: u64,
    pub registers: u64,
    pub swiglu: bool,
    /// Whether the encoder sits under `dinov2.`.
    pub prefixed: bool,
}

/// A DINOv2 checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn dino2_checkpoint_with(
    dir: &Path,
    c: &Dino2,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if c.prefixed { "dinov2." } else { "" };
    let h = c.hidden;
    let mut t = Tensors::new(stored);
    let e = |leaf: &str| format!("{p}embeddings.{leaf}");
    t.put(
        e("patch_embeddings.projection.weight"),
        &[h, 3, c.patch, c.patch],
    );
    t.put(e("patch_embeddings.projection.bias"), &[h]);
    t.put(e("cls_token"), &[1, 1, h]);
    t.put(e("mask_token"), &[1, h]);
    if c.registers > 0 {
        t.put(e("register_tokens"), &[1, c.registers, h]);
    }
    t.put(
        e("position_embeddings"),
        &[1, 1 + c.grid_side * c.grid_side, h],
    );
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}encoder.layer.{l}.{leaf}");
        t.norm(&n("norm1"), h);
        for qkv in ["query", "key", "value"] {
            t.linear(&n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.linear(&n("attention.output.dense"), h, h);
        t.put(n("layer_scale1.lambda1"), &[h]);
        t.norm(&n("norm2"), h);
        if c.swiglu {
            t.linear(&n("mlp.weights_in"), h, 2 * c.inter);
            t.linear(&n("mlp.weights_out"), c.inter, h);
        } else {
            t.linear(&n("mlp.fc1"), h, c.inter);
            t.linear(&n("mlp.fc2"), c.inter, h);
        }
        t.put(n("layer_scale2.lambda1"), &[h]);
    }
    t.norm(&format!("{p}layernorm"), h);
    t.written(dir, edit)
}

/// [`dino2_checkpoint_with`], unedited.
pub fn dino2_checkpoint(dir: &Path, c: &Dino2, stored: Stored) -> ztensor::Source {
    dino2_checkpoint_with(dir, c, stored, |_| {})
}
