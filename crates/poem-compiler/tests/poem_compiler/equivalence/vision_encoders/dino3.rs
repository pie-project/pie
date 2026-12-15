//! DINOv3: timm's `vit_*_patch16_dinov3` as it is released.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A DINOv3's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Dino3 {
    pub layers: u64,
    pub hidden: u64,
    pub inter: u64,
    pub registers: u64,
    /// Its SwiGLU MLP, if any, as it is spelled.
    pub swiglu: Option<Swiglu>,
}

/// How a DINOv3 checkpoint spells its SwiGLU MLP.
#[derive(Clone, Copy, Debug)]
pub enum Swiglu {
    /// The reference's `w12`/`w3`.
    W12,
    /// One packed `fc1` and `fc2`.
    Packed,
    /// timm's own: the gate `fc1_g` and the value `fc1_x` apart, and
    /// `fc2` (as the 7B release spells it).
    Apart,
}

/// A DINOv3 checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn dino3_checkpoint_with(
    dir: &Path,
    c: &Dino3,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let mut t = Tensors::new(stored);
    t.put("patch_embed.proj.weight", &[h, 3, 16, 16]);
    t.put("patch_embed.proj.bias", &[h]);
    t.put("cls_token", &[1, 1, h]);
    t.put("reg_token", &[1, c.registers, h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("blocks.{l}.{leaf}");
        t.norm(&n("norm1"), h);
        t.put(n("attn.qkv.weight"), &[3 * h, h]);
        t.linear(&n("attn.proj"), h, h);
        t.put(n("gamma_1"), &[h]);
        t.norm(&n("norm2"), h);
        let (fc2, wide) = match c.swiglu {
            Some(Swiglu::W12) => ("mlp.w3", vec![("mlp.w12", 2 * c.inter)]),
            Some(Swiglu::Packed) => ("mlp.fc2", vec![("mlp.fc1", 2 * c.inter)]),
            Some(Swiglu::Apart) => (
                "mlp.fc2",
                vec![("mlp.fc1_g", c.inter), ("mlp.fc1_x", c.inter)],
            ),
            None => ("mlp.fc2", vec![("mlp.fc1", c.inter)]),
        };
        for (fc1, rows) in wide {
            t.linear(&n(fc1), h, rows);
        }
        t.linear(&n(fc2), c.inter, h);
        t.put(n("gamma_2"), &[h]);
    }
    t.norm("norm", h);
    t.written(dir, edit)
}

/// [`dino3_checkpoint_with`], unedited.
pub fn dino3_checkpoint(dir: &Path, c: &Dino3, stored: Stored) -> ztensor::Source {
    dino3_checkpoint_with(dir, c, stored, |_| {})
}
