//! V-JEPA 2: Transformers' `VJEPA2Model`.

use std::path::Path;

use super::clip::Tower;
use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A V-JEPA 2's dimensions, as its spec and its entry state them: its
/// encoder and its predictor.
#[derive(Clone, Copy, Debug)]
pub struct Vjepa2 {
    pub encoder: Tower,
    pub predictor: Tower,
    pub mask_tokens: u64,
}

/// A ViT block under `stem`, as V-JEPA 2 spells it.
fn block(t: &mut Tensors, stem: &str, c: &Tower) {
    let h = c.hidden;
    t.norm(&format!("{stem}.norm1"), h);
    for proj in ["query", "key", "value", "proj"] {
        t.linear(&format!("{stem}.attention.{proj}"), h, h);
    }
    t.norm(&format!("{stem}.norm2"), h);
    t.linear(&format!("{stem}.mlp.fc1"), h, c.inter);
    t.linear(&format!("{stem}.mlp.fc2"), c.inter, h);
}

/// A V-JEPA 2 checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn vjepa2_checkpoint_with(
    dir: &Path,
    c: &Vjepa2,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let (h, ph) = (c.encoder.hidden, c.predictor.hidden);
    t.put(
        "encoder.embeddings.patch_embeddings.proj.weight",
        &[h, 3, 2, 16, 16],
    );
    t.put("encoder.embeddings.patch_embeddings.proj.bias", &[h]);
    for l in 0..c.encoder.layers {
        block(&mut t, &format!("encoder.layer.{l}"), &c.encoder);
    }
    t.norm("encoder.layernorm", h);
    t.put(
        "predictor.embeddings.mask_tokens",
        &[c.mask_tokens, 1, 1, ph],
    );
    t.linear("predictor.embeddings.predictor_embeddings", h, ph);
    for l in 0..c.predictor.layers {
        block(&mut t, &format!("predictor.layer.{l}"), &c.predictor);
    }
    t.norm("predictor.layernorm", ph);
    t.linear("predictor.proj", ph, h);
    t.written(dir, edit)
}

/// [`vjepa2_checkpoint_with`], unedited.
pub fn vjepa2_checkpoint(dir: &Path, c: &Vjepa2, stored: Stored) -> ztensor::Source {
    vjepa2_checkpoint_with(dir, c, stored, |_| {})
}
