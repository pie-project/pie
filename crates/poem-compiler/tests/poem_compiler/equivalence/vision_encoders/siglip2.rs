//! SigLIP and SigLIP 2: Transformers' `SiglipModel`.

use std::path::Path;

use super::clip::{Tower, encoder_layers};
use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A SigLIP's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Siglip {
    pub vocab: u64,
    pub text: Tower,
    pub vision: Tower,
    pub patch: u64,
    pub grid_side: u64,
    pub max_pos: u64,
    pub proj_dim: u64,
}

/// A SigLIP checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn siglip_checkpoint_with(
    dir: &Path,
    c: &Siglip,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let (th, vh) = (c.text.hidden, c.vision.hidden);
    t.put("logit_scale", &[1]);
    t.put("logit_bias", &[1]);
    t.put(
        "text_model.embeddings.token_embedding.weight",
        &[c.vocab, th],
    );
    t.put(
        "text_model.embeddings.position_embedding.weight",
        &[c.max_pos, th],
    );
    encoder_layers(&mut t, "text_model", &c.text);
    t.norm("text_model.final_layer_norm", th);
    t.linear("text_model.head", th, c.proj_dim);
    t.put(
        "vision_model.embeddings.patch_embedding.weight",
        &[vh, 3, c.patch, c.patch],
    );
    t.put("vision_model.embeddings.patch_embedding.bias", &[vh]);
    t.put(
        "vision_model.embeddings.position_embedding.weight",
        &[c.grid_side * c.grid_side, vh],
    );
    encoder_layers(&mut t, "vision_model", &c.vision);
    t.norm("vision_model.post_layernorm", vh);
    t.put("vision_model.head.probe", &[1, 1, vh]);
    t.put("vision_model.head.attention.in_proj_weight", &[3 * vh, vh]);
    t.put("vision_model.head.attention.in_proj_bias", &[3 * vh]);
    t.linear("vision_model.head.attention.out_proj", vh, vh);
    t.norm("vision_model.head.layernorm", vh);
    t.linear("vision_model.head.mlp.fc1", vh, c.vision.inter);
    t.linear("vision_model.head.mlp.fc2", c.vision.inter, vh);
    t.written(dir, edit)
}

/// [`siglip_checkpoint_with`], unedited.
pub fn siglip_checkpoint(dir: &Path, c: &Siglip, stored: Stored) -> ztensor::Source {
    siglip_checkpoint_with(dir, c, stored, |_| {})
}
