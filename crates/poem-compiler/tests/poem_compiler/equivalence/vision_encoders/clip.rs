//! CLIP: Transformers' `CLIPModel`.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// One of CLIP's encoders: its depth, width and MLP width.
#[derive(Clone, Copy, Debug)]
pub struct Tower {
    pub layers: u64,
    pub hidden: u64,
    pub inter: u64,
}

/// A CLIP's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Clip {
    pub vocab: u64,
    pub text: Tower,
    pub vision: Tower,
    pub patch: u64,
    pub grid_side: u64,
    pub max_pos: u64,
    pub proj_dim: u64,
    /// Whether its vision encoder's first norm is spelled `pre_layrnorm`
    /// (OpenAI's releases) rather than `pre_layernorm`.
    pub layrnorm: bool,
}

/// An encoder's layers under `prefix`, as CLIP and SigLIP spell them.
pub fn encoder_layers(t: &mut Tensors, prefix: &str, c: &Tower) {
    let h = c.hidden;
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{prefix}.encoder.layers.{l}.{leaf}");
        t.norm(&n("layer_norm1"), h);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            t.linear(&n(&format!("self_attn.{proj}")), h, h);
        }
        t.norm(&n("layer_norm2"), h);
        t.linear(&n("mlp.fc1"), h, c.inter);
        t.linear(&n("mlp.fc2"), c.inter, h);
    }
}

/// A CLIP checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn clip_checkpoint_with(
    dir: &Path,
    c: &Clip,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let (th, vh) = (c.text.hidden, c.vision.hidden);
    t.put("logit_scale", &[]);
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
    t.put("text_projection.weight", &[c.proj_dim, th]);
    t.put("vision_model.embeddings.class_embedding", &[vh]);
    t.put(
        "vision_model.embeddings.patch_embedding.weight",
        &[vh, 3, c.patch, c.patch],
    );
    t.put(
        "vision_model.embeddings.position_embedding.weight",
        &[1 + c.grid_side * c.grid_side, vh],
    );
    let pre = if c.layrnorm {
        "vision_model.pre_layrnorm"
    } else {
        "vision_model.pre_layernorm"
    };
    t.norm(pre, vh);
    encoder_layers(&mut t, "vision_model", &c.vision);
    t.norm("vision_model.post_layernorm", vh);
    t.put("visual_projection.weight", &[c.proj_dim, vh]);
    t.written(dir, edit)
}

/// [`clip_checkpoint_with`], unedited.
pub fn clip_checkpoint(dir: &Path, c: &Clip, stored: Stored) -> ztensor::Source {
    clip_checkpoint_with(dir, c, stored, |_| {})
}
