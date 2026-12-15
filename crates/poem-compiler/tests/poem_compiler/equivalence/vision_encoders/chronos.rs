//! Chronos-Bolt: Amazon's `ChronosBoltModelForForecasting`.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A Chronos-Bolt's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Chronos {
    pub layers: u64,
    pub d_model: u64,
    pub d_ff: u64,
    pub heads: u64,
}

/// A Chronos-Bolt checkpoint of dimensions `c` stored at `stored`, its
/// tensors edited by `edit`.
pub fn chronos_checkpoint_with(
    dir: &Path,
    c: &Chronos,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let (d, ff) = (c.d_model, c.d_ff);
    t.put("shared.weight", &[2, d]);
    for (stem, input, out) in [
        ("input_patch_embedding", 32, d),
        ("output_patch_embedding", d, 9 * 64),
    ] {
        t.linear(&format!("{stem}.hidden_layer"), input, ff);
        t.linear(&format!("{stem}.output_layer"), ff, out);
        t.linear(&format!("{stem}.residual_layer"), input, out);
    }
    let attn = |t: &mut Tensors, stem: &str| {
        for p in ["q", "k", "v", "o"] {
            t.put(format!("{stem}.{p}.weight"), &[d, d]);
        }
    };
    let ffn = |t: &mut Tensors, stem: &str| {
        t.put(format!("{stem}.DenseReluDense.wi.weight"), &[ff, d]);
        t.put(format!("{stem}.DenseReluDense.wo.weight"), &[d, ff]);
        t.put(format!("{stem}.layer_norm.weight"), &[d]);
    };
    for side in ["encoder", "decoder"] {
        t.put(
            format!("{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
            &[32, c.heads],
        );
        for l in 0..c.layers {
            let n = |leaf: &str| format!("{side}.block.{l}.layer.{leaf}");
            attn(&mut t, &n("0.SelfAttention"));
            t.put(n("0.layer_norm.weight"), &[d]);
            if side == "encoder" {
                ffn(&mut t, &n("1"));
            } else {
                attn(&mut t, &n("1.EncDecAttention"));
                t.put(n("1.layer_norm.weight"), &[d]);
                ffn(&mut t, &n("2"));
            }
        }
        t.put(format!("{side}.final_layer_norm.weight"), &[d]);
    }
    t.written(dir, edit)
}

/// [`chronos_checkpoint_with`], unedited.
pub fn chronos_checkpoint(dir: &Path, c: &Chronos, stored: Stored) -> ztensor::Source {
    chronos_checkpoint_with(dir, c, stored, |_| {})
}
