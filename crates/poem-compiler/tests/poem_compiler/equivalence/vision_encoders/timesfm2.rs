//! TimesFM: Google's 2.0 (`decoder.`, `horizon_ff_layer`) and 2.5
//! (`tokenizer`, `stacked_xf`, `output_projection_*`) safetensors.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A TimesFM's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Timesfm {
    pub layers: u64,
    pub hidden: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub patch_len: u64,
    pub horizon_len: u64,
    pub quantiles: u64,
    pub quantile_horizon_len: u64,
    /// TimesFM 2.0's frequency table's rows; 2.5 (none) else.
    pub freq_size: u64,
}

/// A TimesFM checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`: 2.0's where it has a frequency table, 2.5's else.
pub fn timesfm_checkpoint_with(
    dir: &Path,
    c: &Timesfm,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let h = c.hidden;
    let patch_in = 2 * c.patch_len;
    let point = c.horizon_len * c.quantiles;
    // A residual block under `stem`, its first layer `first`.
    let block = |t: &mut Tensors, stem: &str, first: &str, input: u64, out: u64, bias: bool| {
        for (leaf, i, o) in [
            (first, input, h),
            ("output_layer", h, out),
            ("residual_layer", input, out),
        ] {
            t.put(format!("{stem}.{leaf}.weight"), &[o, i]);
            if bias {
                t.put(format!("{stem}.{leaf}.bias"), &[o]);
            }
        }
    };
    if c.freq_size > 0 {
        t.put("decoder.freq_emb.weight", &[c.freq_size, h]);
        block(
            &mut t,
            "decoder.input_ff_layer",
            "input_layer",
            patch_in,
            h,
            true,
        );
        for l in 0..c.layers {
            let n = |leaf: &str| format!("decoder.layers.{l}.{leaf}");
            t.put(n("input_layernorm.weight"), &[h]);
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                t.linear(&n(&format!("self_attn.{proj}")), h, h);
            }
            t.put(n("self_attn.scaling"), &[c.head_dim]);
            t.norm(&n("mlp.layer_norm"), h);
            t.linear(&n("mlp.gate_proj"), h, c.inter);
            t.linear(&n("mlp.down_proj"), c.inter, h);
        }
        block(&mut t, "horizon_ff_layer", "input_layer", h, point, true);
    } else {
        block(&mut t, "tokenizer", "hidden_layer", patch_in, h, true);
        for l in 0..c.layers {
            let n = |leaf: &str| format!("stacked_xf.{l}.{leaf}");
            for norm in ["pre_attn_ln", "post_attn_ln", "pre_ff_ln", "post_ff_ln"] {
                t.put(n(&format!("{norm}.scale")), &[h]);
            }
            t.put(n("attn.qkv_proj.weight"), &[3 * h, h]);
            t.put(n("attn.query_ln.scale"), &[c.head_dim]);
            t.put(n("attn.key_ln.scale"), &[c.head_dim]);
            t.put(n("attn.per_dim_scale.per_dim_scale"), &[c.head_dim]);
            t.put(n("attn.out.weight"), &[h, h]);
            t.put(n("ff0.weight"), &[c.inter, h]);
            t.put(n("ff1.weight"), &[h, c.inter]);
        }
        block(
            &mut t,
            "output_projection_point",
            "hidden_layer",
            h,
            point,
            false,
        );
        block(
            &mut t,
            "output_projection_quantiles",
            "hidden_layer",
            h,
            c.quantile_horizon_len * c.quantiles,
            false,
        );
    }
    t.written(dir, edit)
}

/// [`timesfm_checkpoint_with`], unedited.
pub fn timesfm_checkpoint(dir: &Path, c: &Timesfm, stored: Stored) -> ztensor::Source {
    timesfm_checkpoint_with(dir, c, stored, |_| {})
}
