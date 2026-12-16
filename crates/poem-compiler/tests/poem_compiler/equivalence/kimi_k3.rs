//! Fixture checkpoints of Kimi-K3: a release's tensors, as its safetensors
//! headers list them ([`super::releases`]), respelled as a bf16 or a
//! text-only copy, values zero.

use std::path::Path;

use super::releases::listed;
use super::{Held, sparse_safetensors};

/// Where transformers' names sit and how the experts' legs are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KimiLayout {
    /// Under `language_model.` (the release) or `model.` (a text-only cut).
    pub nested: bool,
    /// Each leg compressed-tensors MXFP4 (`.weight_packed` beside
    /// `.weight_scale`, as released), else bf16 `.weight`.
    pub packed: bool,
}

pub const RELEASE: KimiLayout = KimiLayout {
    nested: true,
    packed: true,
};
pub const BF16: KimiLayout = KimiLayout {
    nested: true,
    packed: false,
};
pub const FLAT: KimiLayout = KimiLayout {
    nested: false,
    packed: false,
};

/// The tensors of the release `entry` serves, laid out as `layout`. The
/// four-layer size has no release of its own: it is K3's first four layers.
pub fn kimi_release(entry: &str, layout: KimiLayout) -> Vec<Held> {
    let entry = entry.trim_end_matches(".poem");
    let layers = "language_model.model.layers.";
    let mut tensors = listed(if entry == "kimi_k3_l4" {
        "kimi_k3_2p8t"
    } else {
        entry
    });
    if entry == "kimi_k3_l4" {
        tensors.retain(|(name, ..)| {
            name.strip_prefix(layers)
                .and_then(|n| n.split_once('.'))
                .is_none_or(|(l, _)| l.parse::<u64>().unwrap() < 4)
        });
    }
    if !layout.packed {
        tensors.retain(|(name, ..)| !name.ends_with(".weight_scale"));
        for (name, shape, dtype) in &mut tensors {
            if let Some(stem) = name.strip_suffix(".weight_packed") {
                *name = format!("{stem}.weight");
                shape[1] *= 2;
                *dtype = "BF16";
            }
        }
    }
    if !layout.nested {
        tensors = tensors
            .into_iter()
            .filter_map(|(name, shape, dtype)| {
                let name = name.strip_prefix("language_model.")?.to_string();
                Some((name, shape, dtype))
            })
            .collect();
    }
    tensors
}

/// [`kimi_release`] as `model.safetensors` under `dir`, `edit` changing its
/// tensors first.
pub fn kimi_checkpoint_with(
    dir: &Path,
    entry: &str,
    layout: KimiLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors = kimi_release(entry, layout);
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`kimi_checkpoint_with`], unchanged.
pub fn kimi_checkpoint(dir: &Path, entry: &str, layout: KimiLayout) -> ztensor::Source {
    kimi_checkpoint_with(dir, entry, layout, |_| {})
}
