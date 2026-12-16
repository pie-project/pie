//! Fixture checkpoints of MiniMax H3: a release's tensors, as its
//! safetensors headers list them ([`super::releases`]), values zero.

use std::path::Path;

use super::releases::listed;
use super::{Held, sparse_safetensors};

/// The tensors of the release `entry` serves. A full size's are its
/// pipeline's, under `dit.` and `te.`; a miniature's (which carries no text
/// encoder) its bare transformer's, under `dit.` where `pipeline`.
pub fn h3_release(entry: &str, pipeline: bool) -> Vec<Held> {
    let entry = entry.trim_end_matches(".poem");
    let mut tensors = listed(entry);
    let bare = !tensors.iter().any(|(name, ..)| name.starts_with("dit."));
    assert!(bare || pipeline, "`{entry}` is released as a pipeline");
    if bare && pipeline {
        for (name, ..) in &mut tensors {
            name.insert_str(0, "dit.");
        }
    }
    tensors
}

/// [`h3_release`] as `model.safetensors` under `dir`, `edit` changing its
/// tensors first.
pub fn h3_checkpoint_with(
    dir: &Path,
    entry: &str,
    pipeline: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors = h3_release(entry, pipeline);
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`h3_checkpoint_with`], unchanged.
pub fn h3_checkpoint(dir: &Path, entry: &str, pipeline: bool) -> ztensor::Source {
    h3_checkpoint_with(dir, entry, pipeline, |_| {})
}
