//! Fixture checkpoints of the vision encoders, dense predictors, video, 3D
//! and time-series families: each a family's release as Transformers (or
//! timm) spells it, its values zero, written by the harness's
//! [`super::sparse_safetensors`].

use std::path::Path;

use super::{Held, sparse_safetensors};

pub mod chronos;
pub mod clip;
pub mod convnext;
pub mod depth_anything2;
pub mod dino2;
pub mod dino3;
pub mod sam2;
pub mod siglip2;
pub mod timesfm2;
pub mod vggt;
pub mod vit;
pub mod vjepa2;

/// The dtype a fixture stores its tensors at: a release's own (these
/// families release f32), or a bf16 repack of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    F32,
    Bf16,
}

/// The tensors a fixture puts down, each at its [`Stored`] dtype.
pub struct Tensors {
    pub held: Vec<Held>,
    dtype: &'static str,
}

impl Tensors {
    pub fn new(stored: Stored) -> Tensors {
        let dtype = match stored {
            Stored::F32 => "F32",
            Stored::Bf16 => "BF16",
        };
        Tensors {
            held: Vec::new(),
            dtype,
        }
    }

    /// A tensor `name` of `shape`.
    pub fn put(&mut self, name: impl Into<String>, shape: &[u64]) {
        self.held.push((name.into(), shape.to_vec(), self.dtype));
    }

    /// A linear's `.weight` (`[out, in]`) and `.bias` under `stem`.
    pub fn linear(&mut self, stem: &str, input: u64, out: u64) {
        self.put(format!("{stem}.weight"), &[out, input]);
        self.put(format!("{stem}.bias"), &[out]);
    }

    /// A LayerNorm's `.weight` and `.bias` under `stem`.
    pub fn norm(&mut self, stem: &str, dim: u64) {
        self.put(format!("{stem}.weight"), &[dim]);
        self.put(format!("{stem}.bias"), &[dim]);
    }

    /// The checkpoint these make, edited by `edit` first, written under
    /// `dir`.
    pub fn written(mut self, dir: &Path, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
        edit(&mut self.held);
        sparse_safetensors(&dir.join("model.safetensors"), self.held)
    }
}
