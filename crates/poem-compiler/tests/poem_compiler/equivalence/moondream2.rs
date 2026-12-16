//! Moondream 2 checkpoints for the gate: a size's dimensions and the tensors
//! its release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Moondream 2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Moondream2 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Its vision tower's depth, width, MLP width, position grid's side and
    /// projection's inner width, where the checkpoint holds it.
    pub vision: Option<(u64, u64, u64, u64, u64)>,
}

/// A Moondream 2 checkpoint of dimensions `c`, its values zero.
pub fn moondream2_hf(dir: &Path, c: &Moondream2) -> ztensor::Source {
    moondream2_hf_with(dir, c, |_| {})
}

/// [`moondream2_hf`], its tensors edited by `edit` before it is written.
pub fn moondream2_hf_with(
    dir: &Path,
    c: &Moondream2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
        let rows = shape[0];
        put(format!("{stem}.weight"), shape);
        put(format!("{stem}.bias"), vec![rows]);
    };
    let h = c.hidden;
    put("model.text.wte".into(), vec![c.vocab, h]);
    biased(&mut put, "model.text.post_ln".into(), vec![h]);
    biased(&mut put, "model.text.lm_head".into(), vec![c.vocab, h]);
    let qkv = 3 * c.heads * c.head_dim;
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.text.blocks.{l}.{leaf}");
        biased(&mut put, n("ln"), vec![h]);
        biased(&mut put, n("attn.qkv"), vec![qkv, h]);
        biased(&mut put, n("attn.proj"), vec![h, c.heads * c.head_dim]);
        biased(&mut put, n("mlp.fc1"), vec![c.inter, h]);
        biased(&mut put, n("mlp.fc2"), vec![h, c.inter]);
    }
    if let Some((depth, th, ti, grid, inner)) = c.vision {
        let v = |leaf: &str| format!("model.vision.{leaf}");
        biased(&mut put, v("patch_emb"), vec![th, 3 * 14 * 14]);
        put(v("pos_emb"), vec![1, grid * grid, th]);
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
            biased(&mut put, b("ln1"), vec![th]);
            biased(&mut put, b("attn.qkv"), vec![3 * th, th]);
            biased(&mut put, b("attn.proj"), vec![th, th]);
            biased(&mut put, b("ln2"), vec![th]);
            biased(&mut put, b("mlp.fc1"), vec![ti, th]);
            biased(&mut put, b("mlp.fc2"), vec![th, ti]);
        }
        biased(&mut put, v("post_ln"), vec![th]);
        biased(&mut put, v("proj_mlp.fc1"), vec![inner, 2 * th]);
        biased(&mut put, v("proj_mlp.fc2"), vec![h, inner]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
