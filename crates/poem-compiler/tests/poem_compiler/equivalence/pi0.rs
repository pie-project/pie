//! Pi0 checkpoints for the gate: a size's dimensions and the tensors
//! LeRobot's release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Pi0 policy's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Pi0 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub expert_hidden: u64,
    pub expert_inter: u64,
    /// Its vision tower's depth, width, MLP width and position grid's side,
    /// where the checkpoint holds it.
    pub vision: Option<(u64, u64, u64, u64)>,
}

const ACTION: u64 = 32;
const STATE: u64 = 32;

/// A LeRobot Pi0 checkpoint of dimensions `c`, its values zero: as the
/// release lays it out, the table held only by the tied `lm_head`, and the
/// expert's unused `lm_head` beside.
pub fn pi0_hf(dir: &Path, c: &Pi0) -> ztensor::Source {
    pi0_hf_with(dir, c, |_| {})
}

/// [`pi0_hf`], its tensors edited by `edit` before it is written.
pub fn pi0_hf_with(dir: &Path, c: &Pi0, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
        let rows = shape[0];
        put(format!("{stem}.weight"), shape);
        put(format!("{stem}.bias"), vec![rows]);
    };
    let (h, eh) = (c.hidden, c.expert_hidden);
    let q_w = c.q_heads * c.head_dim;
    let kv_w = c.kv_heads * c.head_dim;
    let pg = "paligemma_with_expert.paligemma.";
    let ex = "paligemma_with_expert.gemma_expert.";
    put(format!("{pg}lm_head.weight"), vec![c.vocab, h]);
    put(format!("{ex}lm_head.weight"), vec![c.vocab, eh]);
    biased(&mut put, "state_proj".into(), vec![eh, STATE]);
    biased(&mut put, "action_in_proj".into(), vec![eh, ACTION]);
    biased(&mut put, "action_time_mlp_in".into(), vec![eh, 2 * eh]);
    biased(&mut put, "action_time_mlp_out".into(), vec![eh, eh]);
    biased(&mut put, "action_out_proj".into(), vec![ACTION, eh]);
    for (p, width, inter) in [
        (format!("{pg}model.language_model."), h, c.inter),
        (format!("{ex}model."), eh, c.expert_inter),
    ] {
        put(format!("{p}norm.weight"), vec![width]);
        for l in 0..c.layers {
            let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![width]);
            put(n("self_attn.q_proj.weight"), vec![q_w, width]);
            put(n("self_attn.k_proj.weight"), vec![kv_w, width]);
            put(n("self_attn.v_proj.weight"), vec![kv_w, width]);
            put(n("self_attn.o_proj.weight"), vec![width, q_w]);
            put(n("post_attention_layernorm.weight"), vec![width]);
            put(n("mlp.gate_proj.weight"), vec![inter, width]);
            put(n("mlp.up_proj.weight"), vec![inter, width]);
            put(n("mlp.down_proj.weight"), vec![width, inter]);
        }
    }
    if let Some((depth, th, ti, grid)) = c.vision {
        let v = format!("{pg}model.vision_tower.vision_model.");
        biased(
            &mut put,
            format!("{v}embeddings.patch_embedding"),
            vec![th, 3, 14, 14],
        );
        put(
            format!("{v}embeddings.position_embedding.weight"),
            vec![grid * grid, th],
        );
        biased(&mut put, format!("{v}post_layernorm"), vec![th]);
        biased(
            &mut put,
            format!("{pg}model.multi_modal_projector.linear"),
            vec![h, th],
        );
        for l in 0..depth {
            let b = |leaf: &str| format!("{v}encoder.layers.{l}.{leaf}");
            biased(&mut put, b("layer_norm1"), vec![th]);
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                biased(&mut put, b(&format!("self_attn.{proj}")), vec![th, th]);
            }
            biased(&mut put, b("layer_norm2"), vec![th]);
            biased(&mut put, b("mlp.fc1"), vec![ti, th]);
            biased(&mut put, b("mlp.fc2"), vec![th, ti]);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
