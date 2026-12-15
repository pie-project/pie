//! SmolVLA checkpoints for the gate: a size's dimensions and the tensors
//! LeRobot's release holds for them, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A SmolVLA policy's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct SmolVla {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub inter: u64,
    pub expert_hidden: u64,
    pub expert_inter: u64,
    /// Its vision tower's depth, width, MLP width and position grid's side,
    /// where the checkpoint holds it.
    pub vision: Option<(u64, u64, u64, u64)>,
}

const HEAD_DIM: u64 = 64;
const ACTION: u64 = 32;
const STATE: u64 = 32;

/// A LeRobot SmolVLA checkpoint of dimensions `c`, its values zero.
pub fn smolvla_hf(dir: &Path, c: &SmolVla) -> ztensor::Source {
    smolvla_hf_with(dir, c, |_| {})
}

/// [`smolvla_hf`], its tensors edited by `edit` before it is written.
pub fn smolvla_hf_with(
    dir: &Path,
    c: &SmolVla,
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
    let q_w = c.q_heads * HEAD_DIM;
    let kv_w = c.kv_heads * HEAD_DIM;
    let vlm = "model.vlm_with_expert.vlm.";
    let text = format!("{vlm}model.text_model.");
    put(format!("{text}embed_tokens.weight"), vec![c.vocab, h]);
    put(format!("{vlm}lm_head.weight"), vec![c.vocab, h]);
    put(format!("{text}norm.weight"), vec![h]);
    biased(&mut put, "model.state_proj".into(), vec![h, STATE]);
    let mlp = |put: &mut dyn FnMut(String, Vec<u64>), p: &str, width: u64, inter: u64| {
        put(format!("{p}mlp.gate_proj.weight"), vec![inter, width]);
        put(format!("{p}mlp.up_proj.weight"), vec![inter, width]);
        put(format!("{p}mlp.down_proj.weight"), vec![width, inter]);
        put(format!("{p}input_layernorm.weight"), vec![width]);
        put(format!("{p}post_attention_layernorm.weight"), vec![width]);
    };
    for l in 0..c.layers {
        let p = format!("{text}layers.{l}.");
        put(format!("{p}self_attn.q_proj.weight"), vec![q_w, h]);
        put(format!("{p}self_attn.k_proj.weight"), vec![kv_w, h]);
        put(format!("{p}self_attn.v_proj.weight"), vec![kv_w, h]);
        put(format!("{p}self_attn.o_proj.weight"), vec![h, q_w]);
        mlp(&mut put, &p, h, c.inter);
    }
    let eh = c.expert_hidden;
    let expert = "model.vlm_with_expert.lm_expert.";
    put(format!("{expert}norm.weight"), vec![eh]);
    for l in 0..c.layers {
        let p = format!("{expert}layers.{l}.");
        // Odd layers attend to the backbone's KV rows.
        let kv_in = if l % 2 == 1 { kv_w } else { eh };
        put(format!("{p}self_attn.q_proj.weight"), vec![q_w, eh]);
        put(format!("{p}self_attn.k_proj.weight"), vec![kv_w, kv_in]);
        put(format!("{p}self_attn.v_proj.weight"), vec![kv_w, kv_in]);
        put(format!("{p}self_attn.o_proj.weight"), vec![eh, q_w]);
        mlp(&mut put, &p, eh, c.expert_inter);
    }
    biased(&mut put, "model.action_in_proj".into(), vec![eh, ACTION]);
    biased(
        &mut put,
        "model.action_time_mlp_in".into(),
        vec![eh, 2 * eh],
    );
    biased(&mut put, "model.action_time_mlp_out".into(), vec![eh, eh]);
    biased(&mut put, "model.action_out_proj".into(), vec![ACTION, eh]);
    if let Some((depth, th, ti, grid)) = c.vision {
        let v = format!("{vlm}model.vision_model.");
        biased(
            &mut put,
            format!("{v}embeddings.patch_embedding"),
            vec![th, 3, 16, 16],
        );
        put(
            format!("{v}embeddings.position_embedding.weight"),
            vec![grid * grid, th],
        );
        biased(&mut put, format!("{v}post_layernorm"), vec![th]);
        put(
            format!("{vlm}model.connector.modality_projection.proj.weight"),
            vec![h, 16 * th],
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
