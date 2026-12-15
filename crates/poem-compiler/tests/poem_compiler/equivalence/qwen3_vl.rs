//! Qwen3-VL checkpoints for the gate: a size's dimensions and the tensors a
//! release holds for them in each layout the family reads, each zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Qwen3-VL model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Qwen3Vl {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    pub tied: bool,
    /// Its routed experts' count, where its MLPs are routed (each expert
    /// `inter` wide).
    pub experts: Option<u64>,
    /// Its vision tower's depth, width, MLP width, position grid's side and
    /// DeepStack mergers, where the checkpoint holds it.
    pub vision: Option<(u64, u64, u64, u64, u64)>,
}

/// How a checkpoint spells a Qwen3-VL model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Transformers': `model.language_model.`, the tower `model.visual.`, a
    /// routed MLP's banks fused and transposed (`gate_up_proj` `[experts,
    /// hidden, 2 inter]`).
    Hf,
    /// Qwen's FP8 releases: [`Layout::Hf`]'s names, each trunk projection
    /// and expert (stored expert by expert) e4m3 beside an f32
    /// `.weight_scale_inv` a 128-square block; the table, the head, the
    /// router, the norms and the tower bf16.
    Fp8,
    /// mlx_vlm's: `language_model.model.`, the tower `vision_tower.`, its
    /// patch convolution channels last.
    Mlx,
}

/// A Qwen3-VL checkpoint of dimensions `c` laid out as `layout`, its values
/// zero.
pub fn qwen3_vl_checkpoint(dir: &Path, c: &Qwen3Vl, layout: Layout) -> ztensor::Source {
    qwen3_vl_checkpoint_with(dir, c, layout, |_| {})
}

/// [`qwen3_vl_checkpoint`], its tensors edited by `edit` before it is
/// written.
pub fn qwen3_vl_checkpoint_with(
    dir: &Path,
    c: &Qwen3Vl,
    layout: Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mlx = layout == Layout::Mlx;
    let (lm, head, visual) = if mlx {
        (
            "language_model.model.",
            "language_model.lm_head.weight",
            "vision_tower.",
        )
    } else {
        ("model.language_model.", "lm_head.weight", "model.visual.")
    };
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{lm}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{lm}norm.weight"), vec![c.hidden]);
    if !c.tied {
        put(head.to_string(), vec![c.vocab, c.hidden]);
    }
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{lm}layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
        match c.experts {
            None => {
                put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
            }
            Some(experts) => {
                put(n("mlp.gate.weight"), vec![experts, c.hidden]);
                if layout == Layout::Hf {
                    put(
                        n("mlp.experts.gate_up_proj"),
                        vec![experts, c.hidden, 2 * c.inter],
                    );
                    put(n("mlp.experts.down_proj"), vec![experts, c.inter, c.hidden]);
                } else {
                    for i in 0..experts {
                        let e = |leg: &str| n(&format!("mlp.experts.{i}.{leg}.weight"));
                        put(e("gate_proj"), vec![c.inter, c.hidden]);
                        put(e("up_proj"), vec![c.inter, c.hidden]);
                        put(e("down_proj"), vec![c.hidden, c.inter]);
                    }
                }
            }
        }
    }
    if let Some((depth, th, ti, grid, deepstack)) = c.vision {
        let v = |leaf: &str| format!("{visual}{leaf}");
        // 16-pixel patches two frames deep, 2x2 merges.
        let patch = if mlx {
            vec![th, 2, 16, 16, 3]
        } else {
            vec![th, 3, 2, 16, 16]
        };
        put(v("patch_embed.proj.weight"), patch);
        put(v("patch_embed.proj.bias"), vec![th]);
        put(v("pos_embed.weight"), vec![grid * grid, th]);
        let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
            let rows = shape[0];
            put(format!("{stem}.weight"), shape);
            put(format!("{stem}.bias"), vec![rows]);
        };
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
            biased(&mut put, b("norm1"), vec![th]);
            biased(&mut put, b("attn.qkv"), vec![3 * th, th]);
            biased(&mut put, b("attn.proj"), vec![th, th]);
            biased(&mut put, b("norm2"), vec![th]);
            biased(&mut put, b("mlp.linear_fc1"), vec![ti, th]);
            biased(&mut put, b("mlp.linear_fc2"), vec![th, ti]);
        }
        let merged = 4 * th;
        for (stem, norm) in (0..deepstack)
            .map(|i| (v(&format!("deepstack_merger_list.{i}")), merged))
            .chain([(v("merger"), th)])
        {
            biased(&mut put, format!("{stem}.norm"), vec![norm]);
            biased(&mut put, format!("{stem}.linear_fc1"), vec![merged, merged]);
            biased(
                &mut put,
                format!("{stem}.linear_fc2"),
                vec![c.hidden, merged],
            );
        }
    }
    if layout == Layout::Fp8 {
        tensors = block_fp8(tensors);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// `tensors` as Qwen's FP8 releases store them: each trunk projection and
/// expert e4m3 beside an f32 `.weight_scale_inv` factor a 128-square block.
fn block_fp8(tensors: Vec<Held>) -> Vec<Held> {
    const FP8: [&str; 7] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
    ];
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if name.starts_with("model.language_model.layers.") && FP8.iter().any(|t| name.ends_with(t))
        {
            let blocks = vec![shape[0].div_ceil(128), shape[1].div_ceil(128)];
            out.push((format!("{name}_scale_inv"), blocks, "F32"));
            out.push((name, shape, "F8_E4M3"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    out
}
