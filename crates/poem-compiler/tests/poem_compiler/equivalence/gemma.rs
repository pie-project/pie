//! Fixture checkpoints of the Gemma families: sparse safetensors at a size's
//! real widths, their tensors named as each release spells them, their
//! values zero.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Gemma 2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gemma2 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
}

/// A Hugging Face Gemma 2 checkpoint (`Gemma2ForCausalLM`) of dimensions
/// `c`, its tensors' names, shapes and dtypes edited by `edit` before it is
/// written.
pub fn gemma2_checkpoint_with(
    dir: &Path,
    c: &Gemma2,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
    put("model.norm.weight".into(), vec![c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(n(&format!("{norm}.weight")), vec![c.hidden]);
        }
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`gemma2_checkpoint_with`], unedited.
pub fn gemma2_checkpoint(dir: &Path, c: &Gemma2) -> ztensor::Source {
    gemma2_checkpoint_with(dir, c, |_| {})
}

/// A Gemma 3 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gemma3 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// Its SigLIP tower's depth, width, MLP width and side in patches (its
    /// still's side over its patch's), where its checkpoint holds one.
    pub vision: Option<(u64, u64, u64, u64)>,
}

/// A Hugging Face Gemma 3 checkpoint of dimensions `c`: the text-only
/// `Gemma3ForCausalLM` (`model.`) without a tower, else
/// `Gemma3ForConditionalGeneration` (`language_model.model.`,
/// `vision_tower.vision_model.`, `multi_modal_projector.`), its tensors
/// edited by `edit` before it is written.
pub fn gemma3_checkpoint_with(
    dir: &Path,
    c: &Gemma3,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = if c.vision.is_some() {
        "language_model.model."
    } else {
        "model."
    };
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(n(&format!("{norm}.weight")), vec![c.hidden]);
        }
        put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    if let Some((depth, th, ti, side)) = c.vision {
        let v = |leaf: &str| format!("vision_tower.vision_model.{leaf}");
        // 14-pixel patches, as SigLIP's convolution stores them.
        put(v("embeddings.patch_embedding.weight"), vec![th, 3, 14, 14]);
        put(v("embeddings.patch_embedding.bias"), vec![th]);
        put(
            v("embeddings.position_embedding.weight"),
            vec![side * side, th],
        );
        put(v("post_layernorm.weight"), vec![th]);
        put(v("post_layernorm.bias"), vec![th]);
        put(
            "multi_modal_projector.mm_soft_emb_norm.weight".into(),
            vec![th],
        );
        // Stored input-major: the program reads it turned.
        put(
            "multi_modal_projector.mm_input_projection_weight".into(),
            vec![th, c.hidden],
        );
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("encoder.layers.{l}.{leaf}"));
            for (leaf, shape) in [
                ("layer_norm1.weight", vec![th]),
                ("layer_norm1.bias", vec![th]),
                ("self_attn.q_proj.weight", vec![th, th]),
                ("self_attn.q_proj.bias", vec![th]),
                ("self_attn.k_proj.weight", vec![th, th]),
                ("self_attn.k_proj.bias", vec![th]),
                ("self_attn.v_proj.weight", vec![th, th]),
                ("self_attn.v_proj.bias", vec![th]),
                ("self_attn.out_proj.weight", vec![th, th]),
                ("self_attn.out_proj.bias", vec![th]),
                ("layer_norm2.weight", vec![th]),
                ("layer_norm2.bias", vec![th]),
                ("mlp.fc1.weight", vec![ti, th]),
                ("mlp.fc1.bias", vec![ti]),
                ("mlp.fc2.weight", vec![th, ti]),
                ("mlp.fc2.bias", vec![th]),
            ] {
                put(b(leaf), shape);
            }
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`gemma3_checkpoint_with`], unedited.
pub fn gemma3_checkpoint(dir: &Path, c: &Gemma3) -> ztensor::Source {
    gemma3_checkpoint_with(dir, c, |_| {})
}

/// A Gemma 4 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gemma4 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub global_kv_heads: u64,
    pub inter: u64,
    pub full_every: u64,
    /// The release's depth, of which the checkpoint's layers are the first
    /// (a miniature's), and its shared-KV tail's length.
    pub release_layers: u64,
    pub shared_tail: Option<u64>,
    pub ple_dim: Option<u64>,
    pub wide_tail: bool,
    /// Its routed experts' count and width.
    pub moe: Option<(u64, u64)>,
    /// Its vision tower's depth, width, MLP width, heads, position-table
    /// length, and whether its projections clamp and it standardizes.
    pub vision: Option<(u64, u64, u64, u64, u64, bool, bool)>,
    /// The drafter its checkpoint holds under `aux.`.
    pub aux: Option<Aux>,
}

/// A Gemma 4 drafter merged in under `aux.`.
#[derive(Clone, Copy, Debug)]
pub enum Aux {
    /// The MTP assistant: its width and MLP width, four layers.
    Assistant(u64, u64),
    /// E4B's EAGLE head.
    Eagle,
    /// z-lab's DFlash head: taps, blocks, q heads, kv heads, head dim, MLP width.
    Dflash(u64, u64, u64, u64, u64, u64),
}

/// How a checkpoint spells a Gemma 4 model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4Layout {
    /// Transformers': `model.language_model.`, the tower
    /// `model.vision_tower.`, experts in fused banks.
    Hf,
    /// MLX's: `language_model.model.`, the tower `vision_tower.`, experts
    /// `switch_glu`.
    Mlx,
    /// Transformers' names as NVIDIA ModelOpt quantizes a release: the
    /// routed experts expert by expert (or, without experts, the dense MLP)
    /// NVFP4, the rest bf16.
    ModelOpt,
}

const HEAD_DIM: u64 = 256;
const GLOBAL_HEAD_DIM: u64 = 512;

/// A Gemma 4 checkpoint of dimensions `c` as `layout` spells it, its
/// tensors edited by `edit` before it is written.
pub fn gemma4_checkpoint_with(
    dir: &Path,
    c: &Gemma4,
    layout: Gemma4Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mlx = layout == Gemma4Layout::Mlx;
    let (p, tower, embed_vision) = if mlx {
        (
            "language_model.model.",
            "vision_tower.",
            "embed_vision.embedding_projection.weight",
        )
    } else {
        (
            "model.language_model.",
            "model.vision_tower.",
            "model.embed_vision.embedding_projection.weight",
        )
    };
    let h = c.hidden;
    let full_at = |l: u64| l % c.full_every == c.full_every - 1;
    let shared_at = |l: u64| {
        c.shared_tail
            .is_some_and(|tail| l >= c.release_layers - tail)
    };
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, h]);
    put(format!("{p}norm.weight"), vec![h]);
    // One attention: `q`/`o` always, `k`/`v` where it writes its own kv.
    let attn = |put: &mut dyn FnMut(String, Vec<u64>),
                n: &dyn Fn(&str) -> String,
                global: bool,
                own: bool,
                width: u64| {
        let (hd, kv) = if global {
            (GLOBAL_HEAD_DIM, c.global_kv_heads)
        } else {
            (HEAD_DIM, c.kv_heads)
        };
        put(n("self_attn.q_norm.weight"), vec![hd]);
        put(n("self_attn.q_proj.weight"), vec![c.q_heads * hd, width]);
        put(n("self_attn.o_proj.weight"), vec![width, c.q_heads * hd]);
        if own {
            put(n("self_attn.k_norm.weight"), vec![hd]);
            put(n("self_attn.k_proj.weight"), vec![kv * hd, width]);
            put(n("self_attn.v_proj.weight"), vec![kv * hd, width]);
        }
    };
    let norms = |put: &mut dyn FnMut(String, Vec<u64>), n: &dyn Fn(&str) -> String, width: u64| {
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(n(&format!("{norm}.weight")), vec![width]);
        }
    };
    let mlp = |put: &mut dyn FnMut(String, Vec<u64>),
               n: &dyn Fn(&str) -> String,
               width: u64,
               inter: u64| {
        put(n("mlp.gate_proj.weight"), vec![inter, width]);
        put(n("mlp.up_proj.weight"), vec![inter, width]);
        put(n("mlp.down_proj.weight"), vec![width, inter]);
    };
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        norms(&mut put, &n, h);
        attn(&mut put, &n, full_at(l), !shared_at(l), h);
        let iw = if c.wide_tail && shared_at(l) {
            2 * c.inter
        } else {
            c.inter
        };
        mlp(&mut put, &n, h, iw);
        put(n("layer_scalar"), vec![1]);
        if let Some((experts, mi)) = c.moe {
            put(n("router.scale"), vec![h]);
            put(n("router.proj.weight"), vec![experts, h]);
            put(n("router.per_expert_scale"), vec![experts]);
            put(n("pre_feedforward_layernorm_2.weight"), vec![h]);
            put(n("post_feedforward_layernorm_1.weight"), vec![h]);
            put(n("post_feedforward_layernorm_2.weight"), vec![h]);
            match layout {
                Gemma4Layout::Hf => {
                    put(n("experts.gate_up_proj"), vec![experts, 2 * mi, h]);
                    put(n("experts.down_proj"), vec![experts, h, mi]);
                }
                Gemma4Layout::Mlx => {
                    let e = |leg: &str| n(&format!("experts.switch_glu.{leg}.weight"));
                    put(e("gate_proj"), vec![experts, mi, h]);
                    put(e("up_proj"), vec![experts, mi, h]);
                    put(e("down_proj"), vec![experts, h, mi]);
                }
                Gemma4Layout::ModelOpt => {
                    for i in 0..experts {
                        let e = |leg: &str| n(&format!("experts.{i}.{leg}.weight"));
                        put(e("gate_proj"), vec![mi, h]);
                        put(e("up_proj"), vec![mi, h]);
                        put(e("down_proj"), vec![h, mi]);
                    }
                }
            }
        }
        if let Some(ple) = c.ple_dim {
            put(n("per_layer_input_gate.weight"), vec![ple, h]);
            put(n("per_layer_projection.weight"), vec![h, ple]);
            put(n("post_per_layer_input_norm.weight"), vec![h]);
        }
    }
    if let Some(ple) = c.ple_dim {
        put(
            format!("{p}per_layer_model_projection.weight"),
            vec![c.release_layers * ple, h],
        );
        put(format!("{p}per_layer_projection_norm.weight"), vec![ple]);
        put(
            format!("{p}embed_tokens_per_layer.weight"),
            vec![c.vocab, c.release_layers * ple],
        );
    }
    if let Some((depth, th, ti, heads, positions, clipped, standardize)) = c.vision {
        let v = |leaf: &str| format!("{tower}{leaf}");
        put(v("patch_embedder.input_proj.weight"), vec![th, 3 * 16 * 16]);
        put(
            v("patch_embedder.position_embedding_table"),
            vec![2, positions, th],
        );
        put(embed_vision.to_string(), vec![h, th]);
        if standardize {
            put(v("std_bias"), vec![th]);
            put(v("std_scale"), vec![th]);
        }
        let hd = th / heads;
        for l in 0..depth {
            let n = |leaf: &str| v(&format!("encoder.layers.{l}.{leaf}"));
            norms(&mut put, &n, th);
            put(n("self_attn.q_norm.weight"), vec![hd]);
            put(n("self_attn.k_norm.weight"), vec![hd]);
            for (stem, out, inp) in [
                ("self_attn.q_proj", th, th),
                ("self_attn.k_proj", th, th),
                ("self_attn.v_proj", th, th),
                ("self_attn.o_proj", th, th),
                ("mlp.gate_proj", ti, th),
                ("mlp.up_proj", ti, th),
                ("mlp.down_proj", th, ti),
            ] {
                put(n(&format!("{stem}.linear.weight")), vec![out, inp]);
                if clipped {
                    for bound in ["input_min", "input_max", "output_min", "output_max"] {
                        put(n(&format!("{stem}.{bound}")), vec![]);
                    }
                }
            }
        }
    }
    match c.aux {
        None => {}
        Some(Aux::Eagle) => {
            put("aux.fc.weight".into(), vec![h, 2 * h]);
            let n = |leaf: &str| format!("aux.layers.0.{leaf}");
            norms(&mut put, &n, h);
            attn(&mut put, &n, true, true, h);
            mlp(&mut put, &n, h, c.inter);
        }
        Some(Aux::Assistant(ah, ai)) => {
            put("aux.pre_projection.weight".into(), vec![ah, 2 * h]);
            put("aux.post_projection.weight".into(), vec![h, ah]);
            put("aux.model.embed_tokens.weight".into(), vec![c.vocab, ah]);
            put("aux.model.norm.weight".into(), vec![ah]);
            for l in 0..4 {
                let n = |leaf: &str| format!("aux.model.layers.{l}.{leaf}");
                norms(&mut put, &n, ah);
                attn(&mut put, &n, l == 3, false, ah);
                mlp(&mut put, &n, ah, ai);
                put(n("layer_scalar"), vec![1]);
            }
        }
        Some(Aux::Dflash(taps, blocks, dq, dkv, hd, di)) => {
            put("aux.hidden_norm.weight".into(), vec![h]);
            put("aux.fc.weight".into(), vec![h, taps * h]);
            put("aux.norm.weight".into(), vec![h]);
            for l in 0..blocks {
                let n = |leaf: &str| format!("aux.layers.{l}.{leaf}");
                put(n("input_layernorm.weight"), vec![h]);
                put(n("post_attention_layernorm.weight"), vec![h]);
                put(n("self_attn.q_proj.weight"), vec![dq * hd, h]);
                put(n("self_attn.k_proj.weight"), vec![dkv * hd, h]);
                put(n("self_attn.v_proj.weight"), vec![dkv * hd, h]);
                put(n("self_attn.o_proj.weight"), vec![h, dq * hd]);
                put(n("self_attn.q_norm.weight"), vec![hd]);
                put(n("self_attn.k_norm.weight"), vec![hd]);
                mlp(&mut put, &n, h, di);
            }
        }
    }
    if layout == Gemma4Layout::ModelOpt {
        tensors = gemma4_modelopt(tensors, c.moe.is_some());
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`gemma4_checkpoint_with`], unedited.
pub fn gemma4_checkpoint(dir: &Path, c: &Gemma4, layout: Gemma4Layout) -> ztensor::Source {
    gemma4_checkpoint_with(dir, c, layout, |_| {})
}

/// `tensors` as NVIDIA's ModelOpt exports a Gemma 4: each routed expert's
/// legs (`routed`) or else each dense MLP's NVFP4 (`.weight` e2m1 pairs,
/// `.weight_scale` e4m3 a 16, scalar `.weight_scale_2` and `.input_scale`),
/// the rest as they were.
fn gemma4_modelopt(tensors: Vec<Held>, routed: bool) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        let leg = [".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"]
            .iter()
            .any(|t| name.ends_with(t));
        let trunk = name.contains("layers.") && !name.starts_with("aux.");
        let quantized = trunk
            && leg
            && if routed {
                name.contains(".experts.")
            } else {
                name.contains(".mlp.")
            };
        if !quantized {
            out.push((name, shape, dtype));
            continue;
        }
        let stem = name.strip_suffix(".weight").expect("a leg").to_string();
        let (rows, cols) = (shape[0], shape[1]);
        out.push((name, vec![rows, cols / 2], "U8"));
        out.push((
            format!("{stem}.weight_scale"),
            vec![rows, cols / 16],
            "F8_E4M3",
        ));
        out.push((format!("{stem}.weight_scale_2"), vec![], "F32"));
        out.push((format!("{stem}.input_scale"), vec![], "F32"));
    }
    out
}

/// DiffusionGemma's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct DiffusionGemma {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub global_kv_heads: u64,
    pub inter: u64,
    pub full_every: u64,
    pub experts: u64,
    pub moe_inter: u64,
}

/// A DiffusionGemma checkpoint of dimensions `c` (`model.decoder.`): its
/// experts Transformers' fused banks where `bits` quantizes none of
/// them, else MLX's `switch_glu`; each matrix `bits` names stored as MLX's
/// affine codes of that many bits in groups of 64 (`.weight` u32 words
/// beside bf16 `.scales` and `.biases`), the rest bf16.
pub fn diffusion_checkpoint(
    dir: &Path,
    c: &DiffusionGemma,
    bits: impl Fn(&str) -> Option<u64>,
) -> ztensor::Source {
    let p = "model.decoder.";
    let h = c.hidden;
    let full_at = |l: u64| l % c.full_every == c.full_every - 1;
    let switch = bits(&format!("{p}layers.0.experts.switch_glu.gate_proj.weight")).is_some();
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, h]);
    put(format!("{p}norm.weight"), vec![h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_1",
            "post_feedforward_layernorm_2",
        ] {
            put(n(&format!("{norm}.weight")), vec![h]);
        }
        let (hd, kv) = if full_at(l) {
            (GLOBAL_HEAD_DIM, c.global_kv_heads)
        } else {
            (HEAD_DIM, c.kv_heads)
        };
        put(n("self_attn.q_norm.weight"), vec![hd]);
        put(n("self_attn.k_norm.weight"), vec![hd]);
        put(n("self_attn.q_proj.weight"), vec![c.q_heads * hd, h]);
        put(n("self_attn.k_proj.weight"), vec![kv * hd, h]);
        put(n("self_attn.v_proj.weight"), vec![kv * hd, h]);
        put(n("self_attn.o_proj.weight"), vec![h, c.q_heads * hd]);
        put(n("mlp.gate_proj.weight"), vec![c.inter, h]);
        put(n("mlp.up_proj.weight"), vec![c.inter, h]);
        put(n("mlp.down_proj.weight"), vec![h, c.inter]);
        put(n("layer_scalar"), vec![1]);
        put(n("router.scale"), vec![h]);
        put(n("router.proj.weight"), vec![c.experts, h]);
        put(n("router.per_expert_scale"), vec![c.experts]);
        let (e, mi) = (c.experts, c.moe_inter);
        if switch {
            let s = |leg: &str| n(&format!("experts.switch_glu.{leg}.weight"));
            put(s("gate_proj"), vec![e, mi, h]);
            put(s("up_proj"), vec![e, mi, h]);
            put(s("down_proj"), vec![e, h, mi]);
        } else {
            put(n("experts.gate_up_proj"), vec![e, 2 * mi, h]);
            put(n("experts.down_proj"), vec![e, h, mi]);
        }
    }
    put(format!("{p}self_conditioning.pre_norm.weight"), vec![h]);
    put(
        format!("{p}self_conditioning.gate_proj.weight"),
        vec![c.inter, h],
    );
    put(
        format!("{p}self_conditioning.up_proj.weight"),
        vec![c.inter, h],
    );
    put(
        format!("{p}self_conditioning.down_proj.weight"),
        vec![h, c.inter],
    );
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        let Some(b) = bits(&name) else {
            out.push((name, shape, dtype));
            continue;
        };
        let stem = name.strip_suffix(".weight").expect("a matrix").to_string();
        let (lead, cols) = shape.split_at(shape.len() - 1);
        let words: Vec<u64> = lead.iter().copied().chain([cols[0] * b / 32]).collect();
        let groups: Vec<u64> = lead.iter().copied().chain([cols[0] / 64]).collect();
        out.push((name, words, "U32"));
        out.push((format!("{stem}.scales"), groups.clone(), "BF16"));
        out.push((format!("{stem}.biases"), groups, "BF16"));
    }
    sparse_safetensors(&dir.join("model.safetensors"), out)
}

/// [`super::gate_as_stored`], the knobs the deployment states changed by
/// `knob` first.
pub fn gate_as_stored_with(
    deployment: &str,
    entry: &str,
    checkpoint: &ztensor::Source,
    ids: Option<&super::Ids>,
    knob: impl FnOnce(&mut poem::star::Knobs),
) -> Result<super::Alike, String> {
    super::gated(
        deployment,
        entry,
        Some(checkpoint),
        ids,
        super::Precisions::Stored,
        knob,
    )
}
