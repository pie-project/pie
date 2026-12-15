//! Unlimited-OCR and Unlimited-SVG checkpoints for the gate: a size's
//! dimensions and the tensors Baidu's releases hold for them, each zero.
//! The two releases name the same tensors (their indexes list one set).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// An Unlimited-OCR (or -SVG) model's dimensions, as its spec and its
/// entry state them.
#[derive(Clone, Copy, Debug)]
pub struct UnlimitedOcr {
    pub vocab: u64,
    pub layers: u64,
    pub dense_inter: u64,
    pub experts: u64,
    /// Its DeepEncoder's SAM MLP width and depth, its global blocks, and its
    /// CLIP MLP width and depth, where the checkpoint holds it.
    pub vision: Option<Encoder>,
}

#[derive(Clone, Copy, Debug)]
pub struct Encoder {
    pub sam_inter: u64,
    pub sam_depth: u64,
    pub sam_global: &'static [u64],
    pub clip_inter: u64,
    pub clip_depth: u64,
}

const HIDDEN: u64 = 1280;
const MOE_INTER: u64 = 896;
const SHARED_INTER: u64 = 1792;

/// An Unlimited-OCR checkpoint of dimensions `c`, its values zero.
pub fn unlimited_ocr_hf(dir: &Path, c: &UnlimitedOcr) -> ztensor::Source {
    unlimited_ocr_hf_with(dir, c, |_| {})
}

/// The tensors an Unlimited-OCR release of dimensions `c` holds: their
/// names and extents.
pub fn unlimited_ocr_tensors(c: &UnlimitedOcr) -> Vec<Held> {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, shape: Vec<u64>| {
        let rows = shape[0];
        put(format!("{stem}.weight"), shape);
        put(format!("{stem}.bias"), vec![rows]);
    };
    let h = HIDDEN;
    put("model.embed_tokens.weight".into(), vec![c.vocab, h]);
    put("lm_head.weight".into(), vec![c.vocab, h]);
    put("model.norm.weight".into(), vec![h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![h]);
        put(n("post_attention_layernorm.weight"), vec![h]);
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(n(&format!("self_attn.{proj}.weight")), vec![h, h]);
        }
        let mlp = |put: &mut dyn FnMut(String, Vec<u64>), stem: String, inter: u64| {
            put(format!("{stem}.gate_proj.weight"), vec![inter, h]);
            put(format!("{stem}.up_proj.weight"), vec![inter, h]);
            put(format!("{stem}.down_proj.weight"), vec![h, inter]);
        };
        if l == 0 {
            mlp(&mut put, n("mlp"), c.dense_inter);
        } else {
            put(n("mlp.gate.weight"), vec![c.experts, h]);
            for e in 0..c.experts {
                mlp(&mut put, n(&format!("mlp.experts.{e}")), MOE_INTER);
            }
            mlp(&mut put, n("mlp.shared_experts"), SHARED_INTER);
        }
    }
    if let Some(v) = c.vision {
        let sam = |leaf: &str| format!("model.sam_model.{leaf}");
        biased(&mut put, sam("patch_embed.proj"), vec![768, 3, 16, 16]);
        put(sam("pos_embed"), vec![1, 64, 64, 768]);
        for i in 0..v.sam_depth {
            let b = |leaf: &str| sam(&format!("blocks.{i}.{leaf}"));
            let n = if v.sam_global.contains(&i) { 64 } else { 14 };
            biased(&mut put, b("norm1"), vec![768]);
            biased(&mut put, b("attn.qkv"), vec![3 * 768, 768]);
            put(b("attn.rel_pos_h"), vec![2 * n - 1, 64]);
            put(b("attn.rel_pos_w"), vec![2 * n - 1, 64]);
            biased(&mut put, b("attn.proj"), vec![768, 768]);
            biased(&mut put, b("norm2"), vec![768]);
            biased(&mut put, b("mlp.lin1"), vec![v.sam_inter, 768]);
            biased(&mut put, b("mlp.lin2"), vec![768, v.sam_inter]);
        }
        put(sam("neck.0.weight"), vec![256, 768, 1, 1]);
        biased(&mut put, sam("neck.1"), vec![256]);
        put(sam("neck.2.weight"), vec![256, 256, 3, 3]);
        biased(&mut put, sam("neck.3"), vec![256]);
        put(sam("net_2.weight"), vec![512, 256, 3, 3]);
        put(sam("net_3.weight"), vec![1024, 512, 3, 3]);
        let clip = |leaf: &str| format!("model.vision_model.{leaf}");
        put(clip("embeddings.class_embedding"), vec![1024]);
        put(
            clip("embeddings.patch_embedding.weight"),
            vec![1024, 3, 14, 14],
        );
        put(
            clip("embeddings.position_embedding.weight"),
            vec![257, 1024],
        );
        biased(&mut put, clip("pre_layrnorm"), vec![1024]);
        for i in 0..v.clip_depth {
            let b = |leaf: &str| clip(&format!("transformer.layers.{i}.{leaf}"));
            biased(&mut put, b("layer_norm1"), vec![1024]);
            biased(&mut put, b("self_attn.qkv_proj"), vec![3 * 1024, 1024]);
            biased(&mut put, b("self_attn.out_proj"), vec![1024, 1024]);
            biased(&mut put, b("layer_norm2"), vec![1024]);
            biased(&mut put, b("mlp.fc1"), vec![v.clip_inter, 1024]);
            biased(&mut put, b("mlp.fc2"), vec![1024, v.clip_inter]);
        }
        biased(&mut put, "model.projector.layers".into(), vec![h, 2048]);
        put("model.image_newline".into(), vec![h]);
        put("model.view_seperator".into(), vec![h]);
    }
    tensors
}

/// [`unlimited_ocr_hf`], its tensors edited by `edit` before it is written.
pub fn unlimited_ocr_hf_with(
    dir: &Path,
    c: &UnlimitedOcr,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors = unlimited_ocr_tensors(c);
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
