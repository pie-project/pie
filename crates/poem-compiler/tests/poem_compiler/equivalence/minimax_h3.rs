//! Fixture checkpoints of MiniMax H3: a release's tensors spelled from an
//! older deployment's traced weights, as its pipeline (`dit.`, `te.`) or a
//! bare transformer (a miniature, which carries no text encoder) stores
//! them, values zero.

use std::collections::BTreeMap;
use std::path::Path;

use super::{Held, sparse_safetensors};

/// The weights the catalog's deployment `deployment` traces, by state path:
/// each one's shape and dtype.
pub fn params_of(deployment: &str) -> Vec<(String, Vec<u64>, poem::Dtype)> {
    let d = poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("the catalog serves no `{deployment}`"));
    let trace = d
        .package()
        .unwrap()
        .trace(&d.model.id, &d.deploy, &d.name, poem::Platform::Cuda)
        .unwrap_or_else(|e| panic!("`{deployment}` does not trace: {e:#}"));
    trace
        .params
        .iter()
        .map(|p| (p.name.clone(), p.shape.clone(), p.dtype))
        .collect()
}

/// The release's name for a block's (or a refiner block's) weight `leaf`.
fn block_leaf(leaf: &str) -> Option<&'static str> {
    Some(match leaf {
        "norm1.w" => "norm1.weight",
        "norm2.w" => "norm2.weight",
        "attn.qkv" => "attn.qkv_proj.weight",
        "attn.q_norm.w" => "attn.q_norm.weight",
        "attn.k_norm.w" => "attn.k_norm.weight",
        "attn.out" => "attn.out_proj.weight",
        "mlp.fc1" => "mlp.fc1.weight",
        "mlp.fc2" => "mlp.fc2.weight",
        _ => return None,
    })
}

/// The release's name for the text encoder layer's weight `leaf`.
fn te_leaf(leaf: &str) -> Option<&'static str> {
    Some(match leaf {
        "attn_norm.w" => "input_layernorm.weight",
        "q" => "self_attn.q_proj.weight",
        "k" => "self_attn.k_proj.weight",
        "v" => "self_attn.v_proj.weight",
        "o" => "self_attn.o_proj.weight",
        "q_norm.w" => "self_attn.q_norm.weight",
        "k_norm.w" => "self_attn.k_norm.weight",
        "mlp_norm.w" => "post_attention_layernorm.weight",
        "mlp.gate" => "mlp.gate_proj.weight",
        "mlp.up" => "mlp.up_proj.weight",
        "mlp.down" => "mlp.down_proj.weight",
        _ => return None,
    })
}

/// A biased projection's leaf (`w`, `bias`) as the release names it.
fn biased(stem: &str, leaf: &str) -> String {
    match leaf {
        "w" => format!("{stem}.weight"),
        "bias" => format!("{stem}.bias"),
        other => panic!("`{stem}` holds no `{other}`"),
    }
}

/// The tensor the release stores the weight `path` in, and how many of
/// the weights read it as a run of its rows (the blocks' adaLN projections
/// are one tensor a block, a run a modality); `None` for a constant.
fn named(path: &str, at: &str) -> Option<(String, u64)> {
    let (head, rest) = path.split_once('.').expect("a weight under a field");
    if head == "te" {
        let te = "te.model.language_model.";
        if rest == "embed" {
            return Some((format!("{te}embed_tokens.weight"), 1));
        }
        let rest = rest.strip_prefix("layers.").expect("a text encoder layer");
        let (l, leaf) = rest.split_once('.').expect("a layer's weight");
        let name = te_leaf(leaf).unwrap_or_else(|| panic!("no name for `{path}`"));
        return Some((format!("{te}layers.{l}.{name}"), 1));
    }
    assert_eq!(head, "dit", "`{path}`");
    let (field, leaf) = rest.split_once('.').expect("a weight of the DiT's");
    let stem = |s: &str| format!("{at}{s}");
    Some(match field {
        "rope" => return None,
        "video_patch" => (biased(&stem("video_patch_proj"), leaf), 1),
        "audio_patch" => (biased(&stem("audio_patch_proj"), leaf), 1),
        "condition" => (biased(&stem("condition_proj"), leaf), 1),
        "t_in" => (biased(&stem("time_embedder.proj_in"), leaf), 1),
        "t_out" => (biased(&stem("time_embedder.proj_out"), leaf), 1),
        "refine_norm" => (stem("token_refiner.final_norm.weight"), 1),
        "final_norm" => (stem("final_layer.norm.weight"), 1),
        "final_adaln" => (biased(&stem("final_layer.adaln_proj.linear"), leaf), 1),
        "video_out" => (biased(&stem("final_layer.video_out"), leaf), 1),
        "audio_out" => (biased(&stem("final_layer.audio_out"), leaf), 1),
        "refine" | "blocks" => {
            let (i, leaf) = leaf.split_once('.').expect("a block's weight");
            let block = if field == "refine" {
                format!("token_refiner.blocks.{i}")
            } else {
                format!("blocks.{i}")
            };
            if let Some(adaln) = leaf.strip_prefix("adaln.") {
                let (_, leaf) = adaln.split_once('.').expect("a modality's projection");
                return Some((
                    biased(&stem(&format!("{block}.adaln_proj.linear")), leaf),
                    0,
                ));
            }
            let name = block_leaf(leaf).unwrap_or_else(|| panic!("no name for `{path}`"));
            (stem(&format!("{block}.{name}")), 1)
        }
        other => panic!("no name for `{path}` (`{other}`)"),
    })
}

/// The tensors of the release the deployment `deployment` serves: under
/// `dit.` (and its text encoder under `te.`) where `pipeline`, else bare.
/// Each is stored bf16, or f32 where its weight is; a block's adaLN
/// projections are one tensor, the modalities' runs stacked on its rows.
pub fn h3_release(deployment: &str, pipeline: bool) -> Vec<Held> {
    let listed = super::retired::listed(deployment, || {
        super::diffusion::Tensors(h3_spelled(deployment, true))
    })
    .0;
    if pipeline {
        return listed;
    }
    // A bare transformer stores the pipeline's `dit.` names without it.
    listed
        .into_iter()
        .map(|(name, shape, dtype)| {
            let name = name
                .strip_prefix("dit.")
                .map_or(name.clone(), str::to_string);
            (name, shape, dtype)
        })
        .collect()
}

/// The release of `deployment` spelled from its older package's trace.
fn h3_spelled(deployment: &str, pipeline: bool) -> Vec<Held> {
    let at = if pipeline { "dit." } else { "" };
    let mut out: BTreeMap<String, (Vec<u64>, &'static str)> = BTreeMap::new();
    for (path, shape, dtype) in params_of(deployment) {
        let Some((name, whole)) = named(&path, at) else {
            continue;
        };
        let stored = if dtype == poem::Dtype::F32 {
            "F32"
        } else {
            "BF16"
        };
        match out.get_mut(&name) {
            // A run of rows another modality's projection also reads.
            Some((have, _)) if whole == 0 => have[0] += shape[0],
            Some(_) => panic!("`{name}` is stored twice"),
            None => {
                out.insert(name, (shape, stored));
            }
        }
    }
    out.into_iter()
        .map(|(name, (shape, dtype))| (name, shape, dtype))
        .collect()
}

/// [`h3_release`] as `model.safetensors` under `dir`, `edit` changing its
/// tensors first.
pub fn h3_checkpoint_with(
    dir: &Path,
    deployment: &str,
    pipeline: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors = h3_release(deployment, pipeline);
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`h3_checkpoint_with`], unchanged.
pub fn h3_checkpoint(dir: &Path, deployment: &str, pipeline: bool) -> ztensor::Source {
    h3_checkpoint_with(dir, deployment, pipeline, |_| {})
}
