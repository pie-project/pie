//! Fixture checkpoints of Kimi-K3: a release's tensors spelled from an older
//! deployment's traced weights, as transformers stores them (under
//! `language_model.` or `model.`, each expert's legs bf16 or
//! compressed-tensors MXFP4) or as llama.cpp's GGUF does, values zero.

use std::collections::BTreeMap;
use std::path::Path;

use super::gemma::{Ggml, GgufKv, write_gguf};
use super::{Held, sparse_safetensors};

/// The weights the catalog's deployment `deployment` traces, by state path:
/// each one's dense shape and dtype (traced with every weight bf16, as a
/// release stores them; f32 where a weight states it).
pub fn params_of(deployment: &str) -> Vec<(String, Vec<u64>, poem::Dtype)> {
    let d = poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("the catalog serves no `{deployment}`"));
    let mut dense = d.deploy.clone();
    dense.weights.fill(poem::declare::Precision {
        dtype: poem::Dtype::Bf16,
        act: None,
    });
    let trace = d
        .package()
        .unwrap()
        .trace(&d.model.id, &dense, &d.name, poem::Platform::Cuda)
        .unwrap_or_else(|e| panic!("`{deployment}` does not trace: {e:#}"));
    trace
        .params
        .iter()
        .map(|p| (p.name.clone(), p.shape.clone(), p.dtype))
        .collect()
}

/// Where transformers' names sit and how the experts' legs are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KimiLayout {
    /// Under `language_model.` (the release) or `model.` (a text-only cut).
    pub nested: bool,
    /// Each leg compressed-tensors MXFP4 (`.weight_packed` beside
    /// `.weight_scale`), else bf16 `.weight`.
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

const MLA: &[(&str, &str)] = &[
    ("q_a_proj", "self_attn.q_a_proj.weight"),
    ("q_a_norm.w", "self_attn.q_a_layernorm.weight"),
    ("q_b_proj", "self_attn.q_b_proj.weight"),
    ("kv_a_proj", "self_attn.kv_a_proj_with_mqa.weight"),
    ("kv_a_norm.w", "self_attn.kv_a_layernorm.weight"),
    ("kv_b_proj", "self_attn.kv_b_proj.weight"),
    ("gate", "self_attn.g_proj.weight"),
    ("o_proj", "self_attn.o_proj.weight"),
    ("indexer.q_proj", "self_attn.indexer.wq_b.weight"),
    ("indexer.k_proj", "self_attn.indexer.wk.weight"),
    (
        "indexer.weights_proj",
        "self_attn.indexer.weights_proj.weight",
    ),
    ("indexer.k_norm.w", "self_attn.indexer.k_norm.weight"),
    ("indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"),
];

const KDA: &[(&str, &str)] = &[
    ("q", "self_attn.q_proj.weight"),
    ("k", "self_attn.k_proj.weight"),
    ("v", "self_attn.v_proj.weight"),
    ("f_a", "self_attn.f_a_proj.weight"),
    ("f_b", "self_attn.f_b_proj.weight"),
    ("b", "self_attn.b_proj.weight"),
    ("a_log", "self_attn.A_log"),
    ("gate", "self_attn.g_proj.weight"),
    ("o_norm", "self_attn.o_norm.weight"),
    ("o_proj", "self_attn.o_proj.weight"),
];

const LAYER: &[(&str, &str)] = &[
    ("mixer_norm.w", "input_layernorm.weight"),
    ("mlp_norm.w", "post_attention_layernorm.weight"),
    ("res_blend.norm", "self_attention_res_norm.weight"),
    ("res_blend.proj", "self_attention_res_proj.weight"),
    ("mlp_res.norm", "mlp_res_norm.weight"),
    ("mlp_res.proj", "mlp_res_proj.weight"),
    ("mlp.router", "block_sparse_moe.gate.weight"),
    ("mlp.bias", "block_sparse_moe.gate.e_score_correction_bias"),
    (
        "mlp.latent.down",
        "block_sparse_moe.routed_expert_down_proj.weight",
    ),
    (
        "mlp.latent.norm.w",
        "block_sparse_moe.routed_expert_norm.weight",
    ),
    (
        "mlp.latent.up",
        "block_sparse_moe.routed_expert_up_proj.weight",
    ),
    (
        "mlp.shared.gate",
        "block_sparse_moe.shared_experts.gate_proj.weight",
    ),
    (
        "mlp.shared.up",
        "block_sparse_moe.shared_experts.up_proj.weight",
    ),
    (
        "mlp.shared.down",
        "block_sparse_moe.shared_experts.down_proj.weight",
    ),
];

fn looked_up(table: &[(&'static str, &'static str)], leaf: &str) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == leaf).map(|(_, v)| *v)
}

/// The tensors of a release of the deployment `deployment`'s model, laid
/// out as `layout`.
pub fn kimi_release(deployment: &str, layout: KimiLayout) -> Vec<Held> {
    let trunk = if layout.nested {
        "language_model.model."
    } else {
        "model."
    };
    let head = if layout.nested {
        "language_model.lm_head.weight"
    } else {
        "lm_head.weight"
    };
    let mut out: BTreeMap<String, (Vec<u64>, &'static str)> = BTreeMap::new();
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str| {
        assert!(
            out.insert(name.clone(), (shape, dtype)).is_none(),
            "`{name}` is stored twice"
        );
    };
    for (path, shape, dtype) in params_of(deployment) {
        let stored = if dtype == poem::Dtype::F32 {
            "F32"
        } else {
            "BF16"
        };
        match path.as_str() {
            "embed" => put(format!("{trunk}embed_tokens.weight"), shape, stored),
            "head" => put(head.to_string(), shape, stored),
            "final_norm.w" => put(format!("{trunk}norm.weight"), shape, stored),
            "output_res.norm" => put(format!("{trunk}output_attn_res_norm.weight"), shape, stored),
            "output_res.proj" => put(format!("{trunk}output_attn_res_proj.weight"), shape, stored),
            _ => {
                let rest = path
                    .strip_prefix("layers.")
                    .unwrap_or_else(|| panic!("no name for `{path}`"));
                let (l, leaf) = rest.split_once('.').expect("a layer's weight");
                let at = |name: &str| format!("{trunk}layers.{l}.{name}");
                if leaf.starts_with("lora.") {
                    continue;
                }
                if let Some(name) = looked_up(LAYER, leaf) {
                    put(at(name), shape, stored);
                } else if let Some(m) = leaf.strip_prefix("mixer.") {
                    if m == "conv.w" {
                        let width = shape[0] / 3;
                        for p in ["q", "k", "v"] {
                            put(
                                at(&format!("self_attn.{p}_conv1d.weight")),
                                vec![width, 1, shape[1]],
                                stored,
                            );
                        }
                    } else if m == "dt_bias" {
                        put(at("self_attn.dt_bias"), vec![shape.iter().product()], "F32");
                    } else if let Some(name) = looked_up(MLA, m).or_else(|| looked_up(KDA, m)) {
                        put(at(name), shape, stored);
                    } else {
                        panic!("no name for `{path}`");
                    }
                } else if let Some(m) = leaf.strip_prefix("mlp.") {
                    let (legs, what) = match m {
                        "gate" | "up" | "down" if shape.len() == 2 => {
                            put(at(&format!("mlp.{m}_proj.weight")), shape, stored);
                            continue;
                        }
                        "gate" => (shape[0], "w1"),
                        "up" => (shape[0], "w3"),
                        "down" => (shape[0], "w2"),
                        _ => panic!("no name for `{path}`"),
                    };
                    let (rows, cols) = (shape[1], shape[2]);
                    for e in 0..legs {
                        let stem = at(&format!("block_sparse_moe.experts.{e}.{what}"));
                        if layout.packed {
                            put(format!("{stem}.weight_packed"), vec![rows, cols / 2], "U8");
                            put(format!("{stem}.weight_scale"), vec![rows, cols / 32], "U8");
                        } else {
                            put(format!("{stem}.weight"), vec![rows, cols], "BF16");
                        }
                    }
                } else {
                    panic!("no name for `{path}`");
                }
            }
        }
    }
    out.into_iter()
        .map(|(name, (shape, dtype))| (name, shape, dtype))
        .collect()
}

/// [`kimi_release`] as `model.safetensors` under `dir`, `edit` changing its
/// tensors first.
pub fn kimi_checkpoint_with(
    dir: &Path,
    deployment: &str,
    layout: KimiLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut tensors = kimi_release(deployment, layout);
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// [`kimi_checkpoint_with`], unchanged.
pub fn kimi_checkpoint(dir: &Path, deployment: &str, layout: KimiLayout) -> ztensor::Source {
    kimi_checkpoint_with(dir, deployment, layout, |_| {})
}

/// A GGUF of the deployment `deployment`'s model as llama.cpp's converter
/// names it (`blk.N.*`, the KDA's q, k and v one `ssm_in`), its routed
/// banks `experts`, every other matrix bf16 and vectors f32; `edit`
/// changes the tensors (name, logical shape, type) before it is written.
pub fn kimi_gguf(
    dir: &Path,
    deployment: &str,
    experts: Ggml,
    edit: impl FnOnce(&mut Vec<(String, Vec<u64>, Ggml)>),
) -> ztensor::Source {
    let mut t: Vec<(String, Vec<u64>, Ggml)> = Vec::new();
    let mut qkv: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let params = params_of(deployment);
    // The layers mixing by KDA, whose gate and output are `ssm_*`.
    let kda: std::collections::BTreeSet<String> = params
        .iter()
        .filter_map(|(p, _, _)| p.strip_suffix(".mixer.f_a"))
        .filter_map(|p| p.strip_prefix("layers."))
        .map(str::to_string)
        .collect();
    for (path, shape, dtype) in params {
        let ty = if dtype == poem::Dtype::F32 || shape.len() == 1 {
            Ggml::F32
        } else {
            Ggml::Bf16
        };
        let name = match path.as_str() {
            "embed" => "token_embd.weight".to_string(),
            "head" => "output.weight".to_string(),
            "final_norm.w" => "output_norm.weight".to_string(),
            _ => {
                let rest = path
                    .strip_prefix("layers.")
                    .unwrap_or_else(|| panic!("no GGUF name for `{path}`"));
                let (l, leaf) = rest.split_once('.').expect("a layer's weight");
                let blk = |n: &str| format!("blk.{l}.{n}");
                let n = match leaf {
                    _ if leaf.starts_with("lora.") => continue,
                    "mixer_norm.w" => "attn_norm.weight",
                    "mlp_norm.w" => "ffn_norm.weight",
                    "res_blend.norm" => "attn_res_norm.weight",
                    "res_blend.proj" => "attn_res_proj.weight",
                    "mixer.q_a_proj" => "attn_q_a.weight",
                    "mixer.q_a_norm.w" => "attn_q_a_norm.weight",
                    "mixer.q_b_proj" => "attn_q_b.weight",
                    "mixer.kv_a_proj" => "attn_kv_a_mqa.weight",
                    "mixer.kv_a_norm.w" => "attn_kv_a_norm.weight",
                    "mixer.kv_b_proj" => "attn_kv_b.weight",
                    "mixer.o_proj" => "attn_output.weight",
                    "mixer.q" | "mixer.k" | "mixer.v" => {
                        let at = qkv.entry(blk("ssm_in.weight")).or_insert(vec![0, shape[1]]);
                        at[0] += shape[0];
                        continue;
                    }
                    "mixer.conv.w" => "ssm_conv1d.weight",
                    "mixer.f_a" => "ssm_f_a.weight",
                    "mixer.f_b" => "ssm_f_b.weight",
                    "mixer.b" => "ssm_beta.weight",
                    "mixer.dt_bias" => "ssm_dt.bias",
                    "mixer.a_log" => "ssm_a",
                    "mixer.o_norm" => "ssm_norm.weight",
                    "mlp.router" => "ffn_gate_inp.weight",
                    "mlp.shared.gate" => "ffn_gate_shexp.weight",
                    "mlp.shared.up" => "ffn_up_shexp.weight",
                    "mlp.shared.down" => "ffn_down_shexp.weight",
                    "mlp.gate" | "mlp.up" | "mlp.down" => {
                        let what = &leaf["mlp.".len()..];
                        let (name, ty) = if shape.len() == 3 {
                            (format!("ffn_{what}_exps.weight"), experts)
                        } else {
                            (format!("ffn_{what}.weight"), ty)
                        };
                        t.push((blk(&name), shape, ty));
                        continue;
                    }
                    // A KDA's and an MLA's gate share a leaf.
                    "mixer.gate" if kda.contains(l) => "ssm_gate.weight",
                    "mixer.gate" => "attn_gate.weight",
                    _ => panic!("no GGUF name for `{path}`"),
                };
                // The KDA's output projection is `ssm_out`, the MLA's
                // `attn_output`.
                let n = if n == "attn_output.weight" && kda.contains(l) {
                    "ssm_out.weight"
                } else {
                    n
                };
                blk(n)
            }
        };
        t.push((name, shape, ty));
    }
    for (name, shape) in qkv {
        t.push((name, shape, Ggml::Bf16));
    }
    edit(&mut t);
    let path = dir.join("model.gguf");
    write_gguf(
        &path,
        &[("general.architecture", GgufKv::Str("kimi_k3"))],
        &t,
    );
    ztensor_compat::index(&path).expect("a fixture GGUF opens")
}
