//! Nemotron-3's fixture checkpoints: the release's Hugging Face names under
//! `backbone.`, as a bf16 release stores them (Nano's and Ultra's), as
//! ModelOpt exports Super (routed experts NVFP4, most projections e4m3
//! under one scale, the rest bf16, layer by layer as the export chose) and
//! Nano (its experts, shared experts and the Mamba-2 mixers away from the
//! attention NVFP4), and as mlx_lm converts Ultra and Nano to 4 bits (each Linear
//! U32 codes beside bf16 `.scales`/`.biases` a 64, the experts stacked under
//! `switch_mlp`, the table and the head quantized alike, the router left as
//! it was).

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A Nemotron-3 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Debug)]
pub struct NemotronH {
    pub layers: u64,
    pub pattern: &'static str,
    pub hidden: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub mamba_heads: u64,
    pub mamba_head_dim: u64,
    pub experts: u64,
    pub latent: Option<u64>,
    pub moe_inter: u64,
    pub shared_inter: u64,
    pub inter: u64,
}

/// How a fixture stores a Nemotron-3 checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemotronHLayout {
    /// The bf16 release.
    Hf,
    /// ModelOpt's Super export: NVFP4 experts, FP8 and bf16 projections.
    ModelOptSuper,
    /// ModelOpt's Nano export: NVFP4 away from the attention.
    ModelOptNano,
    /// mlx_lm's 4-bit conversion.
    MlxU4,
}

pub const VOCAB: u64 = 131_072;
const HEAD_DIM: u64 = 128;
const GROUPS: u64 = 8;
const STATE: u64 = 128;
const KERNEL: u64 = 4;

/// Super's layers each projection is kept bf16 at where most are FP8, and
/// FP8 at where most are bf16, as its ModelOpt export chose; its one NVFP4
/// shared expert's down projection.
const SUPER_BF16_AT: [(&str, &[u64]); 4] = [
    ("in_proj", &[22, 24, 33, 35, 38, 42, 44, 46, 64, 75, 77, 80]),
    ("out_proj", &[6, 15, 20, 22, 24, 27, 29, 31, 33, 35, 46]),
    ("shared_experts.up_proj", &[41]),
    ("shared_experts.down_proj", &[1, 8, 76]),
];
const SUPER_FP8_AT: [(&str, &[u64]); 3] = [
    ("fc1_latent_proj", &[1, 3, 5]),
    ("fc2_latent_proj", &[3]),
    ("o_proj", &[69, 78]),
];
const SUPER_NVFP4_SHARED_DOWN: u64 = 1;

/// How a projection is stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kept {
    Bf16,
    Fp8,
    Nvfp4,
    Mlx,
}

/// A Nemotron-3 checkpoint of dimensions `c` laid out as `layout`, its
/// values zero.
pub fn nemotron_h_checkpoint(
    dir: &Path,
    c: &NemotronH,
    layout: NemotronHLayout,
) -> ztensor::Source {
    nemotron_h_checkpoint_with(dir, c, layout, |_| {})
}

/// [`nemotron_h_checkpoint`], its tensors edited by `edit` before it is
/// written.
pub fn nemotron_h_checkpoint_with(
    dir: &Path,
    c: &NemotronH,
    layout: NemotronHLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let h = c.hidden;
    let pattern: Vec<char> = c.pattern.chars().collect();
    let inner = c.mamba_heads * c.mamba_head_dim;
    let conv = inner + 2 * GROUPS * STATE;
    let mut tensors: Vec<Held> = Vec::new();
    let mlx = layout == NemotronHLayout::MlxU4;
    // A Mamba-2 mixer ahead of an attention layer, Nano's ModelOpt export
    // keeps bf16.
    let beside_attention = |l: usize| pattern[l] == '*' || pattern.get(l + 1) == Some(&'*');
    let at = |table: &[(&str, &[u64])], kind: &str, l: u64| {
        table.iter().any(|(k, ls)| *k == kind && ls.contains(&l))
    };
    let kept = |kind: &str, l: usize| -> Kept {
        let l64 = l as u64;
        match layout {
            NemotronHLayout::Hf => Kept::Bf16,
            NemotronHLayout::MlxU4 => Kept::Mlx,
            NemotronHLayout::ModelOptNano => match kind {
                "q_proj" | "k_proj" | "v_proj" | "o_proj" => Kept::Bf16,
                "in_proj" | "out_proj" if beside_attention(l) => Kept::Bf16,
                _ => Kept::Nvfp4,
            },
            NemotronHLayout::ModelOptSuper => match kind {
                "q_proj" | "k_proj" | "v_proj" => Kept::Bf16,
                "shared_experts.down_proj" if l64 == SUPER_NVFP4_SHARED_DOWN => Kept::Nvfp4,
                k if at(&SUPER_FP8_AT, k, l64) => Kept::Fp8,
                k if SUPER_FP8_AT.iter().any(|(t, _)| *t == k) => Kept::Bf16,
                k if at(&SUPER_BF16_AT, k, l64) => Kept::Bf16,
                _ => Kept::Fp8,
            },
        }
    };
    let quantized_scalars = matches!(
        layout,
        NemotronHLayout::ModelOptSuper | NemotronHLayout::ModelOptNano
    );
    let mut put =
        |name: String, shape: Vec<u64>, dtype: &'static str| tensors.push((name, shape, dtype));
    let proj = |put: &mut dyn FnMut(String, Vec<u64>, &'static str),
                stem: String,
                rows: u64,
                cols: u64,
                how: Kept| match how {
        Kept::Bf16 => put(format!("{stem}.weight"), vec![rows, cols], "BF16"),
        Kept::Fp8 => {
            put(format!("{stem}.weight"), vec![rows, cols], "F8_E4M3");
            put(format!("{stem}.weight_scale"), vec![], "F32");
            put(format!("{stem}.input_scale"), vec![], "F32");
        }
        Kept::Nvfp4 => {
            put(format!("{stem}.weight"), vec![rows, cols / 2], "U8");
            put(
                format!("{stem}.weight_scale"),
                vec![rows, cols / 16],
                "F8_E4M3",
            );
            put(format!("{stem}.weight_scale_2"), vec![], "F32");
            put(format!("{stem}.input_scale"), vec![], "F32");
        }
        Kept::Mlx => {
            put(format!("{stem}.weight"), vec![rows, cols / 8], "U32");
            put(format!("{stem}.scales"), vec![rows, cols / 64], "BF16");
            put(format!("{stem}.biases"), vec![rows, cols / 64], "BF16");
        }
    };
    // The release's f32 Mamba-2 scalars; ModelOpt's and mlx_lm's are bf16.
    let scalar = if layout == NemotronHLayout::Hf {
        "F32"
    } else {
        "BF16"
    };
    // mlx_lm quantizes the table and the head as it does every Linear.
    let ends = if mlx { Kept::Mlx } else { Kept::Bf16 };
    proj(&mut put, "backbone.embeddings".into(), VOCAB, h, ends);
    proj(&mut put, "lm_head".into(), VOCAB, h, ends);
    put("backbone.norm_f.weight".into(), vec![h], "BF16");
    for (l, &kind) in pattern.iter().enumerate().take(c.layers as usize) {
        let n = |leaf: &str| format!("backbone.layers.{l}.{leaf}");
        let m = |leaf: &str| n(&format!("mixer.{leaf}"));
        put(n("norm.weight"), vec![h], "BF16");
        match kind {
            'M' => {
                put(m("A_log"), vec![c.mamba_heads], scalar);
                put(m("D"), vec![c.mamba_heads], scalar);
                put(m("dt_bias"), vec![c.mamba_heads], "BF16");
                put(m("conv1d.bias"), vec![conv], "BF16");
                let conv_shape = if mlx {
                    vec![conv, KERNEL, 1]
                } else {
                    vec![conv, 1, KERNEL]
                };
                put(m("conv1d.weight"), conv_shape, "BF16");
                put(m("norm.weight"), vec![inner], "BF16");
                let width = inner + conv + c.mamba_heads;
                proj(&mut put, m("in_proj"), width, h, kept("in_proj", l));
                proj(&mut put, m("out_proj"), h, inner, kept("out_proj", l));
            }
            '*' => {
                let q = c.heads * HEAD_DIM;
                let kv = c.kv_heads * HEAD_DIM;
                proj(&mut put, m("q_proj"), q, h, kept("q_proj", l));
                proj(&mut put, m("k_proj"), kv, h, kept("k_proj", l));
                proj(&mut put, m("v_proj"), kv, h, kept("v_proj", l));
                proj(&mut put, m("o_proj"), h, q, kept("o_proj", l));
            }
            '-' => {
                proj(&mut put, m("up_proj"), c.inter, h, kept("up_proj", l));
                proj(&mut put, m("down_proj"), h, c.inter, kept("down_proj", l));
            }
            'E' => {
                // mlx_lm's router stays f32, as Nano's ModelOpt export
                // stores it; the others' is bf16.
                let router = if matches!(
                    layout,
                    NemotronHLayout::MlxU4 | NemotronHLayout::ModelOptNano
                ) {
                    "F32"
                } else {
                    "BF16"
                };
                put(m("gate.weight"), vec![c.experts, h], router);
                put(m("gate.e_score_correction_bias"), vec![c.experts], "F32");
                let width = c.latent.unwrap_or(h);
                if let Some(latent) = c.latent {
                    proj(
                        &mut put,
                        m("fc1_latent_proj"),
                        latent,
                        h,
                        kept("fc1_latent_proj", l),
                    );
                    proj(
                        &mut put,
                        m("fc2_latent_proj"),
                        h,
                        latent,
                        kept("fc2_latent_proj", l),
                    );
                }
                let si = c.shared_inter;
                proj(
                    &mut put,
                    m("shared_experts.up_proj"),
                    si,
                    h,
                    kept("shared_experts.up_proj", l),
                );
                proj(
                    &mut put,
                    m("shared_experts.down_proj"),
                    h,
                    si,
                    kept("shared_experts.down_proj", l),
                );
                let e = c.experts;
                let mi = c.moe_inter;
                if mlx {
                    for (leg, rows, cols) in [("fc1", mi, width), ("fc2", width, mi)] {
                        let stem = m(&format!("switch_mlp.{leg}"));
                        put(format!("{stem}.weight"), vec![e, rows, cols / 8], "U32");
                        put(format!("{stem}.scales"), vec![e, rows, cols / 64], "BF16");
                        put(format!("{stem}.biases"), vec![e, rows, cols / 64], "BF16");
                    }
                    continue;
                }
                let expert = if quantized_scalars {
                    Kept::Nvfp4
                } else {
                    Kept::Bf16
                };
                for x in 0..e {
                    proj(
                        &mut put,
                        m(&format!("experts.{x}.up_proj")),
                        mi,
                        width,
                        expert,
                    );
                    proj(
                        &mut put,
                        m(&format!("experts.{x}.down_proj")),
                        width,
                        mi,
                        expert,
                    );
                }
            }
            kind => panic!("no Nemotron-3 mixer is `{kind}`"),
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
