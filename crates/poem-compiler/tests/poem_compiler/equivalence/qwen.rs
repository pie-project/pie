//! Fixture checkpoints of the dense and routed Qwen 2 / Qwen 3 families
//! (`qwen25`, `qwen3`, `qwen3_embed`, `qwen3_moe`): every layer full
//! attention, as Transformers spells it, at a size's real widths, values zero.

use std::path::Path;

use super::{Held, block_fp8, mlx_quantized, sparse_safetensors};

/// A Qwen 2 or Qwen 3 model's dimensions, as its spec and its entry state
/// them, and what its checkpoint holds past the trunk.
#[derive(Clone, Copy, Debug)]
pub struct Qwen {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// The MLP's width, or each routed expert's.
    pub inter: u64,
    pub tied: bool,
    /// Qwen 2's q, k and v biases.
    pub biased: bool,
    /// Qwen 3's per-head q and k norms.
    pub qk_norm: bool,
    /// The routed experts' count, where its MLPs are routed (Qwen 3 MoE).
    pub experts: Option<u64>,
    /// Whether it holds Qwen 3's MTP draft head (`mtp.`).
    pub mtp: bool,
    /// What its trunk's names start with: `model.`, or nothing (the
    /// Qwen3-Embedding releases).
    pub prefix: &'static str,
}

/// How a checkpoint stores a Qwen model's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwenLayout {
    /// As released: bf16 throughout.
    Hf,
    /// Qwen's FP8 releases: each projection and expert e4m3 beside f32
    /// `.weight_scale_inv` factors a 128-square block.
    BlockFp8,
    /// compressed-tensors' per-channel FP8 (RedHatAI's `*-FP8-dynamic`):
    /// each projection e4m3 beside a `[rows, 1]` `.weight_scale`.
    ChannelFp8,
    /// NVIDIA ModelOpt's NVFP4: each projection and expert e2m1 pairs, e4m3
    /// scales a 16, scalar `.weight_scale_2` and `.input_scale`.
    Nvfp4,
    /// mlx_lm's conversion of a routed model: each layer's experts stacked
    /// under `switch_mlp`, bf16.
    Mlx,
    /// [`QwenLayout::Mlx`] as mlx-community's 4-bit releases store it: each
    /// matrix affine 4-bit codes in groups of 64, the router 8-bit.
    MlxU4,
}

/// A Qwen checkpoint of dimensions `c` laid out as `layout` spells it.
pub fn qwen_checkpoint(dir: &Path, c: &Qwen, layout: QwenLayout) -> ztensor::Source {
    qwen_checkpoint_with(dir, c, layout, |_| {})
}

/// [`qwen_checkpoint`], its tensors' names, shapes and dtypes edited by
/// `edit` before it is written.
pub fn qwen_checkpoint_with(
    dir: &Path,
    c: &Qwen,
    layout: QwenLayout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mlx = matches!(layout, QwenLayout::Mlx | QwenLayout::MlxU4);
    let p = c.prefix;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    if !c.tied {
        put("lm_head.weight".to_string(), vec![c.vocab, c.hidden]);
    }
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        if c.biased {
            put(n("self_attn.q_proj.bias"), vec![q]);
            put(n("self_attn.k_proj.bias"), vec![kv]);
            put(n("self_attn.v_proj.bias"), vec![kv]);
        }
        if c.qk_norm {
            put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
            put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
        }
        match c.experts {
            None => {
                put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
            }
            Some(experts) => {
                put(n("mlp.gate.weight"), vec![experts, c.hidden]);
                if mlx {
                    let e = |leg: &str| n(&format!("mlp.switch_mlp.{leg}.weight"));
                    put(e("gate_proj"), vec![experts, c.inter, c.hidden]);
                    put(e("up_proj"), vec![experts, c.inter, c.hidden]);
                    put(e("down_proj"), vec![experts, c.hidden, c.inter]);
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
    if c.mtp {
        // Qwen 3's MTP head: its own table and head, three taps' `fc`, q, k
        // and v from the embedding and from the hidden state apart.
        let m = |leaf: &str| format!("mtp.{leaf}.weight");
        put(m("embed"), vec![c.vocab, c.hidden]);
        for i in 0..3 {
            put(m(&format!("fc.{i}")), vec![c.hidden, c.hidden]);
        }
        for norm in ["input_norm", "hidden_norm", "mlp_norm", "norm"] {
            put(m(norm), vec![c.hidden]);
        }
        put(m("q_embed"), vec![q, c.hidden]);
        put(m("q_hidden"), vec![q, c.hidden]);
        for leg in ["k_embed", "k_hidden", "v_embed", "v_hidden"] {
            put(m(leg), vec![kv, c.hidden]);
        }
        put(m("o"), vec![c.hidden, q]);
        put(m("gate"), vec![c.inter, c.hidden]);
        put(m("up"), vec![c.inter, c.hidden]);
        put(m("down"), vec![c.hidden, c.inter]);
        put(m("head"), vec![c.vocab, c.hidden]);
    }
    let tensors = match layout {
        QwenLayout::Hf | QwenLayout::Mlx => tensors,
        QwenLayout::BlockFp8 => block_fp8(tensors, &format!("{p}layers.")),
        QwenLayout::ChannelFp8 => channel_fp8(tensors, p),
        QwenLayout::Nvfp4 => nvfp4(tensors, p),
        QwenLayout::MlxU4 => mlx_quantized(tensors),
    };
    let mut tensors = tensors;
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// Whether `name` is a trunk projection or expert leg a quantized release
/// stores quantized: not a norm, the router, the table or the head.
fn quantized_leg(name: &str, prefix: &str) -> bool {
    const LEGS: [&str; 7] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        ".gate_proj.weight",
        ".up_proj.weight",
        ".down_proj.weight",
    ];
    name.starts_with(&format!("{prefix}layers.")) && LEGS.iter().any(|t| name.ends_with(t))
}

/// `tensors` as compressed-tensors' per-channel FP8 stores them: each
/// projection e4m3 beside a bf16 `.weight_scale` of one value a row.
fn channel_fp8(tensors: Vec<Held>, prefix: &str) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if quantized_leg(&name, prefix) {
            let stem = name.strip_suffix(".weight").expect("a leg is a `.weight`");
            out.push((format!("{stem}.weight_scale"), vec![shape[0], 1], "BF16"));
            out.push((name, shape, "F8_E4M3"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    out
}

/// `tensors` as ModelOpt's NVFP4 recipe stores a dense or routed Qwen 3:
/// each projection and expert leg e2m1 pairs, e4m3 scales a 16, scalar
/// `.weight_scale_2` and `.input_scale`; the rest bf16.
fn nvfp4(tensors: Vec<Held>, prefix: &str) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if quantized_leg(&name, prefix) {
            let stem = name.strip_suffix(".weight").expect("a leg is a `.weight`");
            let (rows, cols) = (shape[0], shape[1]);
            out.push((
                format!("{stem}.weight_scale"),
                vec![rows, cols / 16],
                "F8_E4M3",
            ));
            out.push((format!("{stem}.weight_scale_2"), vec![], "F32"));
            out.push((format!("{stem}.input_scale"), vec![], "F32"));
            out.push((name, vec![rows, cols / 2], "U8"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    out
}

/// Every older deployment of the package `package` gated against the entry
/// `moved` names for its model id (`gate`), and, where it stores its weights
/// at one dtype, imported to it as its target (`gate_by_target`): how many
/// were gated each way. A model id no entry serves fails it.
pub fn closure(package: &str, moved: &[(&str, &str)]) -> (usize, usize) {
    closure_with(package, moved, None)
}

/// [`closure`], the media markers found at `ids`, the release tokenizer's.
pub fn closure_with(
    package: &str,
    moved: &[(&str, &str)],
    ids: Option<&super::Ids>,
) -> (usize, usize) {
    let moved: std::collections::BTreeMap<&str, &str> = moved.iter().copied().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
    {
        let id = d.model.id.as_str();
        let entry = moved
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        super::gate(&d.name, entry, None, ids).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            super::gate_by_target(&d.name, entry, None, ids).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
    }
    (weighed, targeted)
}

/// Ternary-Bonsai 27B's dimensions: Qwen 3.6 27B's hybrid trunk.
pub struct Bonsai {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub attn_every: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub k_dim: u64,
    pub v_dim: u64,
    pub conv_kernel: u64,
    pub inter: u64,
}

/// A Ternary-Bonsai MLX pack (the vendor runtime's loaded weights saved
/// whole, bf16) under `dir`, its tensors changed by `edit` first: the trunk
/// under `language_model.model.`, each rotation's signs beside the first
/// layer's projections it turns.
pub fn bonsai_mlx(dir: &Path, c: &Bonsai, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let t = |leaf: &str| format!("language_model.model.{leaf}");
    let qkv = 2 * c.k_heads * c.k_dim + c.v_heads * c.v_dim;
    let v_w = c.v_heads * c.v_dim;
    let mut tensors: Vec<Held> = vec![
        (t("embed_tokens.weight"), vec![c.vocab, c.hidden], "BF16"),
        (t("norm.weight"), vec![c.hidden], "BF16"),
        (
            "language_model.lm_head.weight".to_string(),
            vec![c.vocab, c.hidden],
            "BF16",
        ),
        (
            t("layers.0.linear_attn.in_proj_qkv.signs"),
            vec![c.hidden],
            "BF16",
        ),
        (t("layers.0.linear_attn.out_proj.signs"), vec![v_w], "BF16"),
        (t("layers.0.mlp.down_proj.signs"), vec![c.inter], "BF16"),
    ];
    for l in 0..c.layers {
        let n = |leaf: &str| t(&format!("layers.{l}.{leaf}"));
        let mut put = |leaf: &str, shape: Vec<u64>, dtype: &'static str| {
            tensors.push((n(leaf), shape, dtype));
        };
        put("input_layernorm.weight", vec![c.hidden], "BF16");
        put("post_attention_layernorm.weight", vec![c.hidden], "BF16");
        if l % c.attn_every == c.attn_every - 1 {
            let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
            put("self_attn.q_proj.weight", vec![2 * q, c.hidden], "BF16");
            put("self_attn.k_proj.weight", vec![kv, c.hidden], "BF16");
            put("self_attn.v_proj.weight", vec![kv, c.hidden], "BF16");
            put("self_attn.o_proj.weight", vec![c.hidden, q], "BF16");
            put("self_attn.q_norm.weight", vec![c.head_dim], "BF16");
            put("self_attn.k_norm.weight", vec![c.head_dim], "BF16");
        } else {
            put(
                "linear_attn.in_proj_qkv.weight",
                vec![qkv, c.hidden],
                "BF16",
            );
            put("linear_attn.in_proj_z.weight", vec![v_w, c.hidden], "BF16");
            put(
                "linear_attn.in_proj_b.weight",
                vec![c.v_heads, c.hidden],
                "BF16",
            );
            put(
                "linear_attn.in_proj_a.weight",
                vec![c.v_heads, c.hidden],
                "BF16",
            );
            put(
                "linear_attn.conv1d.weight",
                vec![qkv, c.conv_kernel, 1],
                "BF16",
            );
            put("linear_attn.dt_bias", vec![c.v_heads], "BF16");
            put("linear_attn.A_log", vec![c.v_heads], "F32");
            put("linear_attn.norm.weight", vec![c.v_dim], "F32");
            put("linear_attn.out_proj.weight", vec![c.hidden, v_w], "BF16");
        }
        put("mlp.gate_proj.weight", vec![c.inter, c.hidden], "BF16");
        put("mlp.up_proj.weight", vec![c.inter, c.hidden], "BF16");
        put("mlp.down_proj.weight", vec![c.hidden, c.inter], "BF16");
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// Qwen 4's dimensions, as its entries state them.
pub struct Qwen4 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub k_dim: u64,
    pub v_dim: u64,
    pub conv_kernel: u64,
    pub streams: u64,
    pub lowrank: u64,
    pub experts: u64,
    pub inter: u64,
    pub shared_inter: u64,
    pub ple_layer: u64,
    pub ple_heads_per_ngram: u64,
    pub ple_ngram: u64,
    pub ple_base_vocab: u64,
    pub ple_divisible_by: u64,
    pub ple_split_parts: u64,
    pub ple_conv_kernel: u64,
    pub index_heads: u64,
    pub index_head_dim: u64,
    pub vision_depth: u64,
    pub vision_hidden: u64,
    pub vision_inter: u64,
}

impl Qwen4 {
    /// The n-gram table's rows: a prime a head from the base vocabulary up,
    /// summed and padded, as the checkpoint's own code derives them.
    fn ple_rows(&self) -> u64 {
        let is_prime = |v: u64| {
            v >= 2
                && (2..)
                    .take_while(|d| d * d <= v)
                    .all(|d| !v.is_multiple_of(d))
        };
        let heads = (self.ple_ngram - 1) * self.ple_heads_per_ngram;
        let (mut total, mut prime) = (0, self.ple_base_vocab - 1);
        for _ in 0..heads {
            prime += 1;
            while !is_prime(prime) {
                prime += 1;
            }
            total += prime;
        }
        total.div_ceil(self.ple_divisible_by) * self.ple_divisible_by
    }
}

/// A Qwen 4 checkpoint as Transformers stores it (bf16) under `dir`: the
/// trunk under `model.language_model.`, each layer's routed experts fused
/// (`gate_up_proj`), the n-gram table in `ple_split_parts` shards, with
/// its MTP head (`mtp.`) and tower (`model.visual.`) where asked; its
/// tensors changed by `edit` first.
pub fn qwen4_hf(
    dir: &Path,
    c: &Qwen4,
    mtp: bool,
    tower: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let sh = c.streams * c.hidden;
    let qkv = 2 * c.k_heads * c.k_dim + c.v_heads * c.v_dim;
    let v_w = c.v_heads * c.v_dim;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    let t = |leaf: &str| format!("model.language_model.{leaf}");
    put(t("embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put("lm_head.weight".to_string(), vec![c.vocab, c.hidden]);
    let mixer = |put: &mut dyn FnMut(String, Vec<u64>), site: &str, injects: bool| {
        put(format!("{site}.hc_norm.weight"), vec![sh]);
        put(
            format!("{site}.input_mix_weight_down.weight"),
            vec![c.lowrank, sh],
        );
        put(
            format!("{site}.input_mix_weight_up.weight"),
            vec![sh, c.lowrank],
        );
        if injects {
            put(
                format!("{site}.block_inject_weight.weight"),
                vec![c.streams, sh],
            );
        }
    };
    let attention = |put: &mut dyn FnMut(String, Vec<u64>), n: &dyn Fn(&str) -> String| {
        let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
        put(n("self_attn.q_proj.weight"), vec![2 * q, c.hidden]);
        put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
        put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
        put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
        put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
    };
    let routed = |put: &mut dyn FnMut(String, Vec<u64>), n: &dyn Fn(&str) -> String| {
        put(n("mlp.gate.weight"), vec![c.experts, c.hidden]);
        put(
            n("mlp.experts.gate_up_proj"),
            vec![c.experts, 2 * c.inter, c.hidden],
        );
        put(
            n("mlp.experts.down_proj"),
            vec![c.experts, c.hidden, c.inter],
        );
        put(
            n("mlp.shared_expert.gate_proj.weight"),
            vec![c.shared_inter, c.hidden],
        );
        put(
            n("mlp.shared_expert.up_proj.weight"),
            vec![c.shared_inter, c.hidden],
        );
        put(
            n("mlp.shared_expert.down_proj.weight"),
            vec![c.hidden, c.shared_inter],
        );
        put(n("mlp.shared_expert_gate.weight"), vec![1, c.hidden]);
    };
    for l in 0..c.layers {
        let n = |leaf: &str| t(&format!("layers.{l}.{leaf}"));
        if l % 4 == 3 {
            attention(&mut put, &n);
            let ihd = c.index_head_dim;
            put(
                n("self_attn.indexer.index_qk_proj.weight"),
                vec![c.index_heads * ihd + ihd, c.hidden],
            );
            put(n("self_attn.indexer.q_layernorm.weight"), vec![ihd]);
            put(n("self_attn.indexer.k_layernorm.weight"), vec![ihd]);
        } else {
            put(n("linear_attn.in_proj_qkv.weight"), vec![qkv, c.hidden]);
            put(n("linear_attn.in_proj_z.weight"), vec![v_w, c.hidden]);
            put(n("linear_attn.in_proj_b.weight"), vec![c.v_heads, c.hidden]);
            put(n("linear_attn.in_proj_a.weight"), vec![c.v_heads, c.hidden]);
            put(n("linear_attn.conv1d.weight"), vec![qkv, 1, c.conv_kernel]);
            put(n("linear_attn.dt_bias"), vec![c.v_heads]);
            put(n("linear_attn.A_log"), vec![c.v_heads]);
            put(n("linear_attn.norm.weight"), vec![c.v_dim]);
            put(n("linear_attn.out_proj.weight"), vec![c.hidden, v_w]);
        }
        mixer(&mut put, &n("attn_hyper_connection"), true);
        mixer(&mut put, &n("mlp_hyper_connection"), true);
        routed(&mut put, &n);
    }
    let heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram;
    let p = |leaf: &str| t(&format!("layers.{}.ple.{leaf}", c.ple_layer));
    for i in 0..c.ple_split_parts {
        put(
            p(&format!("ple_embedding.ngram_embedding.shard_{i}.weight")),
            vec![c.ple_rows() / c.ple_split_parts, c.hidden / heads],
        );
    }
    put(p("key_proj.weight"), vec![sh, c.hidden]);
    put(p("value_proj.weight"), vec![c.hidden, c.hidden]);
    for norm in ["norm_key", "norm_query", "norm_conv"] {
        put(p(&format!("{norm}.weight")), vec![sh]);
    }
    put(p("conv1d.weight"), vec![sh, 1, c.ple_conv_kernel]);
    mixer(&mut put, &t("hyper_connection_mixer"), false);
    if mtp {
        put(
            "mtp.pre_fc_norm_embedding.weight".to_string(),
            vec![c.hidden],
        );
        put("mtp.pre_fc_norm_hidden.weight".to_string(), vec![sh]);
        put(
            "mtp.fc_embedding.weight".to_string(),
            vec![c.hidden, c.hidden],
        );
        put("mtp.fc_hidden.weight".to_string(), vec![c.hidden, c.hidden]);
        let n = |leaf: &str| format!("mtp.layers.0.{leaf}");
        attention(&mut put, &n);
        mixer(&mut put, &n("attn_hyper_connection"), true);
        mixer(&mut put, &n("mlp_hyper_connection"), true);
        routed(&mut put, &n);
        mixer(&mut put, "mtp.hyper_connection_mixer", false);
    }
    if tower {
        let (th, ti) = (c.vision_hidden, c.vision_inter);
        let v = |leaf: &str| format!("model.visual.{leaf}");
        put(v("patch_embed.proj.weight"), vec![th, 3, 2, 16, 16]);
        put(v("patch_embed.proj.bias"), vec![th]);
        put(v("pos_embed.weight"), vec![48 * 48, th]);
        for b in 0..c.vision_depth {
            let n = |leaf: &str| v(&format!("blocks.{b}.{leaf}"));
            for (leaf, shape) in [
                ("norm1.weight", vec![th]),
                ("norm1.bias", vec![th]),
                ("attn.qkv.weight", vec![3 * th, th]),
                ("attn.qkv.bias", vec![3 * th]),
                ("attn.proj.weight", vec![th, th]),
                ("attn.proj.bias", vec![th]),
                ("norm2.weight", vec![th]),
                ("norm2.bias", vec![th]),
                ("mlp.linear_fc1.weight", vec![ti, th]),
                ("mlp.linear_fc1.bias", vec![ti]),
                ("mlp.linear_fc2.weight", vec![th, ti]),
                ("mlp.linear_fc2.bias", vec![th]),
            ] {
                put(n(leaf), shape);
            }
        }
        let merged = 4 * th;
        for (leaf, shape) in [
            ("merger.norm.weight", vec![th]),
            ("merger.norm.bias", vec![th]),
            ("merger.linear_fc1.weight", vec![merged, merged]),
            ("merger.linear_fc1.bias", vec![merged]),
            ("merger.linear_fc2.weight", vec![c.hidden, merged]),
            ("merger.linear_fc2.bias", vec![c.hidden]),
        ] {
            put(v(leaf), shape);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}
