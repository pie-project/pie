//! The Qwen families' importers (`qwen3`, `qwen3_moe`, `qwen25` and
//! DeepSeek-R1-Distill-Qwen over it, `qwen4` and Qwen 3.8 Flash Next over
//! it, `qwen36_bonsai`) and FLUX.2's, each read whole at its smallest size.

use poem::star::Knobs;

use crate::common::{Dtype, Tensors, program, reads_whole};

/// A dense or routed Qwen 2 / Qwen 3 model's dimensions.
struct Qwen {
    vocab: usize,
    hidden: usize,
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    tied: bool,
    /// Qwen 2's q, k and v biases.
    biased: bool,
    /// Qwen 3's per-head q and k norms.
    qk_norm: bool,
    /// The routed experts' count, where its MLPs are routed.
    experts: Option<usize>,
}

/// A Qwen 2 / Qwen 3 release as Transformers stores it, under `model.`.
fn qwen(c: &Qwen) -> Tensors {
    let mut t = Tensors::new("model.");
    t.put("embed_tokens.weight", &[c.vocab, c.hidden]);
    t.put("norm.weight", &[c.hidden]);
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        t.put(n("input_layernorm.weight"), &[c.hidden]);
        t.put(n("post_attention_layernorm.weight"), &[c.hidden]);
        let proj = |t: &mut Tensors, leg: &str, out: usize| {
            let stem = n(&format!("self_attn.{leg}_proj"));
            if c.biased {
                t.biased(stem, out, c.hidden);
            } else {
                t.linear(stem, out, c.hidden);
            }
        };
        proj(&mut t, "q", q);
        proj(&mut t, "k", kv);
        proj(&mut t, "v", kv);
        t.linear(n("self_attn.o_proj"), c.hidden, q);
        if c.qk_norm {
            t.put(n("self_attn.q_norm.weight"), &[c.head_dim]);
            t.put(n("self_attn.k_norm.weight"), &[c.head_dim]);
        }
        let mlp = |t: &mut Tensors, stem: &str| {
            t.linear(format!("{stem}.gate_proj"), c.inter, c.hidden);
            t.linear(format!("{stem}.up_proj"), c.inter, c.hidden);
            t.linear(format!("{stem}.down_proj"), c.hidden, c.inter);
        };
        match c.experts {
            None => mlp(&mut t, &n("mlp")),
            Some(experts) => {
                t.linear(n("mlp.gate"), experts, c.hidden);
                for e in 0..experts {
                    mlp(&mut t, &n(&format!("mlp.experts.{e}")));
                }
            }
        }
    }
    t.under("");
    if !c.tied {
        t.linear("lm_head", c.vocab, c.hidden);
    }
    t
}

#[test]
fn qwen3_reads_a_release_whole() {
    let c = Qwen {
        vocab: 151936,
        hidden: 1024,
        layers: 2,
        q_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        inter: 3072,
        tied: true,
        biased: false,
        qk_norm: true,
        experts: None,
    };
    reads_whole(
        "qwen3.poem",
        &["size=0p6b", "layers=2"],
        &qwen(&c).release(),
    );
}

#[test]
fn qwen3_moe_reads_a_release_whole() {
    let c = Qwen {
        vocab: 151936,
        hidden: 2048,
        layers: 1,
        q_heads: 32,
        kv_heads: 4,
        head_dim: 128,
        inter: 768,
        tied: false,
        biased: false,
        qk_norm: true,
        experts: Some(2),
    };
    reads_whole(
        "qwen3_moe.poem",
        &["size=30b_a3b", "layers=1", "experts=2"],
        &qwen(&c).release(),
    );
}

#[test]
fn qwen25_reads_a_release_whole() {
    let c = Qwen {
        vocab: 151936,
        hidden: 896,
        layers: 2,
        q_heads: 14,
        kv_heads: 2,
        head_dim: 64,
        inter: 4864,
        tied: true,
        biased: true,
        qk_norm: false,
        experts: None,
    };
    reads_whole(
        "qwen25.poem",
        &["layers=2", "size=0p5b"],
        &qwen(&c).release(),
    );
}

#[test]
fn r1_distill_qwen_reads_a_release_whole() {
    let c = Qwen {
        vocab: 151936,
        hidden: 1536,
        layers: 28,
        q_heads: 12,
        kv_heads: 2,
        head_dim: 128,
        inter: 8960,
        tied: false,
        biased: true,
        qk_norm: false,
        experts: None,
    };
    reads_whole(
        "qwen25.poem",
        &["size=r1_distill_1p5b"],
        &qwen(&c).release(),
    );
}

/// Ternary-Bonsai's MLX pack (the vendor runtime's loaded weights, bf16):
/// the trunk under `language_model.model.`, each rotation's signs beside
/// the first layer's projections it turns. Qwen 3.6 27B's widths, `layers`
/// deep.
fn bonsai_mlx(layers: usize) -> Tensors {
    let (vocab, hidden, inter, head_dim) = (248320, 5120, 17408, 256);
    let (q_heads, kv_heads, k_heads, v_heads, k_dim, v_dim) = (24, 4, 16, 48, 128, 128);
    let qkv = 2 * k_heads * k_dim + v_heads * v_dim;
    let v_w = v_heads * v_dim;
    let mut t = Tensors::new("language_model.model.");
    t.put("embed_tokens.weight", &[vocab, hidden]);
    t.put("norm.weight", &[hidden]);
    t.put("layers.0.linear_attn.in_proj_qkv.signs", &[hidden]);
    t.put("layers.0.linear_attn.out_proj.signs", &[v_w]);
    t.put("layers.0.mlp.down_proj.signs", &[inter]);
    for l in 0..layers {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        t.put(n("input_layernorm.weight"), &[hidden]);
        t.put(n("post_attention_layernorm.weight"), &[hidden]);
        if l % 4 == 3 {
            let (q, kv) = (q_heads * head_dim, kv_heads * head_dim);
            t.linear(n("self_attn.q_proj"), 2 * q, hidden);
            t.linear(n("self_attn.k_proj"), kv, hidden);
            t.linear(n("self_attn.v_proj"), kv, hidden);
            t.linear(n("self_attn.o_proj"), hidden, q);
            t.put(n("self_attn.q_norm.weight"), &[head_dim]);
            t.put(n("self_attn.k_norm.weight"), &[head_dim]);
        } else {
            t.linear(n("linear_attn.in_proj_qkv"), qkv, hidden);
            t.linear(n("linear_attn.in_proj_z"), v_w, hidden);
            t.linear(n("linear_attn.in_proj_b"), v_heads, hidden);
            t.linear(n("linear_attn.in_proj_a"), v_heads, hidden);
            t.put(n("linear_attn.conv1d.weight"), &[qkv, 4, 1]);
            t.put(n("linear_attn.dt_bias"), &[v_heads]);
            t.put_as(n("linear_attn.A_log"), &[v_heads], Dtype::F32);
            t.put_as(n("linear_attn.norm.weight"), &[v_dim], Dtype::F32);
            t.linear(n("linear_attn.out_proj"), hidden, v_w);
        }
        t.linear(n("mlp.gate_proj"), inter, hidden);
        t.linear(n("mlp.up_proj"), inter, hidden);
        t.linear(n("mlp.down_proj"), hidden, inter);
    }
    t.under("");
    t.linear("language_model.lm_head", vocab, hidden);
    t
}

#[test]
fn qwen36_bonsai_reads_a_release_whole() {
    reads_whole(
        "qwen36_bonsai.poem",
        &["size=27b_2p5", "layers=4"],
        &bonsai_mlx(4).release(),
    );
}

/// Qwen 4's dimensions, as its sizes state them.
struct Qwen4 {
    layers: usize,
    vocab: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    k_heads: usize,
    v_heads: usize,
    k_dim: usize,
    v_dim: usize,
    streams: usize,
    lowrank: usize,
    experts: usize,
    inter: usize,
    shared_inter: usize,
    ple_base_vocab: usize,
    ple_divisible_by: usize,
    ple_split_parts: usize,
    vision_depth: usize,
    vision_hidden: usize,
    vision_inter: usize,
}

/// The heads of Qwen 4's n-gram embedding: eight a gram, bigrams and
/// trigrams.
const PLE_HEADS: usize = 16;

impl Qwen4 {
    /// The n-gram table's rows: a prime a head from the base vocabulary up,
    /// summed and padded, as the release's own code derives them.
    fn ple_rows(&self) -> usize {
        let is_prime = |v: usize| {
            v >= 2
                && (2..)
                    .take_while(|d| d * d <= v)
                    .all(|d| !v.is_multiple_of(d))
        };
        let (mut total, mut prime) = (0, self.ple_base_vocab - 1);
        for _ in 0..PLE_HEADS {
            prime += 1;
            while !is_prime(prime) {
                prime += 1;
            }
            total += prime;
        }
        total.div_ceil(self.ple_divisible_by) * self.ple_divisible_by
    }
}

/// A Qwen 4 release as Transformers stores it (bf16): the trunk under
/// `model.language_model.`, each layer's routed experts fused
/// (`gate_up_proj`), the n-gram table in shards, its MTP head (`mtp.`) and
/// its tower (`model.visual.`).
fn qwen4_hf(c: &Qwen4) -> Tensors {
    let sh = c.streams * c.hidden;
    let qkv = 2 * c.k_heads * c.k_dim + c.v_heads * c.v_dim;
    let v_w = c.v_heads * c.v_dim;
    let mut t = Tensors::new("");
    let lm = |leaf: &str| format!("model.language_model.{leaf}");
    t.put(lm("embed_tokens.weight"), &[c.vocab, c.hidden]);
    t.linear("lm_head", c.vocab, c.hidden);
    let mixer = |t: &mut Tensors, site: &str, injects: bool| {
        t.put(format!("{site}.hc_norm.weight"), &[sh]);
        t.linear(format!("{site}.input_mix_weight_down"), c.lowrank, sh);
        t.linear(format!("{site}.input_mix_weight_up"), sh, c.lowrank);
        if injects {
            t.linear(format!("{site}.block_inject_weight"), c.streams, sh);
        }
    };
    let attention = |t: &mut Tensors, n: &dyn Fn(&str) -> String| {
        let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
        t.linear(n("self_attn.q_proj"), 2 * q, c.hidden);
        t.linear(n("self_attn.k_proj"), kv, c.hidden);
        t.linear(n("self_attn.v_proj"), kv, c.hidden);
        t.linear(n("self_attn.o_proj"), c.hidden, q);
        t.put(n("self_attn.q_norm.weight"), &[c.head_dim]);
        t.put(n("self_attn.k_norm.weight"), &[c.head_dim]);
    };
    let routed = |t: &mut Tensors, n: &dyn Fn(&str) -> String| {
        t.linear(n("mlp.gate"), c.experts, c.hidden);
        t.put(
            n("mlp.experts.gate_up_proj"),
            &[c.experts, 2 * c.inter, c.hidden],
        );
        t.put(n("mlp.experts.down_proj"), &[c.experts, c.hidden, c.inter]);
        t.linear(n("mlp.shared_expert.gate_proj"), c.shared_inter, c.hidden);
        t.linear(n("mlp.shared_expert.up_proj"), c.shared_inter, c.hidden);
        t.linear(n("mlp.shared_expert.down_proj"), c.hidden, c.shared_inter);
        t.linear(n("mlp.shared_expert_gate"), 1, c.hidden);
    };
    for l in 0..c.layers {
        let n = |leaf: &str| lm(&format!("layers.{l}.{leaf}"));
        if l % 4 == 3 {
            attention(&mut t, &n);
            let ihd = 128;
            t.linear(
                n("self_attn.indexer.index_qk_proj"),
                4 * ihd + ihd,
                c.hidden,
            );
            t.put(n("self_attn.indexer.q_layernorm.weight"), &[ihd]);
            t.put(n("self_attn.indexer.k_layernorm.weight"), &[ihd]);
        } else {
            t.linear(n("linear_attn.in_proj_qkv"), qkv, c.hidden);
            t.linear(n("linear_attn.in_proj_z"), v_w, c.hidden);
            t.linear(n("linear_attn.in_proj_b"), c.v_heads, c.hidden);
            t.linear(n("linear_attn.in_proj_a"), c.v_heads, c.hidden);
            t.put(n("linear_attn.conv1d.weight"), &[qkv, 1, 4]);
            t.put(n("linear_attn.dt_bias"), &[c.v_heads]);
            t.put(n("linear_attn.A_log"), &[c.v_heads]);
            t.put(n("linear_attn.norm.weight"), &[c.v_dim]);
            t.linear(n("linear_attn.out_proj"), c.hidden, v_w);
        }
        mixer(&mut t, &n("attn_hyper_connection"), true);
        mixer(&mut t, &n("mlp_hyper_connection"), true);
        routed(&mut t, &n);
    }
    let p = |leaf: &str| lm(&format!("layers.1.ple.{leaf}"));
    for i in 0..c.ple_split_parts {
        t.put(
            p(&format!("ple_embedding.ngram_embedding.shard_{i}.weight")),
            &[c.ple_rows() / c.ple_split_parts, c.hidden / PLE_HEADS],
        );
    }
    t.linear(p("key_proj"), sh, c.hidden);
    t.linear(p("value_proj"), c.hidden, c.hidden);
    for norm in ["norm_key", "norm_query", "norm_conv"] {
        t.put(p(&format!("{norm}.weight")), &[sh]);
    }
    t.put(p("conv1d.weight"), &[sh, 1, 4]);
    mixer(&mut t, &lm("hyper_connection_mixer"), false);
    t.put("mtp.pre_fc_norm_embedding.weight", &[c.hidden]);
    t.put("mtp.pre_fc_norm_hidden.weight", &[sh]);
    t.linear("mtp.fc_embedding", c.hidden, c.hidden);
    t.linear("mtp.fc_hidden", c.hidden, c.hidden);
    let n = |leaf: &str| format!("mtp.layers.0.{leaf}");
    attention(&mut t, &n);
    mixer(&mut t, &n("attn_hyper_connection"), true);
    mixer(&mut t, &n("mlp_hyper_connection"), true);
    routed(&mut t, &n);
    mixer(&mut t, "mtp.hyper_connection_mixer", false);
    let (th, ti) = (c.vision_hidden, c.vision_inter);
    let v = |leaf: &str| format!("model.visual.{leaf}");
    t.put(v("patch_embed.proj.weight"), &[th, 3, 2, 16, 16]);
    t.put(v("patch_embed.proj.bias"), &[th]);
    t.put(v("pos_embed.weight"), &[48 * 48, th]);
    for b in 0..c.vision_depth {
        let n = |leaf: &str| v(&format!("blocks.{b}.{leaf}"));
        t.norm(n("norm1"), th);
        t.biased(n("attn.qkv"), 3 * th, th);
        t.biased(n("attn.proj"), th, th);
        t.norm(n("norm2"), th);
        t.biased(n("mlp.linear_fc1"), ti, th);
        t.biased(n("mlp.linear_fc2"), th, ti);
    }
    let merged = 4 * th;
    t.norm(v("merger.norm"), th);
    t.biased(v("merger.linear_fc1"), merged, merged);
    t.biased(v("merger.linear_fc2"), c.hidden, merged);
    t
}

#[test]
fn qwen4_reads_a_release_whole() {
    let c = Qwen4 {
        layers: 4,
        vocab: 248320,
        hidden: 2048,
        q_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        k_heads: 16,
        v_heads: 32,
        k_dim: 128,
        v_dim: 128,
        streams: 4,
        lowrank: 256,
        experts: 16,
        inter: 512,
        shared_inter: 512,
        ple_base_vocab: 10000000,
        ple_divisible_by: 512,
        ple_split_parts: 128,
        vision_depth: 27,
        vision_hidden: 1152,
        vision_inter: 4304,
    };
    reads_whole(
        "qwen4.poem",
        &["experts=16", "layers=4", "size=35b_a3b"],
        &qwen4_hf(&c).release(),
    );
}

#[test]
fn qwen4_3p8_flash_next_reads_a_release_whole() {
    let c = Qwen4 {
        layers: 4,
        vocab: 248320,
        hidden: 2560,
        q_heads: 24,
        kv_heads: 2,
        head_dim: 256,
        k_heads: 16,
        v_heads: 48,
        k_dim: 128,
        v_dim: 128,
        streams: 4,
        lowrank: 320,
        experts: 16,
        inter: 640,
        shared_inter: 640,
        ple_base_vocab: 20000000,
        ple_divisible_by: 128,
        ple_split_parts: 128,
        vision_depth: 27,
        vision_hidden: 1152,
        vision_inter: 4304,
    };
    reads_whole(
        "qwen4.poem",
        &["experts=16", "layers=4", "size=3p8_flash_next"],
        &qwen4_hf(&c).release(),
    );
}

/// The diffusers stem of the VAE module at the canonical path `path`.
fn vae_stem(path: &str) -> String {
    let mut stem = path.to_string();
    for (from, to) in [
        (".mid.res0", ".mid_block.resnets.0"),
        (".mid.res1", ".mid_block.resnets.1"),
        (".mid.attn.norm", ".mid_block.attentions.0.group_norm"),
        (".mid.attn.out", ".mid_block.attentions.0.to_out.0"),
        (".mid.attn.", ".mid_block.attentions.0.to_"),
        (".up.", ".up_blocks."),
        (".down.", ".down_blocks."),
        (".upsample", ".upsamplers.0.conv"),
        (".downsample", ".downsamplers.0.conv"),
        (".shortcut", ".conv_shortcut"),
        (".norm_out", ".conv_norm_out"),
    ] {
        stem = stem.replacen(from, to, 1);
    }
    stem
}

/// FLUX.2's diffusers name for a weight of the program, by its canonical
/// name, and the shape stored where it is not the weight's own; `None` for
/// one the importer lands from another (the single blocks' output halves
/// but the first, the batch norm's derived planes).
fn flux2_stored(name: &str, shape: &[u64]) -> Option<(String, Vec<u64>)> {
    let leaf = |stem: &str| match name.rsplit_once('.') {
        Some((_, "w")) => format!("{stem}.weight"),
        Some((_, "bias")) => format!("{stem}.bias"),
        _ => unreachable!("{name}"),
    };
    let rules: &[(&str, &str)] = &[
        ("dit.x_embed", "dit.x_embedder.weight"),
        ("dit.context_embed", "dit.context_embedder.weight"),
        (
            "dit.mod_img",
            "dit.double_stream_modulation_img.linear.weight",
        ),
        (
            "dit.mod_txt",
            "dit.double_stream_modulation_txt.linear.weight",
        ),
        (
            "dit.mod_single",
            "dit.single_stream_modulation.linear.weight",
        ),
        ("dit.norm_out", "dit.norm_out.linear.weight"),
        ("dit.proj_out", "dit.proj_out.weight"),
        ("vae.bn_mean", "vae.bn.running_mean"),
        ("vae.bn_scale", "vae.bn.running_var"),
    ];
    if let Some((_, stored)) = rules.iter().find(|(n, _)| *n == name) {
        return Some(((*stored).to_string(), shape.to_vec()));
    }
    if matches!(name, "vae.bn_rscale" | "vae.bn_zero") {
        return None;
    }
    let mut parts: Vec<&str> = name.split('.').collect();
    let named = |parts: &[&str]| parts.join(".");
    match parts.as_slice() {
        ["dit", embed @ ("t_embed" | "g_embed"), l] => {
            let which = if *embed == "t_embed" {
                "timestep"
            } else {
                "guidance"
            };
            Some((
                format!("dit.time_guidance_embed.{which}_embedder.{l}.weight"),
                shape.to_vec(),
            ))
        }
        ["dit", "double", i, side, rest @ ..] => {
            let b = format!("dit.transformer_blocks.{i}");
            let img = *side == "img";
            let stored = match rest {
                ["attn", leg] => {
                    let s = match (*leg, img) {
                        ("q", true) => "to_q",
                        ("k", true) => "to_k",
                        ("v", true) => "to_v",
                        ("out", true) => "to_out.0",
                        ("q", false) => "add_q_proj",
                        ("k", false) => "add_k_proj",
                        ("v", false) => "add_v_proj",
                        ("out", false) => "to_add_out",
                        _ => unreachable!("{name}"),
                    };
                    format!("{b}.attn.{s}.weight")
                }
                ["attn", norm, "w"] => {
                    let s = match (*norm, img) {
                        ("q_norm", true) => "norm_q",
                        ("k_norm", true) => "norm_k",
                        ("q_norm", false) => "norm_added_q",
                        ("k_norm", false) => "norm_added_k",
                        _ => unreachable!("{name}"),
                    };
                    format!("{b}.attn.{s}.weight")
                }
                ["ff", l] => {
                    let ff = if img { "ff" } else { "ff_context" };
                    format!("{b}.{ff}.{l}.weight")
                }
                _ => unreachable!("{name}"),
            };
            Some((stored, shape.to_vec()))
        }
        ["dit", "single", i, rest @ ..] => {
            let b = format!("dit.single_transformer_blocks.{i}.attn");
            match rest {
                ["in_proj"] => Some((format!("{b}.to_qkv_mlp_proj.weight"), shape.to_vec())),
                ["q_norm", "w"] => Some((format!("{b}.norm_q.weight"), shape.to_vec())),
                ["k_norm", "w"] => Some((format!("{b}.norm_k.weight"), shape.to_vec())),
                // The attention's and the MLP's halves of one output
                // projection, stored as one.
                ["out_attn"] => Some((format!("{b}.to_out.weight"), vec![shape[0], shape[1]])),
                ["out_mlp"] => None,
                _ => unreachable!("{name}"),
            }
        }
        ["te", "embed"] => Some(("te.model.embed_tokens.weight".to_string(), shape.to_vec())),
        // Each tap's projection, a column block of the context embedder's
        // (FLUX.2 [klein]'s three taps).
        ["te", "proj", "0"] => Some((
            "dit.context_embedder.weight".to_string(),
            vec![shape[0], 3 * shape[1]],
        )),
        ["te", "proj", _] => None,
        ["te", "layers", l, rest @ ..] => {
            let n = |s: &str| format!("te.model.layers.{l}.{s}");
            let stored = match rest {
                ["attn_norm", "w"] => n("input_layernorm.weight"),
                ["mlp_norm", "w"] => n("post_attention_layernorm.weight"),
                ["q_norm", "w"] => n("self_attn.q_norm.weight"),
                ["k_norm", "w"] => n("self_attn.k_norm.weight"),
                [leg @ ("q" | "k" | "v" | "o")] => n(&format!("self_attn.{leg}_proj.weight")),
                ["mlp", leg] => n(&format!("mlp.{leg}_proj.weight")),
                _ => unreachable!("{name}"),
            };
            Some((stored, shape.to_vec()))
        }
        ["vae", "quant_conv", _] => {
            let mut doubled = shape.to_vec();
            doubled[0] *= 2;
            Some((leaf("vae.quant_conv"), doubled))
        }
        ["vae", ..] => {
            parts.pop();
            Some((leaf(&vae_stem(&named(&parts))), shape.to_vec()))
        }
        _ => unreachable!("{name}"),
    }
}

#[test]
fn flux2_reads_a_release_whole() {
    let args = ["size=klein_4b"];
    let declared = program("flux2.poem", &args)
        .declared_weights(&Knobs::default())
        .expect("FLUX.2 declares its weights");
    let mut t = Tensors::new("");
    for w in &declared {
        if w.values.is_some() {
            continue;
        }
        let Some((stored, shape)) = flux2_stored(&w.name, &w.shape) else {
            continue;
        };
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        if stored.ends_with(".to_out.weight") {
            // The MLP's half beside the attention's.
            let mlp = declared
                .iter()
                .find(|m| m.name == w.name.replace(".out_attn", ".out_mlp"))
                .expect("the MLP's half");
            t.put(&stored, &[shape[0], shape[1] + mlp.shape[1] as usize]);
        } else if stored.contains("running_") {
            t.put_as(&stored, &shape, Dtype::F32);
        } else {
            t.put(&stored, &shape);
        }
    }
    reads_whole("flux2.poem", &args, &t.release());
}
