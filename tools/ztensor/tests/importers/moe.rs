//! Mixture-of-experts language families: DeepSeek-V3's bf16 experts,
//! MiniMax-M2's block-FP8 ones and Mistral 5's MXFP4 ones, each read whole
//! from a release of its smallest size, named as its published release
//! names its tensors.

use crate::common::{Dtype, Release, Tensors, program, reads_whole, reads_whole_without};

/// A tensor as a release holds one: name, shape and safetensors dtype.
type Held = (String, Vec<u64>, &'static str);

/// `held` as a release.
fn written(held: Vec<Held>) -> Release {
    let mut tensors = Tensors::new("");
    for (name, shape, dtype) in held {
        let dtype = match dtype {
            "BF16" => Dtype::BF16,
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "F8_E4M3" => Dtype::F8E4M3,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "U32" => Dtype::U32,
            "U8" => Dtype::U8,
            other => panic!("no dtype `{other}`"),
        };
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        tensors.put_as(name, &shape, dtype);
    }
    tensors.release()
}

/// The tensors a quantized projection is stored as in the place of its
/// `.weight`: what follows its stem, the shape and the dtype of each.
type Form = Vec<(&'static str, Vec<u64>, &'static str)>;

/// `held`, each projection `form` answers for (by its name, rows and
/// columns) stored as it says.
fn quantized(held: Vec<Held>, form: impl Fn(&str, u64, u64) -> Option<Form>) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in held {
        let planes = match (name.strip_suffix(".weight"), &shape[..]) {
            (Some(stem), &[rows, columns]) => form(&name, rows, columns).map(|f| (stem, f)),
            _ => None,
        };
        match planes {
            Some((stem, planes)) => out.extend(
                (planes.into_iter())
                    .map(|(leaf, shape, dtype)| (format!("{stem}{leaf}"), shape, dtype)),
            ),
            None => out.push((name, shape, dtype)),
        }
    }
    out
}

/// compressed-tensors' NVFP4.
fn packed_nvfp4(rows: u64, columns: u64) -> Form {
    vec![
        (".weight_packed", vec![rows, columns / 2], "U8"),
        (".weight_scale", vec![rows, columns / 16], "F8_E4M3"),
        (".weight_global_scale", vec![1], "F32"),
        (".input_global_scale", vec![1], "F32"),
    ]
}

/// MLX's affine codes, a scale and a bias a 64.
fn mlx(bits: u64, rows: u64, columns: u64) -> Form {
    vec![
        (".weight", vec![rows, columns * bits / 32], "U32"),
        (".scales", vec![rows, columns / 64], "F16"),
        (".biases", vec![rows, columns / 64], "F16"),
    ]
}

/// mlx_lm splits GigaChat's latent up-projection in two and packs each half in
/// groups along its own columns. The import joins them in bf16, whatever
/// codes the halves hold.
#[test]
fn a_projection_joined_of_packed_halves_is_held_in_bf16() {
    for bits in [4, 8] {
        let mut tensors = Tensors::new("model.");
        tensors.put("embed_tokens.weight", &[128256, 2560]);
        tensors.put(
            "layers.0.input_layernorm.gate_up_projection.weight",
            &[16, 2560],
        );
        for (half, rows, cols) in [("embed_q", 512, 128), ("unembed_out", 128, 512)] {
            let stem = format!("layers.0.self_attn.{half}");
            let words = [32, rows, cols * bits / 32];
            tensors.put_as(format!("{stem}.weight"), &words, Dtype::U32);
            tensors.put(format!("{stem}.scales"), &[32, rows, cols / 64]);
            tensors.put(format!("{stem}.biases"), &[32, rows, cols / 64]);
        }
        let release = tensors.release();
        let source = checkpoint::file::snapshot::open(release.path()).expect("it opens");
        let stored = program("gigachat4.poem", &["layers=1", "mla_every=1"])
            .stored_precisions(&source)
            .unwrap_or_else(|why| panic!("{bits} bits: {why:#}"));
        // (what is held in bf16 is not named among them)
        let held = stored.get("layers.0.mixer.kv_b_proj");
        assert!(
            held.is_none_or(|held| held.dtype == poem::Dtype::Bf16),
            "{bits} bits: {held:?}"
        );
    }
}

mod deepseek3 {
    use super::*;

    /// A DeepSeek-V3 release's tensors, its first four layers (three dense)
    /// and eight of its experts (`experts=8,layers=4,size=v3`): Hugging
    /// Face names under `model.`, each expert apart, bf16 (the score bias
    /// f32).
    fn v3_cut() -> Vec<Held> {
        let (vocab, hidden, layers, dense_layers, heads) = (129_280, 7168, 4, 3, 128);
        let (q_lora_rank, kv_lora_rank, nope, rope, v_head_dim) = (1536, 512, 128, 64, 128);
        let (dense_inter, experts, moe_inter) = (18432, 8, 2048);
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("model.embed_tokens.weight".into(), vec![vocab, hidden]);
        put("model.norm.weight".into(), vec![hidden]);
        put("lm_head.weight".into(), vec![vocab, hidden]);
        let mut f32s = Vec::new();
        for l in 0..layers {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![hidden]);
            put(n("post_attention_layernorm.weight"), vec![hidden]);
            let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
            put(a("q_a_proj.weight"), vec![q_lora_rank, hidden]);
            put(a("q_a_layernorm.weight"), vec![q_lora_rank]);
            put(
                a("q_b_proj.weight"),
                vec![heads * (nope + rope), q_lora_rank],
            );
            put(
                a("kv_a_proj_with_mqa.weight"),
                vec![kv_lora_rank + rope, hidden],
            );
            put(a("kv_a_layernorm.weight"), vec![kv_lora_rank]);
            put(
                a("kv_b_proj.weight"),
                vec![heads * (nope + v_head_dim), kv_lora_rank],
            );
            put(a("o_proj.weight"), vec![hidden, heads * v_head_dim]);
            let mlp = |put: &mut dyn FnMut(String, Vec<u64>), p: String, inter: u64| {
                put(format!("{p}.gate_proj.weight"), vec![inter, hidden]);
                put(format!("{p}.up_proj.weight"), vec![inter, hidden]);
                put(format!("{p}.down_proj.weight"), vec![hidden, inter]);
            };
            if l < dense_layers {
                mlp(&mut put, n("mlp"), dense_inter);
                continue;
            }
            put(n("mlp.gate.weight"), vec![experts, hidden]);
            f32s.push((n("mlp.gate.e_score_correction_bias"), vec![experts]));
            mlp(&mut put, n("mlp.shared_experts"), moe_inter);
            for e in 0..experts {
                mlp(&mut put, n(&format!("mlp.experts.{e}")), moe_inter);
            }
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors
    }

    #[test]
    fn deepseek3_reads_a_release_of_its_smallest_size_whole() {
        // The importer's format states the rope's turn, as a Transformers
        // configuration spells it.
        let release = written(v3_cut()).with_file("config.json", r#"{"rope_theta": 10000.0}"#);
        reads_whole(
            "deepseek3.poem",
            &["experts=8", "layers=4", "size=v3"],
            &release,
        );
    }
}

mod lfm2_moe {
    use super::*;

    /// mlx_lm's export of LFM2-8B-A1B cut to three layers and four experts,
    /// unquantized and wide: two layers of a short convolution, one attending
    /// and routing.
    fn mlx_export() -> Vec<Held> {
        const HIDDEN: u64 = 2048;
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "F32"));
        put("model.embed_tokens.weight".into(), vec![65536, HIDDEN]);
        put("model.embedding_norm.weight".into(), vec![HIDDEN]);
        for l in 0..3 {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("operator_norm.weight"), vec![HIDDEN]);
            put(n("ffn_norm.weight"), vec![HIDDEN]);
            let (at, lead, inter) = if l < 2 {
                put(n("conv.in_proj.weight"), vec![3 * HIDDEN, HIDDEN]);
                put(n("conv.conv.weight"), vec![HIDDEN, 3, 1]);
                put(n("conv.out_proj.weight"), vec![HIDDEN, HIDDEN]);
                ("feed_forward", vec![], 7168)
            } else {
                for (leg, rows, columns) in [
                    ("q_proj", HIDDEN, HIDDEN),
                    ("k_proj", 512, HIDDEN),
                    ("v_proj", 512, HIDDEN),
                    ("out_proj", HIDDEN, HIDDEN),
                ] {
                    put(n(&format!("self_attn.{leg}.weight")), vec![rows, columns]);
                }
                put(n("self_attn.q_layernorm.weight"), vec![64]);
                put(n("self_attn.k_layernorm.weight"), vec![64]);
                put(n("feed_forward.gate.weight"), vec![4, HIDDEN]);
                put(n("feed_forward.expert_bias"), vec![4]);
                ("feed_forward.switch_mlp", vec![4], 1792)
            };
            for (leg, rows, columns) in [
                ("gate_proj", inter, HIDDEN),
                ("up_proj", inter, HIDDEN),
                ("down_proj", HIDDEN, inter),
            ] {
                let shape = [&lead[..], &[rows, columns]].concat();
                put(n(&format!("{at}.{leg}.weight")), shape);
            }
        }
        tensors
    }

    #[test]
    fn lfm2_moe_reads_a_wide_mlx_export_whole() {
        reads_whole(
            "lfm2_moe.poem",
            &["experts=4", "layers=3", "size=8b_a1b"],
            &written(mlx_export()),
        );
    }
}

mod minimax_m2 {
    use super::*;

    /// A MiniMax-M2 model's dimensions (a miniature's counts as it reads them).
    struct MinimaxM2 {
        vocab: u64,
        hidden: u64,
        layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        experts: u64,
        inter: u64,
    }

    /// The miniature of MiniMax-M2.5: four layers, sixteen experts.
    const M25_MINI: MinimaxM2 = MinimaxM2 {
        vocab: 200_064,
        hidden: 3072,
        layers: 4,
        q_heads: 48,
        kv_heads: 8,
        head_dim: 128,
        experts: 16,
        inter: 1536,
    };

    /// A MiniMax-M2 release of dimensions `c`: the release's names under
    /// `model.`, each expert's `w1`/`w3`/`w2` apart and, as released, e4m3
    /// beside f32 factors a 128-square block; the rest bf16, the score bias
    /// f32.
    fn minimax_m2(c: &MinimaxM2) -> Vec<Held> {
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
        put("model.norm.weight".into(), vec![c.hidden]);
        put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
        let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut f32s = Vec::new();
        let mut fp8s = Vec::new();
        for l in 0..c.layers {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![c.hidden]);
            put(n("post_attention_layernorm.weight"), vec![c.hidden]);
            put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
            put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
            put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
            put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
            put(n("self_attn.q_norm.weight"), vec![q]);
            put(n("self_attn.k_norm.weight"), vec![kv]);
            put(n("block_sparse_moe.gate.weight"), vec![c.experts, c.hidden]);
            f32s.push((
                n("block_sparse_moe.e_score_correction_bias"),
                vec![c.experts],
            ));
            for e in 0..c.experts {
                let x = |leg: &str| n(&format!("block_sparse_moe.experts.{e}.{leg}.weight"));
                for (leg, rows, cols) in [
                    ("w1", c.inter, c.hidden),
                    ("w3", c.inter, c.hidden),
                    ("w2", c.hidden, c.inter),
                ] {
                    f32s.push((
                        format!("{}_scale_inv", x(leg)),
                        vec![rows.div_ceil(128), cols.div_ceil(128)],
                    ));
                    fp8s.push((x(leg), vec![rows, cols]));
                }
            }
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors.extend(fp8s.into_iter().map(|(n, s)| (n, s, "F8_E4M3")));
        tensors
    }

    #[test]
    fn minimax_m2_reads_a_release_of_its_smallest_size_whole() {
        let release = written(minimax_m2(&M25_MINI));
        reads_whole(
            "minimax_m2.poem",
            &["experts=16", "layers=4", "size=m2p5"],
            &release,
        );
    }
}

mod mistral5 {
    use super::*;

    /// A Mistral 5 Nano release's tensors, its first five blocks (`M-`,
    /// `M-`, `M`, `*E`, `ME`: nine sublayers) and eight of its experts
    /// (`experts=8,layers=5,size=nano`), and its tower: Mistral's
    /// consolidated names, a MoE's under its mixer's index; bf16, the
    /// MXFP8 factors and router biases f32, the experts MXFP4 bytes.
    fn nano_cut() -> Vec<Held> {
        let (vocab, dim, experts, latent, inter) = (262_144u64, 3072u64, 8u64, 768u64, 4096u64);
        let mut t: Vec<Held> = Vec::new();
        let mut put =
            |name: String, shape: Vec<u64>, dtype: &'static str| t.push((name, shape, dtype));
        let bf = |put: &mut dyn FnMut(String, Vec<u64>, &'static str), n: String, s: Vec<u64>| {
            put(n, s, "BF16")
        };
        let mx8 = |put: &mut dyn FnMut(String, Vec<u64>, &'static str),
                   stem: String,
                   out: u64,
                   inp: u64| {
            put(format!("{stem}.weight"), vec![out, inp], "BF16");
            put(format!("{stem}.qscale_weight"), vec![out, inp / 32], "F32");
        };
        bf(&mut put, "tok_embeddings.weight".into(), vec![vocab, dim]);
        bf(&mut put, "output.weight".into(), vec![vocab, dim]);
        bf(&mut put, "norm.weight".into(), vec![dim]);
        bf(&mut put, "wide_residual_readout.read_logit".into(), vec![3]);
        let port = |put: &mut dyn FnMut(String, Vec<u64>, &'static str), n: String| {
            for leaf in [
                "reader.read_logit",
                "writer.write_logit",
                "writer.discount.retention_logit",
            ] {
                put(format!("{n}.{leaf}"), vec![3], "BF16");
            }
        };
        for (i, kind) in "M-M-M*EME".chars().enumerate() {
            let n = |leaf: &str| format!("layers.{i}.{leaf}");
            match kind {
                'M' => {
                    port(&mut put, n("attention_connection"));
                    bf(&mut put, n("attention_norm.weight"), vec![dim]);
                    let (h, k, v) = (24u64, 128u64, 64u64);
                    for (leaf, out, inp) in [
                        ("wq", h * k, dim),
                        ("wk", 3 * h * k, dim),
                        ("wv", 3 * h * v, dim),
                        ("wo_gate", h * v, dim),
                        ("w_decay", h, dim),
                        ("w_beta", 3 * h, dim),
                        ("wo", dim, h * v),
                    ] {
                        bf(
                            &mut put,
                            n(&format!("attention.{leaf}.weight")),
                            vec![out, inp],
                        );
                    }
                    for (leaf, ch) in [("q", h * k), ("k", 3 * h * k), ("v", 3 * h * v)] {
                        bf(
                            &mut put,
                            n(&format!("attention.{leaf}_conv1d.weight")),
                            vec![ch, 4],
                        );
                    }
                    bf(&mut put, n("attention.decay.A_log"), vec![h]);
                    bf(&mut put, n("attention.decay.dt_bias"), vec![h]);
                    bf(&mut put, n("attention.o_norm.weight"), vec![h * v]);
                }
                '*' => {
                    port(&mut put, n("attention_connection"));
                    bf(&mut put, n("attention_norm.weight"), vec![dim]);
                    for (leaf, out, inp) in [
                        ("wq", 4096, dim),
                        ("wk", 256, dim),
                        ("wv", 256, dim),
                        ("wo", dim, 4096),
                    ] {
                        mx8(&mut put, n(&format!("attention.{leaf}")), out, inp);
                    }
                    mx8(&mut put, n("attention.indexer.wq_b"), 512, dim);
                    bf(&mut put, n("attention.indexer.wk.weight"), vec![128, dim]);
                    bf(
                        &mut put,
                        n("attention.indexer.weights_proj.weight"),
                        vec![4, dim],
                    );
                    for (norm, d) in [("q_input_norm", dim), ("k_norm", 128)] {
                        bf(
                            &mut put,
                            n(&format!("attention.indexer.{norm}.weight")),
                            vec![d],
                        );
                        bf(
                            &mut put,
                            n(&format!("attention.indexer.{norm}.bias")),
                            vec![d],
                        );
                    }
                }
                '-' => {
                    port(&mut put, n("ffn_connection"));
                    bf(&mut put, n("ffn_norm.weight"), vec![dim]);
                    mx8(&mut put, n("ffn.ffn.w1"), 12288, dim);
                    mx8(&mut put, n("ffn.ffn.w2"), dim, 12288);
                }
                _ => {
                    let n = |leaf: &str| format!("layers.{}.{leaf}", i - 1);
                    port(&mut put, n("ffn_connection"));
                    bf(&mut put, n("ffn_norm.weight"), vec![dim]);
                    bf(&mut put, n("shortcut_moe_reader.read_logit"), vec![3]);
                    bf(&mut put, n("shortcut_moe_pre_norm.weight"), vec![dim]);
                    bf(&mut put, n("gate.weight"), vec![experts, dim]);
                    put(n("router_biases"), vec![experts], "F32");
                    bf(
                        &mut put,
                        n("routed_expert_down_proj.weight"),
                        vec![latent, dim],
                    );
                    bf(&mut put, n("routed_expert_norm.weight"), vec![latent]);
                    bf(
                        &mut put,
                        n("routed_expert_up_proj.weight"),
                        vec![dim, latent],
                    );
                    for e in 0..experts {
                        for (leg, out, inp) in [("w1", inter, latent), ("w2", latent, inter)] {
                            put(
                                n(&format!("experts.{e}.{leg}.weight")),
                                vec![out, inp / 2],
                                "U8",
                            );
                            put(
                                n(&format!("experts.{e}.{leg}.weight_scale")),
                                vec![out, inp / 32],
                                "U8",
                            );
                        }
                    }
                    mx8(&mut put, n("shared_experts.w1"), inter, dim);
                    mx8(&mut put, n("shared_experts.w2"), dim, inter);
                }
            }
        }
        let tw = 2048u64;
        bf(
            &mut put,
            "vision_encoder.patch_conv.weight".into(),
            vec![tw, 3, 14, 14],
        );
        bf(&mut put, "vision_encoder.ln_pre.weight".into(), vec![tw]);
        for l in 0..30 {
            let n = |leaf: &str| format!("vision_encoder.transformer.layers.{l}.{leaf}");
            for leaf in ["wq", "wk", "wv", "wo"] {
                bf(
                    &mut put,
                    n(&format!("attention.{leaf}.weight")),
                    vec![tw, tw],
                );
            }
            bf(&mut put, n("attention_norm.weight"), vec![tw]);
            bf(&mut put, n("ffn_norm.weight"), vec![tw]);
            bf(&mut put, n("feed_forward.w1.weight"), vec![6144, tw]);
            bf(&mut put, n("feed_forward.w2.weight"), vec![tw, 6144]);
            bf(&mut put, n("feed_forward.w3.weight"), vec![6144, tw]);
        }
        bf(&mut put, "pre_mm_projector_norm.weight".into(), vec![tw]);
        bf(
            &mut put,
            "patch_merger.merging_layer.weight".into(),
            vec![tw, 4 * tw],
        );
        bf(
            &mut put,
            "vision_language_adapter.w_in.weight".into(),
            vec![dim, tw],
        );
        bf(
            &mut put,
            "vision_language_adapter.w_out.weight".into(),
            vec![dim, dim],
        );
        t
    }

    #[test]
    fn mistral5_reads_a_release_of_its_smallest_size_whole() {
        reads_whole(
            "mistral5.poem",
            &["experts=8", "layers=5", "size=nano"],
            &written(nano_cut()),
        );
    }
}

mod glm5 {
    use super::*;

    /// A GLM-5.3 release `depth` layers deep (three dense, then eight
    /// experts a layer), its MTP draft head the layer after the last: bf16,
    /// Transformers' names under `model.`.
    fn v5p3(depth: u64) -> Vec<Held> {
        let (vocab, hidden, dense_layers, heads) = (154_880, 6144, 3, 64);
        let (q_lora_rank, kv_lora_rank, nope, rope, v_head_dim) = (2048, 512, 192, 64, 256);
        let (index_heads, index_head_dim) = (32, 128);
        let (dense_inter, experts, moe_inter) = (12288, 8, 2048);
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("model.embed_tokens.weight".into(), vec![vocab, hidden]);
        put("model.norm.weight".into(), vec![hidden]);
        put("lm_head.weight".into(), vec![vocab, hidden]);
        let mut f32s = Vec::new();
        for l in 0..=depth {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![hidden]);
            put(n("post_attention_layernorm.weight"), vec![hidden]);
            let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
            put(a("q_a_proj.weight"), vec![q_lora_rank, hidden]);
            put(a("q_a_layernorm.weight"), vec![q_lora_rank]);
            put(
                a("q_b_proj.weight"),
                vec![heads * (nope + rope), q_lora_rank],
            );
            put(
                a("kv_a_proj_with_mqa.weight"),
                vec![kv_lora_rank + rope, hidden],
            );
            put(a("kv_a_layernorm.weight"), vec![kv_lora_rank]);
            put(
                a("kv_b_proj.weight"),
                vec![heads * (nope + v_head_dim), kv_lora_rank],
            );
            put(a("o_proj.weight"), vec![hidden, heads * v_head_dim]);
            // The dense layers rank keys, then every fourth and the draft
            // head; a layer between reads the last ranking.
            if l == depth || l.saturating_sub(2) % 4 == 0 {
                put(
                    a("indexer.wq_b.weight"),
                    vec![index_heads * index_head_dim, q_lora_rank],
                );
                put(a("indexer.wk.weight"), vec![index_head_dim, hidden]);
                put(a("indexer.weights_proj.weight"), vec![index_heads, hidden]);
                put(a("indexer.k_norm.weight"), vec![index_head_dim]);
                put(a("indexer.k_norm.bias"), vec![index_head_dim]);
            }
            let mlp = |put: &mut dyn FnMut(String, Vec<u64>), p: String, inter: u64| {
                put(format!("{p}.gate_proj.weight"), vec![inter, hidden]);
                put(format!("{p}.up_proj.weight"), vec![inter, hidden]);
                put(format!("{p}.down_proj.weight"), vec![hidden, inter]);
            };
            if l == depth {
                put(n("enorm.weight"), vec![hidden]);
                put(n("hnorm.weight"), vec![hidden]);
                put(n("eh_proj.weight"), vec![hidden, 2 * hidden]);
                put(n("shared_head.norm.weight"), vec![hidden]);
            }
            if l < dense_layers {
                mlp(&mut put, n("mlp"), dense_inter);
                continue;
            }
            put(n("mlp.gate.weight"), vec![experts, hidden]);
            f32s.push((n("mlp.gate.e_score_correction_bias"), vec![experts]));
            mlp(&mut put, n("mlp.shared_experts"), moe_inter);
            for e in 0..experts {
                mlp(&mut put, n(&format!("mlp.experts.{e}")), moe_inter);
            }
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors
    }

    /// A cut shallower than the release (`layers=4` of six) reads the draft
    /// head where the release stores it, after the release's last layer,
    /// not at the cut's depth, where the release holds an ordinary layer.
    #[test]
    fn glm5_reads_the_draft_head_after_the_release_s_last_layer_under_a_cut() {
        let release = written(v5p3(6)).with_file("config.json", r#"{"rope_theta": 8000000.0}"#);
        crate::common::reads_cut(
            "glm5.poem",
            &["experts=8", "layers=4", "size=v5p3"],
            &release,
        );
    }

    /// compressed-tensors' export: the layers' experts packed to NVFP4, the
    /// draft head's left as the release stores them, MXFP8.
    #[test]
    fn glm5_reads_experts_packed_to_nvfp4_beside_a_draft_head_in_mxfp8() {
        let held = quantized(v5p3(4), |name, rows, columns| {
            if !name.contains(".experts.") {
                None
            } else if name.contains(".layers.4.") {
                Some(vec![
                    (".weight", vec![rows, columns], "F8_E4M3"),
                    (".weight_scale_inv", vec![rows, columns / 32], "U8"),
                ])
            } else {
                Some(packed_nvfp4(rows, columns))
            }
        });
        reads_whole(
            "glm5.poem",
            &["experts=8", "layers=4", "size=v5p3"],
            &written(held).with_file("config.json", r#"{"rope_theta": 8000000.0}"#),
        );
    }
}

mod glm5_next {
    use super::*;

    const ARGS: [&str; 4] = ["experts=8", "layers=4", "size=v5p3_flash", "vision=false"];

    /// A GLM-5.3-Flash release's first four layers (three linear and dense,
    /// one latent and routed), eight of its experts, and its draft head,
    /// bf16.
    fn flash() -> Vec<Held> {
        const HIDDEN: u64 = 4096;
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: &[u64]| tensors.push((name, shape.to_vec(), "BF16"));
        put("lm_head.weight".into(), &[154_880, HIDDEN]);
        let root = "model.language_model";
        put(format!("{root}.embed_tokens.weight"), &[154_880, HIDDEN]);
        put(format!("{root}.norm.weight"), &[HIDDEN]);
        for l in 0..=4 {
            let mut put =
                |leaf: &str, shape: &[u64]| put(format!("{root}.layers.{l}.{leaf}"), shape);
            put("input_layernorm.weight", &[HIDDEN]);
            put("post_attention_layernorm.weight", &[HIDDEN]);
            if l == 4 {
                put("enorm.weight", &[HIDDEN]);
                put("hnorm.weight", &[HIDDEN]);
                put("eh_proj.weight", &[HIDDEN, 2 * HIDDEN]);
                put("shared_head.norm.weight", &[HIDDEN]);
            } else {
                for mix in ["hc_attn", "hc_ffn"] {
                    put(&format!("{mix}_base"), &[24]);
                    put(&format!("{mix}_fn"), &[24, 4 * HIDDEN]);
                    put(&format!("{mix}_scale"), &[3]);
                }
            }
            let mut mlp = |stem: &str, inter: u64| {
                put(&format!("{stem}.gate_proj.weight"), &[inter, HIDDEN]);
                put(&format!("{stem}.up_proj.weight"), &[inter, HIDDEN]);
                put(&format!("{stem}.down_proj.weight"), &[HIDDEN, inter]);
            };
            if l < 3 {
                mlp("mlp", 12288);
                for (leaf, shape) in [
                    ("A_log", &[64][..]),
                    ("dt_bias", &[8192]),
                    ("o_norm.weight", &[128]),
                    ("b_proj.weight", &[64, HIDDEN]),
                    ("f_a_proj.weight", &[128, HIDDEN]),
                    ("f_b_proj.weight", &[8192, 128]),
                    ("g_a_proj.weight", &[128, HIDDEN]),
                    ("g_b_proj.weight", &[8192, 128]),
                    ("q_proj.weight", &[8192, HIDDEN]),
                    ("k_proj.weight", &[8192, HIDDEN]),
                    ("v_proj.weight", &[8192, HIDDEN]),
                    ("q_conv1d.weight", &[8192, 1, 4]),
                    ("k_conv1d.weight", &[8192, 1, 4]),
                    ("v_conv1d.weight", &[8192, 1, 4]),
                    ("o_proj.weight", &[HIDDEN, 8192]),
                ] {
                    put(&format!("self_attn.{leaf}"), shape);
                }
                continue;
            }
            mlp("mlp.shared_experts", 2048);
            for e in 0..8 {
                mlp(&format!("mlp.experts.{e}"), 2048);
            }
            put("mlp.gate.weight", &[8, HIDDEN]);
            put("mlp.gate.e_score_correction_bias", &[8]);
            for (leaf, shape) in [
                ("q_a_proj.weight", &[1536, HIDDEN][..]),
                ("q_a_layernorm.weight", &[1536]),
                ("q_b_proj.weight", &[16384, 1536]),
                ("kv_a_proj_with_mqa.weight", &[512, HIDDEN]),
                ("kv_a_layernorm.weight", &[512]),
                ("kv_b_proj.weight", &[32768, 512]),
                ("o_proj.weight", &[HIDDEN, 16384]),
                ("indexer.wq_b.weight", &[4096, 1536]),
                ("indexer.wk.weight", &[128, HIDDEN]),
                ("indexer.weights_proj.weight", &[32, HIDDEN]),
                ("indexer.k_norm.weight", &[128]),
                ("indexer.k_norm.bias", &[128]),
                ("indexer.index_kpool_compress_ape", &[4, 128]),
                ("indexer.index_kpool_compress_gate", &[128, HIDDEN]),
            ] {
                put(&format!("self_attn.{leaf}"), shape);
            }
        }
        tensors
    }

    /// compressed-tensors' export: the layers' experts packed to NVFP4, the
    /// draft head's in FP8 under a bf16 factor a 128-square block.
    #[test]
    fn glm5_next_reads_experts_packed_to_nvfp4_beside_a_draft_head_in_fp8() {
        let held = quantized(flash(), |name, rows, columns| {
            if !name.contains(".experts.") {
                None
            } else if name.contains(".layers.4.") {
                Some(vec![
                    (".weight", vec![rows, columns], "F8_E4M3"),
                    (".weight_scale", vec![rows / 128, columns / 128], "BF16"),
                ])
            } else {
                Some(packed_nvfp4(rows, columns))
            }
        });
        let release = written(held);
        reads_whole("glm5_next.poem", &ARGS, &release);
        // Of the two, `experts_dtype` names the layers' own, and each bank
        // keeps the codes it is stored in.
        let source = checkpoint::file::snapshot::open(release.path()).expect("the release opens");
        let program = crate::common::program("glm5_next.poem", &ARGS);
        let told = program.computing(&source).expect("it is told");
        assert_eq!(told.to_string(), "experts_dtype=nvfp4a4");
    }

    /// MLX's mixed recipe: four bits, five of a down projection, six of the
    /// shared expert.
    #[test]
    fn glm5_next_reads_mlx_codes_of_four_five_and_six_bits() {
        let held = quantized(flash(), |name, rows, columns| {
            let bits = match name {
                n if n.contains("shared_experts") => 6,
                n if n.contains("mlp.") && n.contains("down_proj") => 5,
                n if n.contains("mlp.") && n.contains("_proj") => 4,
                _ => return None,
            };
            Some(mlx(bits, rows, columns))
        });
        reads_whole("glm5_next.poem", &ARGS, &written(held));
    }
}

mod llama4 {
    use super::*;

    /// mlx_vlm's four-bit Llama 4 Scout, its first layer: every projection
    /// quantized, the router's and the table's too, each bank stacked, its
    /// gate and up apart.
    #[test]
    fn llama4_reads_mlx_s_stacked_experts() {
        const HIDDEN: u64 = 5120;
        let mut held: Vec<Held> = Vec::new();
        let layer = "model.layers.0.";
        for (at, leaf, rows, columns) in [
            ("", "lm_head", 202_048, HIDDEN),
            ("model.", "embed_tokens", 202_048, HIDDEN),
            (layer, "self_attn.q_proj", HIDDEN, HIDDEN),
            (layer, "self_attn.k_proj", 1024, HIDDEN),
            (layer, "self_attn.v_proj", 1024, HIDDEN),
            (layer, "self_attn.o_proj", HIDDEN, HIDDEN),
            (layer, "feed_forward.router", 16, HIDDEN),
            (layer, "feed_forward.shared_expert.gate_proj", 8192, HIDDEN),
            (layer, "feed_forward.shared_expert.up_proj", 8192, HIDDEN),
            (layer, "feed_forward.shared_expert.down_proj", HIDDEN, 8192),
            (layer, "feed_forward.experts.gate_proj", 8192, HIDDEN),
            (layer, "feed_forward.experts.up_proj", 8192, HIDDEN),
            (layer, "feed_forward.experts.down_proj", HIDDEN, 8192),
        ] {
            for (plane, mut shape, dtype) in mlx(4, rows, columns) {
                if leaf.contains(".experts.") {
                    shape.insert(0, 16);
                }
                held.push((format!("language_model.{at}{leaf}{plane}"), shape, dtype));
            }
        }
        for norm in [
            "norm",
            "layers.0.input_layernorm",
            "layers.0.post_attention_layernorm",
        ] {
            let name = format!("language_model.model.{norm}.weight");
            held.push((name, vec![HIDDEN], "F16"));
        }
        reads_whole_without(
            "llama4.poem",
            &["layers=1", "size=scout"],
            &written(held),
            &["vision"],
        );
    }
}

mod nemotron_h {
    use super::*;

    /// modelopt's FP8 of Nemotron-3 Nano, its first two layers and eight
    /// experts, `inter` wide: a scale a projection, a scalar; with `plain`,
    /// its experts left bf16.
    fn nano_fp8(inter: u64, plain: bool) -> Release {
        const HIDDEN: u64 = 2688;
        let mut held: Vec<Held> = Vec::new();
        let mut put = |name: &str, shape: &[u64], dtype| {
            held.push((name.to_string(), shape.to_vec(), dtype));
        };
        for table in ["backbone.embeddings.weight", "lm_head.weight"] {
            put(table, &[131_072, HIDDEN], "BF16");
        }
        for norm in ["norm_f", "layers.0.norm", "layers.1.norm"] {
            put(&format!("backbone.{norm}.weight"), &[HIDDEN], "BF16");
        }
        for (leaf, shape) in [
            ("A_log", &[64][..]),
            ("D", &[64]),
            ("dt_bias", &[64]),
            ("conv1d.bias", &[6144]),
            ("conv1d.weight", &[6144, 1, 4]),
            ("norm.weight", &[4096]),
        ] {
            put(&format!("backbone.layers.0.mixer.{leaf}"), shape, "BF16");
        }
        let gate = "backbone.layers.1.mixer.gate";
        put(&format!("{gate}.weight"), &[8, HIDDEN], "F32");
        put(&format!("{gate}.e_score_correction_bias"), &[8], "F32");
        let mut fp8 = |name: &str, rows: u64, columns: u64| {
            let stem = format!("backbone.layers.{name}");
            if plain && name.contains(".experts.") {
                put(&format!("{stem}.weight"), &[rows, columns], "BF16");
                return;
            }
            put(&format!("{stem}.weight"), &[rows, columns], "F8_E4M3");
            put(&format!("{stem}.weight_scale"), &[], "F32");
        };
        fp8("0.mixer.in_proj", 10304, HIDDEN);
        fp8("0.mixer.out_proj", HIDDEN, 4096);
        fp8("1.mixer.shared_experts.up_proj", 3712, HIDDEN);
        fp8("1.mixer.shared_experts.down_proj", HIDDEN, 3712);
        for e in 0..8 {
            fp8(&format!("1.mixer.experts.{e}.up_proj"), inter, HIDDEN);
            fp8(&format!("1.mixer.experts.{e}.down_proj"), HIDDEN, inter);
        }
        let config = r#"{"layer_norm_epsilon": 1e-5, "max_position_embeddings": 262144}"#;
        written(held).with_file("config.json", config)
    }

    /// The release's own width and one no kernel reads FP8 rows of.
    #[test]
    fn nemotron_h_reads_fp8_under_one_scale_a_projection() {
        for inter in [1856, 1840] {
            let wide = format!("moe_inter={inter}");
            let args = ["experts=8", "layers=2", "size=nano", &wide];
            reads_whole("nemotron_h.poem", &args, &nano_fp8(inter, false));
        }
    }

    /// Experts in bf16 compute at no FP8 precision, though the projections
    /// beside them do.
    #[test]
    fn nemotron_h_s_plain_experts_are_told_no_fp8_precision() {
        let release = nano_fp8(1856, true);
        let source = checkpoint::file::snapshot::open(release.path()).expect("the release opens");
        let mut args = vec!["experts=8", "layers=2", "size=nano"];
        for told in ["dtype=e4m3tile128a8", ""] {
            let program = crate::common::program("nemotron_h.poem", &args);
            assert_eq!(program.computing(&source).unwrap().to_string(), told);
            args.push("dtype=e4m3tile128a8");
        }
    }

    /// Nemotron-3 Super's bf16 release, its first two layers and eight
    /// experts, and, with `drafts`, its draft head: an attention and routed
    /// experts under `mtp.layers.`.
    fn super_bf16(drafts: bool) -> Release {
        const HIDDEN: u64 = 4096;
        let mut held: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: &[u64]| {
            let bias = name.ends_with("e_score_correction_bias");
            held.push((name, shape.to_vec(), if bias { "F32" } else { "BF16" }));
        };
        put("backbone.embeddings.weight".into(), &[131_072, HIDDEN]);
        put("lm_head.weight".into(), &[131_072, HIDDEN]);
        put("backbone.norm_f.weight".into(), &[HIDDEN]);
        for (leaf, shape) in [
            ("norm.weight", &[HIDDEN][..]),
            ("mixer.A_log", &[128]),
            ("mixer.D", &[128]),
            ("mixer.dt_bias", &[128]),
            ("mixer.conv1d.bias", &[10240]),
            ("mixer.conv1d.weight", &[10240, 1, 4]),
            ("mixer.norm.weight", &[8192]),
            ("mixer.in_proj.weight", &[18560, HIDDEN]),
            ("mixer.out_proj.weight", &[HIDDEN, 8192]),
        ] {
            put(format!("backbone.layers.0.{leaf}"), shape);
        }
        let mut routed = |layer: &str| {
            for (leaf, shape) in [
                ("norm.weight", &[HIDDEN][..]),
                ("mixer.gate.weight", &[8, HIDDEN]),
                ("mixer.gate.e_score_correction_bias", &[8]),
                ("mixer.fc1_latent_proj.weight", &[1024, HIDDEN]),
                ("mixer.fc2_latent_proj.weight", &[HIDDEN, 1024]),
                ("mixer.shared_experts.up_proj.weight", &[5376, HIDDEN]),
                ("mixer.shared_experts.down_proj.weight", &[HIDDEN, 5376]),
            ] {
                put(format!("{layer}.{leaf}"), shape);
            }
            for e in 0..8 {
                let expert = format!("{layer}.mixer.experts.{e}");
                put(format!("{expert}.up_proj.weight"), &[2688, 1024]);
                put(format!("{expert}.down_proj.weight"), &[1024, 2688]);
            }
        };
        routed("backbone.layers.1");
        if drafts {
            routed("mtp.layers.1");
            put("mtp.layers.1.final_layernorm.weight".into(), &[HIDDEN]);
            for (leaf, shape) in [
                ("enorm.weight", &[HIDDEN][..]),
                ("hnorm.weight", &[HIDDEN]),
                ("eh_proj.weight", &[HIDDEN, 2 * HIDDEN]),
                ("norm.weight", &[HIDDEN]),
                ("mixer.q_proj.weight", &[HIDDEN, HIDDEN]),
                ("mixer.k_proj.weight", &[256, HIDDEN]),
                ("mixer.v_proj.weight", &[256, HIDDEN]),
                ("mixer.o_proj.weight", &[HIDDEN, HIDDEN]),
            ] {
                put(format!("mtp.layers.0.{leaf}"), shape);
            }
        }
        written(held).with_file("config.json", r#"{"layer_norm_epsilon": 1e-5}"#)
    }

    /// Its draft head read where the release ships one, and served without
    /// where it does not.
    #[test]
    fn nemotron_h_reads_super_s_draft_head() {
        let args = ["experts=8", "layers=2", "size=super"];
        reads_whole("nemotron_h.poem", &args, &super_bf16(true));
        reads_whole_without("nemotron_h.poem", &args, &super_bf16(false), &["mtp"]);
    }
}
