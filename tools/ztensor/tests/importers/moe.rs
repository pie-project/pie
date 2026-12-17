//! The mixture-of-experts language families: each read whole from a release
//! of its smallest size, named as its published release names its tensors.

use crate::common::{Dtype, Release, Tensors, reads_whole};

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
            "U8" => Dtype::U8,
            other => panic!("no dtype `{other}`"),
        };
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        tensors.put_as(name, &shape, dtype);
    }
    tensors.release()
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

mod deepseek4 {
    use super::*;

    /// The small V4 base's release (`size=v4_base`): transformers'
    /// deepseek-v3 names, bf16 (the hyper-connections' mixes f32).
    fn v4_base() -> Vec<Held> {
        let (vocab, hidden, heads, head_dim, q_lora, o_lora) = (129_280, 2048, 16, 128, 768, 512);
        let (dense, experts, inter) = (5632, 64, 1024);
        let q_w = heads * head_dim;
        let mut t: Vec<Held> = vec![
            (
                "model.embed_tokens.weight".into(),
                vec![vocab, hidden],
                "BF16",
            ),
            ("model.norm.weight".into(), vec![hidden], "BF16"),
        ];
        for l in 0..6u64 {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            for tag in ["attn", "mlp"] {
                t.push((n(&format!("hc_{tag}_scale")), vec![3], "F32"));
                t.push((n(&format!("hc_{tag}_base")), vec![24], "F32"));
            }
            for (leaf, shape) in [
                ("self_attn.q_a_proj.weight", vec![q_lora, hidden]),
                ("self_attn.q_a_layernorm.weight", vec![q_lora]),
                ("self_attn.q_b_proj.weight", vec![q_w, q_lora]),
                ("self_attn.kv_a_proj_with_mqa.weight", vec![q_w, hidden]),
                ("self_attn.kv_a_layernorm.weight", vec![q_w]),
                ("self_attn.o_a_proj.weight", vec![o_lora, q_w]),
                ("self_attn.o_b_proj.weight", vec![hidden, o_lora]),
                ("self_attn.sinks", vec![heads]),
            ] {
                t.push((n(leaf), shape, "BF16"));
            }
            if l == 0 {
                t.push((n("mlp.gate_proj.weight"), vec![dense, hidden], "BF16"));
                t.push((n("mlp.up_proj.weight"), vec![dense, hidden], "BF16"));
                t.push((n("mlp.down_proj.weight"), vec![hidden, dense], "BF16"));
                continue;
            }
            t.push((n("mlp.gate.weight"), vec![experts, hidden], "BF16"));
            t.push((n("mlp.gate.e_score_correction_bias"), vec![experts], "BF16"));
            for e in 0..experts {
                for (leg, shape) in [
                    ("gate_proj", vec![inter, hidden]),
                    ("up_proj", vec![inter, hidden]),
                    ("down_proj", vec![hidden, inter]),
                ] {
                    t.push((n(&format!("mlp.experts.{e}.{leg}.weight")), shape, "BF16"));
                }
            }
        }
        t
    }

    #[test]
    fn deepseek4_reads_a_release_of_its_smallest_size_whole() {
        let release = written(v4_base());
        reads_whole("deepseek4.poem", &["size=v4_base"], &release);
    }
}

mod kimi_k3 {
    use super::*;

    /// Kimi-K3's first layer as its release spells it (`layers=1,size=2p8t`):
    /// a KDA mixer, the dense SiTU MLP and the AttnRes blends, bf16 (the
    /// decays and the dt bias f32).
    fn first_layer() -> Vec<Held> {
        let (vocab, hidden, heads, head_dim, f_rank, dense_inter) =
            (163_840, 7168, 96, 128, 128, 33792);
        let width = heads * head_dim;
        let trunk = "language_model.model.";
        let n = |leaf: &str| format!("{trunk}layers.0.{leaf}");
        let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
        let mut t: Vec<Held> = vec![
            (
                "language_model.lm_head.weight".into(),
                vec![vocab, hidden],
                "BF16",
            ),
            (
                format!("{trunk}embed_tokens.weight"),
                vec![vocab, hidden],
                "BF16",
            ),
            (format!("{trunk}norm.weight"), vec![hidden], "BF16"),
            (
                format!("{trunk}output_attn_res_norm.weight"),
                vec![hidden],
                "BF16",
            ),
            (
                format!("{trunk}output_attn_res_proj.weight"),
                vec![1, hidden],
                "BF16",
            ),
            (n("input_layernorm.weight"), vec![hidden], "BF16"),
            (n("post_attention_layernorm.weight"), vec![hidden], "BF16"),
            (n("mlp_res_norm.weight"), vec![hidden], "BF16"),
            (n("mlp_res_proj.weight"), vec![1, hidden], "BF16"),
            (n("mlp.gate_proj.weight"), vec![dense_inter, hidden], "BF16"),
            (n("mlp.up_proj.weight"), vec![dense_inter, hidden], "BF16"),
            (n("mlp.down_proj.weight"), vec![hidden, dense_inter], "BF16"),
            (a("A_log"), vec![heads], "F32"),
            (a("dt_bias"), vec![width], "F32"),
            (a("b_proj.weight"), vec![heads, hidden], "BF16"),
            (a("f_a_proj.weight"), vec![f_rank, hidden], "BF16"),
            (a("f_b_proj.weight"), vec![width, f_rank], "BF16"),
            (a("g_proj.weight"), vec![width, hidden], "BF16"),
            (a("o_norm.weight"), vec![head_dim], "F32"),
            (a("o_proj.weight"), vec![hidden, width], "BF16"),
        ];
        for x in ["q", "k", "v"] {
            t.push((a(&format!("{x}_proj.weight")), vec![width, hidden], "BF16"));
            t.push((a(&format!("{x}_conv1d.weight")), vec![width, 1, 4], "BF16"));
        }
        t
    }

    #[test]
    fn kimi_k3_reads_a_release_of_its_smallest_size_whole() {
        let release = written(first_layer());
        reads_whole("kimi_k3.poem", &["layers=1", "size=2p8t"], &release);
    }
}

mod glm4 {
    use super::*;

    /// A GLM-4.5-Air release's tensors at the miniature's dimensions (its
    /// first four layers, one dense, sixteen experts): Transformers' names
    /// under `model.`, each expert apart, bf16 (the score bias f32).
    fn air_mini() -> Vec<Held> {
        let (vocab, hidden, layers, q_heads, kv_heads, head_dim) = (151_552, 4096, 4, 96, 8, 128);
        let (experts, inter, shared_inter, dense_layers, dense_inter) = (16, 1408, 1408, 1, 10944);
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("model.embed_tokens.weight".into(), vec![vocab, hidden]);
        put("model.norm.weight".into(), vec![hidden]);
        put("lm_head.weight".into(), vec![vocab, hidden]);
        let (q, kv) = (q_heads * head_dim, kv_heads * head_dim);
        let mut f32s = Vec::new();
        for l in 0..layers {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![hidden]);
            put(n("post_attention_layernorm.weight"), vec![hidden]);
            for (p, rows) in [("q_proj", q), ("k_proj", kv), ("v_proj", kv)] {
                put(n(&format!("self_attn.{p}.weight")), vec![rows, hidden]);
                put(n(&format!("self_attn.{p}.bias")), vec![rows]);
            }
            put(n("self_attn.o_proj.weight"), vec![hidden, q]);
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
            mlp(&mut put, n("mlp.shared_experts"), shared_inter);
            for e in 0..experts {
                mlp(&mut put, n(&format!("mlp.experts.{e}")), inter);
            }
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors
    }

    #[test]
    fn glm4_reads_a_release_of_its_smallest_size_whole() {
        let release = written(air_mini());
        reads_whole(
            "glm4.poem",
            &["experts=16", "layers=4", "size=v4p5_air"],
            &release,
        );
    }
}

mod glm5 {
    use super::*;

    /// A GLM-5 model's dimensions (a miniature's counts as it reads them).
    struct Glm5 {
        vocab: u64,
        hidden: u64,
        layers: u64,
        dense_layers: u64,
        heads: u64,
        q_lora_rank: u64,
        kv_lora_rank: u64,
        nope: u64,
        rope: u64,
        v_head_dim: u64,
        index_heads: u64,
        index_head_dim: u64,
        /// The layers ranking their keys: `l` where `max(l - offset + 1, 0) %
        /// freq == 0`.
        index_freq: u64,
        index_offset: u64,
        dense_inter: u64,
        experts: u64,
        moe_inter: u64,
        /// Whether the routers hold a score bias.
        router_bias: bool,
        /// Whether it holds the MTP draft head, the layer after the last.
        mtp: bool,
    }

    /// GLM-5.3's miniature: its first seven layers, eight experts, and its
    /// draft head, which GLM-5.3 serves.
    const GLM53_MINI: Glm5 = Glm5 {
        vocab: 154_880,
        hidden: 6144,
        layers: 7,
        dense_layers: 3,
        heads: 64,
        q_lora_rank: 2048,
        kv_lora_rank: 512,
        nope: 192,
        rope: 64,
        v_head_dim: 256,
        index_heads: 32,
        index_head_dim: 128,
        index_freq: 4,
        index_offset: 3,
        dense_inter: 12288,
        experts: 8,
        moe_inter: 2048,
        router_bias: true,
        mtp: true,
    };

    /// A bf16 GLM-5 release of dimensions `c`: Transformers' names, each
    /// expert's projections apart, the draft head the layer after the last.
    fn glm5(c: &Glm5) -> Vec<Held> {
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("model.embed_tokens.weight".into(), vec![c.vocab, c.hidden]);
        put("model.norm.weight".into(), vec![c.hidden]);
        put("lm_head.weight".into(), vec![c.vocab, c.hidden]);
        let mut f32s = Vec::new();
        let ranks = |l: u64| {
            (l + 1)
                .saturating_sub(c.index_offset)
                .is_multiple_of(c.index_freq)
        };
        let last = c.layers + u64::from(c.mtp);
        for l in 0..last {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            let draft = l == c.layers;
            put(n("input_layernorm.weight"), vec![c.hidden]);
            put(n("post_attention_layernorm.weight"), vec![c.hidden]);
            let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
            put(a("q_a_proj.weight"), vec![c.q_lora_rank, c.hidden]);
            put(a("q_a_layernorm.weight"), vec![c.q_lora_rank]);
            put(
                a("q_b_proj.weight"),
                vec![c.heads * (c.nope + c.rope), c.q_lora_rank],
            );
            put(
                a("kv_a_proj_with_mqa.weight"),
                vec![c.kv_lora_rank + c.rope, c.hidden],
            );
            put(a("kv_a_layernorm.weight"), vec![c.kv_lora_rank]);
            put(
                a("kv_b_proj.weight"),
                vec![c.heads * (c.nope + c.v_head_dim), c.kv_lora_rank],
            );
            put(a("o_proj.weight"), vec![c.hidden, c.heads * c.v_head_dim]);
            if draft || ranks(l) {
                let (heads, dim) = (c.index_heads, c.index_head_dim);
                put(a("indexer.wq_b.weight"), vec![heads * dim, c.q_lora_rank]);
                put(a("indexer.wk.weight"), vec![dim, c.hidden]);
                put(a("indexer.weights_proj.weight"), vec![heads, c.hidden]);
                put(a("indexer.k_norm.weight"), vec![dim]);
                put(a("indexer.k_norm.bias"), vec![dim]);
            }
            if draft {
                put(n("enorm.weight"), vec![c.hidden]);
                put(n("hnorm.weight"), vec![c.hidden]);
                put(n("eh_proj.weight"), vec![c.hidden, 2 * c.hidden]);
                put(n("shared_head.norm.weight"), vec![c.hidden]);
            }
            let mlp = |put: &mut dyn FnMut(String, Vec<u64>), p: String, inter: u64| {
                put(format!("{p}.gate_proj.weight"), vec![inter, c.hidden]);
                put(format!("{p}.up_proj.weight"), vec![inter, c.hidden]);
                put(format!("{p}.down_proj.weight"), vec![c.hidden, inter]);
            };
            if l < c.dense_layers {
                mlp(&mut put, n("mlp"), c.dense_inter);
                continue;
            }
            put(n("mlp.gate.weight"), vec![c.experts, c.hidden]);
            if c.router_bias {
                f32s.push((n("mlp.gate.e_score_correction_bias"), vec![c.experts]));
            }
            mlp(&mut put, n("mlp.shared_experts"), c.moe_inter);
            for e in 0..c.experts {
                mlp(&mut put, n(&format!("mlp.experts.{e}")), c.moe_inter);
            }
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors
    }

    #[test]
    fn glm5_reads_a_release_of_its_smallest_size_whole() {
        let release = written(glm5(&GLM53_MINI));
        reads_whole(
            "glm5.poem",
            &["experts=8", "layers=7", "size=v5p3"],
            &release,
        );
    }
}

mod glm5_next {
    use super::*;

    /// GLM-5.3-Flash cut to its first eight layers and 32 experts, its
    /// release written with its draft head (the layer after the last) and
    /// read without its tower.
    const LAYERS: u64 = 8;
    const EXPERTS: u64 = 32;

    const VOCAB: u64 = 154_880;
    const HIDDEN: u64 = 4096;
    const DENSE_LAYERS: u64 = 3;
    const FULL_ATTN_EVERY: u64 = 4;
    const MLA_HEADS: u64 = 64;
    const Q_LORA: u64 = 1536;
    const KV_LORA: u64 = 512;
    const NOPE: u64 = 256;
    const V_HEAD: u64 = 256;
    const KDA_HEADS: u64 = 64;
    const KDA_HEAD: u64 = 128;
    const KDA_F_RANK: u64 = 128;
    const KDA_KERNEL: u64 = 4;
    const INDEX_HEADS: u64 = 32;
    const INDEX_HEAD: u64 = 128;
    const KPOOL: u64 = 4;
    const STREAMS: u64 = 4;
    const DENSE_INTER: u64 = 12288;
    const MOE_INTER: u64 = 2048;

    /// The GLM-5.3-Flash release of the miniature: Transformers' names under
    /// `model.language_model.`, each expert's projections apart (the mixes,
    /// KDA gates and score bias f32), the trunk's projections e4m3 beside
    /// f32 factors a 128-square block, as released.
    fn glm5_next() -> Vec<Held> {
        let mut tensors: Vec<Held> = Vec::new();
        let mut bf = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        let mut f32s: Vec<(String, Vec<u64>)> = Vec::new();
        let lm = |leaf: &str| format!("model.language_model.{leaf}");
        bf(lm("embed_tokens.weight"), vec![VOCAB, HIDDEN]);
        bf(lm("norm.weight"), vec![HIDDEN]);
        bf("lm_head.weight".into(), vec![VOCAB, HIDDEN]);
        let width = 2 * STREAMS + STREAMS * STREAMS;
        let kda = KDA_HEADS * KDA_HEAD;
        for l in 0..=LAYERS {
            let n = |leaf: &str| lm(&format!("layers.{l}.{leaf}"));
            let draft = l == LAYERS;
            bf(n("input_layernorm.weight"), vec![HIDDEN]);
            bf(n("post_attention_layernorm.weight"), vec![HIDDEN]);
            if draft {
                bf(n("enorm.weight"), vec![HIDDEN]);
                bf(n("hnorm.weight"), vec![HIDDEN]);
                bf(n("eh_proj.weight"), vec![HIDDEN, 2 * HIDDEN]);
                bf(n("shared_head.norm.weight"), vec![HIDDEN]);
            } else {
                for mix in ["attn", "ffn"] {
                    f32s.push((n(&format!("hc_{mix}_scale")), vec![3]));
                    f32s.push((n(&format!("hc_{mix}_base")), vec![width]));
                    f32s.push((n(&format!("hc_{mix}_fn")), vec![width, STREAMS * HIDDEN]));
                }
            }
            let a = |leaf: &str| n(&format!("self_attn.{leaf}"));
            if draft || (l + 1).is_multiple_of(FULL_ATTN_EVERY) {
                bf(a("q_a_proj.weight"), vec![Q_LORA, HIDDEN]);
                bf(a("q_a_layernorm.weight"), vec![Q_LORA]);
                bf(a("q_b_proj.weight"), vec![MLA_HEADS * NOPE, Q_LORA]);
                bf(a("kv_a_proj_with_mqa.weight"), vec![KV_LORA, HIDDEN]);
                bf(a("kv_a_layernorm.weight"), vec![KV_LORA]);
                bf(
                    a("kv_b_proj.weight"),
                    vec![MLA_HEADS * (NOPE + V_HEAD), KV_LORA],
                );
                bf(a("o_proj.weight"), vec![HIDDEN, MLA_HEADS * V_HEAD]);
                let ix = |leaf: &str| a(&format!("indexer.{leaf}"));
                bf(ix("wq_b.weight"), vec![INDEX_HEADS * INDEX_HEAD, Q_LORA]);
                bf(ix("wk.weight"), vec![INDEX_HEAD, HIDDEN]);
                bf(ix("weights_proj.weight"), vec![INDEX_HEADS, HIDDEN]);
                bf(ix("k_norm.weight"), vec![INDEX_HEAD]);
                bf(ix("k_norm.bias"), vec![INDEX_HEAD]);
                f32s.push((ix("index_kpool_compress_ape"), vec![KPOOL, INDEX_HEAD]));
                bf(ix("index_kpool_compress_gate"), vec![INDEX_HEAD, HIDDEN]);
            } else {
                for p in ["q", "k", "v"] {
                    bf(a(&format!("{p}_proj.weight")), vec![kda, HIDDEN]);
                    bf(a(&format!("{p}_conv1d.weight")), vec![kda, 1, KDA_KERNEL]);
                }
                bf(a("f_a_proj.weight"), vec![KDA_F_RANK, HIDDEN]);
                bf(a("f_b_proj.weight"), vec![kda, KDA_F_RANK]);
                bf(a("g_a_proj.weight"), vec![KDA_F_RANK, HIDDEN]);
                bf(a("g_b_proj.weight"), vec![kda, KDA_F_RANK]);
                bf(a("b_proj.weight"), vec![KDA_HEADS, HIDDEN]);
                bf(a("o_proj.weight"), vec![HIDDEN, kda]);
                f32s.push((a("dt_bias"), vec![kda]));
                f32s.push((a("A_log"), vec![KDA_HEADS]));
                f32s.push((a("o_norm.weight"), vec![KDA_HEAD]));
            }
            let mut mlp = |at: String, inter: u64| {
                bf(format!("{at}.gate_proj.weight"), vec![inter, HIDDEN]);
                bf(format!("{at}.up_proj.weight"), vec![inter, HIDDEN]);
                bf(format!("{at}.down_proj.weight"), vec![HIDDEN, inter]);
            };
            if l < DENSE_LAYERS {
                mlp(n("mlp"), DENSE_INTER);
                continue;
            }
            mlp(n("mlp.shared_experts"), MOE_INTER);
            for e in 0..EXPERTS {
                mlp(n(&format!("mlp.experts.{e}")), MOE_INTER);
            }
            bf(n("mlp.gate.weight"), vec![EXPERTS, HIDDEN]);
            f32s.push((n("mlp.gate.e_score_correction_bias"), vec![EXPERTS]));
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors
            .into_iter()
            .flat_map(|(name, shape, dtype)| {
                if !block_fp8(&name) {
                    return vec![(name, shape, dtype)];
                }
                let blocks = vec![shape[0].div_ceil(128), shape[1].div_ceil(128)];
                vec![
                    (format!("{name}_scale_inv"), blocks, "F32"),
                    (name, shape, "F8_E4M3"),
                ]
            })
            .collect()
    }

    /// Whether the release stores `name` as block FP8: the MLPs' and the
    /// latent attentions' projections (KDA's output projection stays bf16).
    fn block_fp8(name: &str) -> bool {
        let Some(rest) = name.strip_prefix("model.language_model.layers.") else {
            return false;
        };
        let latent = rest
            .split('.')
            .next()
            .and_then(|l| l.parse::<u64>().ok())
            .is_some_and(|l| (l + 1).is_multiple_of(FULL_ATTN_EVERY));
        let mla = [
            "self_attn.q_a_proj.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.o_proj.weight",
        ]
        .iter()
        .any(|leaf| name.ends_with(leaf));
        (name.contains(".mlp.") && name.ends_with("_proj.weight") || mla)
            && !(name.ends_with("self_attn.o_proj.weight") && !latent)
    }

    #[test]
    fn glm5_next_reads_a_release_of_its_smallest_size_whole() {
        let release = written(glm5_next());
        reads_whole(
            "glm5_next.poem",
            &["experts=32", "layers=8", "size=v5p3_flash", "vision=false"],
            &release,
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
            &[
                "experts=16",
                "experts_dtype=e4m3tile128",
                "layers=4",
                "size=m2p5",
            ],
            &release,
        );
    }
}

mod minimax_m3 {
    use super::*;

    /// A MiniMax-M3 model's dimensions (a miniature's counts as it reads them).
    struct MinimaxM3 {
        vocab: u64,
        hidden: u64,
        layers: u64,
        dense_layers: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        dense_inter: u64,
        experts: u64,
        inter: u64,
        shared_inter: u64,
        index_heads: u64,
        index_head_dim: u64,
    }

    /// MiniMax-M3's miniature: six layers, eight experts.
    const M3_MINI: MinimaxM3 = MinimaxM3 {
        vocab: 200_064,
        hidden: 6144,
        layers: 6,
        dense_layers: 3,
        q_heads: 64,
        kv_heads: 4,
        head_dim: 128,
        dense_inter: 12288,
        experts: 8,
        inter: 3072,
        shared_inter: 3072,
        index_heads: 4,
        index_head_dim: 128,
    };

    /// A MiniMax-M3 release of dimensions `c` as released, bf16 (the score
    /// bias f32): the language model under `language_model.`, each expert's
    /// `w1`/`w3`/`w2` apart, ranking its keys from its first routed layer.
    fn minimax_m3(c: &MinimaxM3) -> Vec<Held> {
        let p = "language_model.model.";
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
        put(format!("{p}norm.weight"), vec![c.hidden]);
        put(
            "language_model.lm_head.weight".into(),
            vec![c.vocab, c.hidden],
        );
        let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
        let mut f32s = Vec::new();
        for l in 0..c.layers {
            let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![c.hidden]);
            put(n("post_attention_layernorm.weight"), vec![c.hidden]);
            put(n("self_attn.q_proj.weight"), vec![q, c.hidden]);
            put(n("self_attn.k_proj.weight"), vec![kv, c.hidden]);
            put(n("self_attn.v_proj.weight"), vec![kv, c.hidden]);
            put(n("self_attn.o_proj.weight"), vec![c.hidden, q]);
            put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
            put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
            let mlp = |put: &mut dyn FnMut(String, Vec<u64>), at: String, inter: u64| {
                put(format!("{at}.gate_proj.weight"), vec![inter, c.hidden]);
                put(format!("{at}.up_proj.weight"), vec![inter, c.hidden]);
                put(format!("{at}.down_proj.weight"), vec![c.hidden, inter]);
            };
            if l >= c.dense_layers {
                let ihd = c.index_head_dim;
                put(
                    n("self_attn.index_q_proj.weight"),
                    vec![c.index_heads * ihd, c.hidden],
                );
                put(n("self_attn.index_k_proj.weight"), vec![ihd, c.hidden]);
                put(n("self_attn.index_q_norm.weight"), vec![ihd]);
                put(n("self_attn.index_k_norm.weight"), vec![ihd]);
            }
            if l < c.dense_layers {
                mlp(&mut put, n("mlp"), c.dense_inter);
                continue;
            }
            put(n("block_sparse_moe.gate.weight"), vec![c.experts, c.hidden]);
            f32s.push((
                n("block_sparse_moe.e_score_correction_bias"),
                vec![c.experts],
            ));
            mlp(
                &mut put,
                n("block_sparse_moe.shared_experts"),
                c.shared_inter,
            );
            for e in 0..c.experts {
                let x = |leg: &str| n(&format!("block_sparse_moe.experts.{e}.{leg}.weight"));
                put(x("w1"), vec![c.inter, c.hidden]);
                put(x("w3"), vec![c.inter, c.hidden]);
                put(x("w2"), vec![c.hidden, c.inter]);
            }
        }
        tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
        tensors
    }

    #[test]
    fn minimax_m3_reads_a_release_of_its_smallest_size_whole() {
        let release = written(minimax_m3(&M3_MINI));
        reads_whole(
            "minimax_m3.poem",
            &["experts=8", "layers=6", "size=m3"],
            &release,
        );
    }
}

mod minimax_h3 {
    use super::*;

    /// FL2VA's DiT: its width, its attention's (56 heads), its heads', its
    /// MLP's, its timestep embedding's, and its blocks.
    const DIM: u64 = 5376;
    const INNER: u64 = 56 * 128;
    const HEAD: u64 = 128;
    const INTER: u64 = 14_336;
    const T_FREQ: u64 = 256;
    const T_DIM: u64 = 2688;
    const TEXT: u64 = 5120;
    const BLOCKS: u64 = 50;
    const REFINE: u64 = 2;

    /// FL2VA's Qwen3-VL text encoder: its width, vocabulary, attention's
    /// widths, MLP and layers.
    const TE_HIDDEN: u64 = 5120;
    const TE_VOCAB: u64 = 151_936;
    const TE_Q: u64 = 64 * 128;
    const TE_KV: u64 = 8 * 128;
    const TE_INTER: u64 = 25_600;
    const TE_LAYERS: u64 = 50;

    /// A bf16 release of MiniMax H3 FL2VA: the pipeline's transformer under
    /// `dit.` (each block's adaLN rows both modalities' runs stacked) and its
    /// text encoder under `te.`.
    fn minimax_h3() -> Vec<Held> {
        let mut tensors: Vec<Held> = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        let mut biased = |stem: &str, out: u64, inp: u64| {
            put(format!("dit.{stem}.weight"), vec![out, inp]);
            put(format!("dit.{stem}.bias"), vec![out]);
        };
        biased("video_patch_proj", DIM, 96);
        biased("audio_patch_proj", DIM, 32);
        biased("condition_proj", DIM, TEXT);
        biased("time_embedder.proj_in", DIM, T_FREQ);
        biased("time_embedder.proj_out", T_DIM, DIM);
        biased("final_layer.adaln_proj.linear", 2 * DIM, T_DIM);
        biased("final_layer.video_out", 96, DIM);
        biased("final_layer.audio_out", 32, DIM);
        let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
        put("dit.token_refiner.final_norm.weight".into(), vec![DIM]);
        put("dit.final_layer.norm.weight".into(), vec![DIM]);
        let block = |put: &mut dyn FnMut(String, Vec<u64>), at: String, adaln: bool| {
            put(format!("{at}.norm1.weight"), vec![DIM]);
            put(format!("{at}.norm2.weight"), vec![DIM]);
            put(format!("{at}.attn.qkv_proj.weight"), vec![3 * INNER, DIM]);
            put(format!("{at}.attn.q_norm.weight"), vec![HEAD]);
            put(format!("{at}.attn.k_norm.weight"), vec![HEAD]);
            put(format!("{at}.attn.out_proj.weight"), vec![DIM, INNER]);
            put(format!("{at}.mlp.fc1.weight"), vec![2 * INTER, DIM]);
            put(format!("{at}.mlp.fc2.weight"), vec![DIM, INTER]);
            if adaln {
                put(
                    format!("{at}.adaln_proj.linear.weight"),
                    vec![18 * DIM, T_DIM],
                );
                put(format!("{at}.adaln_proj.linear.bias"), vec![18 * DIM]);
            }
        };
        for i in 0..REFINE {
            block(&mut put, format!("dit.token_refiner.blocks.{i}"), false);
        }
        for i in 0..BLOCKS {
            block(&mut put, format!("dit.blocks.{i}"), true);
        }
        let te = "te.model.language_model.";
        put(
            format!("{te}embed_tokens.weight"),
            vec![TE_VOCAB, TE_HIDDEN],
        );
        for l in 0..TE_LAYERS {
            let n = |leaf: &str| format!("{te}layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![TE_HIDDEN]);
            put(n("self_attn.q_proj.weight"), vec![TE_Q, TE_HIDDEN]);
            put(n("self_attn.k_proj.weight"), vec![TE_KV, TE_HIDDEN]);
            put(n("self_attn.v_proj.weight"), vec![TE_KV, TE_HIDDEN]);
            put(n("self_attn.o_proj.weight"), vec![TE_HIDDEN, TE_Q]);
            put(n("self_attn.q_norm.weight"), vec![HEAD]);
            put(n("self_attn.k_norm.weight"), vec![HEAD]);
            put(n("post_attention_layernorm.weight"), vec![TE_HIDDEN]);
            put(n("mlp.gate_proj.weight"), vec![TE_INTER, TE_HIDDEN]);
            put(n("mlp.up_proj.weight"), vec![TE_INTER, TE_HIDDEN]);
            put(n("mlp.down_proj.weight"), vec![TE_HIDDEN, TE_INTER]);
        }
        tensors
    }

    #[test]
    fn minimax_h3_reads_a_release_of_fl2va_whole() {
        let release = written(minimax_h3());
        reads_whole("minimax_h3.poem", &["size=fl2va"], &release);
    }
}

mod mimo2 {
    use super::*;

    /// A MiMo-V2.6 model's dimensions, as its spec and its entry state them.
    struct Mimo2 {
        layers: u64,
        hidden: u64,
        full: &'static [u64],
        q_heads: u64,
        full_kv_heads: u64,
        window_kv_heads: u64,
        experts: u64,
        shards: u64,
    }

    /// Flash cut to its first six layers and eight of its experts
    /// (`experts=8,layers=6,size=flash`).
    const FLASH_CUT: Mimo2 = Mimo2 {
        layers: 6,
        hidden: 4096,
        full: &[0, 5],
        q_heads: 64,
        full_kv_heads: 4,
        window_kv_heads: 8,
        experts: 8,
        shards: 4,
    };

    const VOCAB: u64 = 152_576;
    const QK: u64 = 192;
    const V: u64 = 128;
    const INTER: u64 = 2048;
    const DENSE_INTER: u64 = 16384;

    /// A MiMo-V2.6 release of dimensions `c`, as its release stores it: the
    /// fused qkv and the dense MLP FP8 beside 128-square block factors (the
    /// qkv's counted afresh in each pre-sharded chunk), each routed expert
    /// MXFP4.
    fn mimo2_release(c: &Mimo2) -> Vec<Held> {
        let h = c.hidden;
        let blocks = |n: u64| n.div_ceil(128);
        let mut tensors: Vec<Held> = Vec::new();
        let mut put =
            |name: String, shape: Vec<u64>, dtype: &'static str| tensors.push((name, shape, dtype));
        put("model.embed_tokens.weight".into(), vec![VOCAB, h], "BF16");
        put("lm_head.weight".into(), vec![VOCAB, h], "BF16");
        put("model.norm.weight".into(), vec![h], "BF16");
        for l in 0..c.layers {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![h], "BF16");
            put(n("post_attention_layernorm.weight"), vec![h], "BF16");
            let full = c.full.contains(&l);
            let kv = if full {
                c.full_kv_heads
            } else {
                c.window_kv_heads
            };
            let chunk = (c.q_heads / c.shards) * QK + (kv / c.shards) * (QK + V);
            put(
                n("self_attn.qkv_proj.weight"),
                vec![c.shards * chunk, h],
                "F8_E4M3",
            );
            put(
                n("self_attn.qkv_proj.weight_scale_inv"),
                vec![c.shards * blocks(chunk), blocks(h)],
                "F32",
            );
            put(n("self_attn.o_proj.weight"), vec![h, c.q_heads * V], "BF16");
            if !full {
                put(n("self_attn.attention_sink_bias"), vec![c.q_heads], "BF16");
            }
            if l == 0 {
                for (leg, rows, cols) in [
                    ("gate_proj", DENSE_INTER, h),
                    ("up_proj", DENSE_INTER, h),
                    ("down_proj", h, DENSE_INTER),
                ] {
                    put(n(&format!("mlp.{leg}.weight")), vec![rows, cols], "F8_E4M3");
                    put(
                        n(&format!("mlp.{leg}.weight_scale_inv")),
                        vec![blocks(rows), blocks(cols)],
                        "F32",
                    );
                }
                continue;
            }
            put(n("mlp.gate.weight"), vec![c.experts, h], "BF16");
            put(
                n("mlp.gate.e_score_correction_bias"),
                vec![c.experts],
                "F32",
            );
            for e in 0..c.experts {
                for (leg, rows, cols) in [
                    ("gate_proj", INTER, h),
                    ("up_proj", INTER, h),
                    ("down_proj", h, INTER),
                ] {
                    let x = |what: &str| n(&format!("mlp.experts.{e}.{leg}.{what}"));
                    put(x("weight"), vec![rows, cols / 2], "U8");
                    put(x("weight_scale"), vec![rows, cols / 32], "U8");
                }
            }
        }
        tensors
    }

    #[test]
    fn mimo2_reads_a_release_of_its_smallest_size_whole() {
        let release = written(mimo2_release(&FLASH_CUT));
        reads_whole(
            "mimo2.poem",
            &["experts=8", "experts_dtype=mxfp4", "layers=6", "size=flash"],
            &release,
        );
    }
}

mod hunyuan4 {
    use super::*;

    const LAYERS: u64 = 6;
    const EXPERTS: u64 = 16;
    const VOCAB: u64 = 120_832;
    const HIDDEN: u64 = 6144;
    const HEADS: u64 = 64;
    const Q_LORA: u64 = 2048;
    const KV_LORA: u64 = 512;
    const QK_NOPE: u64 = 192;
    const QK_ROPE: u64 = 64;
    const V_HEAD: u64 = 256;
    const INDEX_HEADS: u64 = 32;
    const INDEX_HEAD: u64 = 128;
    const STREAMS: u64 = 4;
    const DENSE_INTER: u64 = 18432;
    const MOE_INTER: u64 = 2048;
    const SHARED_INTER: u64 = 2048;

    /// One attention's tensors under `at`: its indexer's where `ranks`.
    fn attention(t: &mut Vec<Held>, at: &str, ranks: bool) {
        let h = HIDDEN;
        let s = |leaf: &str| format!("{at}self_attn.{leaf}");
        t.push((s("q_a_proj.weight"), vec![Q_LORA, h], "BF16"));
        t.push((s("q_a_layernorm.weight"), vec![Q_LORA], "BF16"));
        t.push((
            s("q_b_proj.weight"),
            vec![HEADS * (QK_NOPE + QK_ROPE), Q_LORA],
            "BF16",
        ));
        t.push((
            s("kv_a_proj_with_mqa.weight"),
            vec![KV_LORA + QK_ROPE, h],
            "BF16",
        ));
        t.push((s("kv_a_layernorm.weight"), vec![KV_LORA], "BF16"));
        t.push((
            s("kv_b_proj.weight"),
            vec![HEADS * (QK_NOPE + V_HEAD), KV_LORA],
            "BF16",
        ));
        t.push((s("linear_gate.weight"), vec![HEADS * V_HEAD, h], "BF16"));
        t.push((s("o_proj.weight"), vec![h, HEADS * V_HEAD], "BF16"));
        t.push((s("learnable_sink_param"), vec![HEADS], "F32"));
        if ranks {
            t.push((
                s("indexer.wq_b.weight"),
                vec![INDEX_HEADS * INDEX_HEAD, Q_LORA],
                "BF16",
            ));
            t.push((s("indexer.wk.weight"), vec![INDEX_HEAD, h], "BF16"));
            t.push((
                s("indexer.weights_proj.weight"),
                vec![INDEX_HEADS, h],
                "BF16",
            ));
            t.push((s("indexer.k_norm.weight"), vec![INDEX_HEAD], "BF16"));
            t.push((s("indexer.k_norm.bias"), vec![INDEX_HEAD], "BF16"));
        }
    }

    /// One routed MLP's tensors under `at`: the routed bank stacked.
    fn moe(t: &mut Vec<Held>, at: &str) {
        let h = HIDDEN;
        t.push((format!("{at}mlp.gate.weight"), vec![EXPERTS, h], "BF16"));
        t.push((
            format!("{at}mlp.gate.e_score_correction_bias"),
            vec![EXPERTS],
            "F32",
        ));
        t.push((
            format!("{at}mlp.experts.gate_up_proj"),
            vec![EXPERTS, 2 * MOE_INTER, h],
            "BF16",
        ));
        t.push((
            format!("{at}mlp.experts.down_proj"),
            vec![EXPERTS, h, MOE_INTER],
            "BF16",
        ));
        for (leg, shape) in [
            ("gate", vec![SHARED_INTER, h]),
            ("up", vec![SHARED_INTER, h]),
            ("down", vec![h, SHARED_INTER]),
        ] {
            t.push((
                format!("{at}mlp.shared_experts.{leg}_proj.weight"),
                shape,
                "BF16",
            ));
        }
    }

    /// Hy4's miniature, bf16: Transformers' names under `model.`, the routed
    /// bank stacked, no MTP head.
    fn hunyuan4_release() -> Vec<Held> {
        let h = HIDDEN;
        let mut t: Vec<Held> = vec![
            ("model.embed_tokens.weight".into(), vec![VOCAB, h], "BF16"),
            ("model.norm.weight".into(), vec![h], "BF16"),
            ("lm_head.weight".into(), vec![VOCAB, h], "BF16"),
            (
                "model.hc_head.hc_head_fn".into(),
                vec![STREAMS, STREAMS * h],
                "F32",
            ),
            ("model.hc_head.hc_head_scale".into(), vec![1], "F32"),
            ("model.hc_head.hc_head_base".into(), vec![STREAMS], "F32"),
        ];
        for l in 0..LAYERS {
            let at = format!("model.layers.{l}.");
            for hc in ["hc_attn_layer", "hc_mlp_layer"] {
                t.push((
                    format!("{at}{hc}.hc_pre.hc_fn"),
                    vec![2 * STREAMS, STREAMS * h],
                    "F32",
                ));
                t.push((format!("{at}{hc}.hc_pre.hc_scale"), vec![2], "F32"));
                t.push((format!("{at}{hc}.hc_pre.hc_base"), vec![2 * STREAMS], "F32"));
            }
            t.push((format!("{at}input_layernorm.weight"), vec![h], "BF16"));
            t.push((
                format!("{at}post_attention_layernorm.weight"),
                vec![h],
                "BF16",
            ));
            attention(&mut t, &at, l == 0 || (l - 1) % 4 == 0);
            if l == 0 {
                t.push((
                    format!("{at}mlp.gate_proj.weight"),
                    vec![DENSE_INTER, h],
                    "BF16",
                ));
                t.push((
                    format!("{at}mlp.up_proj.weight"),
                    vec![DENSE_INTER, h],
                    "BF16",
                ));
                t.push((
                    format!("{at}mlp.down_proj.weight"),
                    vec![h, DENSE_INTER],
                    "BF16",
                ));
            } else {
                moe(&mut t, &at);
            }
        }
        t
    }

    #[test]
    fn hunyuan4_reads_a_release_of_its_smallest_size_whole() {
        let release = written(hunyuan4_release());
        reads_whole(
            "hunyuan4.poem",
            &["size=preview", "layers=6", "experts=16"],
            &release,
        );
    }
}

mod gigachat4 {
    use super::*;

    /// GigaChat-4 37B-A4B cut to four layers (the last a gated MLA).
    const LAYERS: u64 = 4;
    const VOCAB: u64 = 128256;
    const HIDDEN: u64 = 2560;
    const DENSE_LAYERS: u64 = 1;
    const DENSE_INTER: u64 = 8192;
    const MLA_HEADS: u64 = 32;
    const Q_LORA_RANK: u64 = 1536;
    const INDEX_HEADS: u64 = 64;
    const K_HEADS: u64 = 16;
    const V_HEADS: u64 = 32;
    const EXPERTS: u64 = 192;
    const MOE_INTER: u64 = 768;
    const SHARED_INTER: u64 = 768;

    const KV_LORA_RANK: u64 = 512;
    const QK_NOPE: u64 = 128;
    const QK_ROPE: u64 = 64;
    const V_HEAD: u64 = 128;
    const INDEX_HEAD: u64 = 128;
    const K_DIM: u64 = 128;
    const V_DIM: u64 = 128;
    const CONV: u64 = 4;
    const MLA_EVERY: u64 = 4;

    /// A gated norm's tensors under `stem`, `dim` wide.
    fn gn(t: &mut Vec<Held>, stem: &str, dim: u64) {
        t.push((format!("{stem}.weight"), vec![dim], "BF16"));
        t.push((
            format!("{stem}.gate_up_projection.weight"),
            vec![16, dim],
            "BF16",
        ));
        t.push((
            format!("{stem}.gate_down_projection.weight"),
            vec![dim, 16],
            "BF16",
        ));
    }

    /// A SwiGLU MLP's legs under `stem`, `inter` wide.
    fn swiglu(t: &mut Vec<Held>, stem: &str, inter: u64) {
        let h = HIDDEN;
        t.push((format!("{stem}.gate_proj.weight"), vec![inter, h], "BF16"));
        t.push((format!("{stem}.up_proj.weight"), vec![inter, h], "BF16"));
        t.push((format!("{stem}.down_proj.weight"), vec![h, inter], "BF16"));
    }

    /// GigaChat-4 37B-A4B's cut, bf16: Transformers' names under `model.`,
    /// each expert's legs apart.
    fn gigachat4_release() -> Vec<Held> {
        let h = HIDDEN;
        let mut t: Vec<Held> = vec![("model.embed_tokens.weight".into(), vec![VOCAB, h], "BF16")];
        gn(&mut t, "model.norm", h);
        t.push(("lm_head.weight".into(), vec![VOCAB, h], "BF16"));
        for l in 0..LAYERS {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            for norm in [
                "input_layernorm",
                "post_self_attn_layernorm",
                "post_attention_layernorm",
                "post_feedforward_layernorm",
            ] {
                gn(&mut t, &n(norm), h);
            }
            let s = |leaf: &str| n(&format!("self_attn.{leaf}"));
            if (l + 1) % MLA_EVERY == 0 {
                let qk = QK_NOPE + QK_ROPE;
                t.push((s("q_a_proj.weight"), vec![Q_LORA_RANK, h], "BF16"));
                gn(&mut t, &s("q_a_layernorm"), Q_LORA_RANK);
                t.push((
                    s("q_b_proj.weight"),
                    vec![MLA_HEADS * qk, Q_LORA_RANK],
                    "BF16",
                ));
                t.push((
                    s("kv_a_proj_with_mqa.weight"),
                    vec![KV_LORA_RANK + QK_ROPE, h],
                    "BF16",
                ));
                gn(&mut t, &s("kv_a_layernorm"), KV_LORA_RANK);
                t.push((
                    s("kv_b_proj.weight"),
                    vec![MLA_HEADS * (QK_NOPE + V_HEAD), KV_LORA_RANK],
                    "BF16",
                ));
                t.push((s("gate_proj.weight"), vec![MLA_HEADS * V_HEAD, h], "BF16"));
                t.push((s("o_proj.weight"), vec![h, MLA_HEADS * V_HEAD], "BF16"));
                t.push((
                    s("indexer.wq_b.weight"),
                    vec![INDEX_HEADS * INDEX_HEAD, Q_LORA_RANK],
                    "BF16",
                ));
                t.push((s("indexer.wk.weight"), vec![INDEX_HEAD, h], "BF16"));
                t.push((
                    s("indexer.weights_proj.weight"),
                    vec![INDEX_HEADS, h],
                    "BF16",
                ));
                t.push((s("indexer.k_norm.weight"), vec![INDEX_HEAD], "BF16"));
            } else {
                let (kw, vw) = (K_HEADS * K_DIM, V_HEADS * V_DIM);
                t.push((s("in_proj_qkvz.weight"), vec![2 * kw + 2 * vw, h], "BF16"));
                t.push((s("in_proj_ba.weight"), vec![2 * V_HEADS, h], "BF16"));
                t.push((s("conv1d.weight"), vec![2 * kw + vw, 1, CONV], "BF16"));
                t.push((s("dt_bias"), vec![V_HEADS], "BF16"));
                t.push((s("A_log"), vec![V_HEADS], "F32"));
                t.push((s("norm.weight"), vec![V_DIM], "F32"));
                t.push((s("out_proj.weight"), vec![h, vw], "BF16"));
            }
            if l < DENSE_LAYERS {
                swiglu(&mut t, &n("mlp"), DENSE_INTER);
                continue;
            }
            t.push((n("mlp.gate.weight"), vec![EXPERTS, h], "BF16"));
            t.push((n("mlp.gate.e_score_correction_bias"), vec![EXPERTS], "F32"));
            for e in 0..EXPERTS {
                swiglu(&mut t, &n(&format!("mlp.experts.{e}")), MOE_INTER);
            }
            swiglu(&mut t, &n("mlp.shared_experts"), SHARED_INTER);
        }
        t
    }

    #[test]
    fn gigachat4_reads_a_release_of_its_smallest_size_whole() {
        let release = written(gigachat4_release());
        reads_whole("gigachat4.poem", &["layers=4", "size=37b_a4b"], &release);
    }
}

mod dots3_note {
    use super::*;

    /// A Dots3 NOTE latent attention's dimensions.
    struct Mla {
        heads: u64,
        q_lora_rank: u64,
        kv_lora_rank: u64,
        qk_nope_head_dim: u64,
        qk_rope_head_dim: u64,
        v_head_dim: u64,
    }

    /// Its full (indexed) layers' latent attention.
    const FULL: Mla = Mla {
        heads: 128,
        q_lora_rank: 1024,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
    };

    /// Its sliding layers'.
    const SLIDING: Mla = Mla {
        heads: 64,
        q_lora_rank: 1024,
        kv_lora_rank: 1024,
        qk_nope_head_dim: 192,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
    };

    const VOCAB: u64 = 152_064;
    const HIDDEN: u64 = 5120;
    const INDEX_HEADS: u64 = 64;
    const INDEX_HEAD_DIM: u64 = 128;
    const DENSE_INTER: u64 = 13824;
    const MOE_INTER: u64 = 1536;

    /// The release's full layers among its first `layers`.
    fn full_layers(layers: u64) -> Vec<u64> {
        let mut full = vec![0];
        full.extend((1..46).step_by(4));
        full.retain(|l| *l < layers);
        full
    }

    /// A Dots3 NOTE release's first `layers` with `experts` experts:
    /// Transformers' names under `model.`, each expert's legs apart, bf16.
    fn dots3_note_release(layers: u64, experts: u64) -> Vec<Held> {
        let mut tensors: Vec<Held> = Vec::new();
        let mut put =
            |name: String, shape: Vec<u64>, dtype: &'static str| tensors.push((name, shape, dtype));
        put(
            "model.embed_tokens.weight".into(),
            vec![VOCAB, HIDDEN],
            "BF16",
        );
        put("model.norm.weight".into(), vec![HIDDEN], "BF16");
        put("lm_head.weight".into(), vec![VOCAB, HIDDEN], "BF16");
        let full = full_layers(layers);
        for l in 0..layers {
            let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![HIDDEN], "BF16");
            put(n("post_attention_layernorm.weight"), vec![HIDDEN], "BF16");
            let a = if full.contains(&l) { &FULL } else { &SLIDING };
            let qk = a.qk_nope_head_dim + a.qk_rope_head_dim;
            let s = |leaf: &str| n(&format!("self_attn.{leaf}"));
            put(s("q_a_proj.weight"), vec![a.q_lora_rank, HIDDEN], "BF16");
            put(s("q_a_layernorm.weight"), vec![a.q_lora_rank], "BF16");
            put(
                s("q_b_proj.weight"),
                vec![a.heads * qk, a.q_lora_rank],
                "BF16",
            );
            put(
                s("kv_a_proj_with_mqa.weight"),
                vec![a.kv_lora_rank + a.qk_rope_head_dim, HIDDEN],
                "BF16",
            );
            put(s("kv_a_layernorm.weight"), vec![a.kv_lora_rank], "BF16");
            put(
                s("k_rope_only_layernorm.weight"),
                vec![a.qk_rope_head_dim],
                "BF16",
            );
            put(
                s("kv_b_proj.weight"),
                vec![
                    a.heads * (a.qk_nope_head_dim + a.v_head_dim),
                    a.kv_lora_rank,
                ],
                "BF16",
            );
            put(s("g_proj.weight"), vec![a.heads, HIDDEN], "BF16");
            put(
                s("o_proj.weight"),
                vec![HIDDEN, a.heads * a.v_head_dim],
                "BF16",
            );
            if full.contains(&l) {
                let ix = |leaf: &str| s(&format!("indexer.{leaf}"));
                put(
                    ix("wq_b.weight"),
                    vec![INDEX_HEADS * INDEX_HEAD_DIM, a.q_lora_rank],
                    "BF16",
                );
                put(ix("wk.weight"), vec![INDEX_HEAD_DIM, HIDDEN], "BF16");
                put(ix("weights_proj.weight"), vec![INDEX_HEADS, HIDDEN], "BF16");
                put(ix("k_norm.weight"), vec![INDEX_HEAD_DIM], "BF16");
                put(ix("k_norm.bias"), vec![INDEX_HEAD_DIM], "BF16");
            }
            if l < 1 {
                put(n("mlp.gate_proj.weight"), vec![DENSE_INTER, HIDDEN], "BF16");
                put(n("mlp.up_proj.weight"), vec![DENSE_INTER, HIDDEN], "BF16");
                put(n("mlp.down_proj.weight"), vec![HIDDEN, DENSE_INTER], "BF16");
                continue;
            }
            put(n("mlp.gate.weight"), vec![experts, HIDDEN], "BF16");
            put(n("mlp.gate.e_score_correction_bias"), vec![experts], "F32");
            for e in 0..experts {
                let x = |leg: &str| n(&format!("mlp.experts.{e}.{leg}.weight"));
                put(x("gate_proj"), vec![MOE_INTER, HIDDEN], "BF16");
                put(x("up_proj"), vec![MOE_INTER, HIDDEN], "BF16");
                put(x("down_proj"), vec![HIDDEN, MOE_INTER], "BF16");
            }
            let x = |leg: &str| n(&format!("mlp.shared_experts.{leg}.weight"));
            put(x("gate_proj"), vec![MOE_INTER, HIDDEN], "BF16");
            put(x("up_proj"), vec![MOE_INTER, HIDDEN], "BF16");
            put(x("down_proj"), vec![HIDDEN, MOE_INTER], "BF16");
        }
        tensors
    }

    #[test]
    fn dots3_note_reads_a_release_of_its_smallest_size_whole() {
        let release = written(dots3_note_release(6, 16));
        reads_whole("dots3_note.poem", &["experts=16", "layers=6"], &release);
    }
}
