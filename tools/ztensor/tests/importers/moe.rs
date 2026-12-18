//! Mixture-of-experts language families: DeepSeek-V3's bf16 experts and
//! MiniMax-M2's block-FP8 ones, each read whole from a release of its
//! smallest size, named as its published release names its tensors.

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
