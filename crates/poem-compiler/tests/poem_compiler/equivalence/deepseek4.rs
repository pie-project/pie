//! Fixture checkpoints of DeepSeek-V4 (`deepseek4`) in DeepSeek's release
//! layout (`embed.weight`, `layers.{l}.attn.wq_a.weight`, each expert's
//! `w1`/`w2`/`w3`), at a miniature's real widths, values zero: dense planes
//! bf16, the routed experts bf16 or MXFP4 codes beside `.scale` exponents,
//! and a draft head (V4's `mtp.0.`, V4.1's DSpark `mtp.{stage}.`) where
//! asked.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A DeepSeek-V4 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Debug)]
pub struct Ds4 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub q_lora: u64,
    pub kv_latent: u64,
    pub o_groups: u64,
    pub o_lora: u64,
    pub index_heads: u64,
    pub index_head_dim: u64,
    pub streams: u64,
    pub experts: u64,
    pub top_k: u64,
    pub moe_inter: u64,
    pub shared_inter: u64,
    /// V4: each layer's pooling ratio, and the hash-routed layers' count;
    /// the MTP head's experts.
    pub pool: Vec<Option<u64>>,
    pub num_hash_layers: u64,
    pub draft_experts: u64,
    /// V4.1: each layer's ratio, its KV and index sources, its Engram
    /// layers (n-gram order, heads, head width, hashing base), and DSpark's
    /// targets, stages, experts and rank.
    pub v41: Option<V41>,
}

#[derive(Clone, Debug)]
pub struct V41 {
    pub ratios: Vec<u64>,
    pub kv_sources: Vec<u64>,
    pub index_sources: Vec<u64>,
    pub engram_layers: Vec<u64>,
    pub engram_ngram: u64,
    pub engram_heads: u64,
    pub engram_head_dim: u64,
    pub engram_base_vocab: u64,
    pub dspark_targets: u64,
    pub dspark_stages: u64,
    pub dspark_experts: u64,
    pub dspark_rank: u64,
}

/// `dsv4-flash-mini`: five layers, sixteen experts.
pub fn v4_flash_mini() -> Ds4 {
    Ds4 {
        layers: 5,
        vocab: 129_280,
        hidden: 4096,
        heads: 64,
        head_dim: 512,
        q_lora: 1024,
        kv_latent: 512,
        o_groups: 8,
        o_lora: 1024,
        index_heads: 64,
        index_head_dim: 128,
        streams: 4,
        experts: 16,
        top_k: 6,
        moe_inter: 2048,
        shared_inter: 2048,
        pool: vec![None, None, Some(4), Some(128), Some(4)],
        num_hash_layers: 3,
        draft_experts: 256,
        v41: None,
    }
}

/// `dsv4-flash`: V4-Flash at its full size.
pub fn v4_flash() -> Ds4 {
    Ds4 {
        layers: 43,
        experts: 256,
        pool: (0..43)
            .map(|l| match l {
                0 | 1 => None,
                l if l % 2 == 0 => Some(4),
                _ => Some(128),
            })
            .collect(),
        ..v4_flash_mini()
    }
}

/// `dsv41-flash-mini`: eight layers of every kind, sixteen experts.
pub fn v41_flash_mini() -> Ds4 {
    Ds4 {
        layers: 8,
        vocab: 129_280,
        hidden: 5120,
        heads: 64,
        head_dim: 512,
        q_lora: 1280,
        kv_latent: 512,
        o_groups: 8,
        o_lora: 1024,
        index_heads: 32,
        index_head_dim: 128,
        streams: 4,
        experts: 16,
        top_k: 6,
        moe_inter: 2304,
        shared_inter: 2304,
        pool: Vec::new(),
        num_hash_layers: 0,
        draft_experts: 0,
        v41: Some(V41 {
            ratios: vec![0, 0, 2, 2, 1, 1, 1, 1],
            kv_sources: vec![2, 4],
            index_sources: vec![2, 4, 6],
            engram_layers: vec![1],
            engram_ngram: 4,
            engram_heads: 8,
            engram_head_dim: 256,
            engram_base_vocab: 20_000,
            dspark_targets: 3,
            dspark_stages: 3,
            dspark_experts: 16,
            dspark_rank: 256,
        }),
    }
}

/// How a fixture stores its routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    Bf16,
    /// MXFP4: nibble pairs beside one e8m0 exponent every 32 columns.
    Mxfp4,
}

fn is_prime(v: u64) -> bool {
    v >= 2
        && (2..)
            .take_while(|d| d * d <= v)
            .all(|d| !v.is_multiple_of(d))
}

/// The rows of an Engram layer's table: a distinct prime past the hashing
/// base for each head of each n-gram order, summed.
fn engram_rows(v: &V41) -> u64 {
    let mut seen: Vec<u64> = Vec::new();
    for _ in 0..v.engram_ngram - 1 {
        let mut current = v.engram_base_vocab - 1;
        for _ in 0..v.engram_heads {
            current += 1;
            while !is_prime(current) || seen.contains(&current) {
                current += 1;
            }
            seen.push(current);
        }
    }
    seen.iter().sum()
}

/// DeepSeek's release of `c`: its experts stored as `experts`, its draft
/// head (`head`) beside its trunk where asked, then edited by `edit`.
pub fn ds4_release(
    dir: &Path,
    c: &Ds4,
    experts: Experts,
    head: bool,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t: Vec<Held> = Vec::new();
    let sh = c.streams * c.hidden;
    let width = 2 * c.streams + c.streams * c.streams;
    let bf = |t: &mut Vec<Held>, name: String, shape: Vec<u64>| t.push((name, shape, "BF16"));
    let f32 = |t: &mut Vec<Held>, name: String, shape: Vec<u64>| t.push((name, shape, "F32"));
    bf(&mut t, "embed.weight".into(), vec![c.vocab, c.hidden]);
    bf(&mut t, "head.weight".into(), vec![c.vocab, c.hidden]);
    bf(&mut t, "norm.weight".into(), vec![c.hidden]);

    let mixes = |t: &mut Vec<Held>, n: &dyn Fn(&str) -> String| {
        for tag in ["attn", "ffn"] {
            t.push((n(&format!("hc_{tag}_scale")), vec![3], "F32"));
            t.push((n(&format!("hc_{tag}_base")), vec![width], "F32"));
            t.push((n(&format!("hc_{tag}_fn")), vec![width, sh], "F32"));
        }
        t.push((n("attn_norm.weight"), vec![c.hidden], "BF16"));
        t.push((n("ffn_norm.weight"), vec![c.hidden], "BF16"));
    };
    let attention = |t: &mut Vec<Held>, n: &dyn Fn(&str) -> String| {
        let q_w = c.heads * c.head_dim;
        let o_out = c.o_groups * c.o_lora;
        t.push((n("attn.wq_a.weight"), vec![c.q_lora, c.hidden], "BF16"));
        t.push((n("attn.q_norm.weight"), vec![c.q_lora], "BF16"));
        t.push((n("attn.wq_b.weight"), vec![q_w, c.q_lora], "BF16"));
        t.push((n("attn.wkv.weight"), vec![c.kv_latent, c.hidden], "BF16"));
        t.push((n("attn.kv_norm.weight"), vec![c.kv_latent], "BF16"));
        t.push((n("attn.wo_a.weight"), vec![o_out, q_w / c.o_groups], "BF16"));
        t.push((n("attn.wo_b.weight"), vec![c.hidden, o_out], "BF16"));
        t.push((n("attn.attn_sink"), vec![c.heads], "BF16"));
    };
    let compressor =
        |t: &mut Vec<Held>, at: String, entries: u64, norm: u64, gate: bool, ape: Option<u64>| {
            t.push((format!("{at}.wkv.weight"), vec![entries, c.hidden], "BF16"));
            if gate {
                t.push((
                    format!("{at}.wgate.weight"),
                    vec![entries, c.hidden],
                    "BF16",
                ));
            }
            if let Some(ratio) = ape {
                t.push((format!("{at}.ape"), vec![ratio, entries], "F32"));
            }
            t.push((format!("{at}.norm.weight"), vec![norm], "BF16"));
        };
    let moe = |t: &mut Vec<Held>, n: &dyn Fn(&str) -> String, count: u64, hash: bool| {
        t.push((n("ffn.gate.weight"), vec![count, c.hidden], "BF16"));
        if hash {
            t.push((n("ffn.gate.tid2eid"), vec![c.vocab, c.top_k], "I64"));
        } else {
            t.push((n("ffn.gate.bias"), vec![count], "F32"));
        }
        for e in 0..count {
            for (leg, rows, cols) in [
                ("w1", c.moe_inter, c.hidden),
                ("w3", c.moe_inter, c.hidden),
                ("w2", c.hidden, c.moe_inter),
            ] {
                let name = n(&format!("ffn.experts.{e}.{leg}.weight"));
                match experts {
                    Experts::Bf16 => t.push((name, vec![rows, cols], "BF16")),
                    Experts::Mxfp4 => {
                        t.push((name, vec![rows, cols / 2], "I8"));
                        t.push((
                            n(&format!("ffn.experts.{e}.{leg}.scale")),
                            vec![rows, cols / 32],
                            "F8_E8M0",
                        ));
                    }
                }
            }
        }
        for (leg, rows, cols) in [
            ("w1", c.shared_inter, c.hidden),
            ("w3", c.shared_inter, c.hidden),
            ("w2", c.hidden, c.shared_inter),
        ] {
            t.push((
                n(&format!("ffn.shared_experts.{leg}.weight")),
                vec![rows, cols],
                "BF16",
            ));
        }
    };

    match &c.v41 {
        None => {
            f32(&mut t, "hc_head_base".into(), vec![c.streams]);
            f32(&mut t, "hc_head_fn".into(), vec![c.streams, sh]);
            f32(&mut t, "hc_head_scale".into(), vec![1]);
            for l in 0..c.layers {
                let n = |leaf: &str| format!("layers.{l}.{leaf}");
                mixes(&mut t, &n);
                attention(&mut t, &n);
                if let Some(ratio) = c.pool[l as usize] {
                    let indexed = ratio == 4;
                    let entries = if indexed {
                        2 * c.kv_latent
                    } else {
                        c.kv_latent
                    };
                    compressor(
                        &mut t,
                        n("attn.compressor"),
                        entries,
                        c.kv_latent,
                        true,
                        Some(ratio),
                    );
                    if indexed {
                        let iw = c.index_heads * c.index_head_dim;
                        t.push((n("attn.indexer.wq_b.weight"), vec![iw, c.q_lora], "BF16"));
                        t.push((
                            n("attn.indexer.weights_proj.weight"),
                            vec![c.index_heads, c.hidden],
                            "BF16",
                        ));
                        compressor(
                            &mut t,
                            n("attn.indexer.compressor"),
                            2 * c.index_head_dim,
                            c.index_head_dim,
                            true,
                            Some(ratio),
                        );
                    }
                }
                moe(&mut t, &n, c.experts, l < c.num_hash_layers);
            }
            if head {
                let n = |leaf: &str| format!("mtp.0.{leaf}");
                bf(&mut t, n("enorm.weight"), vec![c.hidden]);
                bf(&mut t, n("hnorm.weight"), vec![c.hidden]);
                bf(&mut t, n("e_proj.weight"), vec![c.hidden, c.hidden]);
                bf(&mut t, n("h_proj.weight"), vec![c.hidden, c.hidden]);
                mixes(&mut t, &n);
                attention(&mut t, &n);
                let mut draft = Vec::new();
                moe(&mut draft, &n, c.draft_experts, false);
                // The draft head's experts are MXFP4 whatever the trunk's are.
                if experts == Experts::Bf16 {
                    draft = draft
                        .into_iter()
                        .flat_map(|(name, shape, dtype)| {
                            if name.contains(".experts.") {
                                let stem = name.trim_end_matches(".weight").to_string();
                                vec![
                                    (name, vec![shape[0], shape[1] / 2], "I8"),
                                    (
                                        format!("{stem}.scale"),
                                        vec![shape[0], shape[1] / 32],
                                        "F8_E8M0",
                                    ),
                                ]
                            } else {
                                vec![(name, shape, dtype)]
                            }
                        })
                        .collect();
                }
                t.extend(draft);
                f32(&mut t, n("hc_head_base"), vec![c.streams]);
                f32(&mut t, n("hc_head_fn"), vec![c.streams, sh]);
                f32(&mut t, n("hc_head_scale"), vec![1]);
                bf(&mut t, n("norm.weight"), vec![c.hidden]);
            }
        }
        Some(v) => {
            t.push(("engram.token_map".into(), vec![c.vocab], "I64"));
            for l in 0..c.layers {
                let n = |leaf: &str| format!("layers.{l}.{leaf}");
                mixes(&mut t, &n);
                attention(&mut t, &n);
                let ratio = v.ratios[l as usize];
                let kv_of = v.kv_sources.iter().copied().filter(|s| *s <= l).max();
                let owner = kv_of == Some(l);
                if ratio > 0 && owner {
                    compressor(
                        &mut t,
                        n("attn.compressor"),
                        c.kv_latent,
                        c.kv_latent,
                        ratio > 1,
                        None,
                    );
                }
                if ratio > 0 && (v.kv_sources.contains(&l) || v.index_sources.contains(&l)) {
                    let iw = c.index_heads * c.index_head_dim;
                    t.push((n("attn.indexer.wq_b.weight"), vec![iw, c.q_lora], "BF16"));
                    t.push((
                        n("attn.indexer.weights_proj.weight"),
                        vec![c.index_heads, c.hidden],
                        "BF16",
                    ));
                    if owner {
                        t.push((
                            n("attn.indexer.wk.weight"),
                            vec![c.index_head_dim, c.kv_latent],
                            "BF16",
                        ));
                        t.push((
                            n("attn.indexer.k_norm.weight"),
                            vec![c.index_head_dim],
                            "BF16",
                        ));
                    }
                }
                moe(&mut t, &n, c.experts, false);
                if v.engram_layers.contains(&l) {
                    let cols = (v.engram_ngram - 1) * v.engram_heads;
                    t.push((
                        n("engram.embed.weight"),
                        vec![engram_rows(v), v.engram_head_dim],
                        "BF16",
                    ));
                    t.push((
                        n("engram.wkv.weight"),
                        vec![(c.streams + 1) * c.hidden, cols * v.engram_head_dim],
                        "BF16",
                    ));
                    t.push((n("engram.q_weight"), vec![c.streams, c.hidden], "BF16"));
                    t.push((n("engram.k_weight"), vec![c.streams, c.hidden], "BF16"));
                }
            }
            if head {
                t.push((
                    "mtp.0.main_proj.weight".into(),
                    vec![c.hidden, c.hidden * v.dspark_targets],
                    "BF16",
                ));
                t.push(("mtp.0.main_norm.weight".into(), vec![c.hidden], "BF16"));
                for stage in 0..v.dspark_stages {
                    let n = |leaf: &str| format!("mtp.{stage}.{leaf}");
                    mixes(&mut t, &n);
                    attention(&mut t, &n);
                    moe(&mut t, &n, v.dspark_experts, false);
                }
                let last = v.dspark_stages - 1;
                t.push((format!("mtp.{last}.norm.weight"), vec![c.hidden], "BF16"));
                t.push((
                    format!("mtp.{last}.markov_head.embed.weight"),
                    vec![c.vocab, v.dspark_rank],
                    "BF16",
                ));
                t.push((
                    format!("mtp.{last}.markov_head.head.weight"),
                    vec![c.vocab, v.dspark_rank],
                    "BF16",
                ));
            }
        }
    }
    edit(&mut t);
    sparse_safetensors(&dir.join("model.safetensors"), t)
}

/// A release's planes as DeepSeek stores them: its projections e4m3 beside
/// one e8m0 exponent a `block`-square block (128 in V4's releases, 32 in
/// V4.1's), Engram's table beside one a 1x32 block.
pub fn released_fp8(tensors: &mut Vec<Held>, block: u64) {
    fp8(tensors, block, &["attn.wo_a.weight"]);
}

/// [`released_fp8`] with the grouped projection (`wo_a`) bf16, as the
/// deployments hold it: a grouped product reads no block FP8.
pub fn served_fp8(tensors: &mut Vec<Held>, block: u64) {
    fp8(tensors, block, &[]);
}

fn fp8(tensors: &mut Vec<Held>, block: u64, also: &[&str]) {
    const PROJ: [&str; 12] = [
        "attn.wq_a.weight",
        "attn.wq_b.weight",
        "attn.wkv.weight",
        "attn.wo_b.weight",
        "attn.indexer.wq_b.weight",
        "shared_experts.w1.weight",
        "shared_experts.w2.weight",
        "shared_experts.w3.weight",
        "engram.wkv.weight",
        "main_proj.weight",
        "e_proj.weight",
        "h_proj.weight",
    ];
    let held = std::mem::take(tensors);
    for (name, shape, dtype) in held {
        let (rows, cols) = if name.ends_with("engram.embed.weight") {
            (1, 32)
        } else if PROJ.iter().chain(also).any(|p| name.ends_with(p)) {
            (block, block)
        } else {
            tensors.push((name, shape, dtype));
            continue;
        };
        let stem = name.strip_suffix(".weight").expect("a matrix").to_string();
        let blocks = vec![shape[0].div_ceil(rows), shape[1].div_ceil(cols)];
        tensors.push((name, shape, "F8_E4M3"));
        tensors.push((format!("{stem}.scale"), blocks, "F8_E8M0"));
    }
}

/// The small V4 base's tensors by their GGUF names, each whether it is bf16
/// (else f32): a routed bank one tensor.
pub fn ds4_base_gguf() -> Vec<(String, Vec<u64>, bool)> {
    let mut t = vec![
        ("token_embd.weight".to_string(), vec![129_280, 2048], true),
        ("output_norm.weight".to_string(), vec![2048], true),
    ];
    for l in 0..6u64 {
        let mut put = |leaf: &str, shape: Vec<u64>, bf16: bool| {
            t.push((format!("blk.{l}.{leaf}"), shape, bf16));
        };
        for tag in ["attn", "mlp"] {
            put(&format!("hc_{tag}_scale.weight"), vec![3], false);
            put(&format!("hc_{tag}_base.weight"), vec![24], false);
        }
        put("attn_q_a.weight", vec![768, 2048], true);
        put("attn_q_a_norm.weight", vec![768], true);
        put("attn_q_b.weight", vec![2048, 768], true);
        put("attn_kv_a_mqa.weight", vec![2048, 2048], true);
        put("attn_kv_a_norm.weight", vec![2048], true);
        put("attn_o_a.weight", vec![512, 2048], true);
        put("attn_o_b.weight", vec![2048, 512], true);
        put("attn_sinks", vec![16], true);
        if l == 0 {
            put("ffn_gate.weight", vec![5632, 2048], true);
            put("ffn_up.weight", vec![5632, 2048], true);
            put("ffn_down.weight", vec![2048, 5632], true);
            continue;
        }
        put("ffn_gate_inp.weight", vec![64, 2048], true);
        put("exp_probs_b.bias", vec![64], true);
        put("ffn_gate_exps.weight", vec![64, 1024, 2048], true);
        put("ffn_up_exps.weight", vec![64, 1024, 2048], true);
        put("ffn_down_exps.weight", vec![64, 2048, 1024], true);
    }
    t
}

/// The small V4 base (`dsv4-base`) in transformers' deepseek-v3 names,
/// bf16, then edited by `edit`.
pub fn ds4_base_hf(dir: &Path, edit: impl FnOnce(&mut Vec<Held>)) -> ztensor::Source {
    let (vocab, hidden, heads, head_dim, q_lora, o_lora) = (129_280, 2048, 16, 128, 768, 512);
    let (dense, experts, inter) = (5632, 64, 1024);
    let mut t: Vec<Held> = Vec::new();
    t.push((
        "model.embed_tokens.weight".into(),
        vec![vocab, hidden],
        "BF16",
    ));
    t.push(("model.norm.weight".into(), vec![hidden], "BF16"));
    for l in 0..6u64 {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for tag in ["attn", "mlp"] {
            t.push((n(&format!("hc_{tag}_scale")), vec![3], "F32"));
            t.push((n(&format!("hc_{tag}_base")), vec![24], "F32"));
        }
        let q_w = heads * head_dim;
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
            t.push((
                n(&format!("mlp.experts.{e}.gate_proj.weight")),
                vec![inter, hidden],
                "BF16",
            ));
            t.push((
                n(&format!("mlp.experts.{e}.up_proj.weight")),
                vec![inter, hidden],
                "BF16",
            ));
            t.push((
                n(&format!("mlp.experts.{e}.down_proj.weight")),
                vec![hidden, inter],
                "BF16",
            ));
        }
    }
    edit(&mut t);
    sparse_safetensors(&dir.join("model.safetensors"), t)
}
