//! A release storing its weights at several MLX widths is read by its entry
//! with each weight held as it is stored, but for six-bit codes, which no
//! dtype holds: those are held decoded, at bf16. The names, shapes and widths
//! here are `LiquidAI/LFM2.5-24B-A2B-MLX-4bit`'s at 667408d4, and
//! `mlx-community/Nemotron-3-Ultra-550B-A55B-4bit`'s at bccbfd2b, whose table
//! and head stay bf16 beside four-bit codes in groups of 32.

use std::path::{Path, PathBuf};

use checkpoint::contract::ModelContract;
use poem::star::{Shelf, Source};
use poem_compiler::catalog::entries;
use poem_compiler::identify::identify_entry;
use poem_ir::Platform;
use serde_json::{Map, Value, json};

/// What the release's `config.json` says of its widths and its shape.
const CONFIG: &str = r#"{
    "model_type": "lfm2_moe",
    "hidden_size": 2048,
    "intermediate_size": 11776,
    "moe_intermediate_size": 1536,
    "num_dense_layers": 2,
    "num_experts": 64,
    "num_hidden_layers": 40,
    "vocab_size": 128000,
    "quantization": {
        "group_size": 64, "bits": 4, "mode": "affine",
        "model.embed_tokens": {"group_size": 64, "bits": 6, "mode": "affine"}
    }
}"#;

/// A tensor's name, shape, dtype and bytes an element.
type Held = (String, Vec<u64>, &'static str, u64);

/// LFM2.5's tensors, its table's codes `table` bits wide and the others'
/// `bits`.
fn lfm2(table: u64, bits: u64) -> Vec<Held> {
    let mut tensors: Vec<Held> = Vec::new();
    let mut plain = |name: String, shape: &[u64], dtype, width| {
        tensors.push((name, shape.to_vec(), dtype, width));
    };
    let mut codes = |stem: String, lead: &[u64], columns: u64, bits: u64| {
        let at = |last: u64| [lead, &[last]].concat();
        plain(format!("{stem}.weight"), &at(columns * bits / 32), "U32", 4);
        plain(format!("{stem}.scales"), &at(columns / 64), "BF16", 2);
        plain(format!("{stem}.biases"), &at(columns / 64), "BF16", 2);
    };
    codes("model.embed_tokens".into(), &[128_000], 2048, table);
    for l in 0..40 {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        if l % 4 == 2 {
            codes(n("self_attn.q_proj"), &[2048], 2048, bits);
            codes(n("self_attn.k_proj"), &[512], 2048, bits);
            codes(n("self_attn.v_proj"), &[512], 2048, bits);
            codes(n("self_attn.out_proj"), &[2048], 2048, bits);
        } else {
            codes(n("conv.in_proj"), &[6144], 2048, bits);
            codes(n("conv.out_proj"), &[2048], 2048, bits);
        }
        if l < 2 {
            codes(n("feed_forward.gate_proj"), &[11776], 2048, bits);
            codes(n("feed_forward.up_proj"), &[11776], 2048, bits);
            codes(n("feed_forward.down_proj"), &[2048], 11776, bits);
        } else {
            let bank = |leg: &str| n(&format!("feed_forward.switch_mlp.{leg}"));
            codes(bank("gate_proj"), &[64, 1536], 2048, bits);
            codes(bank("up_proj"), &[64, 1536], 2048, bits);
            codes(bank("down_proj"), &[64, 2048], 1536, bits);
        }
    }
    plain("model.embedding_norm.weight".into(), &[2048], "BF16", 2);
    for l in 0..40 {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        plain(n("operator_norm.weight"), &[2048], "BF16", 2);
        plain(n("ffn_norm.weight"), &[2048], "BF16", 2);
        if l % 4 == 2 {
            plain(n("self_attn.q_layernorm.weight"), &[64], "BF16", 2);
            plain(n("self_attn.k_layernorm.weight"), &[64], "BF16", 2);
        } else {
            plain(n("conv.conv.weight"), &[2048, 3, 1], "BF16", 2);
        }
        if l >= 2 {
            plain(n("feed_forward.gate.weight"), &[64, 2048], "F32", 4);
            plain(n("feed_forward.expert_bias"), &[64], "F32", 4);
        }
    }

    tensors
}

/// Nemotron 3 Ultra's tensors.
fn nemotron() -> Vec<Held> {
    const PATTERN: &str = "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
    let mut tensors: Vec<Held> = Vec::new();
    let mut plain = |name: String, shape: &[u64], dtype, width| {
        tensors.push((name, shape.to_vec(), dtype, width));
    };
    for name in ["backbone.embeddings.weight", "lm_head.weight"] {
        plain(name.into(), &[131_072, 8192], "BF16", 2);
    }
    plain("backbone.norm_f.weight".into(), &[8192], "BF16", 2);
    for (l, kind) in PATTERN.chars().enumerate() {
        plain(
            format!("backbone.layers.{l}.norm.weight"),
            &[8192],
            "BF16",
            2,
        );
        let n = |leaf: &str| format!("backbone.layers.{l}.mixer.{leaf}");
        let coded: &[(&str, &[u64], u64)] = match kind {
            'M' => &[("in_proj", &[35_072], 8192), ("out_proj", &[8192], 16_384)],
            '*' => &[
                ("q_proj", &[8192], 8192),
                ("k_proj", &[256], 8192),
                ("v_proj", &[256], 8192),
                ("o_proj", &[8192], 8192),
            ],
            _ => &[
                ("fc1_latent_proj", &[2048], 8192),
                ("fc2_latent_proj", &[8192], 2048),
                ("shared_experts.up_proj", &[10_240], 8192),
                ("shared_experts.down_proj", &[8192], 10_240),
                ("switch_mlp.fc1", &[512, 5120], 2048),
                ("switch_mlp.fc2", &[512, 2048], 5120),
            ],
        };
        for (stem, lead, columns) in coded {
            let at = |last: u64| [lead, &[last][..]].concat();
            plain(n(&format!("{stem}.weight")), &at(columns / 8), "U32", 4);
            plain(n(&format!("{stem}.scales")), &at(columns / 32), "BF16", 2);
            plain(n(&format!("{stem}.biases")), &at(columns / 32), "BF16", 2);
        }
        match kind {
            'M' => {
                plain(n("conv1d.weight"), &[18_432, 4, 1], "BF16", 2);
                plain(n("conv1d.bias"), &[18_432], "BF16", 2);
                plain(n("norm.weight"), &[16_384], "BF16", 2);
                for leaf in ["A_log", "D", "dt_bias"] {
                    plain(n(leaf), &[256], "BF16", 2);
                }
            }
            'E' => {
                plain(n("gate.weight"), &[512, 8192], "F32", 4);
                plain(n("gate.e_score_correction_bias"), &[512], "F32", 4);
            }
            _ => {}
        }
    }
    tensors
}

/// LFM2 1.2B as Transformers holds it.
fn lfm2_dense() -> Vec<Held> {
    const HIDDEN: u64 = 2048;
    let mut tensors = Vec::new();
    let mut put = |name: String, shape: &[u64]| tensors.push((name, shape.to_vec(), "BF16", 2));
    put("model.embed_tokens.weight".into(), &[65536, HIDDEN]);
    put("model.embedding_norm.weight".into(), &[HIDDEN]);
    for l in 0..16 {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}.weight");
        put(n("operator_norm"), &[HIDDEN]);
        put(n("ffn_norm"), &[HIDDEN]);
        if [2, 5, 8, 10, 12, 14].contains(&l) {
            put(n("self_attn.q_proj"), &[HIDDEN, HIDDEN]);
            put(n("self_attn.k_proj"), &[512, HIDDEN]);
            put(n("self_attn.v_proj"), &[512, HIDDEN]);
            put(n("self_attn.out_proj"), &[HIDDEN, HIDDEN]);
            put(n("self_attn.q_layernorm"), &[64]);
            put(n("self_attn.k_layernorm"), &[64]);
        } else {
            put(n("conv.in_proj"), &[3 * HIDDEN, HIDDEN]);
            put(n("conv.conv"), &[HIDDEN, 1, 3]);
            put(n("conv.out_proj"), &[HIDDEN, HIDDEN]);
        }
        put(n("feed_forward.w1"), &[8192, HIDDEN]);
        put(n("feed_forward.w2"), &[HIDDEN, 8192]);
        put(n("feed_forward.w3"), &[8192, HIDDEN]);
    }
    tensors
}

/// `tensors` in a directory of `label`'s, beside `config`, no byte of them
/// written.
fn release(label: &str, config: &str, tensors: Vec<Held>) -> PathBuf {
    let mut header = Map::new();
    let mut at = 0;
    for (name, shape, dtype, width) in tensors {
        let end = at + shape.iter().product::<u64>() * width;
        let held = json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]});
        header.insert(name, held);
        at = end;
    }
    let mut text = Value::Object(header).to_string();
    text.push_str(&" ".repeat(text.len().next_multiple_of(8) - text.len()));
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(label);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    let path = dir.join("model.safetensors");
    let head = [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
    std::fs::write(&path, &head).unwrap();
    let file = std::fs::File::options().write(true).open(&path).unwrap();
    file.set_len(head.len() as u64 + at).unwrap();
    dir
}

/// The contract `entry` has for the release at `dir`, the one of every
/// entry that reads it: a family's at the size that does
/// (`lfm2_moe(size=24b_a2b)`).
fn served(entry: &str, dir: &Path) -> ModelContract {
    let src = checkpoint::file::snapshot::open(dir).unwrap();
    let metadata = checkpoint::file::read::parse_metadata(dir).unwrap();
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut shelf = Shelf::over(Source::dir(models));
    let programs = entries().iter().map(|stem| {
        let program = shelf.open(&format!("{stem}.poem"));
        (
            stem.as_str(),
            program.unwrap_or_else(|e| panic!("`{stem}`: {e:#}")),
        )
    });
    let found = identify_entry(programs, &src, &metadata, |_| false);
    let served = found.unwrap_or_else(|why| panic!("{why}")).served;
    assert_eq!(served.name, entry);
    served.contract(&src, Platform::Cuda).unwrap()
}

fn held(contract: &ModelContract, name: &str) -> String {
    let of = contract.tensors.iter().find(|t| t.name == name);
    format!("{:?}", of.unwrap_or_else(|| panic!("no `{name}`")).encoding)
}

const WEIGHTS: [&str; 4] = [
    "layers.0.conv.in_proj",
    "layers.0.mlp.gate",
    "layers.2.attn.q",
    "layers.2.mlp.gate_up",
];

#[test]
fn a_release_of_a_family_s_other_size_is_identified_at_that_size() {
    // LFM2 MoE opens at 8B-A1B; its 24B-A2B release is read at the size
    // that fits, with no candidate named.
    let contract = served(
        "lfm2_moe(size=24b_a2b)",
        &release("four-throughout", CONFIG, lfm2(4, 4)),
    );
    assert!(!contract.tensors.is_empty());
    // One whose every layer is dense has no routed layer to be told by.
    let contract = served(
        "lfm2_moe(size=1p2b)",
        &release("dense-throughout", "{}", lfm2_dense()),
    );
    assert!(!contract.tensors.is_empty());
}

#[test]
fn a_six_bit_table_is_held_at_bf16_beside_four_bit_layers() {
    let contract = served(
        "lfm2_moe(size=24b_a2b)",
        &release("mixed-widths", CONFIG, lfm2(6, 4)),
    );
    assert_eq!(held(&contract, "embed"), "Raw(Bf16)");
    for name in WEIGHTS {
        let held = held(&contract, name);
        assert!(held.contains("bits_per_element: 4"), "{name}: {held}");
    }
}

#[test]
fn a_release_of_six_bits_throughout_is_held_at_bf16() {
    let contract = served(
        "lfm2_moe(size=24b_a2b)",
        &release("six-throughout", CONFIG, lfm2(6, 6)),
    );
    for name in ["embed", "layers.2.mlp.gate_up"] {
        assert_eq!(held(&contract, name), "Raw(Bf16)", "{name}");
    }
    for t in contract.tensors.iter().filter(|t| t.visibility.is_public()) {
        assert!(format!("{:?}", t.encoding).starts_with("Raw("), "{t:?}");
    }
}

#[test]
fn a_bf16_table_beside_stacked_four_bit_experts_is_mlx_s_release() {
    let config = r#"{"quantization": {"group_size": 32, "bits": 4, "mode": "affine"}}"#;
    let contract = served(
        "nemotron_h(size=ultra)",
        &release("table-apart", config, nemotron()),
    );
    for name in ["embed", "head"] {
        assert_eq!(held(&contract, name), "Raw(Bf16)", "{name}");
    }
    let experts = held(&contract, "layers.1.moe.up");
    assert!(
        experts.contains("bits_per_element: 4") && experts.contains("group_size: 32"),
        "{experts}"
    );
}
