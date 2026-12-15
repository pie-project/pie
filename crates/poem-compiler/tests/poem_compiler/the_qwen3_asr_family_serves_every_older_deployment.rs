//! The Qwen3-ASR family's closure: every older deployment of the
//! `qwen3_asr` package is served by the program of its size, gated weight by
//! weight, imported to its one dtype and as stored, over a checkpoint of its
//! size; and a program that differs is caught.

use crate::equivalence::audio::{Fixture, edit_tensor, edited_lanes, gate_family};
use crate::equivalence::qwen3_asr::{Qwen3Asr, qwen3_asr_checkpoint, qwen3_asr_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const D0P6B: Qwen3Asr = Qwen3Asr {
    vocab: 151_936,
    layers: 28,
    hidden: 1024,
    q_heads: 16,
    kv_heads: 8,
    head_dim: 128,
    inter: 3072,
    audio_channels: 480,
    audio_bands: 16,
    audio_width: 896,
    audio_inter: 3584,
    audio_layers: 18,
    audio_out: 1024,
};
const D1P7B: Qwen3Asr = Qwen3Asr {
    hidden: 2048,
    inter: 6144,
    audio_width: 1024,
    audio_inter: 4096,
    audio_layers: 24,
    audio_out: 2048,
    ..D0P6B
};
const D1P7B_MINI: Qwen3Asr = Qwen3Asr {
    layers: 2,
    audio_layers: 2,
    ..D1P7B
};

const MOVED: [(&str, &str, Fixture); 3] = [
    ("qwen3-asr-0.6b", "qwen3_asr_0p6b.poem", |dir| {
        qwen3_asr_checkpoint(dir, &D0P6B)
    }),
    ("qwen3-asr-1.7b", "qwen3_asr_1p7b.poem", |dir| {
        qwen3_asr_checkpoint(dir, &D1P7B)
    }),
    ("qwen3-asr-1.7b-mini", "qwen3_asr_1p7b_mini.poem", |dir| {
        qwen3_asr_checkpoint(dir, &D1P7B_MINI)
    }),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    // Two releases at bf16 and u8g64, the miniature at bf16.
    assert_eq!(gate_family("qwen3_asr", &MOVED), (5, 5, 3));
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    let why = edited_lanes(
        "qwen3-asr-1.7b-mini-bf16-kv-bf16",
        "qwen3_asr_1p7b_mini.poem",
        "audio_inter = 4096",
        "audio_inter = 3584",
    )
    .unwrap_err();
    assert!(why.contains("fc1") || why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    let dir = Scratch::new("qwen3-asr-wrong");
    let name = "thinker.model.layers.1.mlp.up_proj.weight";
    let src = qwen3_asr_checkpoint_with(dir.path(), &D1P7B_MINI, |t| {
        edit_tensor(t, name, |t| t.1 = vec![3072, 2048]);
    });
    let why = gate(
        "qwen3-asr-1.7b-mini-bf16-kv-bf16",
        "qwen3_asr_1p7b_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("qwen3-asr-stored-u8");
    let src = qwen3_asr_checkpoint(dir.path(), &D0P6B);
    let why = gate_as_stored(
        "qwen3-asr-0.6b-u8g64-kv-bf16",
        "qwen3_asr_0p6b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen3_asr_0p6b.poem"), "{why}");
}

#[test]
fn the_release_s_audio_markers_are_pinned() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen3_asr_0p6b.poem",
    )
    .unwrap();
    let (spec, paths) = &program.tokenizers()["tokenizer"];
    assert_eq!(spec.vocab, 151_705);
    assert_eq!(spec.specials["<|audio_pad|>"], 151_676);
    assert_eq!(spec.specials["<asr_text>"], 151_704);
    assert_eq!(
        paths,
        &[
            "tokenizer.json".to_string(),
            "vocab.json+merges.txt".to_string()
        ]
    );
}

/// Texts and the ids Transformers' `Qwen2Tokenizer` (4.46.3,
/// `from_pretrained` over the release's `vocab.json`, `merges.txt` and
/// `tokenizer_config.json`, `add_special_tokens = False`) spells them at;
/// both sizes ship the same three files.
const QWEN3_ASR_IDS: &[(&str, &[u32])] = &[
    (
        "Hello, world! How's it going?",
        &[9707, 11, 1879, 0, 2585, 594, 432, 2087, 30],
    ),
    (
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|>\
         <|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n",
        &[
            151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669, 151676, 151676, 151670,
            151645, 198, 151644, 77091, 198,
        ],
    ),
    (
        "language English<asr_text>The quick brown fox.",
        &[11528, 6364, 151704, 785, 3974, 13876, 38835, 13],
    ),
    (
        "数字 12345 and café  spaces\tand\nlines  ",
        &[
            82587, 220, 16, 17, 18, 19, 20, 323, 51950, 220, 12621, 52477, 198, 7969, 256,
        ],
    ),
    (
        "emoji 🌍 ok<|endoftext|>",
        &[37523, 11162, 234, 235, 5394, 151643],
    ),
];

#[test]
#[ignore = "reads the releases' tokenizers from the end-to-end suite's sources"]
fn the_release_s_pair_spells_as_its_reference() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let sources = std::path::PathBuf::from(home).join(".cache/pie-e2e/sources");
    for (release, entry) in [
        ("Qwen--Qwen3-ASR-0.6B", "qwen3_asr_0p6b.poem"),
        ("Qwen--Qwen3-ASR-1.7B", "qwen3_asr_1p7b.poem"),
    ] {
        let program = poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            entry,
        )
        .unwrap();
        let (spec, _) = &program.tokenizers()["tokenizer"];
        let dir = sources.join(release);
        let tok = tokenizer::Tokenizer::from_spec_pair(
            spec,
            &dir.join("vocab.json"),
            &dir.join("merges.txt"),
        )
        .unwrap_or_else(|e| panic!("{release}: {e:#}"));
        for (text, ids) in QWEN3_ASR_IDS {
            assert_eq!(tok.encode(text), *ids, "{release}: {text:?}");
        }
    }
}
