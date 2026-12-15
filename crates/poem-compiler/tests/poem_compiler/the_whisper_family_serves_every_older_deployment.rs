//! The Whisper family's closure: every older deployment of the `whisper`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`) and,
//! where it serves a release's bf16, as stored (`gate_as_stored`), each over
//! a checkpoint of its size; and a program that differs is caught.

use crate::equivalence::audio::{Fixture, edit_tensor, edited_lanes, gate_family};
use crate::equivalence::whisper::{Whisper, whisper_checkpoint, whisper_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_with};

const LARGE_V3_TURBO: Whisper = Whisper {
    vocab: 51866,
    d_model: 1280,
    ffn: 5120,
    enc_layers: 32,
    dec_layers: 4,
    mel_bins: 128,
};
const LARGE_V3: Whisper = Whisper {
    dec_layers: 32,
    ..LARGE_V3_TURBO
};
const SMALL: Whisper = Whisper {
    vocab: 51865,
    d_model: 768,
    ffn: 3072,
    enc_layers: 12,
    dec_layers: 12,
    mel_bins: 80,
};
const BASE: Whisper = Whisper {
    vocab: 51865,
    d_model: 512,
    ffn: 2048,
    enc_layers: 6,
    dec_layers: 6,
    mel_bins: 80,
};
const MINI: Whisper = Whisper {
    vocab: 4096,
    d_model: 256,
    ffn: 512,
    enc_layers: 2,
    dec_layers: 2,
    mel_bins: 80,
};

/// Each model id, the entry serving it and its checkpoint.
const MOVED: [(&str, &str, Fixture); 5] = [
    (
        "whisper-large-v3-turbo",
        "whisper_large_v3_turbo.poem",
        |dir| whisper_checkpoint(dir, &LARGE_V3_TURBO),
    ),
    ("whisper-large-v3", "whisper_large_v3.poem", |dir| {
        whisper_checkpoint(dir, &LARGE_V3)
    }),
    ("whisper-small", "whisper_small.poem", |dir| {
        whisper_checkpoint(dir, &SMALL)
    }),
    ("whisper-base", "whisper_base.poem", |dir| {
        whisper_checkpoint(dir, &BASE)
    }),
    ("whisper-mini", "whisper_mini.poem", |dir| {
        whisper_checkpoint(dir, &MINI)
    }),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    // Four releases at bf16 and u8g64, and the miniature at bf16.
    assert_eq!(gate_family("whisper", &MOVED), (9, 9, 5));
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    // Whisper small's MLP stated at the base's width.
    let why = edited_lanes(
        "whisper-small-bf16-kv-bf16",
        "whisper_small.poem",
        "ffn = 3072",
        "ffn = 2048",
    )
    .unwrap_err();
    assert!(why.contains("fc1"), "{why}");
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    let dir = Scratch::new("whisper-wrong");
    let src = whisper_checkpoint_with(dir.path(), &SMALL, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "model.encoder.layers.3.fc1.weight" {
                t.1 = vec![2048, 768];
            }
        }
    });
    let why = gate(
        "whisper-small-bf16-kv-bf16",
        "whisper_small.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("model.encoder.layers.3.fc1.weight"), "{why}");
}

#[test]
fn a_program_against_another_size_is_caught() {
    let why = gate(
        "whisper-small-bf16-kv-bf16",
        "whisper_base.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(
        why.contains("whisper_base.poem") && why.contains("differs"),
        "{why}"
    );
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("whisper-stored-u8");
    let src = whisper_checkpoint(dir.path(), &BASE);
    let why = gate_as_stored(
        "whisper-base-u8g64-kv-bf16",
        "whisper_base.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("whisper_base.poem"), "{why}");
}

#[test]
fn a_projection_stored_at_another_dtype_is_caught_as_stored() {
    let dir = Scratch::new("whisper-two-dtypes");
    let src = whisper_checkpoint_with(dir.path(), &BASE, |t| {
        edit_tensor(t, "model.encoder.layers.0.self_attn.q_proj.weight", |t| {
            t.2 = "F32";
        });
    });
    let why =
        gate_as_stored("whisper-base-bf16-kv-bf16", "whisper_base.poem", &src, None).unwrap_err();
    assert!(why.contains("q_proj") || why.contains(".q"), "{why}");
}

#[test]
fn a_kv_dtype_other_than_the_deployment_s_is_caught() {
    let why = gate_with(
        "whisper-base-bf16-kv-bf16",
        "whisper_base.poem",
        None,
        None,
        |k| k.kv = Some(poem::Dtype::E4m3),
    )
    .unwrap_err();
    assert!(why.contains("whisper_base.poem"), "{why}");
}

#[test]
fn a_release_s_tokenizer_specials_are_pinned() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "whisper_large_v3.poem",
    )
    .unwrap();
    let (spec, paths) = &program.tokenizers()["tokenizer"];
    assert_eq!(spec.vocab, 51866);
    assert_eq!(spec.specials["<|startoftranscript|>"], 50258);
    assert_eq!(paths, &["tokenizer.json".to_string()]);
    let mini = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "whisper_mini.poem",
    )
    .unwrap();
    assert!(mini.tokenizers().is_empty());
}
