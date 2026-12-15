//! The FastConformer families' closures (Parakeet, Nemotron ASR, Cohere
//! Transcribe): every older deployment of each package is served by the
//! program of its size, gated weight by weight, imported to its one dtype
//! and as stored, over a checkpoint of its size (Parakeet's in both the
//! layouts it reads); and a program that differs is caught.

use crate::equivalence::audio::{
    Divergence, Fixture, edit_tensor, edited_against_itself, edited_lanes, gate_family,
    gate_family_diverging,
};
use crate::equivalence::conformer::{
    Conformer, Layout, conformer_checkpoint, conformer_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const PARAKEET: Conformer = Conformer {
    vocab: 8193,
    enc_dim: 1024,
    enc_ffn: 4096,
    enc_layers: 24,
    conv_ch: 256,
    sub_bands: 16,
    dec_dim: 640,
    dec_layers: 2,
    durations: 5,
    dec_ffn: 0,
    max_pos: 0,
    prompts: 0,
    prompt_ffn: 0,
};
const PARAKEET_MINI: Conformer = Conformer {
    vocab: 4096,
    enc_dim: 256,
    enc_ffn: 512,
    enc_layers: 2,
    conv_ch: 64,
    sub_bands: 16,
    dec_dim: 256,
    dec_layers: 2,
    durations: 5,
    dec_ffn: 0,
    max_pos: 0,
    prompts: 0,
    prompt_ffn: 0,
};
const NEMOTRON: Conformer = Conformer {
    vocab: 13088,
    sub_bands: 17,
    durations: 0,
    prompts: 128,
    prompt_ffn: 2048,
    ..PARAKEET
};
const NEMOTRON_MINI: Conformer = Conformer {
    durations: 0,
    prompts: 16,
    prompt_ffn: 128,
    ..PARAKEET_MINI
};
const COHERE: Conformer = Conformer {
    vocab: 16384,
    enc_dim: 1280,
    enc_ffn: 5120,
    enc_layers: 48,
    conv_ch: 256,
    sub_bands: 16,
    dec_dim: 1024,
    dec_layers: 8,
    durations: 0,
    dec_ffn: 4096,
    max_pos: 1024,
    prompts: 0,
    prompt_ffn: 0,
};
const COHERE_MINI: Conformer = Conformer {
    vocab: 4096,
    enc_dim: 256,
    enc_ffn: 512,
    enc_layers: 2,
    conv_ch: 64,
    sub_bands: 16,
    dec_dim: 256,
    dec_layers: 2,
    durations: 0,
    dec_ffn: 512,
    max_pos: 1024,
    prompts: 0,
    prompt_ffn: 0,
};

#[test]
fn every_older_parakeet_deployment_is_served_by_its_size_s_program() {
    let moved: [(&str, &str, Fixture); 2] = [
        ("parakeet-tdt-0.6b-v3", "parakeet_tdt_0p6b_v3.poem", |dir| {
            conformer_checkpoint(dir, &PARAKEET, Layout::ParakeetHf)
        }),
        ("parakeet-mini", "parakeet_mini.poem", |dir| {
            conformer_checkpoint(dir, &PARAKEET_MINI, Layout::ParakeetHf)
        }),
    ];
    assert_eq!(gate_family("parakeet", &moved), (3, 3, 2));
    // mlx-community's repack, read in its own layout.
    let moved: [(&str, &str, Fixture); 2] = [
        ("parakeet-tdt-0.6b-v3", "parakeet_tdt_0p6b_v3.poem", |dir| {
            conformer_checkpoint(dir, &PARAKEET, Layout::ParakeetMlx)
        }),
        ("parakeet-mini", "parakeet_mini.poem", |dir| {
            conformer_checkpoint(dir, &PARAKEET_MINI, Layout::ParakeetMlx)
        }),
    ];
    assert_eq!(gate_family("parakeet", &moved), (3, 3, 2));
}

#[test]
fn every_older_nemotron_asr_deployment_is_served_by_its_size_s_program() {
    let moved: [(&str, &str, Fixture); 2] = [
        ("nemotron35-asr-0.6b", "nemotron35_asr_0p6b.poem", |dir| {
            conformer_checkpoint(dir, &NEMOTRON, Layout::Nemotron)
        }),
        ("nemotron35-asr-mini", "nemotron35_asr_mini.poem", |dir| {
            conformer_checkpoint(dir, &NEMOTRON_MINI, Layout::Nemotron)
        }),
    ];
    // The older package reads no language prompt; the release projects each
    // encoder row through `prompt_projector` (Transformers'
    // `Nemotron3_5AsrPromptProjector`), and the program does.
    let why = "the older package lacks the release's prompt projector";
    let diverging = [
        Divergence {
            model: "nemotron35-asr-0.6b",
            why,
            shows: "prompt",
        },
        Divergence {
            model: "nemotron35-asr-mini",
            why,
            shows: "prompt",
        },
    ];
    assert_eq!(
        gate_family_diverging("nemotron_asr", &moved, &diverging),
        (0, 0, 0, 3)
    );
}

#[test]
fn every_older_cohere_transcribe_deployment_is_served_by_its_size_s_program() {
    let moved: [(&str, &str, Fixture); 2] = [
        (
            "cohere-transcribe-03-2026",
            "cohere_transcribe_03_2026.poem",
            |dir| conformer_checkpoint(dir, &COHERE, Layout::Cohere),
        ),
        (
            "cohere-transcribe-mini",
            "cohere_transcribe_mini.poem",
            |dir| conformer_checkpoint(dir, &COHERE_MINI, Layout::Cohere),
        ),
    ];
    assert_eq!(gate_family("cohere_transcribe", &moved), (3, 3, 2));
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    for (deployment, entry, from, to) in [
        (
            "parakeet-mini-bf16-kv-bf16",
            "parakeet_mini.poem",
            "enc_ffn = 512",
            "enc_ffn = 1024",
        ),
        (
            "cohere-transcribe-mini-bf16-kv-bf16",
            "cohere_transcribe_mini.poem",
            "dec_ffn = 512",
            "dec_ffn = 256",
        ),
    ] {
        let why = edited_lanes(deployment, entry, from, to).unwrap_err();
        assert!(
            why.contains("differs") || why.contains("linear"),
            "{entry}: {why}"
        );
    }
    // Nemotron's program diverges from its older package (the prompt
    // projector), so an edit of it is caught against the program itself.
    for (from, to) in [
        ("dec_dim = 256", "dec_dim = 128"),
        ("prompt_ffn = 128", "prompt_ffn = 64"),
    ] {
        let why = edited_against_itself(
            "nemotron35-asr-mini-bf16-kv-bf16",
            "nemotron35_asr_mini.poem",
            from,
            to,
        )
        .unwrap_err();
        assert!(
            why.contains("differs") || why.contains("linear"),
            "{from}: {why}"
        );
    }
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    let dir = Scratch::new("parakeet-wrong");
    let name = "encoder.layers.1.feed_forward2.linear1.weight";
    let src = conformer_checkpoint_with(dir.path(), &PARAKEET_MINI, Layout::ParakeetHf, |t| {
        edit_tensor(t, name, |t| t.1 = vec![256, 256]);
    });
    let why = gate(
        "parakeet-mini-bf16-kv-bf16",
        "parakeet_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("parakeet-stored-u8");
    let src = conformer_checkpoint(dir.path(), &PARAKEET, Layout::ParakeetHf);
    let why = gate_as_stored(
        "parakeet-tdt-0.6b-v3-u8g64-kv-bf16",
        "parakeet_tdt_0p6b_v3.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("parakeet_tdt_0p6b_v3.poem"), "{why}");
    // Imported to it as a target, it serves as the deployment does.
    gate_by_target(
        "parakeet-tdt-0.6b-v3-u8g64-kv-bf16",
        "parakeet_tdt_0p6b_v3.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_checkpoint_missing_a_weight_is_refused() {
    let dir = Scratch::new("cohere-missing");
    let src = conformer_checkpoint_with(dir.path(), &COHERE_MINI, Layout::Cohere, |t| {
        t.retain(|t| t.0 != "encoder.layers.0.conv.batch_norm.running_var");
    });
    let why = gate(
        "cohere-transcribe-mini-bf16-kv-bf16",
        "cohere_transcribe_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("running_var"), "{why}");
}
