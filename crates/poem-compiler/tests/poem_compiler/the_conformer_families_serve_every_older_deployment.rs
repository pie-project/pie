//! The FastConformer families' closures (Parakeet, Nemotron ASR, Cohere
//! Transcribe): every older deployment of each package differs from the
//! program of its size by the relative-position attention its release states
//! and the package lacks, and the program serves a checkpoint of its size
//! (Parakeet's in both the layouts it reads) at that deployment's precisions;
//! and a program or a checkpoint that differs is caught.

use crate::equivalence::Scratch;
use crate::equivalence::audio::{
    Divergence, Fixture, edit_tensor, edited_against_itself, gate_family_diverging, serves_alone,
};
use crate::equivalence::conformer::{
    Conformer, Layout, conformer_checkpoint, conformer_checkpoint_with,
};

const PARAKEET: Conformer = Conformer {
    vocab: 8193,
    enc_dim: 1024,
    heads: 8,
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
    heads: 4,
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
    sub_bands: 17,
    durations: 0,
    prompts: 16,
    prompt_ffn: 128,
    ..PARAKEET_MINI
};
const COHERE: Conformer = Conformer {
    vocab: 16384,
    enc_dim: 1280,
    heads: 8,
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
    heads: 4,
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

/// Why no conformer program is its older package's: the package's attention
/// reads no positions, where each release states a relative-position one
/// (`bias_u`, `bias_v` and a projection of the sinusoids, read by neither).
/// With those weights zero the encoder's rows are the older deployment's, and
/// with them drawn transformers' (backend-cpu's
/// `conformer_encoders_answer_transformers`). The package also slides the
/// subsampler's kernels transposed (frames for bands), and Nemotron's pads
/// its causal convolutions on neither side of a clip's rows and its
/// subsampler for 16 bands where the release's has 17.
const POSITIONS: &str = "the older package lacks the release's relative-position attention";

/// Each of `moved`'s older deployments differing from its program by its
/// attention, the program served alone over its checkpoint; how many.
fn diverges_by_positions(package: &str, moved: &[(&str, &str, Fixture)]) -> usize {
    let diverging: Vec<Divergence> = (moved.iter())
        .map(|(model, entry, _)| Divergence {
            model,
            why: POSITIONS,
            // Where the lanes first differ: the Nemotron miniature's
            // subsampler, 17 bands for the package's 16, comes before.
            shows: match *entry {
                "nemotron35_asr_mini.poem" => "conv.out.w",
                _ => "rel_k",
            },
        })
        .collect();
    let (weighed, targeted, stored, diverged) = gate_family_diverging(package, moved, &diverging);
    assert_eq!((weighed, targeted, stored), (0, 0, 0));
    diverged
}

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
    assert_eq!(diverges_by_positions("parakeet", &moved), 3);
    // mlx-community's repack, read in its own layout.
    let moved: [(&str, &str, Fixture); 2] = [
        ("parakeet-tdt-0.6b-v3", "parakeet_tdt_0p6b_v3.poem", |dir| {
            conformer_checkpoint(dir, &PARAKEET, Layout::ParakeetMlx)
        }),
        ("parakeet-mini", "parakeet_mini.poem", |dir| {
            conformer_checkpoint(dir, &PARAKEET_MINI, Layout::ParakeetMlx)
        }),
    ];
    assert_eq!(diverges_by_positions("parakeet", &moved), 3);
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
    // It lacks the release's language prompt (`prompt_projector`) besides.
    assert_eq!(diverges_by_positions("nemotron_asr", &moved), 3);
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
    assert_eq!(diverges_by_positions("cohere_transcribe", &moved), 3);
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    // Each program diverges from its older package, so an edit of it is
    // caught against the program itself.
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
        (
            "nemotron35-asr-mini-bf16-kv-bf16",
            "nemotron35_asr_mini.poem",
            "dec_dim = 256",
            "dec_dim = 128",
        ),
        (
            "nemotron35-asr-mini-bf16-kv-bf16",
            "nemotron35_asr_mini.poem",
            "prompt_ffn = 128",
            "prompt_ffn = 64",
        ),
        (
            "nemotron35-asr-mini-bf16-kv-bf16",
            "nemotron35_asr_mini.poem",
            "left_chunks = 14",
            "left_chunks = 15",
        ),
    ] {
        edited_against_itself(deployment, entry, from, from)
            .unwrap_or_else(|e| panic!("{entry} is not itself: {e}"));
        let why = edited_against_itself(deployment, entry, from, to).unwrap_err();
        assert!(
            why.contains("differ") || why.contains("linear"),
            "{entry}, {to}: {why}"
        );
    }
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    for name in [
        "encoder.layers.1.feed_forward2.linear1.weight",
        "encoder.layers.1.self_attn.relative_k_proj.weight",
    ] {
        let dir = Scratch::new("parakeet-wrong");
        let src = conformer_checkpoint_with(dir.path(), &PARAKEET_MINI, Layout::ParakeetHf, |t| {
            edit_tensor(t, name, |t| t.1 = vec![256, 128]);
        });
        let why = serves_alone(
            "parakeet-mini-bf16-kv-bf16",
            "parakeet_mini.poem",
            &src,
            false,
        )
        .unwrap_err();
        assert!(why.contains(name), "{why}");
    }
}

#[test]
fn a_bf16_release_imports_to_a_quantized_target() {
    let dir = Scratch::new("parakeet-stored-u8");
    let src = conformer_checkpoint(dir.path(), &PARAKEET, Layout::ParakeetHf);
    serves_alone(
        "parakeet-tdt-0.6b-v3-u8g64-kv-bf16",
        "parakeet_tdt_0p6b_v3.poem",
        &src,
        true,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_checkpoint_missing_a_weight_is_refused() {
    for name in [
        "encoder.layers.0.conv.batch_norm.running_var",
        "encoder.layers.0.self_attn.pos_bias_u",
    ] {
        let dir = Scratch::new("cohere-missing");
        let src = conformer_checkpoint_with(dir.path(), &COHERE_MINI, Layout::Cohere, |t| {
            t.retain(|t| t.0 != name);
        });
        let why = serves_alone(
            "cohere-transcribe-mini-bf16-kv-bf16",
            "cohere_transcribe_mini.poem",
            &src,
            false,
        )
        .unwrap_err();
        assert!(why.contains(name), "{why}");
    }
}

/// A release slides its subsampler's kernels over frames by bands; a clip's
/// grid is bands by frames, so each 3x3 kernel is read transposed.
#[test]
fn the_subsampler_s_kernels_are_read_bands_first() {
    for (entry, size, layout, leaf) in [
        (
            "parakeet_mini.poem",
            &PARAKEET_MINI,
            Layout::ParakeetHf,
            "conv.dw0.w",
        ),
        (
            "parakeet_mini.poem",
            &PARAKEET_MINI,
            Layout::ParakeetMlx,
            "conv.dw0.w",
        ),
        (
            "nemotron35_asr_mini.poem",
            &NEMOTRON_MINI,
            Layout::Nemotron,
            "conv.dw0.w",
        ),
        (
            "cohere_transcribe_mini.poem",
            &COHERE_MINI,
            Layout::Cohere,
            "conv.conv2.w",
        ),
    ] {
        let dir = Scratch::new("conformer-kernels");
        let src = conformer_checkpoint(dir.path(), size, layout);
        let contract = poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            entry,
        )
        .unwrap()
        .import(&src, poem::Platform::Cuda, &poem::star::Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e}"));
        let read = (contract.tensors.iter())
            .find(|t| t.name == leaf)
            .unwrap_or_else(|| panic!("{entry}: no `{leaf}`"));
        let read = format!("{:?}", read.expr).replace(char::is_whitespace, "");
        // The first two kernels' taps, frames by bands turned bands by frames.
        assert!(
            read.contains("[0,3,6,1,4,7,2,5,8,9,12,15,10,13,16,11,14,17,"),
            "{entry}: {}",
            &read[..read.len().min(400)]
        );
    }
}
