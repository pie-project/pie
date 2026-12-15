//! The Wav2Vec2 family's closure: every older deployment of the `wav2vec2`
//! package is served by the program of its size, gated weight by weight,
//! imported to its one dtype and as stored, over a checkpoint of its size;
//! and a program that differs is caught.

use crate::equivalence::audio::{Fixture, edit_tensor, edited_lanes, gate_family};
use crate::equivalence::wav2vec2::{Wav2Vec2, wav2vec2_checkpoint, wav2vec2_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const KERNELS: &[u64] = &[10, 3, 3, 3, 3, 2, 2];
const DIMS: &[u64] = &[512; 7];

const BASE_960H: Wav2Vec2 = Wav2Vec2 {
    prefix: "wav2vec2.",
    layers: 12,
    vocab: 32,
    hidden: 768,
    heads: 12,
    ffn: 3072,
    conv_dims: DIMS,
    conv_kernels: KERNELS,
    conv_bias: false,
    layer_norm: false,
    conv_pos_kernel: 128,
    conv_pos_groups: 16,
    rel_buckets: 0,
    ctc_head: true,
};
const LARGE_XLSR_53: Wav2Vec2 = Wav2Vec2 {
    layers: 24,
    hidden: 1024,
    heads: 16,
    ffn: 4096,
    conv_bias: true,
    layer_norm: true,
    ctc_head: false,
    ..BASE_960H
};
const WAVLM_LARGE: Wav2Vec2 = Wav2Vec2 {
    prefix: "wavlm.",
    conv_bias: false,
    rel_buckets: 320,
    ..LARGE_XLSR_53
};
const MINI: Wav2Vec2 = Wav2Vec2 {
    layers: 2,
    hidden: 256,
    heads: 4,
    ffn: 512,
    conv_dims: &[64; 3],
    conv_kernels: &[10, 3, 2],
    conv_pos_kernel: 16,
    conv_pos_groups: 4,
    ..BASE_960H
};

const MOVED: [(&str, &str, Fixture); 4] = [
    ("wav2vec2-base-960h", "wav2vec2_base_960h.poem", |dir| {
        wav2vec2_checkpoint(dir, &BASE_960H)
    }),
    (
        "wav2vec2-large-xlsr-53",
        "wav2vec2_large_xlsr_53.poem",
        |dir| wav2vec2_checkpoint(dir, &LARGE_XLSR_53),
    ),
    ("wavlm-large", "wavlm_large.poem", |dir| {
        wav2vec2_checkpoint(dir, &WAVLM_LARGE)
    }),
    ("wav2vec2-mini", "wav2vec2_mini.poem", |dir| {
        wav2vec2_checkpoint(dir, &MINI)
    }),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    // Three releases at bf16 and u8g64, the miniature at bf16.
    assert_eq!(gate_family("wav2vec2", &MOVED), (7, 7, 4));
}

#[test]
fn the_position_kernel_is_read_under_each_name_a_release_gives_it() {
    // An older release's weight norm: `weight_g` and `weight_v`.
    let pos = "wav2vec2.encoder.pos_conv_embed.conv.";
    let dir = Scratch::new("wav2vec2-weight-v");
    let src = wav2vec2_checkpoint_with(dir.path(), &BASE_960H, |t| {
        edit_tensor(t, &format!("{pos}parametrizations.weight.original1"), |t| {
            t.0 = format!("{pos}weight_v");
        });
        edit_tensor(t, &format!("{pos}parametrizations.weight.original0"), |t| {
            t.0 = format!("{pos}weight_g");
        });
    });
    let deployment = "wav2vec2-base-960h-bf16-kv-bf16";
    gate(deployment, "wav2vec2_base_960h.poem", Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    gate_as_stored(deployment, "wav2vec2_base_960h.poem", &src, None)
        .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    let why = edited_lanes(
        "wav2vec2-mini-bf16-kv-bf16",
        "wav2vec2_mini.poem",
        "ffn = 512",
        "ffn = 1024",
    )
    .unwrap_err();
    assert!(why.contains("fc1") || why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    let dir = Scratch::new("wav2vec2-wrong");
    let name = "wav2vec2.encoder.layers.1.feed_forward.output_dense.weight";
    let src = wav2vec2_checkpoint_with(dir.path(), &MINI, |t| {
        edit_tensor(t, name, |t| t.1 = vec![256, 256]);
    });
    let why = gate(
        "wav2vec2-mini-bf16-kv-bf16",
        "wav2vec2_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn a_checkpoint_without_the_ctc_head_a_size_has_is_not_recognized() {
    let dir = Scratch::new("wav2vec2-no-head");
    let src = wav2vec2_checkpoint_with(dir.path(), &BASE_960H, |t| {
        t.retain(|t| !t.0.starts_with("lm_head."));
    });
    let why = gate(
        "wav2vec2-base-960h-bf16-kv-bf16",
        "wav2vec2_base_960h.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("import"), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("wavlm-stored-u8");
    let src = wav2vec2_checkpoint(dir.path(), &WAVLM_LARGE);
    let why =
        gate_as_stored("wavlm-large-u8g64-kv-bf16", "wavlm_large.poem", &src, None).unwrap_err();
    assert!(why.contains("wavlm_large.poem"), "{why}");
}
