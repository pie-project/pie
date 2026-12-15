//! The Wav2Vec2 family's closure: every older deployment of the `wav2vec2`
//! package is served by the program of its size, gated weight by weight,
//! imported to its one dtype and as stored, over a checkpoint of its size;
//! and a program that differs is caught.

use crate::equivalence::audio::{
    Divergence, Fixture, edit_tensor, edited_lanes, gate_family_diverging,
};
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

/// The older package read a weight-normed position kernel's direction `v`
/// as the kernel and dropped its magnitude `g`; the program reads
/// `g * v / ‖v‖`, as torch's `weight_norm` computes it. Every fixture is
/// weight-normed, as the releases are, so every size diverges where the
/// checkpoint is read; the lanes are alike.
const WEIGHT_NORM: &str = "the older package drops the position kernel's weight-norm magnitude";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let diverging = [
        "wav2vec2-base-960h",
        "wav2vec2-large-xlsr-53",
        "wavlm-large",
        "wav2vec2-mini",
    ]
    .map(|model| Divergence {
        model,
        why: WEIGHT_NORM,
        shows: "reads the checkpoint otherwise",
    });
    // Three releases at bf16 and u8g64, the miniature at bf16.
    assert_eq!(
        gate_family_diverging("wav2vec2", &MOVED, &diverging),
        (0, 0, 0, 7)
    );
}

#[test]
fn a_release_storing_the_kernel_whole_is_read_as_its_older_deployment_reads_it() {
    let pos = "wav2vec2.encoder.pos_conv_embed.conv.";
    let dir = Scratch::new("wav2vec2-whole-kernel");
    let src = wav2vec2_checkpoint_with(dir.path(), &BASE_960H, |t| {
        edit_tensor(t, &format!("{pos}parametrizations.weight.original1"), |t| {
            t.0 = format!("{pos}weight");
        });
        t.retain(|t| !t.0.ends_with("parametrizations.weight.original0"));
    });
    let deployment = "wav2vec2-base-960h-bf16-kv-bf16";
    gate(deployment, "wav2vec2_base_960h.poem", Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    gate_as_stored(deployment, "wav2vec2_base_960h.poem", &src, None)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The checkpoint's tensors the program `entry` reads at the deployment
/// `deployment`'s knobs.
fn read_by(deployment: &str, entry: &str, src: &ztensor::Source) -> Vec<String> {
    let d = poem_compiler::catalog::deployment(deployment).expect("a deployment");
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap();
    let contract = program
        .import(
            src,
            poem::Platform::Cuda,
            &crate::equivalence::knobs(d).unwrap(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    let mut read: Vec<String> = contract
        .tensors
        .iter()
        .flat_map(|t| t.expr.sources().into_iter().map(str::to_string))
        .collect();
    read.sort();
    read.dedup();
    read
}

#[test]
fn the_position_kernel_is_read_with_its_magnitude_under_each_name_a_release_gives_it() {
    let pos = "wav2vec2.encoder.pos_conv_embed.conv.";
    let (v, g) = (
        format!("{pos}parametrizations.weight.original1"),
        format!("{pos}parametrizations.weight.original0"),
    );
    let dir = Scratch::new("wav2vec2-original");
    let src = wav2vec2_checkpoint(dir.path(), &BASE_960H);
    let read = read_by(
        "wav2vec2-base-960h-bf16-kv-bf16",
        "wav2vec2_base_960h.poem",
        &src,
    );
    assert!(read.contains(&v) && read.contains(&g), "{read:?}");

    // An older release's weight norm: `weight_g` and `weight_v`.
    let dir = Scratch::new("wav2vec2-weight-v");
    let src = wav2vec2_checkpoint_with(dir.path(), &BASE_960H, |t| {
        edit_tensor(t, &v, |t| t.0 = format!("{pos}weight_v"));
        edit_tensor(t, &g, |t| t.0 = format!("{pos}weight_g"));
    });
    let read = read_by(
        "wav2vec2-base-960h-bf16-kv-bf16",
        "wav2vec2_base_960h.poem",
        &src,
    );
    assert!(
        read.contains(&format!("{pos}weight_v")) && read.contains(&format!("{pos}weight_g")),
        "{read:?}"
    );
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

/// wav2vec2-base-960h's position kernel as the program loads it, against
/// torch's `_weight_norm(v, g, dim = 2)` over the release's own `weight_v`
/// and `weight_g`. `PIE_WAV2VEC2_POS_CONV` names a directory holding the
/// release's `weight_v` (`v.f32`, [768, 48, 128]) and `weight_g` (`g.f32`,
/// [1, 1, 128]) as little-endian f32, and torch's kernel (`w_ref.f32`).
#[test]
#[ignore = "reads the release's position kernel and torch's weight norm of it from PIE_WAV2VEC2_POS_CONV"]
fn the_position_kernel_loads_as_torch_s_weight_norm_of_the_release() {
    use std::io::{Seek, SeekFrom, Write};
    let refs = std::path::PathBuf::from(
        std::env::var("PIE_WAV2VEC2_POS_CONV").expect("PIE_WAV2VEC2_POS_CONV names the tensors"),
    );
    let f32s = |name: &str| -> Vec<f32> {
        std::fs::read(refs.join(name))
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect()
    };
    let (v, g, want) = (f32s("v.f32"), f32s("g.f32"), f32s("w_ref.f32"));
    let pos = "wav2vec2.encoder.pos_conv_embed.conv.";
    let (v_name, g_name) = (format!("{pos}weight_v"), format!("{pos}weight_g"));

    // The release's sizes, every tensor a hole but the kernel's two, which
    // hold the release's f32 bytes.
    let dir = Scratch::new("wav2vec2-real-pos-conv");
    let src = wav2vec2_checkpoint_with(dir.path(), &BASE_960H, |t| {
        edit_tensor(t, &format!("{pos}parametrizations.weight.original1"), |t| {
            (t.0, t.2) = (v_name.clone(), "F32");
        });
        edit_tensor(t, &format!("{pos}parametrizations.weight.original0"), |t| {
            (t.0, t.2) = (g_name.clone(), "F32");
        });
    });
    let file = dir.path().join("model.safetensors");
    let bytes = std::fs::read(&file).unwrap();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
    let mut out = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
    for (name, values) in [(&v_name, &v), (&g_name, &g)] {
        let at = header[name.as_str()]["data_offsets"][0].as_u64().unwrap();
        out.seek(SeekFrom::Start(8 + len as u64 + at)).unwrap();
        for value in values.iter() {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    drop(out);

    let deployment = "wav2vec2-base-960h-bf16-kv-bf16";
    let d = poem_compiler::catalog::deployment(deployment).unwrap();
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "wav2vec2_base_960h.poem",
    )
    .unwrap();
    let contract = program
        .import(
            &src,
            poem::Platform::Cuda,
            &crate::equivalence::knobs(d).unwrap(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    let held = checkpoint::file::zt::describe(&src).unwrap();
    let plan = checkpoint::plan::build::build(
        &held,
        &contract,
        checkpoint::plan::StorageTarget::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let storage = checkpoint::executor::Execution::new(&plan, dir.path())
        .run()
        .unwrap_or_else(|e| panic!("{e}"));

    // Each group's kernel [96, 48 * 128] is rows `i * 96..` of the
    // [768, 48, 128] kernel, its dtype the deployment's bf16.
    let (groups, g_ch, inner) = (16, 48, 48 * 128);
    let mut worst = 0f32;
    for i in 0..groups {
        let name = format!("frontend.pos_conv.convs.{i}.w");
        let got = storage.tensors.get(&name).unwrap_or_else(|| {
            let mut names: Vec<_> = storage
                .tensors
                .keys()
                .filter(|n| n.contains("pos"))
                .collect();
            names.sort();
            panic!("no `{name}`; the position kernel's: {names:?}")
        });
        let got: Vec<f32> = got
            .as_chunks::<2>()
            .0
            .iter()
            .map(|h| f32::from_bits(u32::from(u16::from_le_bytes(*h)) << 16))
            .collect();
        assert_eq!(got.len(), g_ch * inner, "{name}");
        for (at, &x) in got.iter().enumerate() {
            let w = want[i * g_ch * inner + at];
            // bf16 holds 8 bits of mantissa: within half an ulp of torch's.
            let err = (x - w).abs() / w.abs().max(1e-6);
            worst = worst.max(if w.abs() < 1e-6 { 0.0 } else { err });
            assert!(
                (x - w).abs() <= w.abs() * 2f32.powi(-8) + 1e-7,
                "{name}[{at}]: {x} not torch's {w}"
            );
        }
    }
    eprintln!("the worst relative error over the kernel: {worst:e}");
}
