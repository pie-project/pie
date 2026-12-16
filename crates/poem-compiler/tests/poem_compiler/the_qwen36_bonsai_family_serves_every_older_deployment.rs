//! Ternary-Bonsai 27B as programs (`models/lib/qwen36_bonsai.poem`, an
//! entry a size): every older deployment of the `qwen36_bonsai` package
//! served by its size's program, gated weight by weight and imported to its
//! one dtype; its MLX pack read into the older contracts and served as
//! stored; Prism's GGUF read as the older package reads it, its rotations'
//! signs value for value; and a program that reads or turns otherwise
//! caught.

use crate::equivalence::qwen::{Bonsai, bonsai_mlx, closure};
use crate::equivalence::retired::{self, Reads};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, models};
use crate::sparse_gguf::{self, Kv};
use poem::star::{Program, Source};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 2] = [
    ("qwen36-27b-bonsai-2.5", "qwen36_27b_bonsai_2p5.poem"),
    ("qwen36-27b-bonsai-mini", "qwen36_27b_bonsai_mini.poem"),
];

const MINI_ENTRY: &str = "qwen36_27b_bonsai_mini.poem";

/// The miniature: the release's first four layers, the last an attention.
const MINI: Bonsai = Bonsai {
    layers: 4,
    vocab: 248_320,
    hidden: 5120,
    attn_every: 4,
    q_heads: 24,
    kv_heads: 4,
    head_dim: 256,
    k_heads: 16,
    v_heads: 48,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 17408,
};

#[test]
fn every_older_qwen36_bonsai_deployment_is_served_by_its_size_s_program() {
    assert_eq!(closure("qwen36_bonsai", &MOVED), (5, 5));
}

#[test]
fn an_mlx_pack_reads_into_the_older_contracts() {
    let dir = Scratch::new("bonsai-mlx");
    let src = bonsai_mlx(dir.path(), &MINI, |_| {});
    for deployment in [
        "qwen36-27b-bonsai-mini-bf16-kv-bf16",
        "qwen36-27b-bonsai-mini-u2g128-kv-bf16",
    ] {
        let alike =
            gate(deployment, MINI_ENTRY, Some(&src), None).unwrap_or_else(|why| panic!("{why}"));
        assert!(alike.contract, "{deployment}");
        gate_by_target(deployment, MINI_ENTRY, Some(&src), None)
            .unwrap_or_else(|why| panic!("by target: {why}"));
    }
    gate_as_stored(
        "qwen36-27b-bonsai-mini-bf16-kv-bf16",
        MINI_ENTRY,
        &src,
        None,
    )
    .unwrap_or_else(|why| panic!("as stored: {why}"));
}

/// Prism's GGUF metadata: Qwen 3.5's architecture, its value heads grouped,
/// and each rotation's `±1` signs over blocks of 1024.
fn prism(widths: &[u32]) -> Vec<(&'static str, Kv)> {
    let values: Vec<i32> = widths
        .iter()
        .flat_map(|&w| (0..w).map(move |i| if (i * 7 + w) % 3 == 0 { -1 } else { 1 }))
        .collect();
    vec![
        ("general.architecture", Kv::Str("qwen35".into())),
        ("prism.hadamard.gdn_v_grouped", Kv::Bool(true)),
        ("prism.hadamard.sign_mode", Kv::Str("explicit".into())),
        ("prism.hadamard.block_size", Kv::U32(1024)),
        (
            "prism.hadamard.sign_widths",
            Kv::I32s(widths.iter().map(|&w| w as i32).collect()),
        ),
        ("prism.hadamard.sign_values", Kv::I32s(values)),
    ]
}

/// What the program `entry` reads of a GGUF stating `kvs` as the
/// deployment `deployment` imports.
fn program_reads(tag: &str, entry: &str, deployment: &str, kvs: &[(&str, Kv)]) -> Vec<String> {
    let older = retired::older(deployment).unwrap_or_else(|why| panic!("{why}"));
    let program = Program::open(&Source::dir(models()), entry).unwrap();
    let mut knobs = older.knobs().unwrap_or_else(|why| panic!("{why}"));
    crate::equivalence::acts_by_group(&mut knobs, program.groups()).unwrap();
    let scratch = sparse_gguf::Scratch::new(tag);
    sparse_gguf::reads_by(&scratch.0, tag, kvs, |src| {
        program.import(src, poem::Platform::Metal, &knobs)
    })
}

/// The older package's reads of the GGUF, pinned by their count and digest,
/// are the program's.
#[test]
fn a_prism_gguf_reads_as_the_older_package_reads_it() {
    const DEPLOYMENT: &str = "qwen36-27b-bonsai-2.5-ptq1_0-kv-bf16";
    let kvs = prism(&[5120, 6144, 17408]);
    let older = retired::older(DEPLOYMENT).unwrap_or_else(|why| panic!("{why}"));
    let old = older.reads("prism-gguf", || {
        let scratch = sparse_gguf::Scratch::new("bonsai-gguf-old");
        older_reads(
            &scratch.0,
            "qwen36-27b-bonsai-2.5",
            poem::Dtype::Ptq1_0,
            &kvs,
        )
    });
    let new = program_reads(
        "bonsai-gguf-new",
        "qwen36_27b_bonsai_2p5.poem",
        DEPLOYMENT,
        &kvs,
    );
    assert!(old.count > 600, "{} reads", old.count);
    assert_eq!(old, Reads::of(&new), "the program reads the GGUF otherwise");
}

#[test]
fn a_gguf_missing_a_rotation_is_refused() {
    let kvs = prism(&[5120, 17408]);
    let refused = std::panic::catch_unwind(|| {
        program_reads(
            "bonsai-gguf-unturned",
            "qwen36_27b_bonsai_2p5.poem",
            "qwen36-27b-bonsai-2.5-ptq1_0-kv-bf16",
            &kvs,
        )
    })
    .expect_err("a GGUF without the 6144-wide signs is refused");
    let why = refused
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(why.contains("6144"), "{why}");
}

#[test]
fn a_wrong_width_in_the_checkpoint_is_caught() {
    let dir = Scratch::new("bonsai-misshapen");
    let src = bonsai_mlx(dir.path(), &MINI, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == "language_model.model.layers.1.linear_attn.in_proj_z.weight")
            .unwrap();
        held.1 = vec![4096, 5120];
    });
    let why = gate(
        "qwen36-27b-bonsai-mini-bf16-kv-bf16",
        MINI_ENTRY,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("in_proj_z"), "{why}");
}

#[test]
fn signs_stored_at_another_width_are_caught() {
    let dir = Scratch::new("bonsai-signs-width");
    let src = bonsai_mlx(dir.path(), &MINI, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0.ends_with("mlp.down_proj.signs"))
            .unwrap();
        held.1 = vec![6144];
    });
    let why = gate(
        "qwen36-27b-bonsai-mini-bf16-kv-bf16",
        MINI_ENTRY,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(MINI_ENTRY), "{why}");
}

#[test]
fn a_miniature_against_the_whole_model_is_caught() {
    let why = gate("qwen36-27b-bonsai-2.5-bf16-kv-bf16", MINI_ENTRY, None, None).unwrap_err();
    assert!(why.contains(MINI_ENTRY), "{why}");
}

/// The reads the older package's model `id` (weights `w`, one rank) asks of
/// a GGUF stating `kvs`, as `sparse_gguf::sparse_by` grows it.
fn older_reads(dir: &std::path::Path, id: &str, w: poem::Dtype, kvs: &[(&str, Kv)]) -> Vec<String> {
    let package = poem_compiler::catalog::package_of(id).expect("a package holds the model");
    let deploy = poem::star::Deploy {
        weights: vec![w.into()],
        ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
    };
    sparse_gguf::reads_by(dir, id, kvs, |src| {
        package.import(id, &deploy, src, poem::Platform::Metal)
    })
}
