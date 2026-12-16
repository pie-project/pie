//! Qwen 4 & Qwen 3.8 Flash Next as programs (`models/lib/qwen4.poem`, an
//! entry a size): every older deployment of the `qwen4` package served by
//! its size's program, with and without its tower and MTP head, gated weight
//! by weight and, a deployment of one dtype, imported to it; and a program
//! that serves otherwise caught.

use crate::equivalence::quant::{block_fp8, nvfp4, one_by_one, spelled_as};
use crate::equivalence::qwen::{Qwen4, closure_with, qwen4_hf};
use crate::equivalence::{
    Held, Scratch, added_tokens, gate, gate_as_stored, gate_by_target, gate_with,
    imports_as_stored, program, retired, serves_release,
};
use poem::star::precision_of;

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 4] = [
    ("qwen38-flash-next", "qwen38_flash_next.poem"),
    ("qwen38-flash-next-mini", "qwen38_flash_next_mini.poem"),
    ("qwen4-35b-a3b", "qwen4_35b_a3b.poem"),
    ("qwen4-35b-a3b-mini", "qwen4_35b_a3b_mini.poem"),
];

const MINI_ENTRY: &str = "qwen4_35b_a3b_mini.poem";

/// Qwen 4 35B-A3B's miniature: four layers, sixteen experts, a two-block
/// tower.
const MINI: Qwen4 = Qwen4 {
    layers: 4,
    vocab: 248_320,
    hidden: 2048,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    k_heads: 16,
    v_heads: 32,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    streams: 4,
    lowrank: 256,
    experts: 16,
    inter: 512,
    shared_inter: 512,
    ple_layer: 1,
    ple_heads_per_ngram: 8,
    ple_ngram: 3,
    ple_base_vocab: 1_250_000,
    ple_divisible_by: 512,
    ple_split_parts: 8,
    ple_conv_kernel: 4,
    index_heads: 4,
    index_head_dim: 128,
    vision_depth: 2,
    vision_hidden: 1152,
    vision_inter: 4304,
};

#[test]
fn a_release_reads_into_the_older_contracts() {
    let dir = Scratch::new("qwen4-hf");
    let text = qwen4_hf(dir.path(), &MINI, false, false, |_| {});
    let ids = added_tokens("qwen35_added_tokens");
    let dir = Scratch::new("qwen4-hf-whole");
    let whole = qwen4_hf(dir.path(), &MINI, true, true, |_| {});
    for (deployment, src) in [
        ("qwen4-35b-a3b-mini-bf16-kv-bf16", &text),
        ("qwen4-35b-a3b-mini-bf16-kv-bf16", &whole),
        ("qwen4-35b-a3b-mini-vision-mtp-bf16-kv-bf16", &whole),
        ("qwen4-35b-a3b-mini-u4g64-kv-bf16", &text),
    ] {
        let alike = gate(deployment, MINI_ENTRY, Some(src), Some(&ids))
            .unwrap_or_else(|why| panic!("{why}"));
        assert!(alike.contract, "{deployment}");
        gate_by_target(deployment, MINI_ENTRY, Some(src), Some(&ids))
            .unwrap_or_else(|why| panic!("by target: {why}"));
    }
    for (deployment, src) in [
        ("qwen4-35b-a3b-mini-bf16-kv-bf16", &text),
        ("qwen4-35b-a3b-mini-vision-mtp-bf16-kv-bf16", &whole),
    ] {
        gate_as_stored(deployment, MINI_ENTRY, src, Some(&ids))
            .unwrap_or_else(|why| panic!("as stored: {why}"));
    }
}

#[test]
fn a_release_without_its_tower_or_head_is_caught() {
    // A text-only checkpoint: the older deployment serving the parts does
    // not import it, and the program serves it without them.
    let dir = Scratch::new("qwen4-hf-text");
    let text = qwen4_hf(dir.path(), &MINI, false, false, |_| {});
    let ids = added_tokens("qwen35_added_tokens");
    gate(
        "qwen4-35b-a3b-mini-vision-mtp-bf16-kv-bf16",
        MINI_ENTRY,
        Some(&text),
        Some(&ids),
    )
    .unwrap_err();
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        MINI_ENTRY,
    )
    .unwrap();
    let live = program.live_parts(&text).unwrap();
    assert!(live.is_empty(), "{live:?}");
    // One holding half its MTP head is refused.
    let dir = Scratch::new("qwen4-hf-half");
    let half = qwen4_hf(dir.path(), &MINI, true, false, |tensors| {
        tensors.retain(|t| !t.0.starts_with("mtp.layers.0.mlp."));
    });
    let why = program.live_parts(&half).unwrap_err();
    assert!(format!("{why:#}").contains("mtp"), "{why:#}");
}

#[test]
fn a_wrong_width_in_the_checkpoint_is_caught() {
    let dir = Scratch::new("qwen4-misshapen");
    let src = qwen4_hf(dir.path(), &MINI, false, false, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == "model.language_model.layers.2.linear_attn.in_proj_z.weight")
            .unwrap();
        held.1 = vec![2048, 2048];
    });
    let why = gate(
        "qwen4-35b-a3b-mini-bf16-kv-bf16",
        MINI_ENTRY,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("in_proj_z"), "{why}");
}

#[test]
fn every_older_qwen4_deployment_is_served_by_its_size_s_program() {
    // Its stills' markers sit where Qwen 3.5's release puts them.
    let ids = added_tokens("qwen35_added_tokens");
    assert_eq!(closure_with("qwen4", &MOVED, Some(&ids)), (36, 16));
}

#[test]
fn a_program_serving_other_parts_is_caught() {
    // Without the tower its attentions place tokens by position, not M-RoPE.
    let why = gate_with(
        "qwen4-35b-a3b-vision-bf16-kv-bf16",
        "qwen4_35b_a3b.poem",
        None,
        None,
        |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .remove("vision");
        },
    )
    .unwrap_err();
    assert!(why.contains("qwen4_35b_a3b.poem"), "{why}");
    // Drafting by its MTP head where the deployment drafts not at all.
    let why = gate_with(
        "qwen4-35b-a3b-bf16-kv-bf16",
        "qwen4_35b_a3b.poem",
        None,
        None,
        |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .insert("mtp".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains("qwen4_35b_a3b.poem"), "{why}");
}

#[test]
fn a_miniature_against_the_whole_model_is_caught() {
    let why = gate(
        "qwen4-35b-a3b-bf16-kv-bf16",
        "qwen4_35b_a3b_mini.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen4_35b_a3b_mini.poem"), "{why}");
    let why = gate(
        "qwen4-35b-a3b-bf16-kv-bf16",
        "qwen38_flash_next.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen38_flash_next.poem"), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(
        "qwen4-35b-a3b-bf16-nvfp4a4-kv-bf16",
        "qwen4_35b_a3b.poem",
        None,
        None,
        |knobs| {
            knobs.act.get_or_insert_default().remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains("qwen4_35b_a3b.poem"), "{why}");
}

/// [`MINI`] spelled as the published release `release` spells its model: its
/// experts stored one by one as `experts` quantizes them, its n-gram table
/// e4m3 in shards under one scale of `scale`'s dtype, its drafter and tower where `whole`.
fn released(
    dir: &std::path::Path,
    release: &str,
    scale: &'static str,
    whole: bool,
    experts: fn(Vec<Held>) -> Vec<Held>,
) -> ztensor::Source {
    qwen4_hf(dir, &MINI, whole, whole, |tensors| {
        let mut held = experts(one_by_one(std::mem::take(tensors)));
        for (name, _, dtype) in &mut held {
            if name.contains(".ngram_embedding.shard_") {
                *dtype = "F8_E4M3";
            }
        }
        let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        held.push((format!("{table}.weight_scale"), vec![1], scale));
        spelled_as(&mut held, release);
        *tensors = held;
    })
}

#[test]
fn a_release_s_nvfp4_experts_are_served_as_stored() {
    let dir = Scratch::new("qwen4-nvfp4");
    let src = released(dir.path(), "qwen4-35b-a3b-nvfp4", "F32", false, |t| {
        nvfp4(t, |name| name.contains(".mlp.experts."))
    });
    let ids = added_tokens("qwen35_added_tokens");
    for deployment in [
        "qwen4-35b-a3b-mini-bf16-nvfp4-kv-bf16",
        "qwen4-35b-a3b-mini-bf16-nvfp4a4-kv-bf16",
    ] {
        for alike in [
            gate(deployment, MINI_ENTRY, Some(&src), Some(&ids)),
            gate_as_stored(deployment, MINI_ENTRY, &src, Some(&ids)),
        ] {
            let alike = alike.unwrap_or_else(|why| panic!("{why}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
}

/// No older deployment reads an FP8 release, so what each weight is held at
/// is stated here, and that the program computes over its experts' e4m3 in
/// e4m3 activations a 1x128 block, as the release's config states.
fn holds_its_fp8(src: &ztensor::Source, entry: &str) {
    let told = imports_as_stored(src, entry).unwrap_or_else(|e| panic!("{e}"));
    for (name, dtype) in &told {
        let expert =
            (["gate", "up", "down"].iter()).any(|leg| name.ends_with(&format!(".mlp.{leg}")));
        let want = match name.as_str() {
            "ple.table" => poem::Dtype::E4m3tensor,
            _ if expert => poem::Dtype::E4m3tile128,
            _ => poem::Dtype::Bf16,
        };
        assert_eq!(*dtype, want, "{entry}: {name}");
    }
    assert!(told.contains_key("ple.table") && told.contains_key("layers.0.mlp.gate"));
    let held = (told.iter())
        .map(|(name, dtype)| (name.clone(), poem::Precision::of(*dtype)))
        .collect();
    let acts = (program(entry).stored_acts(&held)).unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let act = precision_of("e4m3tile128a8").and_then(|p| p.act);
    assert_eq!(
        acts,
        act.map(|act| ("experts".to_string(), act))
            .into_iter()
            .collect(),
        "{entry}"
    );
}

#[test]
fn a_release_s_fp8_experts_are_served_as_stored() {
    let dir = Scratch::new("qwen4-fp8");
    let src = released(dir.path(), "qwen4-35b-a3b-fp8", "BF16", true, |t| {
        block_fp8(t, |name| name.contains(".mlp.experts."))
    });
    holds_its_fp8(&src, MINI_ENTRY);
}

/// Every published release, whole: some hundred thousand tensors each.
#[test]
#[ignore = "reads release-size checkpoints, minutes and gigabytes each: run with --ignored"]
fn the_published_releases_are_served_as_stored() {
    const FLASH: &str = "qwen38_flash_next.poem";
    const QWEN4: &str = "qwen4_35b_a3b.poem";
    for (release, entry) in [
        ("qwen38-flash-next-fp8", FLASH),
        ("qwen4-35b-a3b-fp8", QWEN4),
    ] {
        let dir = Scratch::new(release);
        holds_its_fp8(&retired::release(release).write(dir.path()), entry);
    }
    let ids = added_tokens("qwen35_added_tokens");
    let flash = [
        "qwen38-flash-next-bf16-nvfp4-kv-bf16",
        "qwen38-flash-next-bf16-nvfp4a4-kv-bf16",
    ];
    let qwen4 = [
        "qwen4-35b-a3b-bf16-nvfp4-kv-bf16",
        "qwen4-35b-a3b-bf16-nvfp4a4-kv-bf16",
    ];
    for (release, entry, deployments) in [
        ("qwen38-flash-next-nvidia-nvfp4", FLASH, flash),
        ("qwen38-flash-next-radixark-nvfp4", FLASH, flash),
        ("qwen4-35b-a3b-nvfp4", QWEN4, qwen4),
    ] {
        serves_release(release, entry, &deployments, Some(&ids));
    }
}
