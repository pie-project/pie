//! DeepSeek-V4 as programs (`models/lib/deepseek4.poem`, an entry a size):
//! every older deployment of the `deepseek4` package served by its size's
//! program, gated weight by weight and, where it states one dtype, imported
//! to it as its target; its kv rows by the kv dtype; its draft heads (V4's
//! MTP, V4.1's DSpark) parts a checkpoint may ship; DeepSeek's releases,
//! the small base's transformers names and its GGUF read as the older
//! package reads them; and a program that drafts, quantizes or keeps its
//! rows otherwise caught.

use std::collections::BTreeSet;

use poem::star::{Program, Source};

use crate::equivalence::deepseek4::{
    Experts, ds4_base_gguf, ds4_base_hf, ds4_release, released_fp8, served_fp8, v4_flash,
    v4_flash_mini, v41_flash_mini,
};
use crate::equivalence::qwen::closure;
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with, models};
use crate::sparse_gguf;

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 8] = [
    ("dsv41-flash", "deepseek_v41_flash.poem"),
    ("dsv41-flash-trunc8", "deepseek_v41_flash_trunc8.poem"),
    ("dsv41-flash-mini", "deepseek_v41_flash_mini.poem"),
    ("dsv4-flash", "deepseek_v4_flash.poem"),
    ("dsv4-flash-mini", "deepseek_v4_flash_mini.poem"),
    ("dsv4-pro", "deepseek_v4_pro.poem"),
    ("dsv4-pro-mini", "deepseek_v4_pro_mini.poem"),
    ("dsv4-base", "deepseek_v4_base.poem"),
];

const V4_MINI: &str = "deepseek_v4_flash_mini.poem";
const V41_MINI: &str = "deepseek_v41_flash_mini.poem";

fn open(entry: &str) -> Program {
    Program::open(&Source::dir(models()), entry).unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

#[test]
fn every_older_deepseek4_deployment_is_served_by_its_size_s_program() {
    // Four state one dtype: V4.1-Flash's u4g64, and bf16 at V4-Flash, its
    // miniature and the small base.
    assert_eq!(closure("deepseek4", &MOVED), (31, 4));
}

#[test]
fn v4_flash_s_release_reads_as_its_older_deployments_do() {
    let c = v4_flash_mini();
    let dir = Scratch::new("ds4-flash-mxfp4");
    let src = ds4_release(dir.path(), &c, Experts::Mxfp4, true, |_| {});
    let alike = gate(
        "dsv4-flash-mini-bf16-mxfp4-kv-bf16",
        V4_MINI,
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    let alike = gate_as_stored("dsv4-flash-mini-bf16-mxfp4-kv-bf16", V4_MINI, &src, None)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    // Its experts stored bf16, as a conversion may hold them.
    let dir = Scratch::new("ds4-flash-bf16");
    let src = ds4_release(dir.path(), &c, Experts::Bf16, false, |_| {});
    let deployment = "dsv4-flash-mini-bf16-kv-bf16";
    let alike = gate(deployment, V4_MINI, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    let alike =
        gate_by_target(deployment, V4_MINI, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}

#[test]
fn v4_flash_s_mtp_head_reads_beside_its_release() {
    // The one size whose deployments draft over the release's own experts.
    let dir = Scratch::new("ds4-flash-full-mtp");
    let src = ds4_release(dir.path(), &v4_flash(), Experts::Mxfp4, true, |t| {
        released_fp8(t, 128)
    });
    for deployment in [
        "dsv4-flash-mtp-bf16-mxfp4-kv-bf16",
        "dsv4-flash-bf16-mxfp4-kv-bf16",
    ] {
        let alike = gate(deployment, "deepseek_v4_flash.poem", Some(&src), None)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn v41_flash_s_release_reads_as_its_older_deployments_do() {
    let c = v41_flash_mini();
    let dir = Scratch::new("ds41-flash-mxfp4");
    let src = ds4_release(dir.path(), &c, Experts::Mxfp4, true, |_| {});
    let stored = "dsv41-flash-mini-bf16-mxfp4-kv-bf16";
    let alike = gate(stored, V41_MINI, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    let alike = gate_as_stored(stored, V41_MINI, &src, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}

/// Each release as DeepSeek stores it, its projections block FP8: its
/// deployments read it alike, and one serving it as stored holds each
/// projection but the grouped one (`wo_a`), which no grouped product reads
/// at FP8 and each deployment widens to bf16.
#[test]
fn a_release_s_fp8_projections_read_as_its_older_deployments_read_them() {
    for (entry, c, block, deployments) in [
        (
            V4_MINI,
            v4_flash_mini(),
            128,
            vec![
                "dsv4-flash-mini-bf16-mxfp4-kv-bf16",
                "dsv4-flash-mini-fp8b128a8-mxfp4a8-kv-bf16",
            ],
        ),
        (
            V41_MINI,
            v41_flash_mini(),
            32,
            vec![
                "dsv41-flash-mini-fp8b32a8g32-mxfp4a8g32-kv-bf16",
                "dsv41-flash-mini-dspark-fp8b32a8g32-mxfp4a8g32-kv-nvfp4",
            ],
        ),
    ] {
        let dir = Scratch::new("ds4-released");
        let released = ds4_release(dir.path(), &c, Experts::Mxfp4, true, |t| {
            released_fp8(t, block)
        });
        for deployment in &deployments {
            let alike =
                gate(deployment, entry, Some(&released), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
        let held = deployments[1];
        let why = gate_as_stored(held, entry, &released, None).unwrap_err();
        assert!(why.contains("attn.o_down"), "{held}: {why}");
        let dir = Scratch::new("ds4-served");
        let served = ds4_release(dir.path(), &c, Experts::Mxfp4, true, |t| {
            served_fp8(t, block)
        });
        for deployment in &deployments[if block == 32 { 0 } else { 1 }..] {
            let alike =
                gate_as_stored(deployment, entry, &served, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
}

#[test]
fn a_draft_head_is_served_where_the_checkpoint_holds_it_whole() {
    for (entry, c, part, held) in [
        (V4_MINI, v4_flash_mini(), "mtp", "mtp.0.e_proj.weight"),
        (
            V41_MINI,
            v41_flash_mini(),
            "dspark",
            "mtp.0.main_proj.weight",
        ),
    ] {
        let program = open(entry);
        let dir = Scratch::new("ds4-head");
        let whole = ds4_release(dir.path(), &c, Experts::Mxfp4, true, |_| {});
        assert_eq!(
            program.live_parts(&whole).unwrap(),
            BTreeSet::from([part.to_string()])
        );
        let dir = Scratch::new("ds4-headless");
        let none = ds4_release(dir.path(), &c, Experts::Mxfp4, false, |_| {});
        assert!(program.live_parts(&none).unwrap().is_empty(), "{entry}");
        let dir = Scratch::new("ds4-half-head");
        let half = ds4_release(dir.path(), &c, Experts::Mxfp4, true, |t| {
            t.retain(|t| t.0 != held);
        });
        let why = program.live_parts(&half).unwrap_err();
        assert!(format!("{why:#}").contains(part), "{entry}: {why:#}");
    }
}

#[test]
fn a_kv_kept_otherwise_is_caught() {
    for (deployment, entry) in [
        ("dsv4-flash-mini-fp8b128a8-mxfp4a8-kv-e4m3", V4_MINI),
        ("dsv41-flash-mini-fp8b32a8g32-mxfp4a8g32-kv-nvfp4", V41_MINI),
    ] {
        gate(deployment, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        let why = gate_with(deployment, entry, None, None, |knobs| {
            knobs.kv = Some(poem::Dtype::Bf16);
        })
        .unwrap_err();
        assert!(why.contains(entry), "{why}");
    }
}

#[test]
fn a_program_drafting_or_quantizing_otherwise_is_caught() {
    // Without the DSpark head its deployment drafts with.
    let why = gate_with(
        "dsv41-flash-mini-dspark-fp8b32a8g32-mxfp4a8g32-kv-nvfp4",
        V41_MINI,
        None,
        None,
        |knobs| {
            knobs.parts.as_mut().unwrap().remove("dspark");
        },
    )
    .unwrap_err();
    assert!(why.contains(V41_MINI), "{why}");
    // With an MTP head its deployment does not draft with.
    let why = gate_with(
        "dsv4-flash-mini-bf16-mxfp4-kv-bf16",
        V4_MINI,
        None,
        None,
        |knobs| {
            knobs.parts.as_mut().unwrap().insert("mtp".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains(V4_MINI), "{why}");
    // Its experts' activations not quantized as the deployment's are.
    let why = gate_with(
        "dsv4-flash-mini-fp8b128a8-mxfp4a8-kv-bf16",
        V4_MINI,
        None,
        None,
        |knobs| {
            knobs.act.remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains(V4_MINI), "{why}");
}

#[test]
fn a_width_stored_otherwise_is_caught_naming_the_tensor() {
    let name = "layers.3.attn.kv_norm.weight";
    let dir = Scratch::new("ds4-misshapen");
    let src = ds4_release(dir.path(), &v4_flash_mini(), Experts::Mxfp4, false, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![256];
    });
    let why = gate(
        "dsv4-flash-mini-bf16-mxfp4-kv-bf16",
        V4_MINI,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn an_expert_without_its_exponents_is_refused() {
    let dir = Scratch::new("ds4-unscaled");
    let src = ds4_release(dir.path(), &v41_flash_mini(), Experts::Mxfp4, false, |t| {
        t.retain(|t| t.0 != "layers.5.ffn.experts.3.w2.scale");
    });
    let why = gate(
        "dsv41-flash-mini-bf16-mxfp4-kv-bf16",
        V41_MINI,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("layers.5.ffn.experts.3.w2"), "{why}");
}

#[test]
fn a_program_lays_out_its_groups() {
    let groups = open(V41_MINI).groups().clone();
    for (path, group) in [
        ("layers.0.attn.q_down", "proj"),
        ("layers.0.attn.o_down", "dense"),
        ("layers.0.mlp.gate_up.up", "experts"),
        ("layers.0.mlp.router", "held"),
        ("layers.1.engram.table", "table"),
        ("dspark.main_proj", "proj"),
    ] {
        assert_eq!(
            groups.get(path).map(String::as_str),
            Some(group),
            "{path}: {groups:?}"
        );
    }
    // Stated f32, the hyper-connections are in no group.
    assert!(
        !groups.contains_key("layers.0.attn_mix.dynamic"),
        "{groups:?}"
    );
}

#[test]
fn the_small_base_reads_its_transformers_names() {
    let deployment = "dsv4-base-bf16-kv-bf16";
    let entry = "deepseek_v4_base.poem";
    let dir = Scratch::new("ds4-base");
    let src = ds4_base_hf(dir.path(), |_| {});
    let alike = gate(deployment, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    let alike = gate_as_stored(deployment, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}

#[test]
fn the_small_base_s_gguf_reads_as_the_older_package_reads_it() {
    let scratch = Scratch::new("ds4-base-gguf");
    let src = sparse_gguf::sized(&scratch.path().join("model.gguf"), &ds4_base_gguf());
    let alike = gate(
        "dsv4-base-bf16-kv-bf16",
        "deepseek_v4_base.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}
