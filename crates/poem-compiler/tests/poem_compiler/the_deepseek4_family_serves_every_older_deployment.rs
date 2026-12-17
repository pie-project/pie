//! DeepSeek-V4 as programs (`models/lib/deepseek4.poem`, an entry a size):
//! every older deployment of the `deepseek4` package served by its size's
//! program, gated weight by weight and, where it states one dtype, imported
//! to it as its target; its kv rows by the kv dtype; its draft heads (V4's
//! MTP, V4.1's DSpark) parts a checkpoint may ship; DeepSeek's releases,
//! the small base's transformers names read as the older package reads
//! them; and a program that drafts, quantizes or keeps its
//! rows otherwise caught.

use std::collections::BTreeSet;

use poem::star::{Fit, Program, Shelf, Source};

use crate::equivalence::altered::altered_models;
use crate::equivalence::deepseek4::{
    Experts, ds4_base_hf, ds4_release, released_fp8, v4_flash, v4_flash_mini, v41_flash_mini,
};
use crate::equivalence::qwen::closure;
use crate::equivalence::{
    Scratch, gate, gate_as_stored, gate_by_target, gate_with, models, served,
};
use crate::sparse_gguf::{self, Kv};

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
/// deployments read it alike, and the one keeping them FP8 is the release
/// served as stored, the grouped projection (`wo_a`), which no grouped
/// product reads at FP8, held at the bf16 its read yields.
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
        for deployment in deployments.iter().filter(|d| d.contains("-fp8b")) {
            let alike = gate_as_stored(deployment, entry, &released, None)
                .unwrap_or_else(|e| panic!("{e}"));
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
            knobs.act.get_or_insert_default().remove("experts");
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

/// V4.1 is published without the table Engram hashes tokens by: the refusal
/// says what to write, and where.
#[test]
fn v41_s_release_without_its_token_map_is_refused_saying_what_to_write() {
    let dir = Scratch::new("ds41-no-token-map");
    let src = ds4_release(dir.path(), &v41_flash_mini(), Experts::Mxfp4, true, |t| {
        t.retain(|t| t.0 != "engram.token_map");
    });
    let why = served(V41_MINI, &src)
        .map_err(|why| why.0)
        .and_then(|d| {
            d.contract(&src, poem::Platform::Cuda)
                .map_err(|why| why.to_string())
        })
        .map(|_| ())
        .unwrap_err();
    for said in [
        "`engram.token_map`",
        "inference/engram.py",
        "int64 of shape [129280]",
        "engram_token_map.safetensors",
    ] {
        assert!(why.contains(said), "{said}: {why}");
    }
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

/// What every block of llama.cpp's DeepSeek-V4 GGUFs holds, V4's and V4.1's
/// alike (`huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF` at
/// `a8dfba9c`, `antirez/deepseek-v4.1-flash-gguf` at `d87feb39`), from their
/// headers.
const GGUF_BLOCK: [&str; 23] = [
    "attn_kv.weight",
    "attn_kv_a_norm.weight",
    "attn_norm.weight",
    "attn_output_a.weight",
    "attn_output_b.weight",
    "attn_q_a.weight",
    "attn_q_a_norm.weight",
    "attn_q_b.weight",
    "attn_sinks.weight",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_shexp.weight",
    "ffn_norm.weight",
    "ffn_up_exps.weight",
    "ffn_up_shexp.weight",
    "hc_attn_base.weight",
    "hc_attn_fn.weight",
    "hc_attn_scale.weight",
    "hc_ffn_base.weight",
    "hc_ffn_fn.weight",
    "hc_ffn_scale.weight",
];

#[test]
fn a_published_gguf_is_refused_by_name_and_read_by_no_family() {
    let dir = Scratch::new("ds4-gguf");
    let mut shelf = Shelf::over(Source::dir(models()));
    for (arch, blocks) in [("deepseek4", 43), ("deepseek41", 40)] {
        let mut names: Vec<String> = ["token_embd.weight", "output_norm.weight", "output.weight"]
            .map(str::to_string)
            .to_vec();
        for l in 0..blocks {
            names.extend(GGUF_BLOCK.iter().map(|leaf| format!("blk.{l}.{leaf}")));
        }
        let path = dir.path().join(format!("{arch}.gguf"));
        let kvs = [("general.architecture", Kv::Str(arch.into()))];
        sparse_gguf::write(&path, &kvs, &names);
        let src = ztensor_compat::index(&path).unwrap();
        let mut refusing = BTreeSet::new();
        for stem in poem_compiler::catalog::entries() {
            let entry = format!("{stem}.poem");
            let program = shelf.open(&entry).unwrap();
            let fit = program.fits(&src);
            if !program.files().any(|f| f == "lib/deepseek4.poem") {
                assert!(matches!(fit, Fit::Foreign), "{arch}: {entry} recognizes it");
                continue;
            }
            let Fit::Misfit(why) = fit else {
                panic!("{arch}: {entry} takes the GGUF for its own");
            };
            assert!(
                why.contains("DeepSeek-V4's GGUF format is not supported"),
                "{entry}: {why}"
            );
            refusing.insert(entry);
        }
        for (_, entry) in MOVED {
            assert!(refusing.contains(entry), "{arch}: {entry}");
        }
    }
}

/// The mixes the other tests name ([`poem_compiler::testing`]) are the older
/// deployments', graph for graph.
#[test]
fn the_mixes_tests_name_are_the_older_deployments() {
    use crate::equivalence::retired::{older, older_of};

    let mut mixed = 0;
    for d in older_of("deepseek4") {
        let id = d.model.id.as_str();
        let (_, entry) = MOVED.iter().find(|(model, _)| *model == id).unwrap();
        let stem = entry.trim_end_matches(".poem");
        let rest = d.name.strip_prefix(id).unwrap();
        // A drafter's block holds a precision of its own, in no group.
        if rest.starts_with("-mtp") {
            continue;
        }
        let Some(is) = poem_compiler::testing::mixed(&format!("{stem}{rest}")) else {
            continue;
        };
        let trace = is.recorded(poem::Platform::Cuda).unwrap();
        d.same_graph(&trace, entry)
            .unwrap_or_else(|why| panic!("{}: {why}", is.name));
        assert_eq!(is.deploy.weights, d.deploy.weights, "{}", is.name);
        mixed += 1;
    }
    assert_eq!(mixed, 22);
    let rest = "bf16-nvfp4a4-nvfp4-kv-bf16";
    for (was, entry) in [("glm47", "glm47"), ("glm47-mini", "glm47_mini")] {
        let is = poem_compiler::testing::deployment(&format!(
            "{entry}-{rest}@experts=nvfp4a4,mlp=nvfp4"
        ));
        let trace = is.recorded(poem::Platform::Cuda).unwrap();
        older(&format!("{was}-{rest}"))
            .and_then(|d| d.same_graph(&trace, entry))
            .unwrap_or_else(|why| panic!("{why}"));
    }
}

/// The intended divergence over a release at a target other than MXFP4: its
/// routed experts widened by their exponents, where the library before
/// stacked their packed codes as stored (which the load then refused). This
/// edit takes the widening out; its values are checked by
/// `deepseek4_s_mxfp4_experts_at_bf16_widen_each_block_by_its_exponent`.
const WIDENED: [(&str, &str, &str); 1] = [(
    "lib/deepseek4.poem",
    "    elif has(stem_of(parts[0]) + \".scale\")",
    "    elif False and has(stem_of(parts[0]) + \".scale\")",
)];

/// The bf16 miniatures of V4 and V4.1 over their releases, which no older
/// deployment was pinned over: as committed each reads its release
/// otherwise than with [`WIDENED`] taken out in the routed banks alone (and
/// the planes their widening reads through), every other tensor alike.
#[test]
fn over_their_releases_the_bf16_miniatures_differ_by_the_widening_alone() {
    let older = altered_models(&[V4_MINI, V41_MINI, "lib/deepseek4.poem"], &WIDENED);
    for (entry, c) in [(V4_MINI, v4_flash_mini()), (V41_MINI, v41_flash_mini())] {
        let dir = Scratch::new("deepseek4-release-widened");
        let src = ds4_release(dir.path(), &c, Experts::Mxfp4, false, |_| {});
        let contract = |models: &std::path::Path| {
            let program = Program::open(&Source::dir(models), entry).unwrap();
            let c = poem_compiler::catalog::Deployment::of_target(
                program,
                poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
            )
            .unwrap_or_else(|e| panic!("{entry}: {e}"))
            .contract(&src, poem::Platform::Cuda)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
            let tensors = serde_json::to_value(&c).unwrap()["tensors"]
                .as_array()
                .unwrap()
                .clone();
            (tensors.into_iter())
                .map(|t| (t["name"].as_str().unwrap().to_string(), t))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let (now, was) = (contract(&models()), contract(older.path()));
        let differ: BTreeSet<&String> = (now.keys().chain(was.keys()))
            .filter(|n| now.get(*n) != was.get(*n))
            .collect();
        assert!(!differ.is_empty(), "{entry}");
        for name in differ {
            let bank = name.contains(".mlp.")
                && [".gate", ".up", ".down", ".gate_up"]
                    .iter()
                    .any(|s| name.ends_with(s));
            let widening = name.contains(".ffn.experts.")
                && [".e8m0", ".exps", ".bf16"]
                    .iter()
                    .any(|s| name.ends_with(s));
            assert!(bank || widening, "{entry}: `{name}` is read otherwise");
        }
    }
}
