//! The MiniMax-M3 family's closure: every older deployment of the
//! `minimax_m3` package is served by the program of its size, gated weight
//! by weight (`gate`) and, where it states one dtype, imported to it as its
//! target (`gate_by_target`); the miniatures read their checkpoints, as
//! released in bf16, MXFP8 and M3.1-Flash's mix, served as stored.
//!
//! The older `minimax-m3` spec serves M3.1-Flash's mixed release (MXFP8
//! projections, NVFP4 experts) as a deployment of M3 turning its rope at
//! M3.1-Flash's 1e7: it is M3.1-Flash's program that serves it.
//!
//! M3.1-Flash ranks its key blocks on every layer, as its release's
//! `sparse_attention_freq` states (all 1), its three dense layers too; the
//! older package ranks from layer 3 as M3 does. Its program diverges there by
//! intent and nowhere else: each older deployment it serves is gated against
//! the program with that one line set back to 3, and the program as it stands
//! reads the release (indexers on every layer) as stored.

use poem_ir::ActQuant;

use crate::equivalence::altered::altered_models;
use crate::equivalence::minimax_m3::{
    M3_MINI, MinimaxM3Layout, minimax_m3_checkpoint, minimax_m3_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with, within};

const MINI: &str = "minimax_m3_mini.poem";
const FLASH: &str = "minimax_m31_flash.poem";
const FLASH_MINI: &str = "minimax_m31_flash_mini.poem";

/// The entry serving the older deployment `name` of the model `id`.
fn entry(id: &str, name: &str) -> &'static str {
    // M3.1-Flash's mixed release, deployed under M3's spec.
    let flash = name.contains("-mxfp8a8g32-nvfp4a4-");
    match id {
        "minimax-m3" if flash => FLASH,
        "minimax-m3-mini" if flash => FLASH_MINI,
        "minimax-m3" => "minimax_m3_lm.poem",
        "minimax-m3-mini" => MINI,
        "minimax-m31-flash" => FLASH,
        "minimax-m31-flash-mini" => FLASH_MINI,
        other => panic!("`{name}`: no program serves `{other}`"),
    }
}

/// Whether `entry` is M3.1-Flash's, which ranks on every layer where the
/// older package ranks from layer 3: an intended divergence.
fn ranks_every_layer(entry: &str) -> bool {
    entry.starts_with("minimax_m31_flash")
}

/// Runs `f` over M3.1-Flash's programs ranking from layer 3, as the older
/// package does: all that sets them apart from its deployments.
fn ranking_from_layer_3<T>(f: impl FnOnce() -> T) -> T {
    let from = ("    index_from = 0,\n", "    index_from = 3,\n");
    let older = altered_models(
        &[FLASH, FLASH_MINI],
        &[(FLASH, from.0, from.1), (FLASH_MINI, from.0, from.1)],
    );
    within(older.path(), f)
}

/// Gates `d` against `entry`, and by its target where it states one dtype:
/// whether it did.
fn gated(d: &crate::equivalence::retired::Older, entry: &str) -> bool {
    gate(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
    let one = d.deploy.weights.len() == 1;
    if one {
        gate_by_target(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
    }
    one
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted) = (0, 0);
    let mut flash = Vec::new();
    for d in crate::equivalence::retired::older_of("minimax_m3") {
        let entry = entry(&d.model.id, &d.name);
        if ranks_every_layer(entry) {
            // As it stands it differs, as intended.
            let why = gate(&d.name, entry, None, None).expect_err(&d.name);
            assert!(why.contains(entry), "{why}");
            flash.push((d, entry));
            continue;
        }
        targeted += usize::from(gated(&d, entry));
        weighed += 1;
    }
    assert_eq!((weighed, targeted), (6, 6));
    // M3.1-Flash's two, and the two of M3's spec serving its mixed release.
    assert_eq!(flash.len(), 4);
    ranking_from_layer_3(|| {
        for (d, entry) in &flash {
            gated(d, entry);
        }
    });
}

#[test]
fn the_miniatures_read_their_releases_as_their_older_deployments_do() {
    let dir = Scratch::new("minimax-m3-bf16");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Bf16);
    for deployment in [
        "minimax-m3-mini-bf16-kv-bf16",
        "minimax-m3-mini-u4g64-kv-bf16",
    ] {
        for alike in [
            gate(deployment, MINI, Some(&src), None),
            gate_by_target(deployment, MINI, Some(&src), None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
    let bf16 = "minimax-m3-mini-bf16-kv-bf16";
    let alike = gate_as_stored(bf16, MINI, &src, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{bf16}: {alike:?}");

    let dir = Scratch::new("minimax-m3-mxfp8");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Mxfp8);
    let mx = "minimax-m3-mini-mxfp8a8g32-kv-bf16";
    for alike in [
        gate(mx, MINI, Some(&src), None),
        gate_by_target(mx, MINI, Some(&src), None),
        gate_as_stored(mx, MINI, &src, None),
    ] {
        let alike = alike.unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{mx}: {alike:?}");
    }

    let dir = Scratch::new("minimax-m3-flash");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Flash);
    let mixed = "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16";
    let bf16_dir = Scratch::new("minimax-m3-flash-bf16");
    let bf16_src = minimax_m3_checkpoint(bf16_dir.path(), &M3_MINI, MinimaxM3Layout::Bf16);
    let bf16 = "minimax-m31-flash-mini-bf16-kv-bf16";
    ranking_from_layer_3(|| {
        for (deployment, alike) in [
            (mixed, gate(mixed, FLASH_MINI, Some(&src), None)),
            (mixed, gate_as_stored(mixed, FLASH_MINI, &src, None)),
            (bf16, gate(bf16, FLASH_MINI, Some(&bf16_src), None)),
            (
                bf16,
                gate_by_target(bf16, FLASH_MINI, Some(&bf16_src), None),
            ),
            (bf16, gate_as_stored(bf16, FLASH_MINI, &bf16_src, None)),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    });
    // The program reads the release as stored, its indexers on every layer.
    flash_imports_as_stored(&src).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn the_releases_tell_their_precisions() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        FLASH_MINI,
    )
    .unwrap();
    let dir = Scratch::new("minimax-m3-flash-stored");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Flash);
    let stored = program.stored_precisions(&src).unwrap();
    // MXFP8 exponents stored `_scale_inv`, not block FP8's factors; the
    // experts compressed-tensors NVFP4.
    assert_eq!(stored["layers.0.attn.q_proj"].dtype, poem::Dtype::Mxfp8);
    assert_eq!(stored["layers.3.indexer.k_proj"].dtype, poem::Dtype::Mxfp8);
    // Its dense layers rank too.
    assert_eq!(stored["layers.0.indexer.k_proj"].dtype, poem::Dtype::Mxfp8);
    assert_eq!(stored["layers.3.mlp.gate"].dtype, poem::Dtype::Nvfp4);
    assert_eq!(stored["layers.3.mlp.router"].dtype, poem::Dtype::Bf16);
}

#[test]
fn a_program_lays_out_its_groups() {
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.attn.o_proj"], "proj");
    assert_eq!(groups["layers.0.dense.gate"], "proj");
    assert_eq!(groups["layers.3.mlp.shared.up"], "proj");
    assert_eq!(groups["layers.3.indexer.q_proj"], "index");
    assert_eq!(groups["layers.3.mlp.down"], "experts");
    assert_eq!(groups["layers.3.mlp.router"], "router");
    for ungrouped in [
        "layers.3.mlp.bias",
        "layers.3.indexer.q_norm.w",
        "final_norm.w",
    ] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn m3_s_program_is_no_m3_1_flash() {
    // Their ropes turn at other bases: the mixed release on M3's program is
    // caught.
    let why = gate(
        "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16",
        MINI,
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_width_stated_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("minimax-m3-misshapen");
    let name = "language_model.model.layers.4.self_attn.index_q_norm.weight";
    let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, MinimaxM3Layout::Bf16, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![64];
    });
    let why = gate("minimax-m3-mini-bf16-kv-bf16", MINI, Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    const MX: &str = "minimax-m3-mini-mxfp8a8g32-kv-bf16";
    for group in ["experts", "proj"] {
        let why = gate_with(MX, MINI, None, None, |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .remove(group)
                .expect(group);
        })
        .unwrap_err();
        assert!(why.contains(MINI), "{group}: {why}");
        // Quantized as no product of its MXFP8 weights is.
        let why = gate_with(MX, MINI, None, None, |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .insert(group.to_string(), ActQuant::Nvfp4);
        })
        .unwrap_err();
        assert!(why.contains(MINI), "{group}: {why}");
    }
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "language_model.model.layers";
    for (layout, deployment, entry, name, shape) in [
        (
            MinimaxM3Layout::Mxfp8,
            "minimax-m3-mini-mxfp8a8g32-kv-bf16",
            MINI,
            format!("{p}.0.self_attn.o_proj.weight_scale_inv"),
            vec![6144, 128],
        ),
        (
            MinimaxM3Layout::Mxfp8,
            "minimax-m3-mini-mxfp8a8g32-kv-bf16",
            MINI,
            format!("{p}.4.block_sparse_moe.experts.2.w2.weight_scale_inv"),
            vec![6144, 48],
        ),
    ] {
        let dir = Scratch::new("minimax-m3-misshapen-q");
        let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, layout, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(deployment, entry, Some(&src), None).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

/// M3.1-Flash's miniature imports `src` as stored and plans its load with
/// its indexers on every layer, which no older deployment reads.
fn flash_imports_as_stored(src: &ztensor::Source) -> Result<(), String> {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        FLASH_MINI,
    )
    .map_err(|e| format!("{e:#}"))?;
    let knobs = poem::star::Knobs {
        precisions: program
            .stored_precisions(src)
            .map_err(|e| format!("{e:#}"))?,
        ..poem::star::Knobs::default()
    };
    let is = program
        .import(src, poem::Platform::Cuda, &knobs)
        .map_err(|e| format!("does not import: {e:#}"))?;
    // Typed over the checkpoint, as the gate's plan types it.
    let held = checkpoint::file::zt::describe(src).map_err(|e| format!("{e}"))?;
    checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default())
        .map_err(|e| format!("does not plan: {e:#}"))?;
    Ok(())
}

#[test]
fn a_flash_plane_stored_at_other_extents_is_refused() {
    let p = "language_model.model.layers";
    for (name, shape) in [
        (
            format!("{p}.4.block_sparse_moe.experts.2.w1.weight_scale"),
            vec![3072, 192],
        ),
        (
            format!("{p}.4.block_sparse_moe.experts.2.w1.weight_packed"),
            vec![3072, 6144],
        ),
        (
            format!("{p}.0.self_attn.index_k_proj.weight_scale_inv"),
            vec![128, 96],
        ),
    ] {
        let dir = Scratch::new("minimax-m3-flash-misshapen-q");
        let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, MinimaxM3Layout::Flash, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = flash_imports_as_stored(&src).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_release_served_as_mxfp8_is_caught() {
    let dir = Scratch::new("minimax-m3-stored-otherwise");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Bf16);
    let why = gate_as_stored("minimax-m3-mini-mxfp8a8g32-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("minimax-m3-stored-two");
    let leg = "language_model.model.layers.3.block_sparse_moe.experts.1.w3";
    let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, MinimaxM3Layout::Flash, |t| {
        t.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        t.push((format!("{leg}.weight"), vec![3072, 6144], "BF16"));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        FLASH_MINI,
    )
    .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}

/// The intended divergence from the older package over MiniMax-M3-MXFP8: a
/// routed bank imported to a target other than MXFP8 is widened by its
/// exponents, where the older package stacked its codes alone. These edits
/// take the widening out of the library; its values are checked by
/// `minimax_m3_s_mxfp8_release_at_bf16_widens_each_block_by_its_exponent`.
const WIDENED: [(&str, &str, &str); 1] = [(
    "lib/minimax_m3.poem",
    "    elif has(stems[0] + \".weight_scale_inv\"):",
    "    elif False:",
)];

/// The bf16 miniature over the MXFP8 release, which no older deployment
/// was pinned over: as committed it reads the release otherwise than with
/// [`WIDENED`] taken out in the routed banks alone (and the planes their
/// widening reads through), every other tensor read alike.
#[test]
fn over_the_mxfp8_release_the_bf16_miniature_differs_by_the_widening_alone() {
    let dir = Scratch::new("minimax-m3-mxfp8-widened");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Mxfp8);
    let older = altered_models(&[MINI, "lib/minimax_m3.poem"], &WIDENED);
    let contract = |models: &std::path::Path| {
        let program = poem::star::Program::open(&poem::star::Source::dir(models), MINI).unwrap();
        let d = poem_compiler::catalog::Deployment::of_target(
            program,
            poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let c = d
            .contract(&src, poem::Platform::Cuda)
            .unwrap_or_else(|e| panic!("{e}"));
        let tensors = serde_json::to_value(&c).unwrap()["tensors"]
            .as_array()
            .unwrap()
            .clone();
        (tensors.into_iter())
            .map(|t| (t["name"].as_str().unwrap().to_string(), t))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let (now, was) = (
        contract(&crate::equivalence::models()),
        contract(older.path()),
    );
    let banks: Vec<String> = (M3_MINI.dense_layers..6)
        .flat_map(|l| {
            [
                format!("layers.{l}.mlp.gate_up"),
                format!("layers.{l}.mlp.down"),
            ]
        })
        .collect();
    let differ: std::collections::BTreeSet<&String> = (now.keys().chain(was.keys()))
        .filter(|n| now.get(*n) != was.get(*n))
        .collect();
    assert!(!differ.is_empty());
    for name in differ {
        let widening = name.contains(".block_sparse_moe.experts.")
            && [".e8m0", ".exps", ".f32", ".scaled", ".bf16"]
                .iter()
                .any(|s| name.ends_with(s));
        assert!(
            banks.contains(name) || widening,
            "`{name}` is read otherwise"
        );
    }
}
