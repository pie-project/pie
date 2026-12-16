//! The Hy4 family's closure: every older deployment of the `hunyuan4`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) on a fixture of the checkpoint it reads: the FP8 release
//! (MXFP8) for the MXFP8 ones, bf16 for the 4-bit ones, both for the bf16
//! ones; imported to the dtype it lays on its projections as its target
//! (`gate_by_target`, or with the precisions that target's recipe states
//! where the older one listed a dtype each); the bf16 ones served as the
//! bf16 fixture stores them, the MXFP8 ones as the FP8 one does
//! (`gate_as_stored`).

use crate::equivalence::altered::{altered_gate, altered_models};
use crate::equivalence::hunyuan4::{HY4_MINI, HY4_PREVIEW, hunyuan4_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with, within};

const MINI: &str = "hy4_mini.poem";
const LIB: &str = "lib/hunyuan4.poem";

/// The intended divergence from the older package: a weight the FP8 release
/// stores MXFP8 (e4m3 under byte exponents), imported to a target other than
/// MXFP8, is widened by its exponents, where the older package let the
/// importer read its codes alone and dropped them. These edits take the
/// widening out of the library; its values are checked by
/// `hunyuan4_s_fp8_release_at_bf16_widens_each_block_by_its_exponent`.
const WIDENED: [(&str, &str, &str); 2] = [
    (
        LIB,
        "    if not b.reads_weights or kept(w) or not has(scale):",
        "    if True:",
    ),
    (
        LIB,
        "        elif b.reads_weights and has(name + \"_scale\"):",
        "        elif False:",
    ),
];

/// A models directory whose Hy4 library drops the exponents of the MXFP8
/// weights it widens, as the older package did.
fn older() -> Scratch {
    altered_models(&[MINI, "hy4_preview.poem", LIB], &WIDENED)
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0, 0);
    for fp8 in [false, true] {
        for d in crate::equivalence::retired::older_of("hunyuan4") {
            let (entry, c) = match d.model.id.as_str() {
                "hy4-preview" => ("hy4_preview.poem", HY4_PREVIEW),
                "hy4-mini" => (MINI, HY4_MINI),
                id => panic!("`{}`: no program serves `{id}`", d.name),
            };
            let target = d.deploy.weights[0].dtype;
            // The older package reads an MXFP8 deployment's codes as the
            // FP8 release stores them, from no other checkpoint; and a
            // 4-bit one's codes from bf16 only (the release's MXFP8 it
            // takes for affine codes of another width).
            match target {
                poem::Dtype::Mxfp8 if !fp8 => continue,
                poem::Dtype::U4g64 if fp8 => continue,
                _ => {}
            }
            let dir = Scratch::new("hunyuan4");
            let src = hunyuan4_checkpoint(dir.path(), &c, fp8, |_| {});
            // Over the FP8 release, a target other than MXFP8 widens its
            // weights by their exponents, which the older package dropped
            // ([`WIDENED`]): gated with the widening taken out.
            let widens = fp8 && target != poem::Dtype::Mxfp8;
            let older = older();
            let gated_as = |f: &dyn Fn() -> Result<crate::equivalence::Alike, String>| {
                if widens { within(older.path(), f) } else { f() }
            };
            let alike = gated_as(&|| gate(&d.name, entry, Some(&src), None))
                .unwrap_or_else(|e| panic!("{} (fp8 {fp8}): {e}", d.name));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.0 += 1;
            let alike = gated_as(&|| {
                if d.deploy.weights.len() == 1 {
                    gate_by_target(&d.name, entry, Some(&src), None)
                } else {
                    gate_with(&d.name, entry, Some(&src), None, |knobs| {
                        knobs.precisions.clear();
                        knobs.weights = Some(target);
                    })
                }
            })
            .unwrap_or_else(|e| panic!("{} (fp8 {fp8}) by target: {e}", d.name));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
            let stored_alike = match target {
                poem::Dtype::Bf16 => !fp8,
                poem::Dtype::Mxfp8 => fp8,
                _ => false,
            };
            if stored_alike {
                let alike = gate_as_stored(&d.name, entry, &src, None)
                    .unwrap_or_else(|e| panic!("{} (fp8 {fp8}) as stored: {e}", d.name));
                assert!(alike.contract, "{}: {alike:?}", d.name);
                gated.2 += 1;
            }
        }
    }
    // The older package's ten deployments: the three bf16 ones on both
    // fixtures, the four 4-bit ones on the bf16 one, the three MXFP8 ones on
    // the FP8 one; the bf16 ones and the MXFP8 ones served as stored.
    assert_eq!(gated, (13, 13, 6));
}

/// Hy4-preview-FP8 stores the MLA's `kv_b_proj` MXFP8 too, where the
/// fixture the older deployments were pinned over holds it bf16: served as
/// the release stores it, the program holds it bf16 and traces what the
/// older MXFP8 deployments did, and its load plans.
#[test]
fn the_fp8_release_is_served_as_its_older_deployments_serve_it() {
    for (deployment, entry, c) in [
        ("hy4-mini-mxfp8a8g32-kv-bf16", MINI, HY4_MINI),
        (
            "hy4-preview-mtp-mxfp8a8g32-mxfp8a8g32-mxfp8a8g32-kv-bf16",
            "hy4_preview.poem",
            HY4_PREVIEW,
        ),
    ] {
        let dir = Scratch::new("hunyuan4-released");
        let src = hunyuan4_checkpoint(dir.path(), &c, true, |tensors| {
            let mut scales = Vec::new();
            for (name, shape, dtype) in tensors.iter_mut() {
                if name.ends_with("self_attn.kv_b_proj.weight") {
                    *dtype = "F8_E4M3";
                    scales.push((format!("{name}_scale"), vec![shape[0], shape[1] / 32], "U8"));
                }
            }
            assert!(!scales.is_empty());
            tensors.extend(scales);
        });
        let program = poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            entry,
        )
        .unwrap();
        let stored = program.stored_precisions(&src).unwrap();
        for (weight, held) in &stored {
            if weight.ends_with("kv_b_proj") {
                assert_eq!(held.dtype, poem::Dtype::Bf16, "{weight}");
            }
        }
        let mut served = None;
        let alike = gate_with(deployment, entry, None, None, |knobs| {
            knobs.precisions = stored;
            served = Some(knobs.clone());
        })
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.lanes >= 1, "{deployment}: {alike:?}");
        let is = program
            .import(&src, poem::Platform::Cuda, &served.unwrap())
            .unwrap_or_else(|e| panic!("{deployment}: {e:#}"));
        let held = checkpoint::file::zt::describe(&src).unwrap();
        checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default())
            .unwrap_or_else(|e| panic!("{deployment}: {e:#}"));
    }
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("hy4-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_inter = 2048", "moe_inter = 1024")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_ranking_of_other_keys_is_caught() {
    let why = altered_gate("hy4-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("index_top_k = 16", "index_top_k = 32")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn mxfp8_on_what_the_release_keeps_bf16_is_caught() {
    let why = gate_with("hy4-mini-mxfp8a8g32-kv-bf16", MINI, None, None, |knobs| {
        for p in knobs.precisions.values_mut() {
            p.dtype = poem::Dtype::Mxfp8;
        }
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_e4m3_kv_kept_as_bf16_planes_is_caught() {
    let why = gate_with("hy4-mini-bf16-kv-e4m3", MINI, None, None, |knobs| {
        knobs.kv = Some(poem::Dtype::Bf16);
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.layers.1.mlp.experts.gate_up_proj",
            vec![16, 2048, 6144],
        ),
        (
            "model.layers.2.self_attn.kv_b_proj.weight",
            vec![16384, 512],
        ),
        ("model.hc_head.hc_head_fn", vec![4, 6144]),
    ] {
        let dir = Scratch::new("hunyuan4-misshapen");
        let src = hunyuan4_checkpoint(dir.path(), &HY4_MINI, false, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("hy4-mini-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn an_mxfp8_checkpoint_served_as_bf16_is_caught() {
    let dir = Scratch::new("hunyuan4-stored-otherwise");
    let src = hunyuan4_checkpoint(dir.path(), &HY4_MINI, true, |_| {});
    let why = gate_as_stored("hy4-mini-bf16-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

/// [`WIDENED`] alone sets the program apart from the older bf16 deployment
/// over the FP8 release: as committed, it reads that checkpoint otherwise.
#[test]
fn the_intended_divergence_is_the_widening() {
    let dir = Scratch::new("hunyuan4-widening");
    let src = hunyuan4_checkpoint(dir.path(), &HY4_MINI, true, |_| {});
    let why = gate("hy4-mini-bf16-kv-bf16", MINI, Some(&src), None).unwrap_err();
    assert!(why.contains(MINI) && why.contains("contract"), "{why}");
    let older = older();
    let alike = within(older.path(), || {
        gate("hy4-mini-bf16-kv-bf16", MINI, Some(&src), None)
    })
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}
