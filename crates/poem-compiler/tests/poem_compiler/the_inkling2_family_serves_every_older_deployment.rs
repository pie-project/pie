//! The Inkling 2 family's closure: every older deployment of the
//! `inkling2` package is served by the program of its size, gated weight by
//! weight (`gate`) and imported to its one dtype as its target
//! (`gate_by_target`) on a synthetic partition of the checkpoint it reads:
//! the release (NVFP4 and MXFP8 experts) for the bf16 ones,
//! mlx-community's 4-bit conversion for the 4-bit ones; the minis read a
//! prefix of the whole model's. The published release is also served as
//! stored, its experts widened to bf16 as the deployments widen them.

use crate::equivalence::altered::altered_gate;
use crate::equivalence::{
    Scratch, gate, gate_as_stored, gate_by_target, gate_with, widens_release,
};
use crate::the_inkling_2_import_reads_the_release::{mlx_release, release, synthetic};

const MINI: &str = "inkling2_mini_l12_e16.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let dir = Scratch::new("inkling2");
    let native = synthetic(dir.path(), &release());
    let mlx_dir = Scratch::new("inkling2-mlx");
    let mlx = synthetic(mlx_dir.path(), &mlx_release());
    let mut gated = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "inkling2"))
    {
        let entry = match d.model.id.as_str() {
            "inkling2-mini" => "inkling2_mini",
            "inkling2-mini-l12-e16" => "inkling2_mini_l12_e16",
            "inkling2-mini-l24-e16" => "inkling2_mini_l24_e16",
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let src = match d.deploy.weights[0].dtype {
            poem::Dtype::U4g64 => &mlx,
            _ => &native,
        };
        // The deployment keeping the 4-bit release's experts packed
        // (`[u4g64, nvfp4, mxfp8]`) is its size's program with
        // `experts = "packed"`; stored at three dtypes, no one target is
        // its, so it is served as stored instead.
        if d.deploy.weights.len() > 1 {
            let entry = format!("{entry}(experts=packed)");
            let alike = gate(&d.name, &entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.0 += 1;
            let alike =
                gate_as_stored(&d.name, &entry, src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
            continue;
        }
        let entry = format!("{entry}.poem");
        let alike = gate(&d.name, &entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        let alike =
            gate_by_target(&d.name, &entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.1 += 1;
    }
    // The older package's nine deployments: two widening a size each, and
    // one a size keeping the 4-bit release's experts packed.
    assert_eq!(gated, (9, 9));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("inkling2-mini-l12-e16-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_inter = 1152", "moe_inter = 2304")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_loop_of_other_passes_is_caught() {
    let why = altered_gate("inkling2-mini-l12-e16-bf16-kv-bf16", MINI, |text| {
        text.replace("passes = 3", "passes = 2")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn four_bit_codes_beyond_the_projections_are_caught() {
    let why = gate_with(
        "inkling2-mini-l12-e16-u4g64-kv-bf16",
        MINI,
        None,
        None,
        |knobs| {
            for p in knobs.precisions.values_mut() {
                p.dtype = poem::Dtype::U4g64;
            }
        },
    )
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        ("model.llm.layers.1.attn.wq_du.weight", vec![2048, 2304]),
        ("model.llm.layers.0.attn.wk_dv.weight", vec![512, 2304]),
    ] {
        let mut tensors = release();
        tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        let dir = Scratch::new("inkling2-misshapen");
        let src = synthetic(dir.path(), &tensors);
        let why =
            gate("inkling2-mini-l12-e16-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_four_bit_conversion_served_as_bf16_is_caught() {
    let dir = Scratch::new("inkling2-stored-otherwise");
    let src = synthetic(dir.path(), &mlx_release());
    let why = gate_as_stored("inkling2-mini-l12-e16-bf16-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

/// The release as it is published: its experts, NVFP4 and MXFP8 codes under
/// scales no dtype here holds, are widened to bf16, imported to it and
/// served as stored alike.
#[test]
fn the_release_is_served_as_stored() {
    let entry = "inkling2_mini.poem";
    widens_release("inkling2-mini", entry, &["inkling2-mini-bf16-kv-bf16"]);
}
