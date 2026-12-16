//! The Inkling family's closure: every older deployment of the `inkling`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) on a fixture of its release both as bf16 and with its routed
//! experts NVFP4 (widened to bf16 as they are read); the one-dtype ones
//! imported to that dtype as their target (`gate_by_target`) and served as
//! the bf16 fixture stores them (`gate_as_stored`). The `[bf16, u4g64]`
//! deployments, which state no one target, are imported to 4-bit codes as
//! the target with the model's own layout (`precisions(u4g64)`).

use crate::equivalence::altered::altered_gate;
use crate::equivalence::inkling::{inkling, inkling_checkpoint, inkling_small};
use crate::equivalence::{
    Scratch, gate, gate_as_stored, gate_by_target, gate_with, untold, widens_release,
};

fn entry(model: &str) -> &'static str {
    match model {
        "inkling" => "inkling_l66.poem",
        "inkling-mini-l7-e8" => "inkling_mini_l7_e8.poem",
        "inkling-small" => "inkling_small.poem",
        "inkling-small-mini-l7-e8" => "inkling_small_mini_l7_e8.poem",
        id => panic!("no program serves `{id}`"),
    }
}

/// The older deployments of the sizes read from the 66-layer checkpoint
/// (`small` false) or the 42-layer one, on that checkpoint bf16 or with its
/// routed experts NVFP4, each gated as the module's head states: what was
/// gated, gate by gate.
fn gated(small: bool, nvfp4: bool) -> (usize, usize, usize, usize) {
    let mut gated = (0, 0, 0, 0);
    let dir = Scratch::new("inkling");
    let c = if small {
        inkling_small(42)
    } else {
        inkling(66)
    };
    let src = inkling_checkpoint(dir.path(), &c, nvfp4, |_| {});
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "inkling"))
        // A miniature reads a prefix of its size's checkpoint.
        .filter(|d| d.model.id.starts_with("inkling-small") == small)
    {
        let entry = entry(&d.model.id);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        if nvfp4 {
            continue;
        }
        if d.deploy.weights.len() == 1 {
            let alike =
                gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.2 += 1;
        } else {
            let alike = gate_with(&d.name, entry, Some(&src), None, |knobs| {
                knobs.precisions.clear();
                knobs.weights = Some(poem::Dtype::U4g64);
            })
            .unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.3 += 1;
        }
    }
    gated
}

// The older package's nine deployments, each on both fixtures: Inkling's
// two and its miniature's one, all bf16; Inkling-small's three and its
// miniature's three, two of them bf16 beside 4-bit MLPs.

#[test]
fn every_older_deployment_of_inkling_is_served_by_its_size_s_program() {
    assert_eq!(gated(false, false), (3, 3, 3, 0));
}

#[test]
fn every_older_deployment_of_inkling_is_served_from_nvfp4_experts() {
    assert_eq!(gated(false, true), (3, 0, 0, 0));
}

#[test]
fn every_older_deployment_of_inkling_small_is_served_by_its_size_s_program() {
    assert_eq!(gated(true, false), (6, 4, 4, 2));
}

#[test]
fn every_older_deployment_of_inkling_small_is_served_from_nvfp4_experts() {
    assert_eq!(gated(true, true), (6, 0, 0, 0));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate(
        "inkling-small-mini-l7-e8-bf16-kv-bf16",
        "inkling_small_mini_l7_e8.poem",
        |text| text.replace("moe_inter = 2048", "moe_inter = 3072"),
    )
    .unwrap_err();
    assert!(why.contains("inkling_small_mini_l7_e8.poem"), "{why}");
}

#[test]
fn a_global_layer_placed_otherwise_is_caught() {
    let why = altered_gate(
        "inkling-mini-l7-e8-bf16-kv-bf16",
        "inkling_mini_l7_e8.poem",
        |text| text.replace("global_every = 6", "global_every = 4"),
    )
    .unwrap_err();
    assert!(why.contains("inkling_mini_l7_e8.poem"), "{why}");
}

#[test]
fn four_bit_codes_beyond_the_mlps_are_caught() {
    // The `[bf16, u4g64]` deployment served with every weight 4-bit codes.
    let why = gate_with(
        "inkling-small-mini-l7-e8-bf16-u4g64-kv-bf16",
        "inkling_small_mini_l7_e8.poem",
        None,
        None,
        |knobs| {
            for p in knobs.precisions.values_mut() {
                if p.dtype == poem::Dtype::Bf16 {
                    p.dtype = poem::Dtype::U4g64;
                }
            }
        },
    )
    .unwrap_err();
    assert!(why.contains("inkling_small_mini_l7_e8.poem"), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.llm.layers.3.mlp.experts.w2_weight",
            vec![256, 4096, 1024],
        ),
        ("model.llm.layers.0.attn.wk_dv.weight", vec![512, 4096]),
    ] {
        let dir = Scratch::new("inkling-misshapen");
        let src = inkling_checkpoint(dir.path(), &inkling_small(7), false, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "inkling-small-mini-l7-e8-bf16-kv-bf16",
            "inkling_small_mini_l7_e8.poem",
            Some(&src),
            None,
        )
        .expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

/// The NVFP4 releases as they are published, imported to bf16 as the older
/// package imports them. Neither tells what to serve it as: its routed
/// experts are NVFP4 beside shared ones in bf16, one weight here, and the
/// program is refused by name rather than held at either.
#[test]
fn the_nvfp4_releases_are_widened_as_the_older_package_widens_them() {
    for (release, entry, deployments) in [
        (
            "inkling-nvfp4",
            "inkling_l66.poem",
            &["inkling-bf16-kv-bf16", "inkling-bf16-kv-e4m3"][..],
        ),
        (
            "inkling-small-nvfp4",
            "inkling_small.poem",
            &["inkling-small-bf16-kv-bf16"][..],
        ),
    ] {
        widens_release(release, entry, deployments);
        let why = untold(release, entry);
        assert!(why.contains("mlp.experts.w2_weight"), "{release}: {why}");
    }
}
