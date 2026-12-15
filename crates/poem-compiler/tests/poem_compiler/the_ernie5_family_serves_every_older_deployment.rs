//! The ERNIE 5.5 family's closure: every older deployment of the `ernie5`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) on a fixture of the checkpoint it was made for: bf16 for the
//! bf16 ones, the release's layout (block FP8, MXFP4 experts) for those
//! keeping MXFP4 experts, its block FP8 under DeepSeek's e8m0 scales for
//! the fp8b128 one. Each is imported to the target whose recipe it is
//! (`precisions(target)`: bf16, or the quantized dtype it lays on its
//! projections, else on its experts), and the bf16 ones are served as their
//! fixture stores them (`gate_as_stored`).

use crate::equivalence::altered::altered_gate;
use crate::equivalence::ernie5::{
    ernie5_checkpoint, ernie5_checkpoint_e8m0, ernie55_flash, ernie55_flash_mini,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const ENTRY: &str = "ernie55_flash.poem";
const MINI: &str = "ernie55_flash_mini.poem";

/// The target whose recipe a deployment of `weights` is: the one dtype, or
/// of a mix the quantized dtype it lays on its projections (else on its
/// experts).
fn target(weights: &[poem::Dtype]) -> poem::Dtype {
    match weights {
        [one] => *one,
        [poem::Dtype::Bf16, experts] => *experts,
        [proj, _] => *proj,
        _ => panic!("{weights:?}"),
    }
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "ernie5"))
    {
        let (entry, c) = match d.model.id.as_str() {
            "ernie55-flash" => (ENTRY, ernie55_flash()),
            "ernie55-flash-mini" => (MINI, ernie55_flash_mini()),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let weights: Vec<poem::Dtype> = d.deploy.weights.iter().map(|w| w.dtype).collect();
        let release = weights.len() == 2;
        let dir = Scratch::new("ernie5");
        // An fp8b128 deployment reads the release's block FP8 with
        // DeepSeek's e8m0 scales.
        let src = if weights[0] == poem::Dtype::Fp8b128 {
            ernie5_checkpoint_e8m0(dir.path(), &c, |_| {})
        } else {
            ernie5_checkpoint(dir.path(), &c, release, |_| {})
        };
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        let alike = if release {
            gate_with(&d.name, entry, Some(&src), None, |knobs| {
                knobs.precisions.clear();
                knobs.weights = Some(target(&weights));
            })
        } else {
            gate_by_target(&d.name, entry, Some(&src), None)
        }
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.1 += 1;
        if !release {
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.2 += 1;
        }
    }
    // The older package's six deployments; the two bf16 ones as stored.
    assert_eq!(gated, (6, 6, 2));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("ernie55-flash-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_latent = 1024", "moe_latent = 2048")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn mla_layers_other_than_the_release_s_are_caught() {
    let why = altered_gate("ernie55-flash-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("mla_layers = [3]", "mla_layers = [2]")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn mxfp4_on_the_projections_is_caught() {
    let why = gate_with("ernie55-flash-mini-bf16-mxfp4-kv-bf16", MINI, None, None, |knobs| {
        for p in knobs.precisions.values_mut() {
            if p.dtype == poem::Dtype::Bf16 {
                p.dtype = poem::Dtype::Mxfp4;
            }
        }
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        ("model.layers.1.block_sparse_moe.experts.2.w1.weight", vec![256, 1024]),
        ("model.mhc_contract.hc_head_fn", vec![4096, 4]),
    ] {
        let dir = Scratch::new("ernie5-misshapen");
        let src = ernie5_checkpoint(dir.path(), &ernie55_flash_mini(), false, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("ernie55-flash-mini-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_release_served_as_bf16_is_caught() {
    let dir = Scratch::new("ernie5-stored-otherwise");
    let src = ernie5_checkpoint(dir.path(), &ernie55_flash_mini(), true, |_| {});
    let why = gate_as_stored("ernie55-flash-mini-bf16-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}
