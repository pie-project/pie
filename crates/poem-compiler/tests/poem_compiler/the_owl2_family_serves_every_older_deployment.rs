//! The OWLv2 family's closure: every older deployment of the `owl2`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`),
//! each reading a fixture of its checkpoint (f32, as released), which served
//! as stored is its bf16 deployment.

use crate::equivalence::altered::altered_gate;
use crate::equivalence::owl2::{OWL2_MINI, OWLV2_BASE, OWLV2_LARGE, owl2_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const MINI: &str = "owl2_mini.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "owl2"))
    {
        let (entry, c) = match d.model.id.as_str() {
            "owlv2-base-patch16-ensemble" => ("owlv2_base_patch16_ensemble.poem", OWLV2_BASE),
            "owlv2-large-patch14-ensemble" => ("owlv2_large_patch14_ensemble.poem", OWLV2_LARGE),
            "owl2-mini" => (MINI, OWL2_MINI),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let dir = Scratch::new("owl2");
        let src = owl2_checkpoint(dir.path(), &c, |_| {});
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        let alike =
            gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.1 += 1;
    }
    // The older package's five deployments.
    assert_eq!(gated, (5, 5));
}

#[test]
fn a_patch_other_than_the_release_s_is_caught() {
    let why = altered_gate("owl2-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("patch = 16", "patch = 8")
            .replace("grid_side = 8", "grid_side = 16")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "owlv2.vision_model.embeddings.patch_embedding.weight",
            vec![256, 3, 14, 14],
        ),
        ("box_head.dense2.weight", vec![5, 256]),
    ] {
        let dir = Scratch::new("owl2-misshapen");
        let src = owl2_checkpoint(dir.path(), &OWL2_MINI, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("owl2-mini-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn an_f32_checkpoint_served_as_stored_is_its_bf16_deployment() {
    // A weight stored wider than the deployment computes is read over to it
    // at load.
    let dir = Scratch::new("owl2-stored-wide");
    let src = owl2_checkpoint(dir.path(), &OWL2_MINI, |_| {});
    let alike = gate_as_stored("owl2-mini-bf16-kv-bf16", MINI, &src, None)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}
