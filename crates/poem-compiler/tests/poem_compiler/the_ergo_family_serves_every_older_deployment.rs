//! The Ergo family's closure: every older deployment of the `ergo` package
//! is served by the program of its size, gated weight by weight (`gate`),
//! each reading a fixture of the checkpoint it was made for: bf16 for the
//! bf16 deployments, the release's MXFP4 routed experts for the
//! `[bf16, mxfp4]` ones. The one-dtype deployments are also imported to that
//! dtype as their target (`gate_by_target`), and every deployment is served
//! as its fixture stores it (`gate_as_stored`).

use crate::equivalence::altered::altered_gate;
use crate::equivalence::ergo::{ERGO_1P1T, ERGO_MINI, ergo_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const ENTRY: &str = "ergo_1p1t.poem";
const MINI: &str = "ergo_mini.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "ergo"))
    {
        let (entry, c) = match d.model.id.as_str() {
            "ergo-1.1t" => (ENTRY, ERGO_1P1T),
            "ergo-mini" => (MINI, ERGO_MINI),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let mxfp4 = d.deploy.weights.len() == 2;
        let dir = Scratch::new("ergo");
        let src = ergo_checkpoint(dir.path(), &c, mxfp4, |_| {});
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        if !mxfp4 {
            let alike =
                gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
        }
        let alike = gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.2 += 1;
    }
    // The older package's four deployments (bf16, and bf16 beside MXFP4
    // routed experts; the size and its miniature).
    assert_eq!(gated, (4, 2, 4));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("ergo-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_inter = 1024", "moe_inter = 1536")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        ("layers.1.feed_forward.up_proj", vec![16, 1024, 512]),
        ("layers.0.attention.wqkv.weight", vec![2048, 2048]),
    ] {
        let dir = Scratch::new("ergo-misshapen");
        let src = ergo_checkpoint(dir.path(), &ERGO_MINI, true, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("ergo-mini-bf16-mxfp4-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_checkpoint_served_as_mxfp4_experts_is_caught() {
    let dir = Scratch::new("ergo-stored-otherwise");
    let src = ergo_checkpoint(dir.path(), &ERGO_MINI, false, |_| {});
    let why = gate_as_stored("ergo-mini-bf16-mxfp4-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}
