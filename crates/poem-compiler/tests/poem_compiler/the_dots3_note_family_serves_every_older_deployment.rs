//! The Dots3 NOTE family's closure: every older deployment of the
//! `dots3_note` package is served by the program of its size, gated weight
//! by weight (`gate`), each reading a fixture of its checkpoint (bf16, as
//! released); the one-dtype deployments imported to that dtype as their
//! target (`gate_by_target`); the bf16 one served as the fixture stores it
//! (`gate_as_stored`).

use crate::equivalence::altered::altered_gate;
use crate::equivalence::dots3_note::dots3_note_checkpoint;
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const ENTRY: &str = "dots3_note_prev.poem";
const MINI: &str = "dots3_note_prev_mini.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let whole = Scratch::new("dots3-note");
    let src = dots3_note_checkpoint(whole.path(), 46, 256, |_| {});
    let mini = Scratch::new("dots3-note-mini");
    let mini_src = dots3_note_checkpoint(mini.path(), 6, 16, |_| {});
    let mut gated = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "dots3_note"))
    {
        let (entry, src) = match d.model.id.as_str() {
            "dots3-note" => (ENTRY, &src),
            "dots3-note-mini" => (MINI, &mini_src),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let alike = gate(&d.name, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        // A deployment importing to two dtypes (4-bit codes, 2-bit ones on
        // the routed experts) states no one target.
        if d.deploy.weights.len() == 1 {
            let alike =
                gate_by_target(&d.name, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
        }
        if d.deploy.weights[0].dtype == poem::Dtype::Bf16 {
            let alike = gate_as_stored(&d.name, entry, src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.2 += 1;
        }
    }
    // The older package's four deployments.
    assert_eq!(gated, (4, 3, 1));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("dots3-note-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_inter = 1536", "moe_inter = 2048")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn full_layers_other_than_the_release_s_are_caught() {
    let why = altered_gate("dots3-note-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("full_layers = [0, 1, 5]", "full_layers = [0, 1, 4]")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.layers.2.mlp.experts.5.up_proj.weight",
            vec![1024, 5120],
        ),
        ("model.layers.1.self_attn.indexer.wk.weight", vec![64, 5120]),
    ] {
        let dir = Scratch::new("dots3-note-misshapen");
        let src = dots3_note_checkpoint(dir.path(), 6, 16, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("dots3-note-mini-u4g64-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_checkpoint_served_as_4_bit_codes_is_caught() {
    let dir = Scratch::new("dots3-note-stored-otherwise");
    let src = dots3_note_checkpoint(dir.path(), 6, 16, |_| {});
    let why = gate_as_stored("dots3-note-mini-u4g64-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}
