//! The GigaChat-4 family's closure: every older deployment of the
//! `gigachat4` package is served by the program of its size, gated weight
//! by weight (`gate`) on a fixture of its checkpoint as the releases store
//! it (block FP8, widened where the deployment does not keep it) and, but
//! for the FP8 deployments, bf16 too; imported to its one dtype as its
//! target (`gate_by_target`); the bf16 ones served as the bf16 fixture
//! stores them (`gate_as_stored`).

use crate::equivalence::altered::altered_gate;
use crate::equivalence::gigachat4::{
    GIGACHAT4_37B, GIGACHAT4_708B, GIGACHAT4_MINI, gigachat4_checkpoint,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const MINI: &str = "gigachat4_mini.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0, 0);
    for fp8 in [false, true] {
        for d in crate::equivalence::retired::older_of("gigachat4") {
            let (entry, c) = match d.model.id.as_str() {
                "gigachat4-37b-a4b" => ("gigachat4_37b_a4b.poem", GIGACHAT4_37B),
                "gigachat4-708b-a41b" => ("gigachat4_708b_a41b.poem", GIGACHAT4_708B),
                "gigachat4-mini" => (MINI, GIGACHAT4_MINI),
                id => panic!("`{}`: no program serves `{id}`", d.name),
            };
            if d.deploy.weights[0].dtype == poem::Dtype::E4m3tile128 && !fp8 {
                // The older package reads a block-FP8 deployment's codes
                // and scales as the FP8 release stores them, from no other
                // checkpoint.
                continue;
            }
            let dir = Scratch::new("gigachat4");
            let src = gigachat4_checkpoint(dir.path(), &c, fp8, |_| {});
            let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.0 += 1;
            let alike =
                gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
            // The release's FP8 is what an FP8 deployment serves, but for the
            // MLA's `kv_b_proj`, stored FP8 and held bf16 by both.
            let stored = if fp8 {
                poem::Dtype::E4m3tile128
            } else {
                poem::Dtype::Bf16
            };
            if d.deploy.weights[0].dtype == stored {
                let alike =
                    gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{}: {alike:?}", d.name);
                gated.2 += 1;
            }
        }
    }
    // The older package's seven deployments on the FP8 fixture, the five
    // not FP8 on the bf16 one too; the three bf16 ones and the two FP8 ones
    // served as stored.
    assert_eq!(gated, (12, 12, 5));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("gigachat4-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_inter = 512", "moe_inter = 768")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_mla_layer_placed_otherwise_is_caught() {
    let why = altered_gate("gigachat4-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("mla_every = 4", "mla_every = 2")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn four_bit_codes_on_the_dense_weights_are_caught() {
    let why = gate_with("gigachat4-mini-u4g64-kv-bf16", MINI, None, None, |knobs| {
        for p in knobs.precisions.values_mut() {
            p.dtype = poem::Dtype::U4g64;
        }
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.layers.1.mlp.experts.3.up_proj.weight",
            vec![768, 2560],
        ),
        ("model.layers.3.self_attn.kv_b_proj.weight", vec![2048, 512]),
        (
            "model.layers.0.self_attn.in_proj_qkvz.weight",
            vec![8192, 2560],
        ),
    ] {
        let dir = Scratch::new("gigachat4-misshapen");
        let src = gigachat4_checkpoint(dir.path(), &GIGACHAT4_MINI, false, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("gigachat4-mini-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn an_fp8_checkpoint_served_as_bf16_is_caught() {
    let dir = Scratch::new("gigachat4-stored-otherwise");
    let src = gigachat4_checkpoint(dir.path(), &GIGACHAT4_MINI, true, |_| {});
    let why = gate_as_stored("gigachat4-mini-bf16-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}
