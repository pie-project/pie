//! The InfiX family's closure: every older deployment of the `infix`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and imported to its one dtype as its target (`gate_by_target`),
//! each reading fixtures of the release's checkpoint (its experts apart, and
//! stacked); the bf16 ones served as stored (`gate_as_stored`).

use poem_ir::ActQuant;

use crate::equivalence::altered::{acts_set_apart, altered_gate};
use crate::equivalence::infix::{infix_checkpoint, infix_v1, infix_v1_mini};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const ENTRY: &str = "infix_v1.poem";
const MINI: &str = "infix_v1_mini.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0, 0);
    for stacked in [false, true] {
        let whole = Scratch::new("infix");
        let mini = Scratch::new("infix-mini");
        let whole = infix_checkpoint(whole.path(), &infix_v1(), stacked, |_| {});
        let mini = infix_checkpoint(mini.path(), &infix_v1_mini(), stacked, |_| {});
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.package().is_some_and(|p| p.name() == "infix"))
        {
            let (entry, src) = match d.model.id.as_str() {
                "infix-v1" => (ENTRY, &whole),
                "infix-v1-mini" => (MINI, &mini),
                id => panic!("`{}`: no program serves `{id}`", d.name),
            };
            let alike = gate(&d.name, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.0 += 1;
            let alike =
                gate_by_target(&d.name, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.1 += 1;
            if d.deploy.weights[0].dtype == poem::Dtype::Bf16 {
                let alike =
                    gate_as_stored(&d.name, entry, src, None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{}: {alike:?}", d.name);
                gated.2 += 1;
            }
        }
    }
    // The older package's four deployments, each over both layouts.
    assert_eq!(gated, (8, 8, 4));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("infix-v1-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("swa_qk_dim = 192", "swa_qk_dim = 128")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

/// A group's activations are quantized for the members they form a product
/// with only. The family's older deployments hold none (bf16 and 4-bit
/// codes), so there NVFP4 activations change nothing; over NVFP4 experts
/// they do.
#[test]
fn the_experts_activations_are_quantized_where_a_product_takes_them_so() {
    let apart = |dtype| {
        let deployment = "infix-v1-mini-u4g64-kv-bf16";
        acts_set_apart(deployment, MINI, "experts", dtype, ActQuant::Nvfp4)
            .unwrap_or_else(|e| panic!("{e}"))
    };
    assert_eq!(apart(poem::Dtype::U4g64), None);
    assert!(apart(poem::Dtype::Nvfp4).is_some());
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (stacked, name, shape) in [
        (
            false,
            "model.layers.2.mlp.experts.5.up_proj.weight",
            vec![256, 2048],
        ),
        (
            true,
            "model.layers.2.moe.down_proj.weight",
            vec![16, 2048, 256],
        ),
        (
            false,
            "model.layers.1.self_attn.k_proj.weight",
            vec![512, 2048],
        ),
    ] {
        let dir = Scratch::new("infix-misshapen");
        let src = infix_checkpoint(dir.path(), &infix_v1_mini(), stacked, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("infix-v1-mini-u4g64-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_checkpoint_served_as_4_bit_codes_is_caught() {
    let dir = Scratch::new("infix-stored-otherwise");
    let src = infix_checkpoint(dir.path(), &infix_v1_mini(), false, |_| {});
    let why = gate_as_stored("infix-v1-mini-u4g64-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_bank_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("infix-stored-two");
    let src = infix_checkpoint(dir.path(), &infix_v1_mini(), false, |tensors| {
        let leg = tensors
            .iter_mut()
            .find(|t| t.0 == "model.layers.1.mlp.experts.3.up_proj.weight")
            .unwrap();
        leg.2 = "F32";
    });
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
