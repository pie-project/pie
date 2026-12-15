//! The MiniCPM-5 family's closure: every older deployment of the `minicpm5`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and imported to its one dtype as its target (`gate_by_target`),
//! each reading a fixture of the release's checkpoint; the bf16 ones served
//! as the release stores it (`gate_as_stored`).

use poem_ir::ActQuant;

use crate::equivalence::altered::{acts_set_apart, altered_gate};
use crate::equivalence::minicpm5::{minicpm5_15b, minicpm5_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const ENTRY: &str = "minicpm5_15b_a2p5b.poem";
const MINI: &str = "minicpm5_15b_a2p5b_mini.poem";

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap()
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let whole = Scratch::new("minicpm5");
    let src = minicpm5_checkpoint(whole.path(), &minicpm5_15b(28, 160), |_| {});
    let mini = Scratch::new("minicpm5-mini");
    let mini_src = minicpm5_checkpoint(mini.path(), &minicpm5_15b(4, 16), |_| {});
    let mut gated = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "minicpm5"))
    {
        // The miniature is its own (synthetic) checkpoint's, its routers
        // as wide as its experts.
        let (entry, src) = match d.model.id.as_str() {
            "minicpm5-15b-a2.5b" => (ENTRY, &src),
            "minicpm5-15b-a2.5b-mini" => (MINI, &mini_src),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let alike = gate(&d.name, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        let alike =
            gate_by_target(&d.name, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.1 += 1;
        // The release is bf16: its bf16 deployments serve it as stored.
        if d.deploy.weights[0].dtype == poem::Dtype::Bf16 {
            let alike = gate_as_stored(&d.name, entry, src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.2 += 1;
        }
    }
    // The older package's four deployments (bf16 and 4-bit codes, the size
    // and its miniature).
    assert_eq!(gated, (4, 4, 2));
}

#[test]
fn a_routed_program_declares_its_groups() {
    let program = program(MINI);
    let groups = program.groups();
    assert_eq!(groups["layers.1.mlp.gate"], "experts");
    assert_eq!(groups["layers.1.mlp.router"], "router");
    assert_eq!(groups["layers.1.mlp.shared.up"], "shared");
    assert_eq!(groups["layers.0.attn.qg_proj"], "proj");
    assert_eq!(groups["embed"], "table");
    assert!(!groups.contains_key("layers.1.mlp.bias"), "{groups:?}");
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("minicpm5-15b-a2.5b-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("moe_inter = 512", "moe_inter = 768")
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
        let deployment = "minicpm5-15b-a2.5b-mini-u4g64-kv-bf16";
        acts_set_apart(deployment, MINI, "experts", dtype, ActQuant::Nvfp4)
            .unwrap_or_else(|e| panic!("{e}"))
    };
    assert_eq!(apart(poem::Dtype::U4g64), None);
    assert!(apart(poem::Dtype::Nvfp4).is_some());
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.layers.2.mlp.experts.5.up_proj.weight",
            vec![256, 2048],
        ),
        ("model.layers.0.self_attn.q_proj.weight", vec![4096, 2048]),
    ] {
        let dir = Scratch::new("minicpm5-misshapen");
        let src = minicpm5_checkpoint(dir.path(), &minicpm5_15b(4, 16), |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "minicpm5-15b-a2.5b-mini-u4g64-kv-bf16",
            MINI,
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

#[test]
fn a_bf16_checkpoint_served_as_4_bit_codes_is_caught() {
    let dir = Scratch::new("minicpm5-stored-otherwise");
    let src = minicpm5_checkpoint(dir.path(), &minicpm5_15b(4, 16), |_| {});
    let why =
        gate_as_stored("minicpm5-15b-a2.5b-mini-u4g64-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_bank_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("minicpm5-stored-two");
    let src = minicpm5_checkpoint(dir.path(), &minicpm5_15b(4, 16), |tensors| {
        let leg = tensors
            .iter_mut()
            .find(|t| t.0 == "model.layers.1.mlp.experts.3.up_proj.weight")
            .unwrap();
        leg.2 = "F32";
    });
    let why = program(MINI).stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
