//! Qwen 3.6 35B-A3B's miniature as a program: its routed experts read from
//! Transformers', MLX's and ModelOpt's checkpoints, and its activations
//! quantized by group, as the older deployments quantize them weight by
//! weight.

use poem_ir::ActQuant;

use crate::equivalence::{Layout, Qwen35, Scratch, gate, gate_with, qwen35_checkpoint_with};

const ENTRY: &str = "qwen36_35b_a3b_mini.poem";

/// The miniature's dimensions: five layers, sixteen experts.
pub(crate) const A3B_MINI: Qwen35 = Qwen35 {
    vocab: 248320,
    hidden: 2048,
    layers: 5,
    attn_every: 4,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    k_heads: 16,
    v_heads: 32,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 512,
    tied: false,
    vision: None,
    mtp: false,
    eagle: false,
    routed: Some((16, 512)),
    dflash: None,
};

/// ModelOpt's mix: experts NVFP4 (against NVFP4 activations, or not),
/// projections FP8 against e4m3 activations, the rest bf16.
const MIXED: [&str; 3] = [
    "qwen36-35b-a3b-mini-bf16-nvfp4-e4m3tile128a8-kv-e4m3",
    "qwen36-35b-a3b-mini-bf16-nvfp4-e4m3tile128a8-kv-bf16",
    "qwen36-35b-a3b-mini-bf16-nvfp4a4-e4m3tile128a8-kv-e4m3",
];

fn checkpoint(dir: &Scratch, layout: Layout) -> ztensor::Source {
    qwen35_checkpoint_with(dir.path(), &A3B_MINI, layout, |_| {})
}

/// The ModelOpt checkpoint, its tensor `name` stored at `shape`.
fn misshapen(dir: &Scratch, name: &str, shape: &[u64]) -> ztensor::Source {
    qwen35_checkpoint_with(dir.path(), &A3B_MINI, Layout::ModelOpt, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("the fixture holds `{name}`"));
        held.1 = shape.to_vec();
    })
}

#[test]
fn qwen36_a3b_mini_serves_as_its_older_deployments_do() {
    for layout in [Layout::Hf, Layout::Mlx] {
        let dir = Scratch::new("a3b-mini");
        let src = checkpoint(&dir, layout);
        let alike = gate("qwen36-35b-a3b-mini-u4g64-kv-bf16", ENTRY, Some(&src), None)
            .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
        assert!(alike.contract, "{layout:?}: {alike:?}");
    }
    let dir = Scratch::new("a3b-mini-modelopt");
    let src = checkpoint(&dir, Layout::ModelOpt);
    for deployment in MIXED {
        let alike = gate(deployment, ENTRY, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn a_routed_program_declares_its_experts_and_projections_groups() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY,
    )
    .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.mlp.gate"], "experts");
    assert_eq!(groups["layers.3.attn.o_proj"], "proj");
    assert_eq!(groups["layers.0.gdn.in_qkv"], "proj");
    // The router and the shared expert's gate are the group `router`, the
    // recurrences' beta and alpha `ba`, the table `table`: an import lays
    // them out apart; the shared expert is `shared`, its activations
    // quantized apart from the routed experts'. The norms are in none.
    assert_eq!(groups["layers.0.mlp.router"], "router");
    assert_eq!(groups["layers.0.mlp.shared_gate"], "router");
    assert_eq!(groups["layers.0.gdn.in_b"], "ba");
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["layers.0.mlp.shared.gate"], "shared");
    for ungrouped in ["final_norm.w", "layers.0.mixer_norm.w"] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    // NVFP4 experts read against bf16 activations where the deployment
    // quantizes them to NVFP4.
    let why = gate_with(MIXED[2], ENTRY, None, None, |knobs| {
        knobs.act.remove("experts");
    })
    .unwrap_err();
    assert!(why.contains(ENTRY), "{why}");
    // And quantized where it reads them as they are.
    let why = gate_with(MIXED[0], ENTRY, None, None, |knobs| {
        knobs.act.insert("experts".to_string(), ActQuant::Nvfp4);
    })
    .unwrap_err();
    assert!(why.contains(ENTRY), "{why}");
}

#[test]
fn an_act_knob_naming_no_declared_group_is_refused() {
    let why = gate_with(MIXED[0], ENTRY, None, None, |knobs| {
        knobs
            .act
            .insert("attention".to_string(), ActQuant::E4m3 { gran: 128 });
    })
    .unwrap_err();
    assert!(why.contains("names the group `attention`"), "{why}");
}

#[test]
fn activations_stated_by_weight_and_by_group_are_refused() {
    let why = gate_with(MIXED[0], ENTRY, None, None, |knobs| {
        let o = knobs
            .precisions
            .get_mut("layers.3.attn.o_proj")
            .expect("the deployment states the projection's precision");
        o.act = Some(ActQuant::E4m3 { gran: 128 });
    })
    .unwrap_err();
    assert!(why.contains("for its group `proj` too"), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "model.language_model.layers";
    for (name, shape) in [
        // An expert's NVFP4 codes, its e4m3 scales a 32 not a 16, and its
        // tensor scale two values not one.
        (
            format!("{p}.0.mlp.experts.3.up_proj.weight"),
            vec![512, 2048],
        ),
        (
            format!("{p}.0.mlp.experts.3.up_proj.weight_scale"),
            vec![512, 64],
        ),
        (
            format!("{p}.0.mlp.experts.3.up_proj.weight_scale"),
            vec![256, 128],
        ),
        (
            format!("{p}.0.mlp.experts.3.up_proj.weight_scale_2"),
            vec![2],
        ),
        // The shared expert's and the head's scales.
        (
            format!("{p}.0.mlp.shared_expert.down_proj.weight_scale"),
            vec![2048, 16],
        ),
        ("lm_head.weight_scale".to_string(), vec![248320, 64]),
        // A projection's FP8 codes, half its columns, and its scale, 512
        // values not one.
        (format!("{p}.3.self_attn.o_proj.weight"), vec![2048, 2048]),
        (format!("{p}.3.self_attn.o_proj.weight_scale"), vec![16, 32]),
    ] {
        let dir = Scratch::new("a3b-mini-misshapen");
        let src = misshapen(&dir, &name, &shape);
        let why = gate(MIXED[0], ENTRY, Some(&src), None).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}
