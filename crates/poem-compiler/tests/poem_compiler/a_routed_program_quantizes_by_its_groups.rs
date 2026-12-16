//! Qwen 3.6 35B-A3B's miniature as a program: its routed experts read from
//! Transformers', MLX's and ModelOpt's checkpoints, and its activations
//! quantized by group.

use poem::star::Knobs;
use poem::{Dtype, Platform};
use poem_ir::ActQuant;

use crate::equivalence::{
    Layout, Qwen35, Scratch, imported, loads, program, qwen35_checkpoint_with, served,
};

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
fn qwen36_a3b_mini_reads_each_release_s_experts() {
    for layout in [Layout::Hf, Layout::Mlx] {
        let dir = Scratch::new("a3b-mini");
        let src = checkpoint(&dir, layout);
        let d = imported(ENTRY, Dtype::U4g64.into(), &[], None)
            .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
        loads(&d, &src).unwrap_or_else(|e| panic!("{layout:?}: {e}"));
    }
    let dir = Scratch::new("a3b-mini-modelopt");
    let src = checkpoint(&dir, Layout::ModelOpt);
    let d = served(ENTRY, &src).unwrap_or_else(|e| panic!("{e}"));
    loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_routed_program_declares_its_experts_and_projections_groups() {
    let program = program(ENTRY);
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

/// The knobs ModelOpt's mix is served by: each weight as it is stored, and
/// the activations of `act`'s groups quantized.
fn mixed(act: &[(&str, ActQuant)]) -> Knobs {
    let dir = Scratch::new("a3b-mini-knobs");
    let src = checkpoint(&dir, Layout::ModelOpt);
    Knobs {
        compute: Some(Dtype::Bf16),
        precisions: program(ENTRY).stored_precisions(&src).unwrap(),
        act: Some(act.iter().map(|(g, a)| ((*g).to_string(), *a)).collect()),
        ..Knobs::default()
    }
}

#[test]
fn activations_are_quantized_by_the_group_stated() {
    let text = |act: &[(&str, ActQuant)]| {
        let trace = program(ENTRY)
            .trace("m", Platform::Cuda, &mixed(act))
            .unwrap_or_else(|e| panic!("{e:#}"));
        poem_ir::canon::normal(&trace)
    };
    let plain = text(&[]);
    let experts = text(&[("experts", ActQuant::Nvfp4)]);
    let proj = text(&[("proj", ActQuant::E4m3 { gran: 128 })]);
    assert_ne!(plain, experts);
    assert_ne!(plain, proj);
    assert_ne!(experts, proj);
}

#[test]
fn an_act_knob_naming_no_declared_group_is_refused() {
    let knobs = mixed(&[("attention", ActQuant::E4m3 { gran: 128 })]);
    let why = program(ENTRY)
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_err();
    assert!(
        format!("{why:#}").contains("names the group `attention`"),
        "{why:#}"
    );
}

#[test]
fn activations_stated_by_weight_and_by_group_are_refused() {
    let mut knobs = mixed(&[("proj", ActQuant::E4m3 { gran: 128 })]);
    knobs
        .precisions
        .get_mut("layers.3.attn.o_proj")
        .expect("the checkpoint tells the projection's precision")
        .act = Some(ActQuant::E4m3 { gran: 128 });
    let why = program(ENTRY)
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_err();
    assert!(
        format!("{why:#}").contains("for its group `proj` too"),
        "{why:#}"
    );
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
        // values not one, at extents no block reads: one factor a 128-square
        // block ([16, 32]) is compressed-tensors' block FP8, and read.
        (format!("{p}.3.self_attn.o_proj.weight"), vec![2048, 2048]),
        (format!("{p}.3.self_attn.o_proj.weight_scale"), vec![32, 16]),
    ] {
        let dir = Scratch::new("a3b-mini-misshapen");
        let src = misshapen(&dir, &name, &shape);
        let caught = match served(ENTRY, &src) {
            Ok(d) => loads(&d, &src).is_err(),
            Err(_) => true,
        };
        assert!(caught, "{name} at {shape:?} is read");
    }
}
