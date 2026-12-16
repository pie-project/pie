//! The LFM3 family's closure: every older deployment of the `lfm3` package
//! is served by the program of its size, read from a checkpoint of the
//! release's widths and depth as its release stores it (Hugging Face's bf16,
//! or mlx_lm's 4-bit export), gated weight by weight (`gate`), imported to
//! its one dtype as its target (`gate_by_target`) and served as stored
//! (`gate_as_stored`).

use poem::star::{Program, Source};
use poem_ir::ActQuant;

use crate::equivalence::gpt2::{program_edited, traced_difference};
use crate::equivalence::lfm3::{Lfm3, Lfm3Layout, lfm3_checkpoint, lfm3_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const RELEASE: Lfm3 = Lfm3 { layers: 24 };

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry).unwrap()
}

#[test]
fn every_older_lfm3_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "lfm3"))
    {
        let entry = match d.model.id.as_str() {
            "lfm3-1.7b" => "lfm3_1p7b.poem",
            "lfm3-1.7b-mini" => "lfm3_1p7b_mini.poem",
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let layout = match d.deploy.weights[0].dtype {
            poem::Dtype::Bf16 => Lfm3Layout::Hf,
            poem::Dtype::U4g64 => Lfm3Layout::MlxU4,
            other => panic!("`{}`: no release stores {other:?}", d.name),
        };
        // A miniature reads the whole release's first layers.
        let dir = Scratch::new("lfm3");
        let src = lfm3_checkpoint(dir.path(), &RELEASE, layout);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract && alike.lanes >= 1, "{}: {alike:?}", d.name);
        weighed += 1;
        // Imported to its target from the bf16 release.
        let dir = Scratch::new("lfm3-target");
        let bf16 = lfm3_checkpoint(dir.path(), &RELEASE, Lfm3Layout::Hf);
        let alike =
            gate_by_target(&d.name, entry, Some(&bf16), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        targeted += 1;
        let alike = gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        stored += 1;
    }
    assert_eq!((weighed, targeted, stored), (4, 4, 4));
}

#[test]
fn lfm3_declares_its_projections_and_table_groups() {
    let program = program("lfm3_1p7b_mini.poem");
    let groups = program.groups();
    assert_eq!(groups["embed"], "table");
    for proj in [
        "layers.0.conv.in_proj",
        "layers.0.mlp.gate",
        "layers.2.attn.gate_proj",
        "layers.2.attn.q_proj",
    ] {
        assert_eq!(groups[proj], "proj", "{proj}");
    }
    for ungrouped in [
        "layers.0.conv.conv",
        "final_norm.w",
        "layers.2.attn.q_norm.w",
    ] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
    assert!(program.parts().next().is_none());
}

#[test]
fn an_lfm3_entry_stating_a_wrong_width_is_caught() {
    // A 128-token window, not 256: the miniature's layer 4 slides.
    let program = program_edited("lfm3_1p7b_mini.poem", "window = 256", "window = 128");
    assert!(traced_difference("lfm3-1.7b-mini-bf16-kv-bf16", &program).is_some());
    let program = program_edited("lfm3_1p7b_mini.poem", "conv_width = 7", "conv_width = 3");
    assert!(traced_difference("lfm3-1.7b-mini-bf16-kv-bf16", &program).is_some());
}

#[test]
fn an_lfm3_miniature_against_the_whole_model_is_caught() {
    let why = gate("lfm3-1.7b-bf16-kv-bf16", "lfm3_1p7b_mini.poem", None, None).unwrap_err();
    assert!(why.contains("lfm3_1p7b_mini.poem"), "{why}");
}

/// No LFM3 deployment quantizes its activations, and none of its dtypes
/// (bf16, u4g64) forms an acted pair with e4m3 activations: a group's `act`
/// pairs with no member and reads its activations as they are.
#[test]
fn lfm3_activations_pair_with_none_of_its_dtypes() {
    let alike = gate_with(
        "lfm3-1.7b-mini-u4g64-kv-bf16",
        "lfm3_1p7b_mini.poem",
        None,
        None,
        |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .insert("proj".to_string(), ActQuant::E4m3 { gran: 128 });
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.lanes >= 1, "{alike:?}");
}

#[test]
fn an_lfm3_checkpoint_missing_a_layer_s_weight_is_refused() {
    let dir = Scratch::new("lfm3-missing");
    let src = lfm3_checkpoint_with(dir.path(), &RELEASE, Lfm3Layout::Hf, |tensors| {
        tensors.retain(|t| t.0 != "model.layers.2.self_attn.gate_proj.weight");
    });
    let why = gate(
        "lfm3-1.7b-mini-bf16-kv-bf16",
        "lfm3_1p7b_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("gate_proj"), "{why}");
}

#[test]
fn an_lfm3_quantized_plane_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        // A projection's scales a 32, not a 64.
        (
            "language_model.model.layers.0.conv.out_proj.scales",
            vec![2048, 64],
        ),
        // Its codes a row short of their scales (half as wide would be
        // 2-bit codes, a legible import).
        (
            "language_model.model.layers.2.self_attn.q_proj.weight",
            vec![2047, 256],
        ),
    ] {
        let dir = Scratch::new("lfm3-misshapen");
        let src = lfm3_checkpoint_with(dir.path(), &RELEASE, Lfm3Layout::MlxU4, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "lfm3-1.7b-mini-u4g64-kv-bf16",
            "lfm3_1p7b_mini.poem",
            Some(&src),
            None,
        )
        .expect_err(name);
        assert!(
            why.contains("does not import")
                || why.contains("does not plan")
                || why.contains("tells no precisions"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_lfm3_release_served_as_its_4_bit_deployment_is_caught() {
    let dir = Scratch::new("lfm3-stored-otherwise");
    let src = lfm3_checkpoint(dir.path(), &RELEASE, Lfm3Layout::Hf);
    let why = gate_as_stored("lfm3-1.7b-u4g64-kv-bf16", "lfm3_1p7b.poem", &src, None).unwrap_err();
    assert!(why.contains("lfm3_1p7b.poem"), "{why}");
}

#[test]
fn a_bf16_projection_among_4_bit_ones_served_as_stored_is_caught() {
    // One MLP leg stored bf16 in mlx_lm's export: served as stored, it is
    // held bf16 where the deployment holds it 4-bit. (No LFM3 weight joins
    // legs, so no leaf reads two dtypes at once.)
    let dir = Scratch::new("lfm3-two");
    let leg = "language_model.model.layers.0.feed_forward.w1";
    let src = lfm3_checkpoint_with(dir.path(), &RELEASE, Lfm3Layout::MlxU4, |tensors| {
        tensors.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        tensors.push((format!("{leg}.weight"), vec![7680, 2048], "BF16"));
    });
    let why = gate_as_stored(
        "lfm3-1.7b-mini-u4g64-kv-bf16",
        "lfm3_1p7b_mini.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("lfm3_1p7b_mini.poem"), "{why}");
}
