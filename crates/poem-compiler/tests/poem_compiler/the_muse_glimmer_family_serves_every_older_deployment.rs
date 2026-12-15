//! The Muse Glimmer family's closure: every older deployment of the
//! `muse_glimmer` package is served by the program of its size, gated
//! weight by weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`) and, read from a fixture of its release's layout,
//! served as that checkpoint stores it (`gate_as_stored`).

use std::collections::BTreeMap;

use crate::equivalence::diffusion::acts_quantized;
use crate::equivalence::muse::{Glimmer, MuseLayout, glimmer_checkpoint, glimmer_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 3] = [
    ("muse-glimmer-30b", "muse_glimmer_30b.poem"),
    (
        "muse-glimmer-30b-mini-l24",
        "muse_glimmer_30b_mini_l24.poem",
    ),
    ("muse-glimmer-30b-mini-l8", "muse_glimmer_30b_mini_l8.poem"),
];

/// Muse Glimmer 30B's widths at `layers` layers.
const fn glimmer(layers: u64) -> Glimmer {
    Glimmer {
        vocab: 202_048,
        hidden: 6656,
        layers,
        q_heads: 32,
        kv_heads: 2,
        head_dim: 128,
        inter: 19_968,
    }
}

/// The layout a deployment's release is stored in: bf16 under Hugging
/// Face's names, mlx-community's 4-bit under MLX's.
fn layout(d: &poem_compiler::catalog::Deployment) -> MuseLayout {
    if d.deploy
        .weights
        .iter()
        .any(|w| w.dtype == poem::Dtype::U4g64)
    {
        MuseLayout::MlxU4
    } else {
        MuseLayout::Hf
    }
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "muse_glimmer"))
    {
        let id = d.model.id.as_str();
        let entry = moved
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let layers = d.deploy.layers.map_or(
            match id {
                "muse-glimmer-30b-mini-l24" => 24,
                "muse-glimmer-30b-mini-l8" => 8,
                _ => 52,
            },
            u64::from,
        );
        // A fixture of the release at the size's depth: its tensors at full
        // width, the miniature's reads its first layers'.
        let dir = Scratch::new("muse-glimmer");
        let src = glimmer_checkpoint(dir.path(), &glimmer(layers), layout(d));
        gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
        gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        stored += 1;
    }
    assert_eq!((weighed, targeted, stored), (5, 5, 5));
}

#[test]
fn a_wrong_width_in_the_entry_is_caught_by_the_leaf() {
    // The 30B program against the miniature's deployment: its layers differ.
    let why = gate(
        "muse-glimmer-30b-mini-l8-bf16-kv-bf16",
        "muse_glimmer_30b.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("muse_glimmer_30b.poem"), "{why}");
}

#[test]
fn a_projection_stored_at_another_width_is_refused() {
    let dir = Scratch::new("muse-glimmer-narrow");
    let src = glimmer_checkpoint_with(dir.path(), &glimmer(8), MuseLayout::Hf, |t| {
        let gate = t
            .iter_mut()
            .find(|(n, _, _)| n == "model.language_model.layers.3.self_attn.gate_proj.weight")
            .expect("the fixture holds layer 3's gate");
        gate.1[0] -= 128;
    });
    let why = gate(
        "muse-glimmer-30b-mini-l8-bf16-kv-bf16",
        "muse_glimmer_30b_mini_l8.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("gate_proj"), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_4_bit_deployment_is_caught() {
    let dir = Scratch::new("muse-glimmer-bf16-as-u4");
    let src = glimmer_checkpoint(dir.path(), &glimmer(52), MuseLayout::Hf);
    let why = gate_as_stored(
        "muse-glimmer-30b-u4g64-kv-bf16",
        "muse_glimmer_30b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("muse_glimmer_30b.poem"), "{why}");
}

#[test]
fn a_weight_quantizing_activations_the_deployment_does_not_is_caught() {
    let why = gate_with(
        "muse-glimmer-30b-bf16-kv-bf16",
        "muse_glimmer_30b.poem",
        None,
        None,
        acts_quantized,
    )
    .unwrap_err();
    assert!(why.contains("muse_glimmer_30b.poem"), "{why}");
}

#[test]
fn legs_of_one_weight_at_two_dtypes_are_refused() {
    // One MLX 4-bit projection beside its bf16 neighbours, under names
    // the 4-bit deployment reads: the import refuses the bf16 leg as codes.
    let dir = Scratch::new("muse-glimmer-mixed");
    let src = glimmer_checkpoint_with(dir.path(), &glimmer(8), MuseLayout::MlxU4, |t| {
        let at = t
            .iter()
            .position(|(n, _, _)| n == "language_model.model.layers.0.mlp.up_proj.weight")
            .expect("the fixture holds layer 0's up");
        t[at] = (t[at].0.clone(), vec![19_968, 6656], "BF16");
    });
    let why = gate(
        "muse-glimmer-30b-mini-l8-u4g64-kv-bf16",
        "muse_glimmer_30b_mini_l8.poem",
        Some(&src),
        None,
    );
    assert!(why.is_err(), "a bf16 leg among 4-bit codes is read");
}
