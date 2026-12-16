//! The Gemma 2 family's closure: every older deployment of the `gemma2`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`), and
//! read from a release's bf16 as stored (`gate_as_stored`) where it serves
//! bf16; and a program that differs from it is caught.

use std::collections::BTreeMap;

use crate::equivalence::gemma::{Gemma2, gemma2_checkpoint, gemma2_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, Gemma2); 4] = [
    (
        "gemma2-2b",
        "gemma2_2b.poem",
        Gemma2 {
            vocab: 256_000,
            hidden: 2304,
            layers: 26,
            q_heads: 8,
            kv_heads: 4,
            head_dim: 256,
            inter: 9216,
        },
    ),
    (
        "gemma2-9b",
        "gemma2_9b.poem",
        Gemma2 {
            vocab: 256_000,
            hidden: 3584,
            layers: 42,
            q_heads: 16,
            kv_heads: 8,
            head_dim: 256,
            inter: 14336,
        },
    ),
    (
        "gemma2-27b",
        "gemma2_27b.poem",
        Gemma2 {
            vocab: 256_000,
            hidden: 4608,
            layers: 46,
            q_heads: 32,
            kv_heads: 16,
            head_dim: 128,
            inter: 36864,
        },
    ),
    (
        "gemma2-mini",
        "gemma2_mini.poem",
        Gemma2 {
            vocab: 4096,
            hidden: 256,
            layers: 4,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 128,
            inter: 512,
        },
    ),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let sizes: BTreeMap<&str, (&str, Gemma2)> = SIZES
        .iter()
        .map(|(id, entry, c)| (*id, (*entry, *c)))
        .collect();
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gemma2"))
    {
        let id = d.model.id.as_str();
        let (entry, c) = sizes
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = Scratch::new("gemma2");
        let src = gemma2_checkpoint(dir.path(), c);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        weighed += 1;
        let alike =
            gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        targeted += 1;
        // A release stores bf16: the bf16 deployments serve it as stored.
        if d.deploy
            .weights
            .iter()
            .all(|w| w.dtype == poem::Dtype::Bf16)
        {
            gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            stored += 1;
        }
    }
    // The older package's 7 deployments: each size bf16 and u4g64, the
    // miniature bf16.
    assert_eq!((weighed, targeted, stored), (7, 7, 4));
}

#[test]
fn a_size_stated_a_width_off_is_caught_by_its_leaf() {
    // The 2B gated as the 9B: their graphs part at the first projection.
    let why = gate("gemma2-9b-bf16-kv-bf16", "gemma2_2b.poem", None, None).unwrap_err();
    assert!(
        why.contains("gemma2_2b.poem") && why.contains("differs"),
        "{why}"
    );
}

#[test]
fn a_checkpoint_missing_a_weight_is_refused() {
    let (_, entry, c) = SIZES[3];
    let dir = Scratch::new("gemma2-missing");
    let src = gemma2_checkpoint_with(dir.path(), &c, |tensors| {
        tensors.retain(|t| t.0 != "model.layers.2.mlp.up_proj.weight");
    });
    let why = gate("gemma2-mini-bf16-kv-bf16", entry, Some(&src), None).unwrap_err();
    assert!(why.contains("model.layers.2.mlp.up_proj.weight"), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_u4g64_deployment_is_caught() {
    let (_, entry, c) = SIZES[0];
    let dir = Scratch::new("gemma2-stored");
    let src = gemma2_checkpoint(dir.path(), &c);
    let why = gate_as_stored("gemma2-2b-u4g64-kv-bf16", entry, &src, None).unwrap_err();
    assert!(why.contains(entry), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let (_, entry, c) = SIZES[3];
    let dir = Scratch::new("gemma2-extent");
    let name = "model.layers.1.self_attn.o_proj.weight";
    let src = gemma2_checkpoint_with(dir.path(), &c, |tensors| {
        let held = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        held.1 = vec![c.hidden, c.q_heads * c.head_dim / 2];
    });
    let why = gate("gemma2-mini-bf16-kv-bf16", entry, Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn a_kv_dtype_other_than_the_deployment_s_is_caught() {
    let why = gate_with(
        "gemma2-2b-bf16-kv-bf16",
        "gemma2_2b.poem",
        None,
        None,
        |knobs| {
            knobs.kv = Some(poem::Dtype::E4m3);
        },
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
