//! The Gemma 3 family's closure: every older deployment of the `gemma3`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`), and
//! read from a release's bf16 as stored (`gate_as_stored`) where it serves
//! bf16; its tower a part a deployment may serve without; and a program
//! that differs from it is caught.

use std::collections::BTreeMap;

use crate::equivalence::gemma::{Gemma3, gemma3_checkpoint, gemma3_checkpoint_with};
use crate::equivalence::{
    Scratch, added_tokens, gate, gate_as_stored, gate_by_target, gate_with, models,
};

const TOWER: Option<(u64, u64, u64, u64)> = Some((27, 1152, 4304, 64));

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, Gemma3); 5] = [
    (
        "gemma3-1b",
        "gemma3_1b.poem",
        Gemma3 {
            vocab: 262_144,
            hidden: 1152,
            layers: 26,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 256,
            inter: 6912,
            vision: None,
        },
    ),
    (
        "gemma3-4b",
        "gemma3_4b.poem",
        Gemma3 {
            vocab: 262_208,
            hidden: 2560,
            layers: 34,
            q_heads: 8,
            kv_heads: 4,
            head_dim: 256,
            inter: 10240,
            vision: TOWER,
        },
    ),
    (
        "gemma3-12b",
        "gemma3_12b.poem",
        Gemma3 {
            vocab: 262_208,
            hidden: 3840,
            layers: 48,
            q_heads: 16,
            kv_heads: 8,
            head_dim: 256,
            inter: 15360,
            vision: TOWER,
        },
    ),
    (
        "gemma3-27b",
        "gemma3_27b.poem",
        Gemma3 {
            vocab: 262_208,
            hidden: 5376,
            layers: 62,
            q_heads: 32,
            kv_heads: 16,
            head_dim: 128,
            inter: 21504,
            vision: TOWER,
        },
    ),
    (
        "gemma3-mini",
        "gemma3_mini.poem",
        Gemma3 {
            vocab: 32768,
            hidden: 1024,
            layers: 6,
            q_heads: 8,
            kv_heads: 2,
            head_dim: 128,
            inter: 2816,
            vision: Some((2, 512, 1024, 16)),
        },
    ),
];

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), entry).unwrap()
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let ids = added_tokens("gemma3_added_tokens");
    let sizes: BTreeMap<&str, (&str, Gemma3)> = SIZES
        .iter()
        .map(|(id, entry, c)| (*id, (*entry, *c)))
        .collect();
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gemma3"))
    {
        let id = d.model.id.as_str();
        let (entry, c) = sizes
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = Scratch::new("gemma3");
        let src = gemma3_checkpoint(dir.path(), c);
        let alike = gate(&d.name, entry, Some(&src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        let vision = d.deploy.parts.iter().any(|p| p == "vision");
        assert_eq!(
            alike.media,
            if vision { vec!["vision"] } else { vec![] },
            "{}",
            d.name
        );
        weighed += 1;
        let alike = gate_by_target(&d.name, entry, Some(&src), Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        targeted += 1;
        if d.deploy
            .weights
            .iter()
            .all(|w| w.dtype == poem::Dtype::Bf16)
        {
            gate_as_stored(&d.name, entry, &src, Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
            stored += 1;
        }
    }
    // The older package's 21 deployments: each size bf16 (kv bf16 or e4m3)
    // and u4g64, with its tower and without; the miniature three.
    assert_eq!((weighed, targeted, stored), (21, 21, 13));
}

#[test]
fn a_text_only_checkpoint_cuts_the_tower_and_a_partial_one_is_refused() {
    let (_, entry, c) = SIZES[4];
    let held = program(entry);
    let dir = Scratch::new("gemma3-towered");
    let src = gemma3_checkpoint(dir.path(), &c);
    assert_eq!(
        held.live_parts(&src)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        ["vision"]
    );
    // The text-only layout (`model.`) holds no tower: the part is cut.
    let dir = Scratch::new("gemma3-text");
    let text = gemma3_checkpoint(dir.path(), &Gemma3 { vision: None, ..c });
    assert!(held.live_parts(&text).unwrap().is_empty());
    // Half a tower is no tower.
    let dir = Scratch::new("gemma3-half");
    let half = gemma3_checkpoint_with(dir.path(), &c, |tensors| {
        tensors.retain(|t| !t.0.contains("encoder.layers.1."));
    });
    let why = held.live_parts(&half).unwrap_err();
    assert!(format!("{why:#}").contains("vision"), "{why:#}");
}

#[test]
fn a_program_serving_without_the_tower_its_deployment_serves_is_caught() {
    let why = gate_with(
        "gemma3-4b-vision-bf16-kv-bf16",
        "gemma3_4b.poem",
        None,
        Some(&added_tokens("gemma3_added_tokens")),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
    // And the tower served where the deployment serves none.
    let why = gate_with(
        "gemma3-4b-bf16-kv-bf16",
        "gemma3_4b.poem",
        None,
        None,
        |knobs| knobs.parts = Some(["vision".to_string()].into_iter().collect()),
    )
    .unwrap_err();
    assert!(
        why.contains("reads stills and the deployment none"),
        "{why}"
    );
}

#[test]
fn a_size_stated_a_width_off_is_caught() {
    let why = gate("gemma3-12b-bf16-kv-bf16", "gemma3_4b.poem", None, None).unwrap_err();
    assert!(
        why.contains("gemma3_4b.poem") && why.contains("differs"),
        "{why}"
    );
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let (_, entry, c) = SIZES[4];
    let dir = Scratch::new("gemma3-extent");
    let name = "multi_modal_projector.mm_input_projection_weight";
    let src = gemma3_checkpoint_with(dir.path(), &c, |tensors| {
        tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![512, 512];
    });
    let why = gate(
        "gemma3-mini-vision-bf16-kv-bf16",
        entry,
        Some(&src),
        Some(&added_tokens("gemma3_added_tokens")),
    )
    .unwrap_err();
    // Refused where the load is planned, by the leaf it would fill.
    assert!(why.contains("'tower.mm_proj'"), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_u4g64_deployment_is_caught() {
    let (_, entry, c) = SIZES[0];
    let dir = Scratch::new("gemma3-stored");
    let src = gemma3_checkpoint(dir.path(), &c);
    let why = gate_as_stored("gemma3-1b-u4g64-kv-bf16", entry, &src, None).unwrap_err();
    assert!(why.contains(entry), "{why}");
}

#[test]
fn a_marker_pinned_off_the_release_s_id_is_caught() {
    let mut ids = added_tokens("gemma3_added_tokens");
    ids.insert("<image_soft_token>".to_string(), 7);
    let why = gate(
        "gemma3-4b-vision-bf16-kv-bf16",
        "gemma3_4b.poem",
        None,
        Some(&ids),
    )
    .unwrap_err();
    assert!(why.contains("<image_soft_token>"), "{why}");
}
