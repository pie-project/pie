//! The Nanbeige 4 family's closure: every older deployment of the
//! `nanbeige4` package is served by the program of its size, gated weight by
//! weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`) and served as its release stores it (`gate_as_stored`),
//! each reading a fixture of the release's checkpoint.

use crate::equivalence::altered::altered_gate;
use crate::equivalence::nanbeige4::{nanbeige4_checkpoint, nanbeige43_3b};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each older model id, its entry, and the depth of the checkpoint it reads
/// (the miniature a prefix of the whole one's).
const MOVED: [(&str, &str); 2] = [
    ("nanbeige43-3b", "nanbeige43_3b.poem"),
    ("nanbeige43-3b-mini", "nanbeige43_3b_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let dir = Scratch::new("nanbeige4");
    let src = nanbeige4_checkpoint(dir.path(), &nanbeige43_3b(22), |_| {});
    let mut gated = 0;
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "nanbeige4"))
    {
        let id = d.model.id.as_str();
        let (_, entry) = MOVED
            .iter()
            .find(|(m, _)| *m == id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        for (kind, alike) in [
            ("gate", gate(&d.name, entry, Some(&src), None)),
            (
                "gate_by_target",
                gate_by_target(&d.name, entry, Some(&src), None),
            ),
            ("gate_as_stored", gate_as_stored(&d.name, entry, &src, None)),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{kind}: {e}"));
            assert!(alike.contract, "{kind} `{}`: {alike:?}", d.name);
        }
        gated += 1;
    }
    // The older package's two deployments, each bf16.
    assert_eq!(gated, 2);
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("nanbeige43-3b-bf16-kv-bf16", "nanbeige43_3b.poem", |text| {
        text.replace("inter = 10752", "inter = 10240")
    })
    .unwrap_err();
    assert!(why.contains("nanbeige43_3b.poem"), "{why}");
}

#[test]
fn the_miniature_against_the_whole_model_is_caught() {
    let why = gate(
        "nanbeige43-3b-mini-bf16-kv-bf16",
        "nanbeige43_3b.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("nanbeige43_3b.poem"), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        ("model.layers.1.self_attn.k_proj.weight", vec![512, 3072]),
        ("lm_head.weight", vec![166_144, 2048]),
    ] {
        let dir = Scratch::new("nanbeige4-misshapen");
        let src = nanbeige4_checkpoint(dir.path(), &nanbeige43_3b(4), |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "nanbeige43-3b-mini-bf16-kv-bf16",
            "nanbeige43_3b_mini.poem",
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
fn a_kv_dtype_other_than_the_deployment_s_is_caught() {
    let why = gate_with(
        "nanbeige43-3b-mini-bf16-kv-bf16",
        "nanbeige43_3b_mini.poem",
        None,
        None,
        |knobs| knobs.kv = Some(poem::Dtype::E4m3),
    )
    .unwrap_err();
    assert!(why.contains("nanbeige43_3b_mini.poem"), "{why}");
}

#[test]
fn a_checkpoint_no_format_reads_is_refused() {
    // A release with per-head q norms is another family's.
    let dir = Scratch::new("nanbeige4-other");
    let src = nanbeige4_checkpoint(dir.path(), &nanbeige43_3b(4), |tensors| {
        tensors.push((
            "model.layers.0.self_attn.q_norm.weight".into(),
            vec![128],
            "BF16",
        ));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "nanbeige43_3b_mini.poem",
    )
    .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("no format"), "{why:#}");
}
