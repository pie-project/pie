//! The Qwen 3.5 family's closure: every older deployment of the `qwen35`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, where it states one dtype, imported to it as its target
//! (`gate_by_target`); or it is named among the sizes not yet moved.

use std::collections::BTreeMap;

use crate::equivalence::{added_tokens, gate, gate_by_target};

/// Each moved size's model id and the entry serving it.
const MOVED: [(&str, &str); 21] = [
    ("qwen35-tiny", "qwen35_tiny.poem"),
    ("qwen35-d0.8b", "qwen35_d0p8b.poem"),
    ("qwen35-d2b", "qwen35_d2b.poem"),
    ("qwen35-d3b", "qwen35_d3b.poem"),
    ("qwen35-d4b", "qwen35_d4b.poem"),
    ("qwen35-d9b", "qwen35_d9b.poem"),
    ("qwen35-a3b", "qwen35_a3b.poem"),
    ("qwen36-27b", "qwen36_27b.poem"),
    ("qwen36-27b-mini", "qwen36_27b_mini.poem"),
    ("qwen38-27b", "qwen38_27b.poem"),
    ("qwen38-27b-mini", "qwen38_27b_mini.poem"),
    ("qwen36-35b-a3b", "qwen36_35b_a3b.poem"),
    ("qwen36-35b-a3b-mini", "qwen36_35b_a3b_mini.poem"),
    ("qwen36-35b-a3b-mini64", "qwen36_35b_a3b_mini64.poem"),
    ("qwen35-122b-a10b", "qwen35_122b_a10b.poem"),
    ("qwen35-122b-a10b-mini", "qwen35_122b_a10b_mini.poem"),
    ("qwen35-397b-a17b", "qwen35_397b_a17b.poem"),
    ("ornith15-397b", "ornith15_397b.poem"),
    ("ornith15-397b-mini", "ornith15_397b_mini.poem"),
    ("qwen38-max", "qwen38_max.poem"),
    ("qwen38-max-mini", "qwen38_max_mini.poem"),
];

/// The sizes not yet moved, and why.
const PENDING: [(&str, &str); 2] = [
    ("qwen3-next-80b-a3b", "Qwen3-Next's checkpoint layout"),
    ("qwen3-next-80b-a3b-mini", "Qwen3-Next's checkpoint layout"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let ids = added_tokens("qwen35_added_tokens");
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let pending: BTreeMap<&str, &str> = PENDING.into_iter().collect();
    let (mut weighed, mut targeted, mut waiting) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package.name() == "qwen35")
    {
        let id = d.model.id.as_str();
        let Some(entry) = moved.get(id) else {
            assert!(
                pending.contains_key(id),
                "`{}`: `{id}` is neither moved nor pending",
                d.name
            );
            waiting += 1;
            continue;
        };
        gate(&d.name, entry, None, Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, None, Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
    }
    // The older package's 99 deployments: those moved, gated both ways but
    // for the mixes a release stores (served as stored, not by a target).
    assert_eq!((weighed, targeted, waiting), (93, 85, 6));
}

#[test]
fn a_size_whose_mtp_head_drafts_over_text_alone_refuses_vision_beside_it() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen36_35b_a3b.poem",
    )
    .unwrap();
    let knobs = poem::star::Knobs {
        parts: Some(["vision", "mtp"].map(str::to_string).into_iter().collect()),
        ..poem::star::Knobs::default()
    };
    let Err(why) = program.trace("m", poem::Platform::Cuda, &knobs) else {
        panic!("vision beside MTP is refused");
    };
    assert!(
        format!("{why:#}").contains("drafts over text alone"),
        "{why:#}"
    );
}
