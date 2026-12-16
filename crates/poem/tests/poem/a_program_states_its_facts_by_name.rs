//! A program states facts of its model by name (`model(..., facts = {...})`):
//! what a guest reads, a diffusion driver its latent space by, passed
//! through, not known by the host.

use poem::facts::FactValue;
use poem::star::{Program, Source};

fn entry(facts: &str) -> String {
    format!(
        r#"
def forward(s, inputs):
    output("velocity", s.proj(inputs.input("latents", dtype.bf16, "row", 64)))

MODEL = model(struct(proj = linear(64, 64)), forward{facts})
"#
    )
}

fn open(text: &str) -> anyhow::Result<Program> {
    Program::open(&Source::files([("m.poem", text)])?, "m.poem")
}

#[test]
fn the_stated_facts_are_the_program_s_by_name_in_name_order() {
    let program = open(&entry(
        r#", facts = {
            "latent.spatial_compression": 8,
            "latent.channels": 16,
            "schedule.shift": 3.0,
            "schedule.kind": "flow",
            "schedule.pinned_sigmas": [1, 0.5],
            "draft.rows": [16, 8],
            "thinks": True,
        }"#,
    ))
    .unwrap();
    assert_eq!(
        program.stated_facts(),
        vec![
            ("draft.rows".to_string(), FactValue::Ints(vec![16, 8])),
            ("latent.channels".to_string(), FactValue::Int(16)),
            ("latent.spatial_compression".to_string(), FactValue::Int(8)),
            ("schedule.kind".to_string(), FactValue::Text("flow".into())),
            (
                "schedule.pinned_sigmas".to_string(),
                FactValue::Floats(vec![1.0, 0.5])
            ),
            ("schedule.shift".to_string(), FactValue::Float(3.0)),
            ("thinks".to_string(), FactValue::Flag(true)),
        ]
    );
}

#[test]
fn a_model_stating_none_states_no_fact() {
    assert!(open(&entry("")).unwrap().stated_facts().is_empty());
}

#[test]
fn facts_that_are_no_dict_of_plain_values_are_refused() {
    for (facts, says) in [
        (", facts = 16", "maps each fact's name"),
        (", facts = {1: 2}", "a fact is named"),
        (r#", facts = {"a": {"b": 1}}"#, "the fact `a` is a bool"),
        (r#", facts = {"a": [1, "b"]}"#, "the fact `a` is a bool"),
        (r#", facts = {"a": float("inf")}"#, "finite float"),
    ] {
        let why = open(&entry(facts)).unwrap_err();
        assert!(format!("{why:#}").contains(says), "{facts}: {why:#}");
    }
}
