//! A model states the driver a host runs its turns by and the knobs it
//! reads (`model(..., driver = "chatml", driver_args = {...})`), each knob
//! a bool, an int or a string: what [`Program::driver`] answers. Anything
//! else is refused by name when the model is made.

use poem::star::{Program, Source};

fn opened(stated: &str) -> anyhow::Result<Program> {
    let text = format!(
        r#"
def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

MODEL = model(
    struct(embed = embed(64, 16), head = linear(16, 64)),
    forward,
    {stated}
)
"#
    );
    Program::open(&Source::files([("m.poem", text.as_str())])?, "m.poem")
}

#[test]
fn a_model_states_its_driver_and_the_plain_knobs_it_reads() {
    let program = opened(
        r#"driver = "chatml", driver_args = {"xml_tools": True, "think_cue": False, "depth": 3, "cue": "<think>"},"#,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let (driver, args) = program.driver().expect("a driver stated");
    assert_eq!(driver, "chatml");
    assert_eq!(
        args,
        serde_json::json!({"xml_tools": true, "think_cue": false, "depth": 3, "cue": "<think>"})
    );

    // A driver with no knobs reads none; a model stating none has none.
    let bare = opened(r#"driver = "chatml","#).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        bare.driver(),
        Some(("chatml".to_string(), serde_json::json!({})))
    );
    let none = opened("").unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(none.driver(), None);
}

#[test]
fn a_knob_that_is_no_plain_value_or_names_no_driver_is_refused() {
    for (stated, said) in [
        (
            r#"driver = "chatml", driver_args = {"x": [1]},"#,
            "the knob `x` is a bool, an int or a string",
        ),
        (
            r#"driver = "chatml", driver_args = {"x": 1.5},"#,
            "the knob `x` is a bool, an int or a string",
        ),
        (
            r#"driver = "chatml", driver_args = [1],"#,
            "maps each knob's name to its value",
        ),
        (
            r#"driver = "chatml", driver_args = {1: True},"#,
            "a knob is named",
        ),
        (r#"driver_args = {"x": True},"#, "knobs of no driver"),
        (r#"driver = 3,"#, "`driver` names a driver"),
        (r#"driver = "","#, "`driver` names a driver"),
    ] {
        let Err(why) = opened(stated) else {
            panic!("`{stated}` is refused");
        };
        let why = format!("{why:#}");
        assert!(why.contains(said), "`{stated}`: {why}");
    }
}
