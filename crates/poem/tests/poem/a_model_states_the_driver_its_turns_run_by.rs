//! A model states the driver a host runs its turns by and the knobs it
//! reads (`model(..., driver = "chatml", driver_args = {...})`), each knob
//! plain data (a bool, an int, a finite float, a string, or a list or a dict
//! of them): what [`Program::driver`] answers. Anything else is refused by
//! its path when the model is made.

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
fn a_knob_nests_lists_and_dicts_whose_order_states_nothing() {
    let stated = |args: &str| {
        let program = opened(&format!(r#"driver = "d", driver_args = {args},"#))
            .unwrap_or_else(|e| panic!("{e:#}"));
        program.driver().expect("a driver stated").1
    };
    let args = stated(
        r#"{"features": {"hop": 160, "floor": 0.25}, "clip": [[3, 2, 2], []], "scale": 1.0, "axes": {}}"#,
    );
    assert_eq!(
        args,
        serde_json::json!({
            "features": {"hop": 160, "floor": 0.25}, "clip": [[3, 2, 2], []], "scale": 1.0, "axes": {}
        })
    );
    let other = stated(
        r#"{"axes": {}, "scale": 1.0, "clip": [[3, 2, 2], []], "features": {"floor": 0.25, "hop": 160}}"#,
    );
    assert_eq!(args.to_string(), other.to_string());
    assert_eq!(
        args.to_string(),
        r#"{"axes":{},"clip":[[3,2,2],[]],"features":{"floor":0.25,"hop":160},"scale":1.0}"#
    );
}

#[test]
fn a_knob_that_is_no_plain_value_or_names_no_driver_is_refused() {
    for (stated, said) in [
        (
            r#"driver = "chatml", driver_args = {"x": None},"#,
            "the knob `x` is a bool, an int of 32 bits, a float, a string",
        ),
        (
            r#"driver = "chatml", driver_args = {"x": {"y": [1, (2,)]}},"#,
            "the knob `x.y[1]` is a bool",
        ),
        (
            r#"driver = "chatml", driver_args = {"x": {"y": float("inf")}},"#,
            "the knob `x.y` is a finite float",
        ),
        (
            r#"driver = "chatml", driver_args = {"x": float("nan")},"#,
            "the knob `x` is a finite float",
        ),
        (
            r#"driver = "chatml", driver_args = {"x": {1: True}},"#,
            "a knob of `x` is named",
        ),
        (
            r#"driver = "chatml", driver_args = {"x": [[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]},"#,
            "nests past 16 levels",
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
