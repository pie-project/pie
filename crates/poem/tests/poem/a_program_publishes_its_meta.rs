//! A program publishes what its guests read of its model as meta
//! (`program(..., meta = {...})`): a diffusion driver's latent space and
//! what a prompt makes of its inputs, a draft head's depth, passed on as
//! one JSON object, not read by the host.

use poem::star::{Program, Source};

fn entry(meta: &str) -> String {
    format!(
        r#"
def forward(s, inputs):
    output("velocity", s.proj(inputs.input("latents", dtype.bf16, "row", 64)))

def model():
    return program(struct(proj = linear(64, 64)), forward{meta})
"#
    )
}

fn open(text: &str) -> anyhow::Result<Program> {
    Program::open(&Source::files([("m.poem", text)])?, "m.poem")
}

#[test]
fn the_meta_is_the_program_s_as_stated() {
    let program = open(&entry(
        r#", meta = {
            "latent": {"spatial_compression": 8, "channels": 16},
            "schedule": {"kind": "flow", "shift": 3.0, "pinned_sigmas": [1, 0.5]},
            "conditions": [{"input": "pooled", "blocks": [[{"reading": "clip", "tokens": 77, "rows": "end"}]], "width": None}],
            "draft": {"depth": 1},
            "context": 131072,
            "thinks": True,
        }"#,
    ))
    .unwrap();
    let meta: serde_json::Value = serde_json::from_str(&program.meta()).unwrap();
    assert_eq!(
        meta,
        serde_json::json!({
            "latent": {"spatial_compression": 8, "channels": 16},
            "schedule": {"kind": "flow", "shift": 3.0, "pinned_sigmas": [1, 0.5]},
            "conditions": [{"input": "pooled", "blocks": [[{"reading": "clip", "tokens": 77, "rows": "end"}]], "width": null}],
            "draft": {"depth": 1},
            "context": 131_072,
            "thinks": true,
        })
    );
    assert_eq!(poem::meta::context(&program.meta()), Some(131_072));
}

#[test]
fn a_model_stating_none_publishes_an_empty_object() {
    let program = open(&entry("")).unwrap();
    assert_eq!(program.meta(), "{}");
    assert_eq!(poem::meta::context(&program.meta()), None);
}

#[test]
fn meta_that_is_no_dict_of_plain_values_is_refused() {
    for (meta, says) in [
        (", meta = 16", "is a dict of what the model publishes"),
        (", meta = {1: 2}", "keyed by strings"),
        (r#", meta = {"a": {"b": dtype.bf16}}"#, "`a.b` is a bool"),
        (r#", meta = {"a": [1, linear]}"#, "`a[1]` is a bool"),
        (r#", meta = {"a": float("inf")}"#, "finite float"),
    ] {
        let why = open(&entry(meta)).unwrap_err();
        assert!(format!("{why:#}").contains(says), "{meta}: {why:#}");
    }
}
