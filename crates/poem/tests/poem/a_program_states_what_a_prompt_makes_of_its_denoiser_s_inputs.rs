//! A diffusion program states what a prompt makes of its denoiser's inputs
//! (`model(..., conditions = {...})`): each input's encodings, by the text
//! reading and tokenizer each is read by, side by side in blocks one after
//! another, passed through to a driver as stated.

use poem::generative::{Condition, Encoding, Rows};
use poem::star::{Program, Source};

fn entry(conditions: &str) -> String {
    format!(
        r#"
def forward(s, inputs):
    output("velocity", s.proj(inputs.input("latents", dtype.bf16, "row", 64)))

LATENT = {{"latent.channels": 16, "latent.spatial_compression": 8, "latent.temporal_compression": 1, "latent.first_frames": 1}}

MODEL = model(struct(proj = linear(64, 64)), forward, facts = LATENT{conditions})
"#
    )
}

fn open(text: &str) -> anyhow::Result<Program> {
    Program::open(&Source::files([("m.poem", text)])?, "m.poem")
}

/// Why `text` is refused.
fn why(text: &str) -> String {
    match open(text) {
        Ok(_) => panic!("refused"),
        Err(e) => format!("{e:#}"),
    }
}

fn refusal(conditions: &str) -> String {
    why(&entry(conditions))
}

#[test]
fn stated_conditions_are_the_program_s_in_order() {
    let program = open(&entry(
        r#", conditions = {
    "pooled": condition([[encoded("clip", tokenizer = "tokenizer", tokens = 77, rows = "end")]]),
    "context": condition(
        [[encoded("text", tokenizer = "tokenizer", tokens = 77, output = "penultimate")], [encoded("text_3", tokenizer = "tokenizer_3", tokens = 256)]],
        width = 4096,
    ),
}"#,
    ))
    .unwrap_or_else(|e| panic!("{e:#}"));
    let encoding = |reading: &str, tokenizer: &str, output: &str, tokens, rows| Encoding {
        reading: reading.into(),
        tokenizer: tokenizer.into(),
        output: output.into(),
        tokens,
        rows,
    };
    assert_eq!(
        program.conditions(),
        [
            (
                "pooled".to_string(),
                Condition {
                    blocks: vec![vec![encoding("clip", "tokenizer", "hidden", 77, Rows::End)]],
                    width: None,
                }
            ),
            (
                "context".to_string(),
                Condition {
                    blocks: vec![
                        vec![encoding("text", "tokenizer", "penultimate", 77, Rows::All)],
                        vec![encoding("text_3", "tokenizer_3", "hidden", 256, Rows::All)],
                    ],
                    width: Some(4096),
                }
            ),
        ]
    );
}

#[test]
fn a_model_stating_none_makes_none() {
    assert!(open(&entry("")).unwrap().conditions().is_empty());
}

#[test]
fn a_condition_stated_otherwise_is_refused_by_what_it_is() {
    for (conditions, says) in [
        (r#", conditions = [1]"#, "maps a denoiser input's name"),
        (
            r#", conditions = {"pooled": 1}"#,
            "`conditions[\"pooled\"]`",
        ),
        (
            r#", conditions = {"pooled": condition([])}"#,
            "each block holds an encoding",
        ),
        (
            r#", conditions = {"pooled": condition([[]])}"#,
            "each block holds an encoding",
        ),
        (
            r#", conditions = {"pooled": condition([[1]])}"#,
            "`encoded(...)`",
        ),
        (
            r#", conditions = {"pooled": condition([[encoded("clip", tokenizer = "t", tokens = 0)]])}"#,
            "at least one token",
        ),
        (
            r#", conditions = {"pooled": condition([[encoded("clip", tokenizer = "t", tokens = 77, rows = "first")]])}"#,
            "an encoding's rows",
        ),
    ] {
        let why = refusal(conditions);
        assert!(why.contains(says), "{conditions}: {why}");
    }
}

#[test]
fn conditions_without_a_latent_space_are_refused() {
    let text = entry(r#", conditions = {"pooled": condition([[encoded("clip", tokenizer = "t", tokens = 77)]])}"#)
        .replace(", facts = LATENT", "");
    let why = why(&text);
    assert!(why.contains("state its latent space"), "{why}");
}
