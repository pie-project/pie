//! How the model's text encoder reads a prompt, as its `driver_args` state
//! it: a `format`, the release's, or `prompt`, a pattern with one `{}` where
//! the prompt goes, and `drop`, how many leading rows of the encoder's output
//! are the template's own and cut (none).

use inferlet::latent::PromptTemplate;
use inferlet_wire::args::{Args, TABLE, one_of};
use serde_json::Value;

/// What `driver_args.format` names: the release's `prompt` and its `drop`.
const FORMATS: &[(&str, (&str, u32))] = &[
    (
        "flux2",
        (
            "[SYSTEM_PROMPT]You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\nattribution and actions without speculation.[/SYSTEM_PROMPT][INST]{}[/INST]",
            0,
        ),
    ),
    (
        "flux2_klein",
        (
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            0,
        ),
    ),
    (
        "krea2",
        (
            "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            34,
        ),
    ),
    (
        "qwen_image",
        (
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            14,
        ),
    ),
    (
        "z_image",
        ("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", 0),
    ),
    ("plain", ("{}", 0)),
];

/// The template `driver_args` state: a `format`, or a `prompt` of the
/// deployment's own. What this driver does not read is refused by name.
pub fn of_args(args: &Value) -> Result<PromptTemplate, String> {
    let mut args = Args::of("latent", args)?;
    let format = args.stated_format(FORMATS)?;
    let stated = args.text("prompt")?;
    let Some(prompt) = stated.as_deref().or(format.map(|(prompt, _)| prompt)) else {
        return Err(format!(
            "the latent driver needs `driver_args.format`, {}, or a `prompt` of the model's own; \
             {TABLE}",
            one_of(FORMATS)
        ));
    };
    let drop = match args.take("drop") {
        None => format.map_or(0, |(_, drop)| drop),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("`driver_args.drop` is a count of rows, not {value}"))?,
    };
    args.finish()?;
    PromptTemplate::new(prompt, drop).map_err(|why| format!("`driver_args.prompt`: {why}"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_template_is_a_formats_or_the_deployments_own() {
        for args in [
            json!({"format": "plain"}),
            json!({"prompt": "{}", "drop": 0}),
        ] {
            assert_eq!(of_args(&args), Ok(PromptTemplate::default()), "{args}");
        }
        for args in [Value::Null, json!({}), json!({"drop": 3})] {
            let why = of_args(&args).unwrap_err();
            assert!(
                why.contains("\"flux2\"") && why.contains("`prompt`"),
                "{why}"
            );
        }
        assert_eq!(of_args(&json!({"format": "krea2"})).unwrap().drop, 34);
        let stated = of_args(&json!({"prompt": "<s>{}</s>", "drop": 3})).unwrap();
        assert_eq!(stated.drop, 3);
        assert_eq!(stated.pieces("hi").text(), "<s>hi</s>");
    }

    /// Each format writes a prompt as its release's pipeline does
    /// (`tests/golden/prompts.json`), after the `bos` a tokenizer states.
    #[test]
    fn each_format_writes_a_prompt_as_its_releases_pipeline_does() {
        let goldens: Value =
            serde_json::from_str(include_str!("../tests/golden/prompts.json")).unwrap();
        for (format, release, bos) in [
            ("flux2", "flux2-dev", "<s>"),
            ("flux2_klein", "flux2-klein", ""),
            ("krea2", "krea-2", ""),
            ("qwen_image", "qwen-image-2.1", ""),
            ("z_image", "z-image", ""),
            ("plain", "p-image", ""),
        ] {
            let template = of_args(&json!({ "format": format })).unwrap();
            let cases = goldens[release].as_array().unwrap();
            assert!(cases.len() >= 3, "{release}");
            for case in cases {
                let written = template.pieces(case["prompt"].as_str().unwrap()).text();
                assert_eq!(format!("{bos}{written}"), case["text"], "{format}");
                assert_eq!(u64::from(template.drop), case["drop"], "{format}");
            }
        }
    }

    #[test]
    fn a_key_or_a_value_it_does_not_read_is_refused_by_name() {
        for (args, named) in [
            (json!({"format": "plain", "promt": "{}"}), "`promt`"),
            (json!({"format": "flux"}), "`driver_args.format`"),
            (json!({"prompt": 1}), "`driver_args.prompt`"),
            (json!({"prompt": "nowhere"}), "`driver_args.prompt`"),
            (json!({"format": "plain", "drop": -1}), "`driver_args.drop`"),
            (
                json!({"format": "plain", "drop": "34"}),
                "`driver_args.drop`",
            ),
            (json!(["{}"]), "a table"),
        ] {
            let why = of_args(&args).unwrap_err();
            assert!(why.contains(named), "{args}: {why}");
        }
    }
}
