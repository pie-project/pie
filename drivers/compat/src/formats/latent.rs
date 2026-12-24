//! How the model's text encoder reads a prompt, as its `args` state
//! it: a `format`, the release's, or `prompt`, a pattern with one `{}` where
//! the prompt goes, and `drop`, how many leading rows of the encoder's output
//! are the template's own and cut (none).

use crate::args::{Args, one_of};
use inferlet::latent::PromptTemplate;
use serde_json::Value;

/// What a model's `format` names: the release's `prompt` and its `drop`.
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
        "flux3",
        ("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", 0),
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

/// The template of the `format` the model's meta states, or of a `prompt`
/// its route's `args` state of the deployment's own. What this driver does
/// not read is refused by name.
pub fn stated(model: &Value, args: &Value) -> Result<PromptTemplate, String> {
    let mut args = Args::of("latent", model, args)?;
    let format = args.stated_format(FORMATS)?;
    let stated = args.text("prompt")?;
    let Some(prompt) = stated.as_deref().or(format.map(|(prompt, _)| prompt)) else {
        return Err(format!(
            "the latent driver serves a model whose meta states its `format`, {}, or a \
             route whose `args` state a `prompt` of the model's own",
            one_of(FORMATS)
        ));
    };
    let drop = match args.take("drop") {
        None => format.map_or(0, |(_, drop)| drop),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("`args.drop` is a count of rows, not {value}"))?,
    };
    args.finish()?;
    PromptTemplate::new(prompt, drop).map_err(|why| format!("`args.prompt`: {why}"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn model(format: &str) -> Value {
        json!({ "format": format })
    }

    #[test]
    fn a_template_is_a_formats_or_the_deployments_own() {
        assert_eq!(
            stated(&model("plain"), &json!({})),
            Ok(PromptTemplate::default())
        );
        assert_eq!(
            stated(&json!({}), &json!({"prompt": "{}", "drop": 0})),
            Ok(PromptTemplate::default())
        );
        for args in [Value::Null, json!({}), json!({"drop": 3})] {
            let why = stated(&json!({}), &args).unwrap_err();
            assert!(
                why.contains("\"flux2\"") && why.contains("`prompt`"),
                "{why}"
            );
        }
        assert_eq!(stated(&model("krea2"), &json!({})).unwrap().drop, 34);
        let stated = stated(&json!({}), &json!({"prompt": "<s>{}</s>", "drop": 3})).unwrap();
        assert_eq!(stated.drop, 3);
        assert_eq!(stated.pieces("hi").text(), "<s>hi</s>");
    }

    #[test]
    fn a_key_or_a_value_it_does_not_read_is_refused_by_name() {
        for (meta, args, named) in [
            (model("plain"), json!({"promt": "{}"}), "`promt`"),
            (model("flux"), json!({}), "the model's `format`"),
            (
                model("plain"),
                json!({"format": "plain"}),
                "stated by its meta",
            ),
            (json!({}), json!({"prompt": 1}), "`args.prompt`"),
            (json!({}), json!({"prompt": "nowhere"}), "`args.prompt`"),
            (model("plain"), json!({"drop": -1}), "`args.drop`"),
            (model("plain"), json!({"drop": "34"}), "`args.drop`"),
            (json!({}), json!(["{}"]), "a table"),
        ] {
            let why = stated(&meta, &args).unwrap_err();
            assert!(why.contains(named), "{args}: {why}");
        }
    }
}
