//! How the model's text encoder reads a prompt, as its `args` state
//! it: a `format`, the release's, or `prompt`, a pattern with one `{}` where
//! the prompt goes, and `drop`, how many leading rows of the encoder's output
//! are the template's own and cut (none). The template is the `text`
//! reading's alone, where it makes `context`: an encoding the model's meta
//! states under `conditions` reads the prompt as given.

use crate::args::{Args, one_of};
use inferlet::latent::PromptTemplate;
use inferlet::meta::Condition;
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
    // HunyuanVideo's video template, its first 95 rows cut
    // (Tencent-Hunyuan/HunyuanVideo@4eda9cb4 hyvideo/constants.py:38-57).
    (
        "hunyuan_video",
        (
            "<|start_header_id|>system<|end_header_id|>\n\nDescribe the video by detailing the following aspects: 1. The main content and theme of the video.2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.4. background environment, light, style and atmosphere.5. camera angles, movements, and transitions used in the video:<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>",
            95,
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
    // (its release's chat, thinking: pipeline_moss_image.py `encode_prompt`)
    (
        "moss_image",
        (
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            0,
        ),
    ),
    (
        "z_image",
        ("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", 0),
    ),
    ("minimax_h3", ("{}", 0)),
    ("minimax_h3_image", ("{}", 0)),
    ("p_image", ("{}", 0)),
    ("plain", ("{}", 0)),
];

/// How a release writes the pictures its text encoder reads before an
/// edit's prompt, within its template: each `label` (`{}` its place, from
/// 1), then its run of `pad` between `open` and `close`, `between` two of
/// them; and `opening` before a prompt that begins with none of `opened`.
#[derive(Debug, PartialEq, Eq)]
pub struct Seen {
    pub label: &'static str,
    pub open: &'static str,
    pub pad: &'static str,
    pub close: &'static str,
    pub between: &'static str,
    pub opening: &'static str,
    pub opened: &'static [&'static str],
}

/// The formats whose release's text encoder reads an edit's pictures.
const SEEN: &[(&str, Seen)] = &[
    // diffusers 0.43.0 modular_pipelines/minimax_h3/encoders.py:270-291
    (
        "minimax_h3",
        Seen {
            label: "<Picture {}>: ",
            open: "<|vision_start|>",
            pad: "<|image_pad|>",
            close: "<|vision_end|>",
            between: "",
            opening: "",
            opened: &[],
        },
    ),
    // diffusers@64e6f041 modular_pipelines/minimax_h3_image/encoders.py:
    // 241-256
    (
        "minimax_h3_image",
        Seen {
            label: "Picture {}: ",
            open: "<|vision_start|>",
            pad: "<|image_pad|>",
            close: "<|vision_end|>",
            between: "",
            opening: "",
            opened: &[],
        },
    ),
    // diffusers 0.43.0 modular_pipelines/p_h3_image/encoders.py:238-255
    (
        "p_image",
        Seen {
            label: "<Picture {}>: ",
            open: "<|vision_start|>",
            pad: "<|image_pad|>",
            close: "<|vision_end|>",
            between: "",
            opening: "Edit <Picture 1>. ",
            opened: &["Edit <Picture 1>.", "subject_definitions:"],
        },
    ),
    // diffusers 0.43.0 pipelines/qwenimage21/pipeline_qwenimage21.py:214-218,
    // :256-266
    (
        "qwen_image",
        Seen {
            label: "<image{}>",
            open: "<|vision_start|>",
            pad: "<|image_pad|>",
            close: "<|vision_end|>",
            between: " ",
            opening: "",
            opened: &[],
        },
    ),
];

/// How the `format` the model's meta states writes an edit's pictures.
#[must_use]
pub fn seen(model: &Value) -> Option<&'static Seen> {
    let format = model.get("format")?.as_str()?;
    (SEEN.iter().find(|(name, _)| *name == format)).map(|(_, seen)| seen)
}

impl Seen {
    /// `prompt` as the release writes an edit's.
    #[must_use]
    pub fn prompt(&self, prompt: &str) -> String {
        let said = prompt.trim_start();
        if self.opened.iter().any(|opened| said.starts_with(opened)) {
            prompt.to_owned()
        } else {
            format!("{}{prompt}", self.opening)
        }
    }
}

/// The template of the `format` the model's meta states, or of a `prompt`
/// its route's `args` state of the deployment's own. What this driver does
/// not read is refused by name, and so is a template other than the text
/// alone where a condition the meta states makes `context`: its encodings
/// read the prompt as given, and no template would reach them.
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
    let template =
        PromptTemplate::new(prompt, drop).map_err(|why| format!("`args.prompt`: {why}"))?;
    let conditioned = Condition::all_of(model)
        .iter()
        .any(|c| c.input == "context");
    if conditioned && template != PromptTemplate::default() {
        return Err(
            "the model's conditions make its `context`, each reading the prompt as given: \
             a route of it states no `prompt` or `drop` but the text alone"
                .into(),
        );
    }
    Ok(template)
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
    fn an_edits_prompt_opens_once() {
        let seen = seen(&model("p_image")).unwrap();
        assert_eq!(seen.prompt("a red cap"), "Edit <Picture 1>. a red cap");
        for said in [
            " Edit <Picture 1>. A red cap.",
            "subject_definitions: a cap",
        ] {
            assert_eq!(seen.prompt(said), said);
        }
    }

    #[test]
    fn a_template_is_refused_where_a_condition_makes_context() {
        let conditioned = |input: &str| {
            json!({
                "format": "plain",
                "conditions": [{"input": input, "blocks": [[{"reading": "clip", "tokenizer": "tokenizer", "tokens": 77}]]}],
            })
        };
        let photo = json!({"prompt": "a photo of {}"});
        let why = stated(&conditioned("context"), &photo).unwrap_err();
        assert!(why.contains("conditions make its `context`"), "{why}");
        let why = stated(&conditioned("context"), &json!({"drop": 1})).unwrap_err();
        assert!(why.contains("conditions make its `context`"), "{why}");
        // the text alone, as the format states it or as a route writes it
        assert_eq!(
            stated(&conditioned("context"), &json!({})),
            Ok(PromptTemplate::default())
        );
        assert_eq!(
            stated(&conditioned("context"), &json!({"prompt": "{}"})),
            Ok(PromptTemplate::default())
        );
        // a condition making another input leaves `context` to the template
        assert!(stated(&conditioned("pooled"), &photo).is_ok());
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
