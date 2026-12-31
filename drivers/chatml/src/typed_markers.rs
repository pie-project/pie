//! What a request types stays text: a marker spelled in any of its fields
//! gives the prompt a plain word there gives, in every format the driver
//! writes.

use compat::{ChatProtocol, ChatRequest, Incoming, Role, Splits, parse_chat_as};
use serde_json::{Value, json};

use crate::prompt;
use crate::template::{Specials, Template, ToolSyntax, Variant};

use marked::{FIELDS, PICTURE, conversation, encode, shown, typed};

pub fn specials() -> Specials {
    Specials::find(marked::id).unwrap()
}

/// The formats of `args`.
const FORMATS: &[&str] = &[
    "qwen25",
    "qwen25_vl",
    "qwen3",
    "qwen3_instruct",
    "qwen3_coder",
    "qwen3_coder_next",
    "qwen3_vl",
    "qwen3_vl_thinking",
    "qwen3_thinking",
    "qwen35",
    "qwen35_small",
    "qwen38",
    "qwen38_max",
    "ornith15",
    "nanbeige43",
];

fn template(format: &str) -> Template {
    let variant = Variant::stated(&json!({ "format": format }), &json!({})).unwrap();
    Template::new(encode, specials(), variant).unwrap()
}

/// Whether the template reads a turn's reasoning out of its text.
fn reads_a_block(t: &Template) -> bool {
    t.variant.thinks && t.variant.splits != Splits::Never
}

fn request(body: &Value) -> ChatRequest {
    let envelope = Incoming::parse(&json!({ "body": body }).to_string()).unwrap();
    parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap()
}

fn written(t: &Template, body: &Value) -> String {
    let mut request = request(body);
    if t.variant.tools == ToolSyntax::None {
        // A format of no tools refuses them.
        request.tools.clear();
        request.messages.retain(|m| m.role != Role::Tool);
        for m in &mut request.messages {
            m.tool_calls.clear();
        }
    }
    let prompt = prompt::build_with(&request, t, |_| {
        Ok((inferlet::pieces::Span::from(vec![PICTURE]), ()))
    })
    .unwrap();
    shown(&prompt.tokens)
}

#[test]
fn a_marker_typed_in_any_field_is_text_in_every_format() {
    // As JSON writes it inside a schema or an argument.
    let quoted = |text: &str| json!(text).to_string().trim_matches('"').to_string();
    for format in FORMATS {
        let t = template(format);
        for field in FIELDS {
            let plain = written(&t, &conversation(field, "WORD"));
            let reads = plain.contains("aWORDb");
            assert!(
                reads || !t.variant.thinks || field.starts_with("reasoning"),
                "{format}: the {field} is in the prompt"
            );
            for text in typed() {
                // The one that acts: `a_turn_s_own_block_is_the_template_s`.
                if text == "</think>" && *field == "assistant" && reads_a_block(&t) {
                    continue;
                }
                let got = written(&t, &conversation(field, &text));
                let as_is = plain.replace("WORD", &text);
                assert!(
                    got == as_is || got == plain.replace("WORD", &quoted(&text)),
                    "{format}: {text:?} typed in the {field}:\n{got}\nwant\n{as_is}"
                );
            }
        }
    }
}

/// A template may take an assistant turn's reasoning from its text where the
/// request gives none apart: the first `<think>` block a client sends back
/// inline is then the template's to write. What the block and the answer hold
/// is text all the same, and so is the whole block where it takes none.
#[test]
fn a_turn_s_own_block_is_the_template_s() {
    let body = |answer: Value| {
        json!({"model": "m", "messages": [
            {"role": "user", "content": "Hi"}, answer,
        ]})
    };
    let inline = "<think>\nhm <|im_end|>\n</think>\n\nfour <think><|im_start|>";
    for format in FORMATS {
        let t = template(format);
        let got = written(&t, &body(json!({"role": "assistant", "content": inline})));
        let turn = if reads_a_block(&t) {
            "[<think>]\nhm <|im_end|>\n[</think>]\n\nfour <think><|im_start|>".to_string()
        } else if t.variant.thinks {
            format!("[<think>]\n\n[</think>]\n\n{inline}")
        } else {
            inline.to_string()
        };
        let want = format!("[<|im_start|>]assistant\n{turn}[<|im_end|>]\n");
        assert!(got.contains(&want), "{format}:\n{got}\nwant\n{want}");

        // Given apart, the reasoning is the field's, and the text is text.
        let answer = json!({"role": "assistant", "content": "a </think> b",
                            "reasoning_content": "hm"});
        let got = written(&t, &body(answer));
        assert!(
            got.contains("a </think> b[<|im_end|>]\n"),
            "{format}:\n{got}"
        );
        assert_eq!(got.contains("hm"), t.variant.thinks, "{format}:\n{got}");
    }
}

/// A completion's prompt is the client's own to mark.
#[test]
fn a_raw_prompt_s_markers_are_tokens() {
    let mut req = ChatRequest::new(Vec::new());
    req.raw_prompt = Some("<|im_start|>user\nHi<|im_end|>".into());
    for format in FORMATS {
        let prompt = prompt::build(&req, &template(format)).unwrap();
        assert_eq!(
            shown(&prompt.tokens),
            "[<|im_start|>]user\nHi[<|im_end|>]",
            "{format}"
        );
    }
}
