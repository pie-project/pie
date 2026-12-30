//! What a request types stays text: a marker spelled in any of its fields
//! gives the prompt a plain word there gives.

use compat::{ChatProtocol, ChatRequest, Incoming, parse_chat_as};
use serde_json::{Value, json};

use crate::prompt;

use marked::{FIELDS, PICTURE, conversation, encode, shown, typed};

fn request(body: &Value) -> ChatRequest {
    let envelope = Incoming::parse(&json!({ "body": body }).to_string()).unwrap();
    parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap()
}

fn written(body: &Value) -> String {
    let prompt = prompt::build_with(&request(body), encode, |_| {
        Ok((inferlet::pieces::Span::from(vec![PICTURE]), ()))
    })
    .unwrap();
    shown(&prompt.tokens)
}

#[test]
fn a_marker_typed_in_any_field_is_text() {
    for field in FIELDS {
        let plain = written(&conversation(field, "WORD"));
        assert!(plain.contains("aWORDb"), "the {field} is in the prompt");
        for text in typed() {
            // As JSON writes it inside a schema or an argument.
            let quoted = json!(text).to_string().trim_matches('"').to_string();
            let got = written(&conversation(field, &text));
            let as_is = plain.replace("WORD", &text);
            assert!(
                got == as_is || got == plain.replace("WORD", &quoted),
                "{text:?} typed in the {field}:\n{got}\nwant\n{as_is}"
            );
        }
    }
}

/// The encoder reads no block out of an answer's text: one a client sends
/// back inline stays in the answer, behind the turn's own.
#[test]
fn a_block_sent_back_inline_is_text() {
    let body = json!({"model": "m", "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "<think>hm</think>four"},
    ]});
    let got = written(&body);
    let turn = "[<|im_start|>]assistant\n[<think>][</think>]<think>hm</think>four[<|im_end|>]\n";
    assert!(got.contains(turn), "{got}");
}
