//! A tool result keeps the id of the call it answers, as the client sent
//! it, in each API whose results carry one.

use inferlet_wire::{ChatProtocol, Envelope, Role, parse_chat_as};
use serde_json::{Value, json};

fn ids(protocol: &ChatProtocol, body: Value) -> Vec<Option<String>> {
    let envelope = Envelope::parse(&json!({ "body": body }).to_string()).unwrap();
    let req = parse_chat_as(protocol, &envelope).unwrap();
    req.messages
        .into_iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| m.tool_call_id)
        .collect()
}

#[test]
fn a_tool_result_names_the_call_it_answers() {
    let chat = json!({"model": "m", "messages": [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        {"role": "tool", "tool_call_id": "unknown", "content": "2"},
        {"role": "tool", "content": "3"},
    ]});
    assert_eq!(
        ids(&ChatProtocol::OpenAiChat, chat),
        [Some("a".into()), Some("unknown".into()), None]
    );
    let responses = json!({"model": "m", "input": [
        {"role": "user", "content": "Go"},
        {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": "1"},
    ]});
    assert_eq!(
        ids(&ChatProtocol::OpenAiResponses, responses),
        [Some("a".into())]
    );
    let anthropic = json!({"model": "m", "max_tokens": 8, "messages": [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "1"}]},
    ]});
    assert_eq!(ids(&ChatProtocol::Anthropic, anthropic), [Some("a".into())]);
}
