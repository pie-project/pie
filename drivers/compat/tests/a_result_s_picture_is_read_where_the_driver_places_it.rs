//! A picture in a tool's result or a system message is read, where it
//! stands among the texts, for a driver that places one there, and refused
//! for any other; an assistant message's is refused for both.

use compat::{Incoming, Part, Role, parse_chat, parse_chat_pictured};
use serde_json::{Value, json};

const HI: &str = "data:image/png;base64,aGk=";

fn envelope(path: &str, body: &Value) -> Incoming {
    Incoming::parse(&json!({"path": path, "body": body}).to_string()).unwrap()
}

/// `body` refused by [`parse_chat`], and its message of `role` read by
/// [`parse_chat_pictured`]: text, the picture, text.
fn read(path: &str, role: Role, body: Value) {
    let envelope = envelope(path, &body);
    let (_, req) = parse_chat_pictured(&envelope).unwrap();
    let m = req.messages.iter().find(|m| m.role == role).unwrap();
    assert_eq!(m.images, [compat::Still::Encoded(b"hi".to_vec())], "{path}");
    assert!(
        matches!(&m.parts[..], [Part::Text(a), Part::Image(0), Part::Text(b)] if a == "a" && b == "b"),
        "{path}: {:?}",
        m.parts
    );
    if let Ok((_, req)) = parse_chat(&envelope) {
        // The Responses API's output is a value: without its picture, text.
        assert_eq!(path, "/v1/responses");
        assert!(req.messages.iter().all(|m| m.images.is_empty()));
    }
}

fn chat(role: &str) -> Value {
    json!({"messages": [{"role": "user", "content": "Go"}, {"role": role, "content": [
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {"url": HI}},
        {"type": "text", "text": "b"}]}]})
}

#[test]
fn a_result_s_picture_is_read_where_the_driver_places_it() {
    read("/v1/chat/completions", Role::Tool, chat("tool"));
    read("/v1/chat/completions", Role::System, chat("system"));
    read(
        "/v1/responses",
        Role::Tool,
        json!({"input": [
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": [
                {"type": "input_text", "text": "a"},
                {"type": "input_image", "image_url": HI},
                {"type": "input_text", "text": "b"}]}]}),
    );
    read(
        "/v1/messages",
        Role::Tool,
        json!({"max_tokens": 8, "messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c", "content": [
                {"type": "text", "text": "a"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                {"type": "text", "text": "b"}]}]}]}),
    );
}

#[test]
fn an_assistant_s_picture_is_refused() {
    let asked = envelope("/v1/chat/completions", &chat("assistant"));
    assert!(parse_chat(&asked).is_err());
    assert_eq!(parse_chat_pictured(&asked).unwrap_err().status, 400);
}
