//! A stream that fails once open (its status already sent) ends with the
//! error as its API streams one, never dropped without a word: a client
//! reads what failed, and that another try may land where the host was
//! short of room.

use compat::{ChatProtocol, ChatStream, Host, Incoming, parse_chat_as, sse_error, sse_start};
use serde_json::{Value, json};

fn stream(protocol: &ChatProtocol, body: Value) -> ChatStream {
    let envelope = Incoming::parse(&json!({ "body": body }).to_string()).unwrap();
    let req = parse_chat_as(protocol, &envelope).unwrap();
    let host = Host {
        short_id: "abc".into(),
        created: 0,
        model: "m".into(),
        prefix_tokens: 0,
    };
    ChatStream::new(protocol, &req, &host)
}

#[test]
fn a_stream_that_fails_once_open_ends_with_its_api_s_error() {
    let short = "pipeline: [starved] There wasn't enough memory to answer.";
    let told = "There wasn't enough memory to answer.";
    let user = json!([{"role": "user", "content": "Go"}]);

    let chat = ChatProtocol::OpenAiChat;
    let mut s = stream(
        &chat,
        json!({"model": "m", "messages": user, "stream": true}),
    );
    let frames = sse_error(&mut s, &chat.server(short));
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].event, None);
    assert_eq!(frames[0].data["error"]["type"], "overloaded_error");
    assert_eq!(frames[0].data["error"]["message"], told);

    let messages = ChatProtocol::Anthropic;
    let mut s = stream(
        &messages,
        json!({"model": "m", "max_tokens": 8, "messages": user, "stream": true}),
    );
    let frames = sse_error(&mut s, &messages.server(short));
    assert_eq!(frames[0].event.as_deref(), Some("error"));
    assert_eq!(frames[0].data["type"], "error");
    assert_eq!(frames[0].data["error"]["type"], "overloaded_error");

    let responses = ChatProtocol::OpenAiResponses;
    let mut s = stream(
        &responses,
        json!({"model": "m", "input": "Go", "stream": true}),
    );
    let opened = sse_start(&mut s, 3).len();
    let frames = sse_error(&mut s, &responses.server(short));
    assert_eq!(frames[0].event.as_deref(), Some("error"));
    assert_eq!(frames[0].data["type"], "error");
    assert_eq!(frames[0].data["code"], "overloaded_error");
    assert_eq!(frames[0].data["message"], told);
    assert_eq!(frames[0].data["sequence_number"], opened);

    let failed = chat.server("pipeline: forward failed");
    let mut s = stream(
        &chat,
        json!({"model": "m", "messages": user, "stream": true}),
    );
    assert_eq!(
        sse_error(&mut s, &failed)[0].data["error"]["type"],
        "server_error"
    );
}

/// A refused lane streamed ends with its own sentence alone, as a whole
/// answer's error does: no path of a build, nothing of a channel.
#[test]
fn a_streamed_refusal_ends_with_the_request_s_own_sentence() {
    let own = "token 200000, out of range for a vocabulary of 151936";
    let refused = format!(
        "prefill drain: channel /pie/crates/inferlet/src/step/mod.rs:598 take: channel is \
         poisoned: pipeline: forward failed: engine: lane 0 refused: instance 1: \
         [invalid_request] {own}"
    );
    let user = json!([{"role": "user", "content": "Go"}]);
    for (protocol, body) in [
        (
            ChatProtocol::OpenAiChat,
            json!({"model": "m", "messages": user, "stream": true}),
        ),
        (
            ChatProtocol::Anthropic,
            json!({"model": "m", "max_tokens": 8, "messages": user, "stream": true}),
        ),
        (
            ChatProtocol::OpenAiResponses,
            json!({"model": "m", "input": "Go", "stream": true}),
        ),
    ] {
        let mut s = stream(&protocol, body);
        let frames = sse_error(&mut s, &protocol.server(&refused));
        let said = frames
            .iter()
            .map(|frame| frame.data.to_string())
            .collect::<String>();
        assert!(said.contains(own), "{said}");
        assert!(!said.contains('/') && !said.contains("poisoned"), "{said}");
    }
}
