//! A field a route would read as another meant is refused by name, never
//! read as something else: a `thinking.type` but those Messages takes, a
//! `stop` entry that is no string. What they default to passes, null too.

use compat::{ApiError, ChatProtocol, ChatRequest, Incoming, Thinking, parse_chat_as};
use serde_json::{Value, json};

fn read(body: Value, protocol: &ChatProtocol) -> Result<ChatRequest, ApiError> {
    let envelope = Incoming::parse(&json!({ "body": body }).to_string()).unwrap();
    parse_chat_as(protocol, &envelope)
}

#[test]
fn a_thinking_type_messages_does_not_take_is_refused() {
    let thinking = |thinking: Value| {
        read(
            json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}],
                "thinking": thinking}),
            &ChatProtocol::Anthropic,
        )
    };
    for (stated, on) in [
        (json!(null), Thinking::Disabled),
        (
            json!({"type": "enabled", "budget_tokens": 1024}),
            Thinking::Enabled,
        ),
        (json!({"type": "adaptive"}), Thinking::Enabled),
        (json!({"type": "disabled"}), Thinking::Disabled),
    ] {
        assert_eq!(
            thinking(stated.clone()).map(|r| r.thinking),
            Ok(on),
            "{stated}"
        );
    }
    for stated in [json!({"type": "on"}), json!({"type": 1})] {
        let why = thinking(stated.clone()).expect_err("a type Messages does not take");
        assert_eq!(why.status, 400, "{stated}");
        assert!(
            why.message().contains("`thinking.type`"),
            "{}",
            why.message()
        );
    }
}

#[test]
fn a_stop_entry_that_is_no_string_is_refused() {
    let stop = |stop: Value| {
        read(
            json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "stop": stop}),
            &ChatProtocol::OpenAiChat,
        )
    };
    for passes in [json!(null), json!([]), json!("x"), json!(["x", "y"])] {
        assert!(stop(passes.clone()).is_ok(), "{passes}");
    }
    let why = stop(json!(["x", 3])).expect_err("an entry that is no string");
    assert_eq!(why.status, 400);
    assert_eq!(why.body["error"]["param"], "stop");
}
