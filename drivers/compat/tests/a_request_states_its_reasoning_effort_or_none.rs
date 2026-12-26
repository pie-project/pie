//! A request's reasoning effort as it states it, the same from Chat
//! Completions and Responses: `high` apart from `xhigh`, none where it
//! states none, and a value OpenAI's schema does not hold refused.

use compat::{ApiError, ChatProtocol, ChatRequest, Effort, Incoming, Thinking, parse_chat_as};
use serde_json::{Value, json};

fn read(body: Value, protocol: &ChatProtocol) -> Result<ChatRequest, ApiError> {
    let envelope = Incoming::parse(&json!({ "body": body }).to_string()).unwrap();
    parse_chat_as(protocol, &envelope)
}

/// `stated` as each place a request states an effort.
fn everywhere(stated: &Value) -> [(&'static str, Result<ChatRequest, ApiError>); 3] {
    let messages = json!([{"role": "user", "content": "Hi"}]);
    [
        (
            "reasoning_effort",
            read(
                json!({"model": "m", "messages": messages, "reasoning_effort": stated}),
                &ChatProtocol::OpenAiChat,
            ),
        ),
        (
            "chat_template_kwargs.reasoning_effort",
            read(
                json!({"model": "m", "messages": messages,
                    "chat_template_kwargs": {"reasoning_effort": stated}}),
                &ChatProtocol::OpenAiChat,
            ),
        ),
        (
            "reasoning.effort",
            read(
                json!({"model": "m", "input": "Hi", "reasoning": {"effort": stated}}),
                &ChatProtocol::OpenAiResponses,
            ),
        ),
    ]
}

#[test]
fn a_request_states_its_reasoning_effort_or_none() {
    for (stated, effort, thinking) in [
        (json!(null), None, Thinking::ModelDefault),
        (json!("none"), None, Thinking::Disabled),
        (json!("minimal"), Some(Effort::Low), Thinking::Enabled),
        (json!("low"), Some(Effort::Low), Thinking::Enabled),
        (json!("medium"), Some(Effort::Medium), Thinking::Enabled),
        (json!("high"), Some(Effort::High), Thinking::Enabled),
        (json!("xhigh"), Some(Effort::Xhigh), Thinking::Enabled),
        (json!("max"), Some(Effort::Xhigh), Thinking::Enabled),
    ] {
        for (at, req) in everywhere(&stated) {
            let req = req.unwrap();
            assert_eq!(
                (req.effort, req.thinking),
                (effort, thinking),
                "{at} {stated}"
            );
            assert_eq!(req.effort_minimal, stated == "minimal", "{at} {stated}");
        }
    }
}

#[test]
fn an_effort_of_another_name_is_refused() {
    for stated in [
        json!("off"),
        json!("High"),
        json!(""),
        json!(3),
        json!(true),
    ] {
        for (at, req) in everywhere(&stated) {
            let e = req.unwrap_err();
            let error = &e.body["error"];
            assert_eq!(
                (e.status, error["param"].as_str()),
                (400, Some(at)),
                "{stated}"
            );
            let message = error["message"].as_str().unwrap();
            for accepted in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
                assert!(message.contains(&format!("`{accepted}`")), "{message}");
            }
        }
    }
}
