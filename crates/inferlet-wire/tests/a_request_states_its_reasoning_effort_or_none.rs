//! A chat request's reasoning effort as it states it: `high` apart from
//! `xhigh`, and none where it states none.

use inferlet_wire::{ChatProtocol, Effort, Envelope, Thinking, parse_chat_as};
use serde_json::json;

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
    ] {
        let body = json!({"model": "m", "reasoning_effort": stated,
            "messages": [{"role": "user", "content": "Hi"}]});
        let envelope = Envelope::parse(&json!({ "body": body }).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
        assert_eq!((req.effort, req.thinking), (effort, thinking), "{stated}");
    }
}
