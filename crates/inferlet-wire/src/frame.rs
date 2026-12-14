//! The streaming side of the gateway contract.
//!
//! Every `session.send` from a driver is one SSE frame:
//!
//! ```json
//! {"event": "content_block_delta", "data": {…}}
//! {"data": "[DONE]"}
//! ```
//!
//! `event` is optional and becomes the frame's `event:` line; `data` is
//! serialized as JSON unless it is a string, which is written verbatim (that
//! is how OpenAI's `[DONE]` terminator goes out). On a continuable input the
//! driver adds `continuation` to a frame before it sends it; nothing here
//! knows of it.

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub event: Option<String>,
    pub data: Value,
}

impl Frame {
    /// A JSON frame with no event name.
    pub fn data(data: Value) -> Self {
        Self { event: None, data }
    }

    /// A JSON frame under an SSE event name.
    pub fn event(event: &str, data: Value) -> Self {
        Self {
            event: Some(event.to_string()),
            data,
        }
    }

    /// A frame whose data is written as-is.
    pub fn raw(data: &str) -> Self {
        Self::data(Value::String(data.to_string()))
    }

    /// The frame as the gateway reads it.
    pub fn to_value(&self) -> Value {
        match &self.event {
            None => json!({"data": self.data}),
            Some(event) => json!({"event": event, "data": self.data}),
        }
    }
}

impl std::fmt::Display for Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_value())
    }
}
