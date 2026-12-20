//! A streamed reply's events, as the stream functions write them: an
//! optional `event:` name and the `data`, written as JSON unless it is a
//! string, which goes out verbatim (that is how OpenAI's `[DONE]`
//! terminator goes out). `compat::turn` writes each to the route's
//! server-sent event stream.

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: Value,
}

impl SseEvent {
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

    /// The event as JSON: its `event`, where it has one, and its `data`.
    pub fn to_value(&self) -> Value {
        match &self.event {
            None => json!({"data": self.data}),
            Some(event) => json!({"event": event, "data": self.data}),
        }
    }
}

impl std::fmt::Display for SseEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_value())
    }
}
