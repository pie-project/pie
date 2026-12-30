//! What a watching model says, told as OpenAI's text responses: one opens at
//! its first word and closes where it falls silent or is asked anew.

use crate::wire::Wire;
use serde_json::{Value, json};

/// Why a response ended before the model fell silent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// It was asked something else.
    Asked,
    /// The client cancelled it.
    Cancelled,
    /// The session ended.
    Ended,
}

/// The response being said.
pub struct Reply {
    response: String,
    item: String,
    said: String,
    tokens: usize,
}

impl Reply {
    /// Opens the session's `n`th response, its item the `k`th.
    pub async fn open(wire: &mut Wire, n: u64, k: u64) -> Reply {
        let reply = Reply {
            response: wire.id("resp", n),
            item: wire.id("item", k),
            said: String::new(),
            tokens: 0,
        };
        let response = reply.response(wire, "in_progress", None, 0);
        wire.send("response.created", json!({"response": response}))
            .await;
        let item = reply.item("in_progress");
        let added = json!({"response_id": reply.response, "output_index": 0, "item": item});
        wire.send("response.output_item.added", added).await;
        let part = json!({"part": {"type": "text", "text": ""}});
        reply.tell(wire, "response.content_part.added", part).await;
        reply
    }

    /// `text` said by one token.
    pub async fn say(&mut self, wire: &mut Wire, text: &str) {
        self.tokens += 1;
        if !text.is_empty() {
            self.said.push_str(text);
            self.tell(wire, "response.output_text.delta", json!({"delta": text}))
                .await;
        }
    }

    /// Closes it, whole or `cut`; `context`: the rows of text it ends at.
    pub async fn close(self, wire: &mut Wire, cut: Option<Cut>, context: usize) {
        let status = match cut {
            None => "completed",
            Some(Cut::Ended) => "incomplete",
            Some(_) => "cancelled",
        };
        let done = json!({"text": self.said});
        self.tell(wire, "response.output_text.done", done).await;
        let part = json!({"part": {"type": "text", "text": self.said}});
        self.tell(wire, "response.content_part.done", part).await;
        let item = self.item(status);
        let done = json!({"response_id": self.response, "output_index": 0, "item": item});
        wire.send("response.output_item.done", done).await;
        let response = self.response(wire, status, cut, context);
        wire.send("response.done", json!({"response": response}))
            .await;
    }

    async fn tell(&self, wire: &mut Wire, kind: &str, mut event: Value) {
        event["response_id"] = self.response.as_str().into();
        event["item_id"] = self.item.as_str().into();
        event["output_index"] = 0.into();
        event["content_index"] = 0.into();
        wire.send(kind, event).await;
    }

    fn item(&self, status: &str) -> Value {
        // (an item is whole or it is not; a response says why)
        let (status, content) = match status {
            "in_progress" => (status, json!([])),
            "completed" => (status, json!([{"type": "output_text", "text": self.said}])),
            _ => (
                "incomplete",
                json!([{"type": "output_text", "text": self.said}]),
            ),
        };
        json!({
            "id": self.item,
            "object": "realtime.item",
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": content,
        })
    }

    fn response(&self, wire: &Wire, status: &str, cut: Option<Cut>, context: usize) -> Value {
        let done = status != "in_progress";
        let reason = cut.map(|cut| match cut {
            Cut::Asked => "turn_detected",
            Cut::Cancelled => "client_cancelled",
            Cut::Ended => "session_ended",
        });
        let input = context.saturating_sub(self.tokens);
        json!({
            "object": "realtime.response",
            "id": self.response,
            "conversation_id": wire.id("conv", 1),
            "status": status,
            "status_details": reason.map(|reason| json!({"type": status, "reason": reason})),
            "output": if done { json!([self.item(status)]) } else { json!([]) },
            "output_modalities": ["text"],
            "max_output_tokens": "inf",
            "usage": done.then(|| json!({
                "total_tokens": input + self.tokens,
                "input_tokens": input,
                "output_tokens": self.tokens,
            })),
            "metadata": null,
        })
    }
}
