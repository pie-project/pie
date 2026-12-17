//! Anthropic Messages (`POST /v1/messages`) over the loaded model.
//!
//! The Messages request becomes a [`ChatRequest`], and a reply is content
//! blocks — one `message`
//! body, or the named SSE events (`message_start`, `content_block_start`,
//! `content_block_delta`, `content_block_stop`, `message_delta`,
//! `message_stop`) with `stream: true`. Reasoning is a `thinking` block.
//!
//! Supported: `system` (string or text blocks), `messages` with `text`,
//! `tool_use` and `tool_result` blocks and a user's `image` blocks (a
//! `base64` source, or a `url` one, fetched), `tools` (custom tools with
//! `input_schema`), `tool_choice` (`auto`/`any`/`tool`/`none`), `thinking`
//! (`enabled`/`disabled`; off when absent, as the API says),
//! `stop_sequences`, `temperature`, `top_p`, `top_k`, `max_tokens`
//! (required), `stream`.
//!
//! Refused with 400: an image `url` that is no http(s) URL, document
//! blocks, built-in tool types, and more than one candidate. `anthropic-version` and
//! `metadata` are ignored.

use serde::Deserialize;
use serde_json::{Value, json};

use crate::chat::Pictures;
use crate::error::ApiError;
use crate::image::Picture;
use crate::reply::{Finish, Finished, Host};
use crate::request::{ChatRequest, Message, Role, Thinking, ToolCall, ToolChoice};
use crate::sse::SseEvent;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Body {
    max_tokens: Option<usize>,
    messages: Vec<Msg>,
    system: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    thinking: Option<Value>,
    stop_sequences: Option<Vec<String>>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    stream: bool,
}

#[derive(Deserialize)]
struct Msg {
    role: String,
    content: Value,
}

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::anthropic(message)
}

/// The picture of an `image` block: a `base64` source, its payload beside
/// its `media_type`, or a `url` source, fetched.
fn image_of(block: &Value, what: &str) -> Result<Picture, ApiError> {
    let source = block.get("source").unwrap_or(&Value::Null);
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let data = source.get("data").and_then(Value::as_str).unwrap_or("");
            crate::image::base64(data)
                .map(Picture::Bytes)
                .map_err(|_| invalid(format!("{what}: the image's `data` is not valid base64")))
        }
        Some("url") => {
            let url = source.get("url").and_then(Value::as_str).unwrap_or("");
            crate::image::remote(url).map_err(|e| invalid(format!("{what}: {e}")))
        }
        Some(other) => Err(invalid(format!(
            "{what}: an image source of type `{other}` is not supported; send its bytes as a `base64` source"
        ))),
        None => Err(invalid(format!("{what}: an image block needs a `source`"))),
    }
}

/// Appends text blocks (or a bare string) to `message`.
fn push_texts(message: &mut Message, value: &Value, what: &str) -> Result<(), ApiError> {
    match value {
        Value::String(s) => message.push_text(s.as_str()),
        Value::Array(blocks) => {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        message.push_text(block.get("text").and_then(Value::as_str).unwrap_or(""))
                    }
                    Some(other) => {
                        return Err(invalid(format!(
                            "{what}: block type `{other}` is not supported here"
                        )));
                    }
                    None => return Err(invalid(format!("{what}: block has no `type`"))),
                }
            }
        }
        Value::Null => {}
        _ => {
            return Err(invalid(format!(
                "{what}: must be a string or an array of blocks"
            )));
        }
    }
    Ok(())
}

/// Appends a tool result's blocks to `message`: its texts, and its pictures
/// where `pictures` reads a result's.
fn push_result(
    message: &mut Message,
    value: &Value,
    what: &str,
    pictures: Pictures,
) -> Result<(), ApiError> {
    let blocks = match value {
        Value::Array(blocks) if pictures.refuse(Role::Tool).is_none() => blocks,
        _ => return push_texts(message, value, what),
    };
    for block in blocks {
        if block.get("type").and_then(Value::as_str) == Some("image") {
            message.push_picture(image_of(block, what)?);
        } else {
            push_texts(message, &Value::Array(vec![block.clone()]), what)?;
        }
    }
    Ok(())
}

pub(crate) fn parse(body: Value, pictures: Pictures) -> Result<ChatRequest, ApiError> {
    let body: Body =
        serde_json::from_value(body).map_err(|e| invalid(format!("request body: {e}")))?;
    let max_tokens = body
        .max_tokens
        .ok_or_else(|| invalid("`max_tokens` is required"))?;
    if max_tokens == 0 {
        return Err(invalid("`max_tokens` must be at least 1"));
    }
    if body.messages.is_empty() {
        return Err(invalid("`messages` must not be empty"));
    }

    let mut messages = Vec::new();
    if let Some(system) = &body.system {
        let mut message = Message::new(Role::System);
        push_texts(&mut message, system, "system")?;
        if !message.content.is_empty() {
            messages.push(message);
        }
    }

    let mut call_names: Vec<(String, String)> = Vec::new();
    for (i, m) in body.messages.iter().enumerate() {
        let what = format!("messages[{i}]");
        match m.role.as_str() {
            "user" => match &m.content {
                Value::String(s) => messages.push(Message::text(Role::User, s.clone())),
                Value::Array(blocks) => {
                    let mut message = Message::new(Role::User);
                    for block in blocks {
                        match block.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                message.push_text(
                                    block.get("text").and_then(Value::as_str).unwrap_or(""),
                                );
                            }
                            Some("image") => message.push_picture(image_of(block, &what)?),
                            Some("tool_result") => {
                                let id = block
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                let mut result = Message::new(Role::Tool);
                                if let Some(v) = block.get("content") {
                                    let what = format!("{what}.tool_result");
                                    push_result(&mut result, v, &what, pictures)?;
                                }
                                result.tool_name = call_names
                                    .iter()
                                    .find(|(call_id, _)| call_id == id)
                                    .map(|(_, name)| name.clone());
                                result.tool_call_id = block
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                                messages.push(result);
                            }
                            Some(other) => {
                                return Err(invalid(format!(
                                    "{what}: block type `{other}` is not supported; only `text`, `image` and `tool_result` are"
                                )));
                            }
                            None => return Err(invalid(format!("{what}: block has no `type`"))),
                        }
                    }
                    if !message.content.is_empty() || !message.images.is_empty() {
                        messages.push(message);
                    }
                }
                _ => {
                    return Err(invalid(format!(
                        "{what}: content must be a string or blocks"
                    )));
                }
            },
            "assistant" => {
                let mut message = Message::new(Role::Assistant);
                match &m.content {
                    Value::String(s) => message.push_text(s.as_str()),
                    Value::Array(blocks) => {
                        for block in blocks {
                            match block.get("type").and_then(Value::as_str) {
                                Some("text") => message.push_text(
                                    block.get("text").and_then(Value::as_str).unwrap_or(""),
                                ),
                                Some("tool_use") => {
                                    let id = block
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let name = block
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let arguments = block
                                        .get("input")
                                        .cloned()
                                        .unwrap_or(json!({}))
                                        .to_string();
                                    call_names.push((id.clone(), name.clone()));
                                    message.tool_calls.push(ToolCall {
                                        id,
                                        name,
                                        arguments,
                                    });
                                }
                                Some("thinking") | Some("redacted_thinking") => {}
                                Some(other) => {
                                    return Err(invalid(format!(
                                        "{what}: block type `{other}` is not supported"
                                    )));
                                }
                                None => {
                                    return Err(invalid(format!("{what}: block has no `type`")));
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(invalid(format!(
                            "{what}: content must be a string or blocks"
                        )));
                    }
                }
                messages.push(message);
            }
            other => return Err(invalid(format!("{what}: unknown role `{other}`"))),
        }
    }

    let mut req = ChatRequest::new(messages);
    req.max_tokens = max_tokens;
    req.stream = body.stream;
    for (i, tool) in body.tools.unwrap_or_default().iter().enumerate() {
        if let Some(kind) = tool.get("type").and_then(Value::as_str)
            && kind != "custom"
        {
            return Err(invalid(format!(
                "tools[{i}]: built-in tool type `{kind}` is not supported"
            )));
        }
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("tools[{i}]: `name` is required")))?;
        let function = json!({
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description").cloned().unwrap_or(Value::Null),
                "parameters": tool.get("input_schema").cloned().unwrap_or(json!({"type": "object"})),
            },
        });
        req.tools.push(function.to_string());
    }
    req.tool_choice = match body
        .tool_choice
        .as_ref()
        .and_then(|c| c.get("type"))
        .and_then(Value::as_str)
    {
        None | Some("auto") => ToolChoice::Auto,
        Some("any") => ToolChoice::Required,
        Some("none") => ToolChoice::None,
        Some("tool") => {
            let name = body
                .tool_choice
                .as_ref()
                .and_then(|c| c.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("tool_choice of type `tool` needs `name`"))?;
            ToolChoice::Named(name.to_string())
        }
        Some(other) => return Err(invalid(format!("unknown tool_choice type `{other}`"))),
    };
    if req.tools.is_empty() && req.forces_tool_call() {
        return Err(invalid("tool_choice forces a call but `tools` is empty"));
    }
    req.thinking = match body
        .thinking
        .as_ref()
        .and_then(|t| t.get("type"))
        .and_then(Value::as_str)
    {
        Some("enabled") => Thinking::Enabled,
        _ => Thinking::Disabled,
    };
    if let Some(t) = body.temperature {
        req.sampling.temperature = t;
    }
    if let Some(p) = body.top_p {
        req.sampling.top_p = p;
    }
    if let Some(k) = body.top_k {
        req.sampling.top_k = k;
    }
    req.sampling.validate().map_err(invalid)?;
    req.stop = body.stop_sequences.unwrap_or_default();
    Ok(req)
}

fn stop_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop => "end_turn",
        Finish::Length => "max_tokens",
        Finish::ToolCalls => "tool_use",
        Finish::StopSequence => "stop_sequence",
        // Anthropic names no host stop; the turn ended as the host said.
        Finish::Abort => "end_turn",
    }
}

fn tool_use_block(short_id: &str, index: usize, call: &ToolCall) -> Value {
    let input: Value = serde_json::from_str(&call.arguments).unwrap_or(json!({}));
    let id = format!("toolu_{short_id}_{index}");
    json!({"type": "tool_use", "id": id, "name": call.name, "input": input})
}

fn usage(input: usize, output: usize) -> Value {
    json!({"input_tokens": input, "output_tokens": output})
}

/// The open content block of a streamed reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    short_id: String,
    model: String,
    frames: Vec<SseEvent>,
    index: usize,
    open: Option<Block>,
    calls: usize,
}

impl Stream {
    pub(crate) fn new(host: &Host) -> Self {
        Self {
            short_id: host.short_id.clone(),
            model: host.model.clone(),
            frames: Vec::new(),
            index: 0,
            open: None,
            calls: 0,
        }
    }

    fn send_event(&mut self, event: &str, data: Value) {
        self.frames.push(SseEvent::event(event, data));
    }

    fn take(&mut self) -> Vec<SseEvent> {
        std::mem::take(&mut self.frames)
    }

    fn close(&mut self) {
        if self.open.take().is_some() {
            let index = self.index;
            self.send_event(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            );
            self.index += 1;
        }
    }

    fn ensure(&mut self, block: Block) {
        if self.open == Some(block) {
            return;
        }
        self.close();
        let content_block = match block {
            Block::Thinking => json!({"type": "thinking", "thinking": ""}),
            Block::Text => json!({"type": "text", "text": ""}),
        };
        let index = self.index;
        self.send_event(
            "content_block_start",
            json!({"type": "content_block_start", "index": index, "content_block": content_block}),
        );
        self.open = Some(block);
    }

    fn delta(&mut self, delta: Value) {
        let index = self.index;
        self.send_event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": index, "delta": delta}),
        );
    }

    /// `message_start`: clients read `input_tokens` off it, before
    /// generation begins, so the driver counts the rendered prompt first.
    pub(crate) fn start(&mut self, prompt_tokens: usize) -> Vec<SseEvent> {
        let id = format!("msg_{}", self.short_id);
        let model = self.model.clone();
        self.send_event(
            "message_start",
            json!({"type": "message_start", "message": {
                "id": id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": usage(prompt_tokens, 0),
            }}),
        );
        self.take()
    }

    pub(crate) fn reasoning(&mut self, text: &str) -> Vec<SseEvent> {
        self.ensure(Block::Thinking);
        self.delta(json!({"type": "thinking_delta", "thinking": text}));
        self.take()
    }

    pub(crate) fn reasoning_end(&mut self) -> Vec<SseEvent> {
        self.close();
        self.take()
    }

    pub(crate) fn content(&mut self, text: &str) -> Vec<SseEvent> {
        self.ensure(Block::Text);
        self.delta(json!({"type": "text_delta", "text": text}));
        self.take()
    }

    pub(crate) fn tool_call(&mut self, call: &ToolCall) -> Vec<SseEvent> {
        self.close();
        let block = tool_use_block(&self.short_id, self.calls, call);
        let mut start = block.clone();
        start["input"] = json!({});
        let index = self.index;
        self.send_event(
            "content_block_start",
            json!({"type": "content_block_start", "index": index, "content_block": start}),
        );
        self.delta(json!({"type": "input_json_delta", "partial_json": call.arguments}));
        self.send_event(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        );
        self.index += 1;
        self.calls += 1;
        self.take()
    }

    pub(crate) fn finish(&mut self, outcome: &Finished) -> Vec<SseEvent> {
        if self.index == 0 && self.open.is_none() {
            self.ensure(Block::Text);
        }
        self.close();
        self.send_event(
            "message_delta",
            json!({"type": "message_delta",
                "delta": {"stop_reason": stop_reason(outcome.finish), "stop_sequence": outcome.stop_sequence},
                "usage": usage(outcome.prompt_tokens, outcome.completion_tokens)}),
        );
        self.send_event("message_stop", json!({"type": "message_stop"}));
        self.take()
    }
}

/// The `message` body.
pub(crate) fn body(host: &Host, outcome: &Finished) -> String {
    let id = format!("msg_{}", host.short_id);
    let mut content = Vec::new();
    let reasoning = outcome.reasoning.trim();
    if !reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": reasoning, "signature": ""}));
    }
    if !outcome.content.is_empty() || outcome.tool_calls.is_empty() {
        content.push(json!({"type": "text", "text": outcome.content}));
    }
    for (i, call) in outcome.tool_calls.iter().enumerate() {
        content.push(tool_use_block(&host.short_id, i, call));
    }
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": host.model,
        "content": content,
        "stop_reason": stop_reason(outcome.finish),
        "stop_sequence": outcome.stop_sequence,
        "usage": usage(outcome.prompt_tokens, outcome.completion_tokens),
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Part;

    fn turn(content: Value) -> Result<ChatRequest, ApiError> {
        parse(
            json!({"max_tokens": 8, "messages": [{"role": "user", "content": content}]}),
            Pictures::User,
        )
    }

    #[test]
    fn a_base64_image_block_lands_its_bytes_on_the_user_turn() {
        let req = turn(json!([
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}},
            {"type": "text", "text": "What is this?"},
        ]))
        .expect("an image block parses");
        let user = req.messages.last().expect("a user turn");
        assert_eq!(user.content, "What is this?");
        assert_eq!(user.images, vec![b"hello".to_vec()]);
        assert_eq!(
            user.parts,
            [Part::Image(0), Part::Text("What is this?".into())]
        );

        let alone = turn(json!([
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
        ]))
        .expect("an image alone is a turn");
        assert_eq!(alone.messages.last().unwrap().images, vec![b"hi".to_vec()]);
    }

    #[test]
    fn an_image_by_url_is_fetched() {
        let req = turn(json!([
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        ]))
        .expect("a url source parses");
        let user = req.messages.last().unwrap();
        assert_eq!(user.remote, [(0, "https://example.com/a.png".to_string())]);
        assert_eq!(user.parts, [Part::Image(0)]);
        let why = turn(json!([
            {"type": "image", "source": {"type": "url", "url": "file:///etc/a.png"}},
        ]))
        .expect_err("a url that is no http(s) is refused");
        assert_eq!(why.status, 400);
        assert!(why.body.to_string().contains("http(s)"), "{}", why.body);
    }
}
