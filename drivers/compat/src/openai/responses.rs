//! OpenAI Responses (`POST /v1/responses`) over the loaded model.
//!
//! `input` items become a [`ChatRequest`], and a reply is output items — a `reasoning` item, a
//! `message` with `output_text`, and `function_call` items — either as one
//! `response` body or as the named streaming events (`response.created`,
//! `response.output_item.added`, `response.output_text.delta`, …,
//! `response.completed`).
//!
//! Supported: `input` as a string or as message / `function_call` /
//! `function_call_output` items (a user message's `input_image` parts as
//! base64 `data:` URLs or http(s) URLs, fetched), `instructions`, function `tools`,
//! `tool_choice`, `text.format` (`text`/`json_object`/`json_schema`),
//! `reasoning.effort` (read as Chat Completions' `reasoning_effort`), `max_output_tokens`,
//! `temperature`, `top_p`, `top_k`, `stream`.
//!
//! Refused with 400: `previous_response_id` (this server keeps no
//! conversation state), input parts other than text and images, an image by
//! `file_id` or by a URL neither `data:` nor http(s), and built-in tool types.

use serde::Deserialize;
use serde_json::{Value, json};

use super::invalid;
use crate::chat::Pictures;
use crate::error::ApiError;
use crate::reply::{Finish, Finished, Host};
use crate::request::{ChatRequest, Message, ResponseFormat, Role, ToolCall, ToolChoice};
use crate::sse::SseEvent;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Body {
    input: Value,
    instructions: Option<String>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    text: Option<Value>,
    reasoning: Option<Value>,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    stream: bool,
    previous_response_id: Option<String>,
}

/// Appends `content` to `message`: its texts, and the pictures its
/// `input_image` parts carry.
fn push_content(message: &mut Message, content: &Value, what: &str) -> Result<(), ApiError> {
    match content {
        Value::String(s) => message.push_text(s.as_str()),
        Value::Array(parts) => {
            message.listed = true;
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("input_text") | Some("output_text") | Some("text") => {
                        message.push_text(part.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    Some("input_image") => {
                        if part.get("file_id").is_some_and(|f| !f.is_null()) {
                            return Err(invalid(
                                format!(
                                    "{what}: an `input_image` by `file_id` is not supported; send its bytes as a `data:` URL in `image_url`"
                                ),
                                Some("input"),
                            ));
                        }
                        let url = part
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        message.push_picture(
                            crate::image::url(url)
                                .map_err(|e| invalid(format!("{what}: {e}"), Some("input")))?,
                        );
                    }
                    Some(other) => {
                        return Err(invalid(
                            format!(
                                "{what}: part type `{other}` is not supported; only text and `input_image` parts are"
                            ),
                            Some("input"),
                        ));
                    }
                    None => {
                        return Err(invalid(
                            format!("{what}: part has no `type`"),
                            Some("input"),
                        ));
                    }
                }
            }
        }
        Value::Null => {}
        _ => {
            return Err(invalid(
                format!("{what}: content must be a string or parts"),
                Some("input"),
            ));
        }
    }
    Ok(())
}

/// Whether a call's output is parts, a picture among them.
fn pictured(output: &Value) -> bool {
    let is = |part: &Value| part.get("type").and_then(Value::as_str) == Some("input_image");
    output.as_array().is_some_and(|parts| parts.iter().any(is))
}

pub(crate) fn parse(body: Value, pictures: Pictures) -> Result<ChatRequest, ApiError> {
    let body: Body =
        serde_json::from_value(body).map_err(|e| invalid(format!("request body: {e}"), None))?;
    if body.previous_response_id.is_some() {
        return Err(invalid(
            "`previous_response_id` is not supported: this server keeps no conversation state; send the whole conversation as `input`",
            Some("previous_response_id"),
        ));
    }
    let mut messages = Vec::new();
    if let Some(instructions) = body.instructions.filter(|s| !s.is_empty()) {
        messages.push(Message::text(Role::System, instructions));
    }
    let mut call_names: Vec<(String, String)> = Vec::new();
    // Not replayed, but stated: the text of the turn it is ahead of is the
    // answer.
    let mut reasoned = false;
    match &body.input {
        Value::String(s) => messages.push(Message::text(Role::User, s.clone())),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                let what = format!("input[{i}]");
                match item.get("type").and_then(Value::as_str) {
                    None | Some("message") => {
                        let role = match item.get("role").and_then(Value::as_str) {
                            Some("user") => Role::User,
                            Some("assistant") => Role::Assistant,
                            Some("system") | Some("developer") => Role::System,
                            Some(other) => {
                                return Err(invalid(
                                    format!("{what}: unknown role `{other}`"),
                                    Some("input"),
                                ));
                            }
                            None => {
                                return Err(invalid(
                                    format!("{what}: message has no `role`"),
                                    Some("input"),
                                ));
                            }
                        };
                        let mut message = Message::new(role);
                        push_content(
                            &mut message,
                            item.get("content").unwrap_or(&Value::Null),
                            &what,
                        )?;
                        if let (false, Some(why)) =
                            (message.images.is_empty(), pictures.refuse(role))
                        {
                            return Err(invalid(format!("{what}: {why}"), Some("input")));
                        }
                        messages.push(message);
                    }
                    Some("function_call") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        call_names.push((call_id.clone(), name.clone()));
                        let call = ToolCall {
                            id: call_id,
                            name,
                            arguments,
                        };
                        match messages.last_mut() {
                            Some(last) if last.role == Role::Assistant => {
                                last.tool_calls.push(call)
                            }
                            _ => {
                                let mut m = Message::new(Role::Assistant);
                                m.tool_calls.push(call);
                                messages.push(m);
                            }
                        }
                    }
                    Some("function_call_output") => {
                        let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                        let mut m = Message::new(Role::Tool);
                        match item.get("output") {
                            Some(parts)
                                if pictures.refuse(Role::Tool).is_none() && pictured(parts) =>
                            {
                                push_content(&mut m, parts, &what)?
                            }
                            Some(Value::String(s)) => m.push_text(s.as_str()),
                            Some(other) => m.push_text(other.to_string()),
                            None => m.push_text(""),
                        }
                        m.tool_name = call_names
                            .iter()
                            .find(|(id, _)| id == call_id)
                            .map(|(_, name)| name.clone());
                        m.tool_call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        messages.push(m);
                    }
                    Some("reasoning") => {
                        reasoned = true;
                        continue;
                    }
                    Some(other) => {
                        return Err(invalid(
                            format!("{what}: item type `{other}` is not supported"),
                            Some("input"),
                        ));
                    }
                }
                if std::mem::take(&mut reasoned)
                    && let Some(turn) = messages.last_mut()
                    && turn.role == Role::Assistant
                {
                    turn.reasoning = Some(String::new());
                }
            }
        }
        Value::Null => return Err(invalid("`input` is required", Some("input"))),
        _ => {
            return Err(invalid(
                "`input` must be a string or an array of items",
                Some("input"),
            ));
        }
    }
    if messages.is_empty() {
        return Err(invalid("`input` must not be empty", Some("input")));
    }

    let mut req = ChatRequest::new(messages);
    req.stream = body.stream;
    for (i, tool) in body.tools.unwrap_or_default().iter().enumerate() {
        match tool.get("type").and_then(Value::as_str) {
            Some("function") => {
                let name = tool.get("name").and_then(Value::as_str).ok_or_else(|| {
                    invalid(format!("tools[{i}]: `name` is required"), Some("tools"))
                })?;
                let function = json!({"type": "function", "function": {
                    "name": name,
                    "description": tool.get("description").cloned().unwrap_or(Value::Null),
                    "parameters": tool.get("parameters").cloned().unwrap_or(json!({"type": "object"})),
                }});
                req.tools.push(function.to_string());
            }
            Some(other) => {
                return Err(invalid(
                    format!("tools[{i}]: tool type `{other}` is not supported"),
                    Some("tools"),
                ));
            }
            None => {
                return Err(invalid(
                    format!("tools[{i}]: tool has no `type`"),
                    Some("tools"),
                ));
            }
        }
    }
    req.tool_choice = match body.tool_choice {
        None => ToolChoice::Auto,
        Some(Value::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => {
                return Err(invalid(
                    format!("unknown tool_choice `{other}`"),
                    Some("tool_choice"),
                ));
            }
        },
        Some(Value::Object(o)) => {
            let name = o
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("tool_choice object needs `name`", Some("tool_choice")))?;
            ToolChoice::Named(name.to_string())
        }
        Some(_) => {
            return Err(invalid(
                "tool_choice must be a string or an object",
                Some("tool_choice"),
            ));
        }
    };
    if req.tools.is_empty() && req.forces_tool_call() {
        return Err(invalid(
            "tool_choice forces a call but `tools` is empty",
            Some("tool_choice"),
        ));
    }
    let format = body.text.as_ref().and_then(|t| t.get("format"));
    req.response_format = match format.and_then(|f| f.get("type")).and_then(Value::as_str) {
        None | Some("text") => ResponseFormat::Text,
        Some("json_object") => ResponseFormat::JsonObject,
        Some("json_schema") => {
            let schema = format.and_then(|f| f.get("schema")).ok_or_else(|| {
                invalid(
                    "text.format of type json_schema needs `schema`",
                    Some("text"),
                )
            })?;
            ResponseFormat::JsonSchema(schema.to_string())
        }
        Some(other) => {
            return Err(invalid(
                format!("unknown text.format type `{other}`"),
                Some("text"),
            ));
        }
    };
    super::reasoning_effort(
        &mut req,
        body.reasoning.as_ref().and_then(|r| r.get("effort")),
        "reasoning.effort",
    )?;
    if let Some(max) = body.max_output_tokens {
        if max == 0 {
            return Err(invalid(
                "max_output_tokens must be at least 1",
                Some("max_output_tokens"),
            ));
        }
        req.max_tokens = max;
    }
    if let Some(t) = body.temperature {
        req.sampling.temperature = Some(t);
    }
    if let Some(p) = body.top_p {
        req.sampling.top_p = Some(p);
    }
    if let Some(k) = body.top_k {
        req.sampling.top_k = Some(k);
    }
    req.sampling.validate().map_err(|e| invalid(e, None))?;
    Ok(req)
}

fn usage(outcome: &Finished) -> Value {
    json!({
        "input_tokens": outcome.prompt_tokens,
        "output_tokens": outcome.completion_tokens,
        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
        "input_tokens_details": {"cached_tokens": outcome.cached_tokens},
        "output_tokens_details": {"reasoning_tokens": 0},
    })
}

/// The response object, with whatever `output` and `status` it has now.
#[derive(Clone, Debug, PartialEq)]
struct Shell {
    id: String,
    created_at: u64,
    model: String,
}

impl Shell {
    fn response(
        &self,
        status: &str,
        output: Vec<Value>,
        usage: Option<Value>,
        finish: Option<Finish>,
    ) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": null,
            "incomplete_details": match finish {
                Some(Finish::Length) => json!({"reason": "max_output_tokens"}),
                _ => Value::Null,
            },
            "model": self.model,
            "output": output,
            "usage": usage,
            "parallel_tool_calls": true,
            "previous_response_id": null,
            "store": false,
            "metadata": {},
        })
    }
}

fn reasoning_item(id: &str, text: &str) -> Value {
    json!({"type": "reasoning", "id": id, "summary": [], "content": [{"type": "reasoning_text", "text": text}]})
}

fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({"type": "message", "id": id, "status": status, "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]})
}

fn function_call_item(id: &str, call: &ToolCall, status: &str) -> Value {
    json!({"type": "function_call", "id": id, "call_id": call.id, "name": call.name,
        "arguments": call.arguments, "status": status})
}

/// The open output item of a streamed reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Reasoning,
    Message,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    short_id: String,
    shell: Shell,
    frames: Vec<SseEvent>,
    seq: u64,
    index: usize,
    open: Option<Item>,
    item_id: String,
    text: String,
    reasoning: String,
    output: Vec<Value>,
}

impl Stream {
    fn event(&mut self, kind: &str, mut data: Value) {
        data["type"] = Value::String(kind.to_string());
        data["sequence_number"] = Value::from(self.seq);
        self.seq += 1;
        self.frames.push(SseEvent::event(kind, data));
    }

    fn close(&mut self) {
        let Some(item) = self.open.take() else {
            return;
        };
        let id = self.item_id.clone();
        let done = match item {
            Item::Reasoning => {
                let text = std::mem::take(&mut self.reasoning);
                self.event("response.reasoning_text.done", json!({"item_id": id, "output_index": self.index, "content_index": 0, "text": text}));
                reasoning_item(&id, &text)
            }
            Item::Message => {
                let text = std::mem::take(&mut self.text);
                self.event("response.output_text.delta", json!({"item_id": id, "output_index": self.index, "content_index": 0, "delta": "", "logprobs": []}));
                self.event("response.output_text.done", json!({"item_id": id, "output_index": self.index, "content_index": 0, "text": text, "logprobs": []}));
                let part =
                    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []});
                self.event("response.content_part.done", json!({"item_id": id, "output_index": self.index, "content_index": 0, "part": part}));
                message_item(&id, &text, "completed")
            }
        };
        self.event(
            "response.output_item.done",
            json!({"output_index": self.index, "item": done.clone()}),
        );
        self.output.push(done);
        self.index += 1;
    }

    fn ensure(&mut self, item: Item) {
        if self.open == Some(item) {
            return;
        }
        self.close();
        let id = match item {
            Item::Reasoning => format!("rs_{}_{}", self.short_id, self.index),
            Item::Message => format!("msg_{}_{}", self.short_id, self.index),
        };
        let added = match item {
            Item::Reasoning => json!({"type": "reasoning", "id": id, "summary": []}),
            Item::Message => message_item(&id, "", "in_progress"),
        };
        self.event(
            "response.output_item.added",
            json!({"output_index": self.index, "item": added}),
        );
        if item == Item::Message {
            let part =
                json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []});
            self.event("response.content_part.added", json!({"item_id": id, "output_index": self.index, "content_index": 0, "part": part}));
        }
        self.item_id = id;
        self.open = Some(item);
    }

    fn take(&mut self) -> Vec<SseEvent> {
        std::mem::take(&mut self.frames)
    }

    pub(crate) fn new(host: &Host) -> Self {
        Self {
            short_id: host.short_id.clone(),
            shell: Shell::of(host),
            frames: Vec::new(),
            seq: 0,
            index: 0,
            open: None,
            item_id: String::new(),
            text: String::new(),
            reasoning: String::new(),
            output: Vec::new(),
        }
    }

    /// The stream failed once open: an `error` event, its code the
    /// error's type, numbered in the stream's sequence.
    pub(crate) fn error(&mut self, error: &crate::error::ApiError) -> Vec<SseEvent> {
        let code = error
            .body
            .pointer("/error/type")
            .cloned()
            .unwrap_or(Value::Null);
        self.event(
            "error",
            json!({"code": code, "message": error.message(), "param": error.param()}),
        );
        self.take()
    }

    pub(crate) fn start(&mut self) -> Vec<SseEvent> {
        let created = self.shell.response("in_progress", Vec::new(), None, None);
        self.event("response.created", json!({"response": created.clone()}));
        self.event("response.in_progress", json!({"response": created}));
        self.take()
    }

    pub(crate) fn reasoning(&mut self, delta: &str) -> Vec<SseEvent> {
        self.ensure(Item::Reasoning);
        self.reasoning.push_str(delta);
        let id = self.item_id.clone();
        self.event(
            "response.reasoning_text.delta",
            json!({"item_id": id, "output_index": self.index, "content_index": 0, "delta": delta}),
        );
        self.take()
    }

    pub(crate) fn reasoning_end(&mut self) -> Vec<SseEvent> {
        self.close();
        self.take()
    }

    pub(crate) fn content(&mut self, delta: &str) -> Vec<SseEvent> {
        self.ensure(Item::Message);
        self.text.push_str(delta);
        let id = self.item_id.clone();
        self.event("response.output_text.delta", json!({"item_id": id, "output_index": self.index, "content_index": 0, "delta": delta, "logprobs": []}));
        self.take()
    }

    pub(crate) fn tool_call(&mut self, call: &ToolCall) -> Vec<SseEvent> {
        self.close();
        let id = format!("fc_{}_{}", self.short_id, self.index);
        let mut added = function_call_item(&id, call, "in_progress");
        added["arguments"] = Value::String(String::new());
        self.event(
            "response.output_item.added",
            json!({"output_index": self.index, "item": added}),
        );
        self.event(
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": self.index, "delta": call.arguments}),
        );
        self.event(
            "response.function_call_arguments.done",
            json!({"item_id": id, "output_index": self.index, "arguments": call.arguments}),
        );
        let done = function_call_item(&id, call, "completed");
        self.event(
            "response.output_item.done",
            json!({"output_index": self.index, "item": done.clone()}),
        );
        self.output.push(done);
        self.index += 1;
        self.take()
    }

    pub(crate) fn finish(&mut self, outcome: &Finished) -> Vec<SseEvent> {
        let status = status(outcome);
        if self.output.is_empty() && self.open.is_none() {
            self.ensure(Item::Message);
        }
        self.close();
        let output = std::mem::take(&mut self.output);
        let usage = usage(outcome);
        let response = self
            .shell
            .response(status, output, Some(usage), Some(outcome.finish));
        let kind = if status == "completed" {
            "response.completed"
        } else {
            "response.incomplete"
        };
        self.event(kind, json!({"response": response}));
        self.take()
    }
}

fn status(outcome: &Finished) -> &'static str {
    if outcome.finish == Finish::Length {
        "incomplete"
    } else {
        "completed"
    }
}

impl Shell {
    fn of(host: &Host) -> Self {
        Self {
            id: format!("resp_{}", host.short_id),
            created_at: host.created,
            model: host.model.clone(),
        }
    }
}

/// The `response` body.
pub(crate) fn body(host: &Host, outcome: &Finished) -> String {
    let shell = Shell::of(host);
    let short_id = &host.short_id;
    let mut output = Vec::new();
    let reasoning = outcome.reasoning.trim();
    if !reasoning.is_empty() {
        output.push(reasoning_item(&format!("rs_{short_id}"), reasoning));
    }
    if !outcome.content.is_empty() || outcome.tool_calls.is_empty() {
        output.push(message_item(
            &format!("msg_{short_id}"),
            &outcome.content,
            "completed",
        ));
    }
    for (i, call) in outcome.tool_calls.iter().enumerate() {
        output.push(function_call_item(
            &format!("fc_{short_id}_{i}"),
            call,
            "completed",
        ));
    }
    let usage = usage(outcome);
    shell
        .response(status(outcome), output, Some(usage), Some(outcome.finish))
        .to_string()
}
#[cfg(test)]
mod tests {
    use super::*;

    fn turn(role: &str, content: Value) -> Result<ChatRequest, ApiError> {
        parse(
            json!({"input": [{"type": "message", "role": role, "content": content}]}),
            Pictures::User,
        )
    }

    #[test]
    fn an_http_image_is_fetched_and_one_by_file_id_or_another_url_or_off_a_user_turn_is_refused() {
        let remote = turn(
            "user",
            json!([{"type": "input_image", "image_url": "https://example.com/a.png"}]),
        )
        .expect("an http(s) image is fetched");
        let user = remote.messages.last().unwrap();
        assert_eq!(user.remote, [(0, "https://example.com/a.png".to_string())]);
        for (role, part) in [
            ("user", json!({"type": "input_image", "file_id": "file-1"})),
            (
                "user",
                json!({"type": "input_image", "image_url": "ftp://example.com/a.png"}),
            ),
            (
                "assistant",
                json!({"type": "input_image", "image_url": "data:image/png;base64,aGk="}),
            ),
        ] {
            let why = turn(role, json!([part])).expect_err("refused");
            assert_eq!(why.status, 400, "{}", why.body);
        }
    }
}
