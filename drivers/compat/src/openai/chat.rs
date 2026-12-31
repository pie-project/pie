//! OpenAI Chat Completions (`POST /v1/chat/completions`).
//!
//! The request body becomes a [`ChatRequest`]; a reply is
//! `chat.completion.chunk` frames (with `stream: true`) or one
//! `chat.completion` body. Reasoning goes out as `reasoning_content`, the
//! convention the open inference servers share.
//!
//! Supported: `messages` (system/user/assistant/tool, text and image
//! parts, an image by `data:` URL or fetched by http(s) URL, and
//! `video_url` parts as well, a video looked at as often as its model's
//! release does or as vLLM's `mm_processor_kwargs` or
//! `media_io_kwargs.video` ask, by `fps` or `num_frames`), `tools` and `tool_choice` (`none`/`auto`/`required`/named),
//! `response_format` (`text`/`json_object`/`json_schema`, and vLLM's and
//! SGLang's `structural_tag`), `stream` and `stream_options.include_usage`,
//! `temperature`, `top_p`, `top_k`, the penalties, vLLM's `min_tokens` and
//! `min_p`, `n`, `logprobs`/`top_logprobs`/`logprobs_mode`, vLLM's
//! `prompt_logprobs` (an integer, unstreamed, text prompts),
//! `reasoning_effort` (`none` switches thinking off; `minimal`/`low`,
//! `medium`, `high` and `xhigh`/`max` state the effort a template writes) and
//! `chat_template_kwargs.enable_thinking`,
//! `chat_template_kwargs.preserve_thinking` (read where the model's release
//! template reads it), and an assistant message's
//! `reasoning_content` replayed.
//!
//! Refused with 400: content parts other than text and images, a reasoning
//! effort of another name, and a non-empty `logit_bias`. Every other unknown field is ignored, as OpenAI
//! does.

use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    PendingIds, chat_logprob, choices, invalid, no_logit_bias, stop_reason, stop_sequences,
    usage_of,
};
use crate::chat::Pictures;
use crate::error::ApiError;
use crate::numbers;
use crate::reply::{Finish, Finished, Host, Logprob, Token};
use crate::request::{ChatRequest, Message, Pace, Role, Thinking, ToolCall, ToolChoice};
use crate::sse::SseEvent;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Body {
    messages: Vec<Msg>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    stream: bool,
    stream_options: Option<StreamOptions>,
    return_token_ids: bool,
    return_tokens_as_token_ids: bool,
    temperature: Option<f32>,
    speculative: Option<bool>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    min_tokens: usize,
    ignore_eos: bool,
    stop: Option<Value>,
    stop_token_ids: Option<Vec<u32>>,
    include_stop_str_in_output: bool,
    seed: Option<i64>,
    n: Option<u32>,
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
    logprobs_mode: Option<String>,
    prompt_logprobs: Option<i64>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    reasoning_effort: Option<Value>,
    chat_template_kwargs: Option<Value>,
    mm_processor_kwargs: Option<Value>,
    media_io_kwargs: Option<Value>,
    logit_bias: Option<Value>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
struct Msg {
    role: String,
    content: Option<Value>,
    /// An earlier answer's reasoning, as the open servers return it.
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    tool_calls: Option<Vec<WireToolCall>>,
    tool_call_id: Option<String>,
    name: Option<String>,
}

#[derive(Deserialize)]
struct WireToolCall {
    id: Option<String>,
    function: WireFunction,
}

#[derive(Deserialize)]
struct WireFunction {
    name: String,
    arguments: Option<Value>,
}

/// The clip an `input_audio` part (OpenAI's: base64 beside its format) or an
/// `audio_url` part (the open servers': a URL, as an `image_url`'s) carries.
fn clip(part: &Value, kind: &str) -> Result<crate::image::Picture, String> {
    let held = part.get(kind);
    if kind == "audio_url" {
        let url = held.and_then(|u| u.get("url").or(Some(u)));
        return crate::image::clip_url(url.and_then(Value::as_str).unwrap_or(""));
    }
    // (its bytes say what they are, whatever `format` calls them)
    let data = (held.and_then(|a| a.get("data"))).and_then(Value::as_str);
    let data = data.ok_or("`input_audio` has no `data`")?;
    crate::image::base64(data)
        .map(crate::image::Picture::Bytes)
        .map_err(|_| "`input_audio.data` is not valid base64".into())
}

/// The usage of every choice, and in it that a video's sound went unheard.
fn usage(req: &ChatRequest, outcomes: &[Finished]) -> Value {
    let mut usage = usage_of(outcomes);
    if req.options.unheard {
        usage["prompt_tokens_details"]["video_sound"] = json!("unheard");
    }
    usage
}

/// How often the request asks its videos to be looked at.
fn pace(body: &Body) -> Result<Pace, ApiError> {
    let video = body.media_io_kwargs.as_ref().and_then(|k| k.get("video"));
    let asked = |key: &str| {
        let stated = |at: Option<&Value>| at?.get(key).filter(|v| !v.is_null()).cloned();
        stated(body.mm_processor_kwargs.as_ref()).or_else(|| stated(video))
    };
    // (vLLM's -1: every one there is, which the model's own way thins)
    let asked = |key: &str| asked(key).filter(|v| v.as_i64() != Some(-1));
    let refuse = |key: &str| invalid(format!("`{key}` of a video is a number above 0"), Some(key));
    let fps = match asked("fps") {
        None => None,
        Some(v) => Some(
            v.as_f64()
                .filter(|&n| n > 0.0 && numbers::held("fps", n, &(0.0..=numbers::LARGEST)).is_ok())
                .ok_or_else(|| refuse("fps"))?,
        ),
    };
    let frames = match asked("num_frames") {
        None => None,
        Some(v) => {
            let count = v.as_u64().and_then(|n| u32::try_from(n).ok());
            Some(
                count
                    .filter(|&n| n > 0)
                    .ok_or_else(|| refuse("num_frames"))?,
            )
        }
    };
    Ok(Pace { fps, frames })
}

/// Appends `content` to `message`: its texts, the pictures its `image_url`
/// parts carry, the videos its `video_url` parts do, looked at as `pace`
/// says, and the clips its `input_audio` and `audio_url` parts do.
fn push_content(
    message: &mut Message,
    content: Option<Value>,
    pace: Pace,
    param: &str,
) -> Result<(), ApiError> {
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => message.push_text(s),
        Some(Value::Array(parts)) => {
            message.listed = true;
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        message.push_text(part.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    Some("image_url") => {
                        let url = part
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        message.push_picture(
                            crate::image::url(url).map_err(|e| invalid(e, Some(param)))?,
                        );
                    }
                    Some("video_url") => {
                        let held = part.get("video_url");
                        let url = held.and_then(|u| u.get("url").or(Some(u)));
                        let url = url.and_then(Value::as_str).unwrap_or("");
                        let video = crate::image::video_url(url);
                        message.push_video(video.map_err(|e| invalid(e, Some(param)))?, pace);
                    }
                    Some(kind @ ("input_audio" | "audio_url")) => {
                        message.push_clip(clip(&part, kind).map_err(|e| invalid(e, Some(param)))?);
                    }
                    Some(other) => {
                        return Err(invalid(
                            format!(
                                "content part type `{other}` is not supported; only `text`, `image_url`, `video_url`, `input_audio` and `audio_url` parts are"
                            ),
                            Some(param),
                        ));
                    }
                    None => return Err(invalid("content part has no `type`", Some(param))),
                }
            }
        }
        Some(_) => {
            return Err(invalid(
                "`content` must be a string or an array of parts",
                Some(param),
            ));
        }
    }
    Ok(())
}

/// The normalized request: its choices, usage chunk and token labels in
/// [`ChatRequest::options`].
pub(crate) fn parse(body: Value, pictures: Pictures) -> Result<ChatRequest, ApiError> {
    let body: Body =
        serde_json::from_value(body).map_err(|e| invalid(format!("request body: {e}"), None))?;
    if body.messages.is_empty() {
        return Err(invalid("`messages` must not be empty", Some("messages")));
    }
    no_logit_bias(&body.logit_bias)?;
    let n = choices(body.n)?;
    let logprobs = match (body.logprobs.unwrap_or(false), body.top_logprobs) {
        (false, Some(k)) if k > 0 => {
            return Err(invalid(
                "`top_logprobs` needs `logprobs: true`",
                Some("top_logprobs"),
            ));
        }
        (false, _) => None,
        (true, k) => Some(k.unwrap_or(0)),
    };

    // Tool-result messages carry a call id; the template wants the tool's
    // name, which the assistant turn that made the call knows.
    let mut call_names: Vec<(String, String)> = Vec::new();
    let pace = pace(&body)?;
    let mut messages = Vec::with_capacity(body.messages.len());
    for (i, m) in body.messages.into_iter().enumerate() {
        let param = format!("messages[{i}]");
        let role = match m.role.as_str() {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => {
                return Err(invalid(format!("unknown role `{other}`"), Some(&param)));
            }
        };
        let mut message = Message::new(role);
        push_content(&mut message, m.content, pace, &param)?;
        if let (false, Some(why)) = (message.images.is_empty(), pictures.refuse(role)) {
            return Err(invalid(why, Some(&param)));
        }
        if role != Role::User && !message.videos.is_empty() {
            return Err(invalid("only user messages may carry videos", Some(&param)));
        }
        if role != Role::User && !message.clips.is_empty() {
            return Err(invalid("only user messages may carry audio", Some(&param)));
        }
        if role == Role::Assistant {
            message.reasoning = m.reasoning_content.or(m.reasoning).unwrap_or_default();
        }
        if role == Role::Assistant {
            for (j, call) in m.tool_calls.unwrap_or_default().into_iter().enumerate() {
                let id = call.id.unwrap_or_else(|| format!("call_{i}_{j}"));
                let arguments = match call.function.arguments {
                    None | Some(Value::Null) => "{}".to_string(),
                    Some(Value::String(s)) => s,
                    Some(other) => other.to_string(),
                };
                call_names.push((id.clone(), call.function.name.clone()));
                message.tool_calls.push(ToolCall {
                    id,
                    name: call.function.name,
                    arguments,
                });
            }
        }
        if role == Role::Tool {
            let name = m.name.or_else(|| {
                let id = m.tool_call_id.as_deref()?;
                call_names
                    .iter()
                    .find(|(call_id, _)| call_id == id)
                    .map(|(_, name)| name.clone())
            });
            message.tool_name = name;
            message.tool_call_id = m.tool_call_id;
        }
        messages.push(message);
    }

    let mut req = ChatRequest::new(messages);
    req.stream = body.stream;
    req.return_token_ids = body.return_token_ids;
    req.tools = body
        .tools
        .unwrap_or_default()
        .into_iter()
        .map(|t| t.to_string())
        .collect();
    req.tool_choice = match body.tool_choice {
        None => ToolChoice::Auto,
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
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
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    invalid(
                        "tool_choice object needs `function.name`",
                        Some("tool_choice"),
                    )
                })?;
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
    req.response_format = super::response_format(body.response_format)?;
    if let Some(t) = body.temperature {
        req.sampling.temperature = Some(t);
    }
    if let Some(enabled) = body.speculative {
        req.sampling.speculative = enabled;
        req.sampling.speculative_asked = enabled;
    }
    if let Some(p) = body.top_p {
        req.sampling.top_p = Some(p);
    }
    if let Some(k) = body.top_k {
        req.sampling.top_k = Some(k);
    }
    if let Some(p) = body.presence_penalty {
        req.sampling.presence_penalty = p;
    }
    if let Some(p) = body.frequency_penalty {
        req.sampling.frequency_penalty = p;
    }
    if let Some(p) = body.repetition_penalty {
        req.sampling.repetition_penalty = p;
    }
    if let Some(p) = body.min_p {
        req.sampling.min_p = p;
    }
    req.sampling.logprobs = logprobs;
    req.sampling.logprobs_mode = super::logprobs_mode(body.logprobs_mode)?;
    req.sampling.prompt_logprobs = super::prompt_logprobs(body.prompt_logprobs, body.stream)?;
    let text = |m: &Message| m.images.is_empty() && m.clips.is_empty() && m.videos.is_empty();
    if req.sampling.prompt_logprobs.is_some() && !req.messages.iter().all(text) {
        return Err(invalid(
            "`prompt_logprobs` scores text prompts; this one carries images, videos or audio",
            Some("prompt_logprobs"),
        ));
    }
    if let Some(seed) = body.seed {
        req.sampling.set_seed(seed);
    }
    req.sampling.validate().map_err(|e| invalid(e, None))?;
    if let Some(max) = body.max_completion_tokens.or(body.max_tokens) {
        if max == 0 {
            return Err(invalid("max_tokens must be at least 1", Some("max_tokens")));
        }
        req.max_tokens = max;
    }
    req.min_tokens = body.min_tokens;
    req.ignore_eos = body.ignore_eos;
    req.stop = stop_sequences(body.stop)?;
    req.stop_token_ids = body.stop_token_ids.unwrap_or_default();
    req.include_stop_str_in_output = body.include_stop_str_in_output;
    let kwargs = body.chat_template_kwargs.as_ref();
    match &body.reasoning_effort {
        Some(stated) => super::reasoning_effort(&mut req, Some(stated), "reasoning_effort")?,
        None => super::reasoning_effort(
            &mut req,
            kwargs.and_then(|k| k.get("reasoning_effort")),
            "chat_template_kwargs.reasoning_effort",
        )?,
    }
    if let Some(enable) = kwargs
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool)
    {
        req.thinking = if enable {
            Thinking::Enabled
        } else {
            Thinking::Disabled
        };
    }
    req.preserve_thinking = kwargs
        .and_then(|k| k.get("preserve_thinking"))
        .and_then(Value::as_bool);
    req.options.n = n;
    req.options.include_usage = body.stream_options.is_some_and(|o| o.include_usage);
    req.options.tokens_as_ids = body.return_tokens_as_token_ids;
    Ok(req)
}

fn finish_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop | Finish::StopSequence => "stop",
        Finish::Length => "length",
        Finish::ToolCalls => "tool_calls",
        Finish::Abort => "abort",
    }
}

fn tool_call_json(index: usize, call: &ToolCall) -> Value {
    json!({
        "index": index,
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    })
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Ids {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
}

impl Ids {
    pub(crate) fn of(host: &Host) -> Self {
        Self {
            id: format!("chatcmpl-{}", host.short_id),
            created: host.created,
            model: host.model.clone(),
        }
    }

    fn chunk(&self, index: u32, delta: Value, finish: Option<&str>, logprobs: Value) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": index, "delta": delta, "finish_reason": finish, "logprobs": logprobs}],
        })
    }
}

/// The `logprobs` a chunk or a choice carries: the entries, or null where
/// the request asked for none.
fn logprobs_field(asked: bool, entries: Vec<Value>) -> Value {
    if asked {
        json!({"content": entries})
    } else {
        Value::Null
    }
}

/// One choice's stream: its chunks under its index.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    ids: Ids,
    index: u32,
    asked: bool,
    as_ids: bool,
    token_ids: bool,
    pending_ids: PendingIds,
    /// The role rides on the first delta, as the open servers send it: an
    /// empty role chunk ahead of the prefill would read as the first token.
    role: Option<&'static str>,
    calls: usize,
    /// Logprobs of sampled tokens not yet sent: they ride on the next chunk.
    pending: Vec<Value>,
}

impl Stream {
    pub(crate) fn new(req: &ChatRequest, host: &Host) -> Self {
        Self {
            ids: Ids::of(host),
            index: req.choice,
            asked: req.sampling.logprobs.is_some(),
            as_ids: req.options.tokens_as_ids,
            token_ids: req.return_token_ids,
            pending_ids: PendingIds::default(),
            role: Some("assistant"),
            calls: 0,
            pending: Vec::new(),
        }
    }

    fn delta(&mut self, mut v: Value) -> Value {
        if let Some(r) = self.role.take() {
            v["role"] = json!(r);
        }
        v
    }

    fn send(&mut self, mut chunk: Value) -> Vec<SseEvent> {
        if self.token_ids {
            self.pending_ids.attach(&mut chunk, false);
        }
        vec![SseEvent::data(chunk)]
    }

    fn body(&mut self, body: Value) -> Vec<SseEvent> {
        let logprobs = logprobs_field(self.asked, std::mem::take(&mut self.pending));
        let chunk = self.ids.chunk(self.index, body, None, logprobs);
        self.send(chunk)
    }

    pub(crate) fn reasoning(&mut self, text: &str) -> Vec<SseEvent> {
        let body = self.delta(json!({"reasoning_content": text}));
        self.body(body)
    }

    pub(crate) fn content(&mut self, text: &str) -> Vec<SseEvent> {
        let body = self.delta(json!({"content": text}));
        self.body(body)
    }

    pub(crate) fn tool_call(&mut self, call: &ToolCall) -> Vec<SseEvent> {
        let body = self.delta(json!({"tool_calls": [tool_call_json(self.calls, call)]}));
        self.calls += 1;
        self.body(body)
    }

    pub(crate) fn logprobs(&mut self, steps: &[(Token, Logprob)]) {
        let as_ids = self.as_ids;
        self.pending
            .extend(steps.iter().map(|(t, lp)| chat_logprob(t, lp, as_ids)));
    }

    pub(crate) fn prompt_tokens(&mut self, prompt: &[u32]) {
        self.pending_ids.prompt = Some(prompt.to_vec());
    }

    pub(crate) fn tokens(&mut self, tokens: &[u32]) {
        self.pending_ids.tokens.extend_from_slice(tokens);
    }

    pub(crate) fn finish(&mut self, outcome: &Finished) -> Vec<SseEvent> {
        let logprobs = logprobs_field(self.asked, std::mem::take(&mut self.pending));
        let delta = self.delta(json!({}));
        let mut last = self.ids.chunk(
            self.index,
            delta,
            Some(finish_reason(outcome.finish)),
            logprobs,
        );
        last["choices"][0]["stop_reason"] = stop_reason(outcome);
        self.send(last)
    }
}

/// The frames that end a streamed reply, after every choice finished.
pub(crate) fn done(req: &ChatRequest, host: &Host, outcomes: &[Finished]) -> Vec<SseEvent> {
    let ids = Ids::of(host);
    let mut frames = Vec::new();
    if req.options.include_usage {
        frames.push(SseEvent::data(json!({
            "id": ids.id,
            "object": "chat.completion.chunk",
            "created": ids.created,
            "model": ids.model,
            "choices": [],
            "usage": usage(req, outcomes),
        })));
    }
    frames.push(SseEvent::raw("[DONE]"));
    frames
}

/// The `chat.completion` body of every choice, in order.
pub(crate) fn body(req: &ChatRequest, host: &Host, outcomes: &[Finished]) -> String {
    let ids = Ids::of(host);
    let asked = req.sampling.logprobs.is_some();
    let as_ids = req.options.tokens_as_ids;
    let total = usage(req, outcomes);
    let prompt_scored = outcomes.first().map(|o| o.prompt_logprobs.clone());
    let prompt_ids = outcomes.first().map(|o| o.prompt_token_ids.clone());
    let choices: Vec<Value> = outcomes
        .iter()
        .zip(0u32..)
        .map(|(outcome, index)| {
            let mut message = json!({"role": "assistant"});
            message["content"] = if outcome.content.is_empty() && !outcome.tool_calls.is_empty() {
                Value::Null
            } else {
                Value::String(outcome.content.clone())
            };
            let reasoning = outcome.reasoning.trim();
            if !reasoning.is_empty() {
                message["reasoning_content"] = Value::String(reasoning.to_string());
            }
            if !outcome.tool_calls.is_empty() {
                message["tool_calls"] = Value::Array(
                    outcome
                        .tool_calls
                        .iter()
                        .enumerate()
                        .map(|(i, c)| tool_call_json(i, c))
                        .collect(),
                );
            }
            let logprobs = logprobs_field(
                asked,
                outcome
                    .logprobs
                    .iter()
                    .map(|(t, lp)| chat_logprob(t, lp, as_ids))
                    .collect(),
            );
            let mut choice = json!({"index": index, "message": message, "finish_reason": finish_reason(outcome.finish), "stop_reason": stop_reason(outcome), "logprobs": logprobs});
            if req.return_token_ids {
                choice["token_ids"] = json!(outcome.token_ids);
            }
            choice
        })
        .collect();
    let mut body = json!({
        "id": ids.id,
        "object": "chat.completion",
        "created": ids.created,
        "model": ids.model,
        "choices": choices,
        "usage": total,
    });
    // The first choice scored the prompt, the same for every choice.
    if let (Some(top), Some(first)) = (req.sampling.prompt_logprobs, prompt_scored) {
        body["prompt_logprobs"] = super::vllm_prompt_logprobs(&first, top as usize);
    }
    if let (true, Some(prompt)) = (req.return_token_ids, prompt_ids) {
        body["prompt_token_ids"] = json!(prompt);
    }
    body.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Part;

    #[test]
    fn a_message_keeps_its_parts_in_the_order_sent() {
        let picture = |data: &str| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}});
        let req = parse(json!({"messages": [
            {"role": "system", "content": [{"type": "text", "text": "Be"}, {"type": "text", "text": " brief."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "One "}, picture("aGVsbG8="), {"type": "text", "text": "two"}, picture("aGk="),
            ]},
            {"role": "assistant", "content": null},
            {"role": "user", "content": "Go"},
        ]}), Pictures::User)
        .expect("the parts parse");
        let text = |s: &str| Part::Text(s.into());
        let [system, user, assistant, bare] = &req.messages[..] else {
            panic!("four messages");
        };
        assert_eq!(system.parts, [text("Be"), text(" brief.")]);
        assert_eq!(system.content, "Be brief.");
        assert_eq!(
            user.parts,
            [text("One "), Part::Image(0), text("two"), Part::Image(1)]
        );
        assert_eq!(user.content, "One two");
        assert_eq!(
            user.images,
            [
                crate::Still::Encoded(b"hello".to_vec()),
                crate::Still::Encoded(b"hi".to_vec())
            ]
        );
        assert_eq!(assistant.parts, []);
        assert_eq!(bare.parts, [text("Go")]);
    }

    #[test]
    fn a_logit_bias_is_refused_by_name() {
        let messages = json!([{"role": "user", "content": "Hi"}]);
        let refused = parse(
            json!({"messages": messages, "logit_bias": {"50256": -100}}),
            Pictures::User,
        )
        .expect_err("a logit_bias is refused");
        assert_eq!(refused.status, 400);
        assert!(
            refused
                .body
                .to_string()
                .contains("logit_bias is not supported")
        );
        for bias in [json!(null), json!({})] {
            assert!(
                parse(
                    json!({"messages": messages, "logit_bias": bias}),
                    Pictures::User
                )
                .is_ok()
            );
        }
    }
}
