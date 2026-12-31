//! Gemini `generateContent` and `streamGenerateContent`
//! (`POST /v1beta/models/{model}:{method}`) over the loaded model.
//!
//! `contents` become a [`ChatRequest`], and a reply is candidate parts — `text`, thought
//! parts (with `includeThoughts`), and `functionCall` parts — as one
//! response or, for `streamGenerateContent?alt=sse`, one chunk per SSE
//! frame. Without `alt=sse` a stream is the JSON array of its chunks, as
//! the API defines it, returned whole.
//!
//! Supported: `contents` with `text`, `inlineData` (an image's base64
//! bytes and its `mimeType`, on a user turn), `fileData` (an image by http(s)
//! `fileUri`, fetched), `functionCall` and
//! `functionResponse` parts, `systemInstruction`, `tools[].functionDeclarations`,
//! `toolConfig.functionCallingConfig` (`AUTO`/`ANY`/`NONE` and
//! `allowedFunctionNames`), and in `generationConfig`: `temperature`,
//! `topP`, `topK`, `maxOutputTokens`, `stopSequences`, `seed`,
//! `presencePenalty`, `frequencyPenalty`, `responseMimeType` with
//! `responseSchema` or `responseJsonSchema`, and `thinkingConfig`
//! (`thinkingBudget: 0` switches thinking off, `includeThoughts` returns
//! it).
//!
//! Refused with 400: an image on a model turn, media that is no image,
//! `fileData` by another URI (`gs://`, a Files API name), built-in tools, and
//! `candidateCount > 1`.

use serde_json::{Value, json};

use crate::chat::Pictures;
use crate::error::ApiError;
use crate::image::Picture;
use crate::numbers;
use crate::reply::{Finish, Finished, Host};
use crate::request::{
    ChatRequest, Message, Pace, ResponseFormat, Role, Thinking, ToolCall, ToolChoice,
};
use crate::sse::SseEvent;

fn error(code: u16, status: &str, message: impl Into<String>) -> ApiError {
    ApiError::gemini(code, status, message)
}

fn invalid(message: impl Into<String>) -> ApiError {
    error(400, "INVALID_ARGUMENT", message)
}

/// `key` in camelCase or snake_case.
fn field<'a>(object: &'a Value, camel: &str, snake: &str) -> Option<&'a Value> {
    object.get(camel).or_else(|| object.get(snake))
}

/// Appends the text parts of `content` (or a bare string) to `message`.
fn push_texts(message: &mut Message, content: &Value, what: &str) -> Result<(), ApiError> {
    match content {
        Value::String(s) => message.push_text(s.as_str()),
        Value::Object(_) => {
            for part in content
                .get("parts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    message.push_text(t);
                } else {
                    return Err(invalid(format!(
                        "{what}: only text parts are supported here"
                    )));
                }
            }
        }
        _ => return Err(invalid(format!("{what}: expected content with parts"))),
    }
    Ok(())
}

/// Appends the picture or the video `data` is of, that of an `inlineData`
/// `part` or of a `fileData` one, a video looked at as often as the part's
/// `videoMetadata` asks.
fn push(
    message: &mut Message,
    part: &Value,
    data: &Value,
    inline: bool,
    pictures: Pictures,
    what: &str,
) -> Result<(), ApiError> {
    let mime = field(data, "mimeType", "mime_type").and_then(Value::as_str);
    if !mime.is_some_and(|mime| mime.starts_with("video/")) {
        let image = image_of(data, inline, message.role, pictures, what)?;
        message.push_picture(image);
        return Ok(());
    }
    if message.role != Role::User {
        return Err(invalid(format!(
            "{what}: only user messages may carry videos"
        )));
    }
    let asked = field(part, "videoMetadata", "video_metadata").unwrap_or(&Value::Null);
    let cut =
        field(asked, "startOffset", "start_offset").or(field(asked, "endOffset", "end_offset"));
    if cut.is_some() {
        return Err(invalid(format!(
            "{what}: `videoMetadata` offsets are not supported; send the part of the video alone"
        )));
    }
    let fps = asked.get("fps").map(|fps| {
        let held = |fps| numbers::held("fps", fps, &(0.0..=numbers::LARGEST)).is_ok();
        let fps = fps.as_f64().filter(|&fps| fps > 0.0 && held(fps));
        fps.ok_or_else(|| invalid(format!("{what}: `fps` is a number above 0")))
    });
    let pace = Pace {
        fps: fps.transpose()?,
        frames: None,
    };
    message.push_video(held(data, inline, what)?, pace);
    Ok(())
}

/// The picture of an `inlineData` part, its base64 bytes, or of a
/// `fileData` part, its http(s) `fileUri` fetched, on a turn of `role`.
fn image_of(
    data: &Value,
    inline: bool,
    role: Role,
    pictures: Pictures,
    what: &str,
) -> Result<Picture, ApiError> {
    let mime = field(data, "mimeType", "mime_type").and_then(Value::as_str);
    let kind = if inline { "inline data" } else { "file data" };
    // A file's type may go unstated: the fetched bytes say it.
    if !mime
        .unwrap_or(if inline { "" } else { "image/" })
        .starts_with("image/")
    {
        return Err(invalid(format!(
            "{what}: {kind} of type `{}` is not supported; only images and videos are",
            mime.unwrap_or("")
        )));
    }
    if let Some(why) = pictures.refuse(role) {
        return Err(invalid(format!("{what}: {why}")));
    }
    held(data, inline, what)
}

/// The bytes `data` holds, or where they are fetched from.
fn held(data: &Value, inline: bool, what: &str) -> Result<Picture, ApiError> {
    if !inline {
        let uri = field(data, "fileUri", "file_uri")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("{what}: file data needs its `fileUri`")))?;
        return crate::image::remote(uri).map_err(|e| {
            invalid(format!(
                "{what}: `fileData` is fetched by http(s) only, {e}; send the file's bytes as `inlineData`"
            ))
        });
    }
    let payload = data
        .get("data")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid(format!("{what}: inline data needs its base64 `data`")))?;
    crate::image::base64(payload)
        .map(Picture::Bytes)
        .map_err(|_| invalid(format!("{what}: the inline data is not valid base64")))
}

/// Gemini's `responseSchema` spells types in upper case (`OBJECT`); JSON
/// Schema wants them lower.
fn lower_types(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if let Some(Value::String(t)) = map.get_mut("type") {
                *t = t.to_lowercase();
            }
            for v in map.values_mut() {
                lower_types(v);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(lower_types),
        _ => {}
    }
}

/// The normalized request; whether thoughts are returned
/// (`thinkingConfig.includeThoughts`) is in [`ChatRequest::options`].
pub(crate) fn parse(body: &Value, pictures: Pictures) -> Result<ChatRequest, ApiError> {
    let Some(object) = body.as_object() else {
        return Err(invalid("request body must be a JSON object"));
    };
    let mut messages = Vec::new();
    if let Some(system) = field(body, "systemInstruction", "system_instruction") {
        let mut message = Message::new(Role::System);
        push_texts(&mut message, system, "systemInstruction")?;
        if !message.content.is_empty() {
            messages.push(message);
        }
    }
    let contents = object
        .get("contents")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("`contents` is required"))?;
    for (i, content) in contents.iter().enumerate() {
        let what = format!("contents[{i}]");
        let role = match content.get("role").and_then(Value::as_str) {
            None | Some("user") => Role::User,
            Some("model") => Role::Assistant,
            Some(other) => return Err(invalid(format!("{what}: unknown role `{other}`"))),
        };
        let mut message = Message::new(role);
        for part in content
            .get("parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                // Not replayed, but stated: the text is the answer.
                message.reasoning = Some(String::new());
                continue;
            }
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                message.push_text(t);
            } else if let Some(data) = field(part, "inlineData", "inline_data") {
                push(&mut message, part, data, true, pictures, &what)?;
            } else if let Some(data) = field(part, "fileData", "file_data") {
                push(&mut message, part, data, false, pictures, &what)?;
            } else if let Some(call) = field(part, "functionCall", "function_call") {
                message.tool_calls.push(ToolCall {
                    id: String::new(),
                    name: call
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    arguments: call.get("args").cloned().unwrap_or(json!({})).to_string(),
                });
            } else if let Some(response) = field(part, "functionResponse", "function_response") {
                let mut m = Message::text(
                    Role::Tool,
                    response
                        .get("response")
                        .cloned()
                        .unwrap_or(json!({}))
                        .to_string(),
                );
                m.tool_name = response
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                messages.push(m);
            } else {
                return Err(invalid(format!(
                    "{what}: only text, inlineData, functionCall and functionResponse parts are supported"
                )));
            }
        }
        if !message.content.is_empty()
            || !message.images.is_empty()
            || !message.videos.is_empty()
            || !message.tool_calls.is_empty()
        {
            messages.push(message);
        }
    }
    if messages.is_empty() {
        return Err(invalid("`contents` must not be empty"));
    }

    let mut req = ChatRequest::new(messages);
    for tool in object
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(declarations) = field(tool, "functionDeclarations", "function_declarations")
        else {
            return Err(invalid("only `functionDeclarations` tools are supported"));
        };
        for declaration in declarations.as_array().into_iter().flatten() {
            let name = declaration
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("functionDeclarations[]: `name` is required"))?;
            let mut parameters = field(
                declaration,
                "parametersJsonSchema",
                "parameters_json_schema",
            )
            .cloned()
            .or_else(|| declaration.get("parameters").cloned())
            .unwrap_or(json!({"type": "object"}));
            lower_types(&mut parameters);
            req.tools.push(
                json!({"type": "function", "function": {
                    "name": name,
                    "description": declaration.get("description").cloned().unwrap_or(Value::Null),
                    "parameters": parameters,
                }})
                .to_string(),
            );
        }
    }
    if let Some(config) = field(body, "toolConfig", "tool_config")
        .and_then(|c| field(c, "functionCallingConfig", "function_calling_config"))
    {
        let allowed: Vec<String> = field(config, "allowedFunctionNames", "allowed_function_names")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        req.tool_choice = match config.get("mode").and_then(Value::as_str) {
            None | Some("AUTO") | Some("MODE_UNSPECIFIED") | Some("VALIDATED") => ToolChoice::Auto,
            Some("NONE") => ToolChoice::None,
            Some("ANY") => match allowed.as_slice() {
                [one] => ToolChoice::Named(one.clone()),
                _ => ToolChoice::Required,
            },
            Some(other) => {
                return Err(invalid(format!(
                    "unknown functionCallingConfig mode `{other}`"
                )));
            }
        };
    }
    if req.tools.is_empty() && req.forces_tool_call() {
        return Err(invalid(
            "functionCallingConfig mode ANY needs function declarations",
        ));
    }

    let mut include_thoughts = false;
    if let Some(config) = field(body, "generationConfig", "generation_config") {
        if field(config, "candidateCount", "candidate_count")
            .and_then(Value::as_u64)
            .is_some_and(|n| n != 1)
        {
            return Err(invalid("`candidateCount` other than 1 is not supported"));
        }
        if let Some(t) = config.get("temperature").and_then(Value::as_f64) {
            req.sampling.temperature = Some(t as f32);
        }
        if let Some(p) = field(config, "topP", "top_p").and_then(Value::as_f64) {
            req.sampling.top_p = Some(p as f32);
        }
        if let Some(k) = field(config, "topK", "top_k").and_then(Value::as_u64) {
            req.sampling.top_k = Some(k as u32);
        }
        if let Some(p) =
            field(config, "presencePenalty", "presence_penalty").and_then(Value::as_f64)
        {
            req.sampling.presence_penalty = p as f32;
        }
        if let Some(p) =
            field(config, "frequencyPenalty", "frequency_penalty").and_then(Value::as_f64)
        {
            req.sampling.frequency_penalty = p as f32;
        }
        if let Some(seed) = config.get("seed").and_then(Value::as_i64) {
            req.sampling.set_seed(seed);
        }
        if let Some(max) =
            field(config, "maxOutputTokens", "max_output_tokens").and_then(Value::as_u64)
        {
            if max == 0 {
                return Err(invalid("`maxOutputTokens` must be at least 1"));
            }
            req.max_tokens = max as usize;
        }
        req.stop = field(config, "stopSequences", "stop_sequences")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let mime = field(config, "responseMimeType", "response_mime_type").and_then(Value::as_str);
        if mime == Some("application/json") {
            req.response_format =
                if let Some(schema) = field(config, "responseJsonSchema", "response_json_schema") {
                    ResponseFormat::JsonSchema(schema.to_string())
                } else if let Some(schema) = field(config, "responseSchema", "response_schema") {
                    let mut schema = schema.clone();
                    lower_types(&mut schema);
                    ResponseFormat::JsonSchema(schema.to_string())
                } else {
                    ResponseFormat::JsonObject
                };
        } else if let Some(other) = mime.filter(|m| *m != "text/plain") {
            return Err(invalid(format!(
                "`responseMimeType` `{other}` is not supported"
            )));
        }
        if let Some(thinking) = field(config, "thinkingConfig", "thinking_config") {
            include_thoughts = field(thinking, "includeThoughts", "include_thoughts")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            req.thinking = match field(thinking, "thinkingBudget", "thinking_budget")
                .and_then(Value::as_i64)
            {
                Some(0) => Thinking::Disabled,
                Some(_) => Thinking::Enabled,
                None => Thinking::ModelDefault,
            };
        }
    }
    req.sampling.validate().map_err(invalid)?;
    req.options.include_thoughts = include_thoughts;
    Ok(req)
}

fn finish_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop | Finish::StopSequence | Finish::ToolCalls => "STOP",
        Finish::Length => "MAX_TOKENS",
        Finish::Abort => "OTHER",
    }
}

fn function_call_part(call: &ToolCall) -> Value {
    let args: Value = serde_json::from_str(&call.arguments).unwrap_or(json!({}));
    json!({"functionCall": {"name": call.name, "args": args}})
}

#[derive(Clone, Debug, PartialEq)]
struct Shell {
    id: String,
    model: String,
}

impl Shell {
    /// A path that names a model answers under it; otherwise the host's.
    fn of(host: &Host, model: &str) -> Self {
        Self {
            id: host.short_id.clone(),
            model: if model.is_empty() {
                host.model.clone()
            } else {
                model.to_string()
            },
        }
    }

    fn chunk(
        &self,
        parts: Vec<Value>,
        finish: Option<Finish>,
        usage: Option<(usize, usize)>,
    ) -> Value {
        let mut out = json!({
            "candidates": [{"content": {"parts": parts, "role": "model"}, "index": 0}],
            "modelVersion": self.model,
            "responseId": self.id,
        });
        if let Some(finish) = finish {
            out["candidates"][0]["finishReason"] = json!(finish_reason(finish));
        }
        if let Some((prompt, completion)) = usage {
            out["usageMetadata"] = json!({
                "promptTokenCount": prompt,
                "candidatesTokenCount": completion,
                "totalTokenCount": prompt + completion,
            });
        }
        out
    }
}

/// `/v1beta/models/{model}:{method}`, and whether it streams; `pie run`
/// gives no path at all.
pub(crate) fn route(path: &str) -> Result<(String, bool), ApiError> {
    let (model, method) = match path.rsplit_once('/') {
        Some((_, last)) => match last.split_once(':') {
            Some((model, method)) => (model.to_string(), method.to_string()),
            None => (last.to_string(), "generateContent".to_string()),
        },
        None => (String::new(), "generateContent".to_string()),
    };
    let stream = match method.as_str() {
        "generateContent" => false,
        "streamGenerateContent" => true,
        other => {
            return Err(error(
                404,
                "NOT_FOUND",
                format!("method `{other}` is not supported"),
            ));
        }
    };
    Ok((model, stream))
}

/// A `streamGenerateContent?alt=sse` reply: one chunk per part.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    shell: Shell,
    include_thoughts: bool,
}

impl Stream {
    pub(crate) fn new(req: &ChatRequest, host: &Host, model: &str) -> Self {
        Self {
            shell: Shell::of(host, model),
            include_thoughts: req.options.include_thoughts,
        }
    }

    fn part(&self, part: Value) -> Vec<SseEvent> {
        vec![SseEvent::data(self.shell.chunk(vec![part], None, None))]
    }

    pub(crate) fn reasoning(&mut self, text: &str) -> Vec<SseEvent> {
        if !self.include_thoughts {
            return Vec::new();
        }
        self.part(json!({"text": text, "thought": true}))
    }

    pub(crate) fn content(&mut self, text: &str) -> Vec<SseEvent> {
        self.part(json!({"text": text}))
    }

    pub(crate) fn tool_call(&mut self, call: &ToolCall) -> Vec<SseEvent> {
        self.part(function_call_part(call))
    }

    pub(crate) fn finish(&mut self, outcome: &Finished) -> Vec<SseEvent> {
        let usage = (outcome.prompt_tokens, outcome.completion_tokens);
        vec![SseEvent::data(self.shell.chunk(
            Vec::new(),
            Some(outcome.finish),
            Some(usage),
        ))]
    }
}

/// The response, or for a stream not read as SSE the JSON array of its
/// chunks, which unstreamed is that one response.
pub(crate) fn body(
    req: &ChatRequest,
    host: &Host,
    model: &str,
    stream: bool,
    outcome: &Finished,
) -> String {
    let shell = Shell::of(host, model);
    let include_thoughts = req.options.include_thoughts;
    let usage = (outcome.prompt_tokens, outcome.completion_tokens);
    let mut parts = Vec::new();
    let reasoning = outcome.reasoning.trim();
    if include_thoughts && !reasoning.is_empty() {
        parts.push(json!({"text": reasoning, "thought": true}));
    }
    if !outcome.content.is_empty() || outcome.tool_calls.is_empty() {
        parts.push(json!({"text": outcome.content}));
    }
    for call in &outcome.tool_calls {
        parts.push(function_call_part(call));
    }
    let response = shell.chunk(parts, Some(outcome.finish), Some(usage));
    if stream {
        json!([response]).to_string()
    } else {
        response.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Part;

    fn contents(contents: Value, pictures: Pictures) -> Result<ChatRequest, ApiError> {
        parse(&json!({ "contents": contents }), pictures)
    }

    fn refused(why: &ApiError, says: &str) {
        assert_eq!(why.status, 400);
        assert!(why.body.to_string().contains(says), "{}", why.body);
    }

    #[test]
    fn an_inline_image_lands_its_bytes_on_the_user_turn() {
        let req = contents(
            json!([{"parts": [
                {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}},
                {"text": "What is this?"},
            ]}]),
            Pictures::User,
        )
        .expect("an inline image parses");
        let user = req.messages.last().expect("a user turn");
        assert_eq!(user.images, vec![crate::Still::Encoded(b"hello".to_vec())]);
        assert_eq!(
            user.parts,
            [Part::Image(0), Part::Text("What is this?".into())]
        );

        let alone = contents(
            json!([{"role": "user", "parts": [{"inline_data": {"mime_type": "image/jpeg", "data": "aGk="}}]}]),
            Pictures::User,
        )
        .expect("an image alone is a turn");
        assert_eq!(
            alone.messages.last().unwrap().images,
            vec![crate::Still::Encoded(b"hi".to_vec())]
        );
    }

    #[test]
    fn inline_data_that_no_turn_may_carry_is_refused() {
        let image = json!({"inlineData": {"mimeType": "image/png", "data": "aGk="}});
        let model = json!([{"role": "user", "parts": [{"text": "hi"}]}, {"role": "model", "parts": [image]}]);
        refused(
            &contents(model.clone(), Pictures::User).unwrap_err(),
            "only user messages may carry images",
        );
        refused(
            &contents(model, Pictures::AllButAssistant).unwrap_err(),
            "an assistant message may carry no images",
        );
        let audio = json!([{"parts": [{"inlineData": {"mimeType": "audio/wav", "data": "aGk="}}]}]);
        refused(
            &contents(audio, Pictures::User).unwrap_err(),
            "`audio/wav` is not supported",
        );
        let bad = json!([{"parts": [{"inlineData": {"mimeType": "image/png", "data": "*"}}]}]);
        refused(
            &contents(bad, Pictures::User).unwrap_err(),
            "not valid base64",
        );
        let file = json!([{"parts": [{"fileData": {"mimeType": "image/png", "fileUri": "gs://a/b.png"}}]}]);
        refused(&contents(file, Pictures::User).unwrap_err(), "`fileData`");
    }

    #[test]
    fn file_data_by_http_url_is_fetched() {
        let req = contents(
            json!([{"parts": [
                {"text": "What is this?"},
                {"file_data": {"file_uri": "https://example.com/a.png"}},
            ]}]),
            Pictures::User,
        )
        .expect("an http(s) fileUri parses");
        let user = req.messages.last().unwrap();
        assert_eq!(user.remote, [(0, "https://example.com/a.png".to_string())]);
        assert_eq!(
            user.parts,
            [Part::Text("What is this?".into()), Part::Image(0)]
        );
        let video = json!([{"fileData": {"mimeType": "video/mp4", "fileUri": "https://example.com/a.mp4"},
            "videoMetadata": {"fps": 0.5}}]);
        refused(
            &contents(json!([{"role": "model", "parts": video}]), Pictures::User).unwrap_err(),
            "only user messages",
        );
        let req = contents(json!([{"parts": video}]), Pictures::User).expect("a video parses");
        let user = req.messages.last().unwrap();
        assert_eq!(
            user.remote_videos,
            [(0, "https://example.com/a.mp4".to_string())]
        );
        assert_eq!(user.videos[0].pace.fps, Some(0.5));
    }
}
