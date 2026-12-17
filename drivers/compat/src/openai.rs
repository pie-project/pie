//! The OpenAI API: three routes.
//!
//! - `POST /v1/chat/completions` — [`chat`]
//! - `POST /v1/completions` — [`completions`] (the legacy raw-prompt API)
//! - `POST /v1/responses` — [`responses`]
//!
//! The route names the API in its `path`; a request written out with no
//! path says which by its body: `messages` is a chat completion, `prompt` a
//! completion, `input` a response.
//!
//! [`OpenAiError`] is an error in OpenAI's shape for a driver whose API is
//! OpenAI's alone (audio, speech).

use serde_json::{Value, json};

use crate::error::ApiError;
use crate::incoming::Incoming;
use crate::reply::{Finished, Logprob, Token};
use crate::request::{
    ChatRequest, Effort, LogprobsMode, MAX_TOP_LOGPROBS, ResponseFormat, StructuralTag, Structure,
    Thinking,
};

pub mod chat;
pub mod completions;
pub mod responses;

/// An error as OpenAI's API answers one: `{"error": {"message", "type",
/// "param", "code"}}`, its type the request's fault below 500 and the
/// server's from 500.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenAiError {
    pub status: u16,
    pub message: String,
    pub param: Option<&'static str>,
}

impl OpenAiError {
    /// The request's fault, naming the field at fault if one is.
    pub fn invalid(message: impl Into<String>, param: Option<&'static str>) -> Self {
        Self {
            status: 400,
            message: message.into(),
            param,
        }
    }

    /// The server's fault.
    pub fn server(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
            param: None,
        }
    }

    #[must_use]
    pub fn kind(&self) -> &'static str {
        if self.status < 500 {
            "invalid_request_error"
        } else {
            "server_error"
        }
    }

    #[must_use]
    pub fn body(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": self.kind(),
                "param": self.param,
                "code": null,
            }
        })
    }
}

impl From<crate::multipart::MultipartError> for OpenAiError {
    fn from(e: crate::multipart::MultipartError) -> Self {
        Self::invalid(e.0, None)
    }
}

impl From<OpenAiError> for inferlet::Response {
    fn from(e: OpenAiError) -> inferlet::Response {
        inferlet::Response::json(e.status, &e.body())
    }
}

/// A 400 in OpenAI's error shape, blaming `param` when one is to blame.
pub(crate) fn invalid(message: impl Into<String>, param: Option<&str>) -> ApiError {
    ApiError::openai(message, param)
}

/// `logit_bias` is refused by name: no sampler here biases a token, and a
/// bias silently dropped answers what the caller ruled out. An absent, `null`
/// or empty one asks for nothing and passes.
fn no_logit_bias(bias: &Option<Value>) -> Result<(), ApiError> {
    match bias {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(map)) if map.is_empty() => Ok(()),
        Some(_) => Err(invalid("logit_bias is not supported", Some("logit_bias"))),
    }
}

/// The usage of every choice together: the prompt once, every choice's
/// completion.
pub(crate) fn usage_of<'a>(outcomes: impl IntoIterator<Item = &'a Finished>) -> Value {
    let mut outcomes = outcomes.into_iter().peekable();
    let (prompt, cached) = outcomes
        .peek()
        .map_or((0, 0), |o| (o.prompt_tokens, o.cached_tokens));
    let completion: usize = outcomes.map(|o| o.completion_tokens).sum();
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
}

/// Token ids not yet sent: they ride on the next chunk.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PendingIds {
    pub(crate) prompt: Option<Vec<u32>>,
    pub(crate) tokens: Vec<u32>,
}

impl PendingIds {
    pub(crate) fn attach(&mut self, chunk: &mut Value, prompt_on_choice: bool) {
        if let Some(prompt) = self.prompt.take() {
            if prompt_on_choice {
                chunk["choices"][0]["prompt_token_ids"] = json!(prompt);
            } else {
                chunk["prompt_token_ids"] = json!(prompt);
            }
        }
        chunk["choices"][0]["token_ids"] = json!(std::mem::take(&mut self.tokens));
    }
}

/// A sampled token's alternatives as vLLM lists them: the sampled token
/// first, then the likeliest others, as many as were asked.
pub(crate) fn alternatives<'a>(
    token: &'a Token,
    logprob: &'a Logprob,
) -> impl Iterator<Item = (&'a Token, f32)> + 'a {
    std::iter::once((token, logprob.logprob))
        .chain(
            logprob
                .top
                .iter()
                .filter(move |(t, _)| t.id != token.id)
                .map(|(t, lp)| (t, *lp)),
        )
        .take(logprob.top.len())
}

/// One chat-completions logprob entry: the sampled token and its
/// alternatives.
pub(crate) fn chat_logprob(token: &Token, logprob: &Logprob, as_ids: bool) -> Value {
    let entry = |token: &Token, logprob: f32| json!({"token": token.label(as_ids), "logprob": logprob.max(-9999.0), "bytes": token.bytes});
    let mut out = entry(token, logprob.logprob);
    out["top_logprobs"] = Value::Array(
        alternatives(token, logprob)
            .map(|(token, logprob)| entry(token, logprob))
            .collect(),
    );
    out
}

/// vLLM's `prompt_logprobs`: `null` for the first prompt token, then for
/// each token a map from token id to its logprob, rank and text — the
/// prompt's own token first, then the `top` likeliest.
pub(crate) fn vllm_prompt_logprobs(prompt: &[(Token, Option<Logprob>)], top: usize) -> Value {
    let entry = |logprob: f32, rank: Option<u32>, token: &Token| json!({"logprob": logprob.max(-9999.0), "rank": rank, "decoded_token": token.shown()});
    let rows = prompt.iter().map(|(token, lp)| {
        let Some(lp) = lp else {
            return Value::Null;
        };
        let mut row = serde_json::Map::new();
        row.insert(token.id.to_string(), entry(lp.logprob, lp.rank, token));
        for (rank, (alt, alt_lp)) in (1u32..).zip(lp.top.iter().take(top)) {
            row.entry(alt.id.to_string())
                .or_insert_with(|| entry(*alt_lp, Some(rank), alt));
        }
        Value::Object(row)
    });
    Value::Array(rows.collect())
}

/// Reads a stated reasoning effort into `req`: OpenAI's values, the same in
/// both of its APIs (`none` switches thinking off; `max` is the highest, as
/// `xhigh`), and any other is refused. `param` is where the request states it.
fn reasoning_effort(
    req: &mut ChatRequest,
    stated: Option<&Value>,
    param: &str,
) -> Result<(), ApiError> {
    let Some(stated) = stated.filter(|stated| !stated.is_null()) else {
        return Ok(());
    };
    let effort = match stated.as_str() {
        Some("none") => None,
        Some("minimal" | "low") => Some(Effort::Low),
        Some("medium") => Some(Effort::Medium),
        Some("high") => Some(Effort::High),
        Some("xhigh" | "max") => Some(Effort::Xhigh),
        _ => {
            return Err(invalid(
                format!(
                    "`{param}` is `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, \
                     not {stated}"
                ),
                Some(param),
            ));
        }
    };
    req.effort_none = effort.is_none();
    req.thinking = if req.effort_none {
        Thinking::Disabled
    } else {
        Thinking::Enabled
    };
    req.effort = effort;
    Ok(())
}

fn logprobs_mode(mode: Option<String>) -> Result<LogprobsMode, ApiError> {
    let Some(name) = mode else {
        return Ok(LogprobsMode::default());
    };
    LogprobsMode::from_name(&name).ok_or_else(|| {
        invalid(
            format!(
                "unknown logprobs_mode `{name}`: one of raw_logprobs, raw_logits, processed_logprobs, processed_logits"
            ),
            Some("logprobs_mode"),
        )
    })
}

/// The `prompt_logprobs` field (vLLM's): how many alternatives each prompt
/// token is scored with. It is not streamed, as vLLM does not.
fn prompt_logprobs(asked: Option<i64>, stream: bool) -> Result<Option<u32>, ApiError> {
    let Some(top) = asked else {
        return Ok(None);
    };
    if stream {
        return Err(invalid(
            "`prompt_logprobs` is not supported with `stream`",
            Some("prompt_logprobs"),
        ));
    }
    u32::try_from(top)
        .ok()
        .filter(|&k| k <= MAX_TOP_LOGPROBS)
        .map(Some)
        .ok_or_else(|| {
            invalid(
                format!("`prompt_logprobs` must be between 0 and {MAX_TOP_LOGPROBS}"),
                Some("prompt_logprobs"),
            )
        })
}

/// The `response_format` field: `text`, `json_object`, `json_schema`, or
/// vLLM's and SGLang's `structural_tag` —
///
/// ```json
/// {"type": "structural_tag",
///  "structures": [{"begin": "<function=get_weather>", "schema": {…}, "end": "</function>"}],
///  "triggers": ["<function="]}
/// ```
///
/// — free text in which a trigger opens the structures whose `begin` it
/// starts: the rest of the `begin`, a document the `schema` admits and the
/// `end` are then forced.
fn response_format(format: Option<Value>) -> Result<ResponseFormat, ApiError> {
    let blame = Some("response_format");
    let Some(v) = format else {
        return Ok(ResponseFormat::Text);
    };
    Ok(match v.get("type").and_then(Value::as_str) {
        None | Some("text") => ResponseFormat::Text,
        Some("json_object") => ResponseFormat::JsonObject,
        Some("json_schema") => {
            let schema = v
                .get("json_schema")
                .and_then(|s| s.get("schema"))
                .ok_or_else(|| {
                    invalid(
                        "response_format json_schema needs `json_schema.schema`",
                        blame,
                    )
                })?;
            ResponseFormat::JsonSchema(schema.to_string())
        }
        Some("structural_tag") => ResponseFormat::StructuralTag(structural_tag(&v)?),
        Some(other) => {
            return Err(invalid(
                format!("unknown response_format type `{other}`"),
                blame,
            ));
        }
    })
}

/// A `structural_tag` response format's structures and triggers.
fn structural_tag(v: &Value) -> Result<StructuralTag, ApiError> {
    let blame = Some("response_format");
    if v.get("format").is_some() {
        return Err(invalid(
            "a structural_tag `format` is not supported; send `structures` and `triggers`",
            blame,
        ));
    }
    let text = |item: &Value, key: &str| -> Result<String, ApiError> {
        match item.get(key) {
            None => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(invalid(
                format!("structural_tag `{key}` must be a string"),
                blame,
            )),
        }
    };
    let structures = v
        .get("structures")
        .and_then(Value::as_array)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("structural_tag needs a non-empty `structures` array", blame))?
        .iter()
        .map(|item| {
            let schema = item
                .get("schema")
                .ok_or_else(|| invalid("a structural_tag structure needs a `schema`", blame))?;
            Ok(Structure {
                begin: text(item, "begin")?,
                schema: schema.to_string(),
                end: text(item, "end")?,
            })
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    let triggers = v
        .get("triggers")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("structural_tag needs a `triggers` array", blame))?
        .iter()
        .map(|t| {
            t.as_str()
                .map(str::to_string)
                .ok_or_else(|| invalid("structural_tag triggers must be strings", blame))
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    let tag = StructuralTag {
        structures,
        triggers,
    };
    tag.validate().map_err(|e| invalid(e, blame))?;
    Ok(tag)
}

/// The `n` field: how many choices, at least one.
fn choices(n: Option<u32>) -> Result<u32, ApiError> {
    match n {
        None => Ok(1),
        Some(0) => Err(invalid("`n` must be at least 1", Some("n"))),
        Some(n) if n > 128 => Err(invalid("`n` must be at most 128", Some("n"))),
        Some(n) => Ok(n),
    }
}

pub(crate) fn stop_reason(outcome: &Finished) -> Value {
    // Stopped by the host: why, in vLLM's field for what stopped it.
    if let Some(reason) = &outcome.stop_reason {
        return json!(reason);
    }
    match (&outcome.stop_sequence, outcome.stop_token) {
        (Some(sequence), _) => json!(sequence),
        (None, Some(token)) => json!(token),
        (None, None) => Value::Null,
    }
}

/// The `stop` field: absent, one string, or an array of them.
fn stop_sequences(stop: Option<Value>) -> Result<Vec<String>, ApiError> {
    match stop {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s]),
        Some(Value::Array(items)) => Ok(items
            .into_iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()),
        Some(_) => Err(invalid(
            "`stop` must be a string or an array of strings",
            Some("stop"),
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Api {
    ChatCompletions,
    Completions,
    Responses,
}

pub(crate) fn route(incoming: &Incoming) -> Result<Api, ApiError> {
    match incoming.path.trim_end_matches('/') {
        "/v1/chat/completions" => return Ok(Api::ChatCompletions),
        "/v1/completions" => return Ok(Api::Completions),
        "/v1/responses" => return Ok(Api::Responses),
        "" => {}
        other => {
            return Err(ApiError::new(
                404,
                json!({"error": {"message": format!("no OpenAI API at `{other}`"), "type": "invalid_request_error", "param": null, "code": null}}),
            ));
        }
    }
    let body = &incoming.body;
    if body.get("messages").is_some() {
        Ok(Api::ChatCompletions)
    } else if body.get("prompt").is_some() {
        Ok(Api::Completions)
    } else if body.get("input").is_some() {
        Ok(Api::Responses)
    } else {
        Err(invalid(
            "the body has none of `messages`, `prompt` or `input`, so it is not a chat completion, a completion or a response",
            None,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_logprob_s_bytes_are_the_token_s_own_where_its_text_is_none() {
        // Two of a character's three bytes, then a word with its space.
        let part = Token::new(8, "\u{fffd}", vec![0xE5, 0x8C]);
        let word = Token::new(9, " Hi", b" Hi".to_vec());
        let scored = Logprob {
            logprob: -1.0,
            rank: None,
            top: vec![(part.clone(), -1.0), (word, -2.0)],
        };
        let entry = chat_logprob(&part, &scored, false);
        assert_eq!(entry["token"], "");
        assert_eq!(entry["bytes"], json!([0xE5, 0x8C]));
        assert_eq!(entry["top_logprobs"][0]["bytes"], json!([0xE5, 0x8C]));
        assert_eq!(entry["top_logprobs"][1]["token"], " Hi");
        assert_eq!(entry["top_logprobs"][1]["bytes"], json!(b" Hi"));
    }
}
