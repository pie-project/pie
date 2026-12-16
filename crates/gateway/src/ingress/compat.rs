//! The API relay: every `/v1/*` and `/v1beta/*` request the gateway does not
//! answer itself goes, as it came, to the driver of the model it names.
//!
//! The gateway knows no API's routes here. Every request launches
//! [`client::DRIVER`] on a worker serving the model the request names (a JSON
//! body's `model`, a form's `model` field, the model a `/v1beta/models/...`
//! path names; none, or `pie`/`default`, is any model), and arrives there as
//! `{"method", "path", "query", "headers", "body", "time"}`: a JSON body as
//! itself, a form as the object [`multipart`] reads it into, no body as `{}`.
//! The driver answers the paths it serves and refuses the rest (a 404 in its
//! API's shape). Its events come back as the HTTP response, decided by the
//! first event it emits:
//!
//! - `message` — a streamed reply. The response is `text/event-stream`, and
//!   every message `{"event"?: name, "data": value}` is one SSE frame (a
//!   string `data` goes out as-is, anything else as JSON).
//! - `return` — one JSON body, status 200.
//! - a file (`session.send-file`, `send-pcm`, `send-frames`) — the body is the
//!   file's bytes, sent as they come, its content type told by the extension
//!   of its name. The bytes of every later file follow them. A turn that
//!   fails after that aborts the connection, so a cut-off body is never taken
//!   for a whole one.
//! - `error` — `{"status": n, "body": …}` becomes exactly that response;
//!   any other error text is a 500.
//!
//! A streamed reply whose worker is lost after the client had output goes
//! on elsewhere: each frame may name, under `continuation`, the tokens it
//! covers (taken off before the client sees it), and the request is
//! launched again with them, the new run dropping the frames the client
//! has. A driver whose frames name none is not continued; its turn ends and
//! its client retries.
//!
//! These routes carry no authentication: pie is an offline, single-user
//! server, and every request runs as tenant `default` unless an
//! `x-plex-tenant` header names another. Credentials a client sends anyway
//! are not passed on ([`forwarded`]).
//!
//! Hints (props, to the runtime) come from `x-plex-hint-<name>` headers (JSON if it parses) over a
//! `plex` body object; `x-plex-session` names the session; `prompt` defaults to
//! the request's text.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State, rejection::BytesRejection},
    http::{HeaderMap, Method, StatusCode, Uri, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use client::{ClientMessage, Props, ServerMessage};
use fabric::gateway::{Priority, Tokens};
use futures::{Stream, StreamExt};
use ids::TenantId;
use serde_json::{Value, json};

use super::multipart::{self, Unread};
use crate::GatewayState;
use crate::ingress::identity::REQUEST_ID_HEADER;
use crate::session::{Identity, Resume, SessionError, SessionHandle, TokenRx, TurnInput};
use crate::worker::MAX_CLIENT_FRAME_BYTES;

/// The handler of every `/v1/*` and `/v1beta/*` path the gateway does not
/// answer itself, of any method: the request relayed to the model's driver.
pub async fn relay_request(
    State(state): State<GatewayState>,
    method: Method,
    uri: Uri,
    Query(query): Query<HashMap<String, String>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let dialect = Dialect::of(uri.path(), &headers);
    match body {
        Ok(body) => relay(state, dialect, method, uri, query, headers, body).await,
        Err(why) if why.status() == StatusCode::PAYLOAD_TOO_LARGE => too_large(
            dialect,
            multipart::boundary(&headers).map(|_| multipart::largest_file()),
        ),
        Err(why) => refused(dialect, why.status(), &why.body_text()),
    }
}

/// The error shape of what the gateway refuses itself, before any driver
/// sees the request: a body past the limit, or a form that does not read.
/// Told by the protocol's own marks, never by a route: Anthropic's clients
/// state `anthropic-version` on every request, and Google's API lives under
/// `/v1beta`. Everything else reads OpenAI's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dialect {
    OpenAi,
    Anthropic,
    Gemini,
}

impl Dialect {
    fn of(path: &str, headers: &HeaderMap) -> Self {
        if path.starts_with("/v1beta/") {
            Self::Gemini
        } else if headers.contains_key("anthropic-version") {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }
}

/// A body past the limit: as it came, or, where it is a form, as the JSON it
/// is read into, which a file of at most `largest` bytes fits.
fn too_large(dialect: Dialect, largest: Option<usize>) -> Response {
    let mut message = format!("request too large: the limit is {MAX_CLIENT_FRAME_BYTES} bytes");
    if let Some(largest) = largest {
        message += &format!(
            " as JSON, its files in base64; the largest file that fits is {largest} bytes"
        );
    }
    refused(dialect, StatusCode::PAYLOAD_TOO_LARGE, &message)
}

/// A body that was not read, in the error shape of the API `dialect` names.
fn refused(dialect: Dialect, status: StatusCode, message: &str) -> Response {
    let large = status == StatusCode::PAYLOAD_TOO_LARGE;
    let body = match dialect {
        Dialect::Anthropic => {
            let kind = if large {
                "request_too_large"
            } else {
                "invalid_request_error"
            };
            json!({"type": "error", "error": {"type": kind, "message": message}})
        }
        Dialect::Gemini => json!({"error": {
            "code": status.as_u16(),
            "message": message,
            "status": "INVALID_ARGUMENT",
        }}),
        Dialect::OpenAi => json!({"error": {
            "message": message,
            "type": "invalid_request_error",
            "param": null,
            "code": large.then_some("request_too_large"),
        }}),
    };
    (status, Json(body)).into_response()
}

pub fn tenant(headers: &HeaderMap) -> String {
    headers
        .get(TENANT_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|t| !t.is_empty() && !t.contains('/'))
        .unwrap_or("default")
        .to_string()
}

fn identity(headers: &HeaderMap) -> Identity {
    Identity {
        tenant: TenantId(tenant(headers)),
        user: "http".to_string(),
        client_ip: None,
        request_id: headers
            .get(REQUEST_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .filter(|s| !s.is_empty()),
    }
}

const PROP_HEADER_PREFIX: &str = "x-plex-hint-";
const TENANT_HEADER: &str = "x-plex-tenant";
const SESSION_HEADER: &str = "x-plex-session";

fn props(headers: &HeaderMap, body: &Value) -> Props {
    let mut props: Props = match body.get("plex") {
        Some(Value::Object(plex)) => plex.clone().into_iter().collect(),
        _ => Props::new(),
    };
    for (name, value) in headers {
        let (Some(name), Ok(value)) = (
            name.as_str().strip_prefix(PROP_HEADER_PREFIX),
            value.to_str(),
        ) else {
            continue;
        };
        let value =
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
        props.insert(name.to_string(), value);
    }
    if !props.contains_key(client::props::PROMPT)
        && let Some(text) = prompt_text(body)
    {
        props.insert(client::props::PROMPT.to_string(), Value::String(text));
    }
    if !props.contains_key(client::props::MAX_TOKENS)
        && let Some(limit) = ["max_completion_tokens", "max_tokens", "max_output_tokens"]
            .iter()
            .find_map(|key| body.get(*key).and_then(Value::as_u64))
    {
        props.insert(client::props::MAX_TOKENS.to_string(), Value::from(limit));
    }
    props
}

/// A completion's one prompt, as the compat inferlet reads it: a string, or
/// an array of one string.
fn completion_prompt(body: &Value) -> Option<&str> {
    match body.get("prompt")? {
        Value::String(text) => Some(text),
        Value::Array(items) => match items.as_slice() {
            [Value::String(text)] => Some(text),
            _ => None,
        },
        _ => None,
    }
}

/// A completion's one prompt given as token ids: an array of integers, or
/// an array of one such array.
fn completion_token_ids(body: &Value) -> Option<Value> {
    let ids = |v: &Value| {
        v.as_array()
            .filter(|ids| !ids.is_empty() && ids.iter().all(Value::is_u64))
            .map(|_| v.clone())
    };
    let prompt = body.get("prompt")?;
    ids(prompt).or_else(|| match prompt.as_array()?.as_slice() {
        [one] => ids(one),
        _ => None,
    })
}

/// The prompt the runtime looks up at arrival, from the request body alone:
/// a completion's text as `raw-prompt`, or its token ids as `prompt-tokens`.
/// Whatever a client set for either is dropped, so no client can state a
/// cached prefix its request does not have. A completion is told by its
/// body, not its path: a JSON `prompt` with no `messages` (a chat request
/// states neither, and a form's `prompt`, a transcription's hint, is none).
fn state_prompt(body: &Value, form: bool, props: &mut Props) {
    props.remove(client::props::RAW_PROMPT);
    props.remove(client::props::PROMPT_TOKENS);
    if form || body.get("messages").is_some() {
        return;
    }
    if let Some(text) = completion_prompt(body) {
        props.insert(
            client::props::RAW_PROMPT.to_string(),
            Value::String(text.to_string()),
        );
    } else if let Some(ids) = completion_token_ids(body) {
        props.insert(client::props::PROMPT_TOKENS.to_string(), ids);
    }
}

/// Headers no driver is handed: the connection's own, those the relay
/// rewrites (the body's length), credentials (these routes carry no
/// authentication, and a driver has no use for a client's keys), and the
/// gateway's own `x-plex-*`, which it reads itself.
const UNFORWARDED: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "host",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "content-length",
];

/// The most bytes of headers a driver is handed: past it, the rest are left.
const FORWARDED_BYTES: usize = 16 * 1024;

/// The request's headers as a driver reads them: lowercased names, values
/// that are text, a name sent twice joined by `, `; none of [`UNFORWARDED`],
/// and at most [`FORWARDED_BYTES`] of them.
fn forwarded(headers: &HeaderMap) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    let mut bytes = 0;
    for (name, value) in headers {
        let name = name.as_str();
        if UNFORWARDED.contains(&name) || name.starts_with("x-plex-") {
            continue;
        }
        let Ok(value) = value.to_str() else {
            continue;
        };
        bytes += name.len() + value.len();
        if bytes > FORWARDED_BYTES {
            break;
        }
        match out.get_mut(name) {
            Some(Value::String(joined)) => {
                joined.push_str(", ");
                joined.push_str(value);
            }
            _ => {
                out.insert(name.to_string(), Value::String(value.to_string()));
            }
        }
    }
    out
}

/// In order, so a later turn's text starts with an earlier one's.
fn prompt_text(body: &Value) -> Option<String> {
    fn gather(value: &Value, text: &mut String) {
        match value {
            Value::String(part) => {
                text.push_str(part);
                text.push('\n');
            }
            Value::Array(items) => items.iter().for_each(|item| gather(item, text)),
            Value::Object(map) => ["role", "content", "text", "parts"]
                .iter()
                .filter_map(|key| map.get(*key))
                .for_each(|value| gather(value, text)),
            _ => {}
        }
    }
    let mut text = String::new();
    for key in [
        "system",
        "instructions",
        "systemInstruction",
        "messages",
        "contents",
        "input",
        "prompt",
    ] {
        if let Some(value) = body.get(key) {
            gather(value, &mut text);
        }
    }
    let mut end = text.len().min(client::props::MAX_PROMPT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    (!text.is_empty()).then_some(text)
}

fn error_body(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error": {"message": message.into(), "type": "server_error"}})),
    )
        .into_response()
}

/// What the runtime says when a request's media spans or voxel clips exceed
/// this engine's per-fire limits.
const MEDIA_LIMIT: &[&str] = &[
    "indivisible media span",
    "images, exceeding engine limit",
    "patch rows",
    "voxel clip",
    "voxel rows",
];

/// A turn that failed because its media spans or voxel clips exceed engine
/// limits is the client's to shorten: a 400 with a media-specific code.
fn media_limit(message: &str) -> Option<Response> {
    MEDIA_LIMIT.iter().any(|m| message.contains(m)).then(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {
                "message": format!("the request's media exceeds this engine's limits: {message}"),
                "type": "invalid_request_error",
                "param": "messages",
                "code": "media_limit_exceeded",
            }})),
        )
            .into_response()
    })
}

/// What the worker says of a reply past one message of its link.
const OVERSIZE: &str = "-byte message limit";

/// A whole reply too large to relay (ten pictures of 2048x2048, say) is the
/// client's to ask for in parts: a 400, whose limit a retry does not move.
///
/// This comes only once the reply is computed. A driver that can bound its
/// reply beforehand (the latent driver by its count and size) would better
/// refuse the request up front.
fn oversize(message: &str) -> Option<Response> {
    message.contains(OVERSIZE).then(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {
                "message": format!("the reply is too large to send whole; ask for less in one request (fewer or smaller pictures, fewer inputs): {message}"),
                "type": "invalid_request_error",
                "param": null,
                "code": "reply_too_large",
            }})),
        )
            .into_response()
    })
}

/// A route no driver is bound to run: the server has no such route until its
/// operator configures one, and the answer says how.
fn undriven(message: &str) -> Option<Response> {
    message.starts_with(client::NO_DRIVER).then(|| {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {
                "message": message,
                "type": "invalid_request_error",
                "param": null,
                "code": "no_driver",
            }})),
        )
            .into_response()
    })
}

/// The runtime's stable error codes, carried at the head of a failed
/// process's result as `[code] ...` (`runtime::planner::PlannerError::code`,
/// `runtime::planner::lead_code`) through the worker's reply unchanged: set
/// by the error's kind where it is made, read here by that code alone,
/// never by the wording around it. Each code's status and the code the
/// client reads by machine. An admission refusal is retried (503); every
/// tier full and a starved allocation fail the process (503 too, each its
/// own code). A need that can never fit (`never_fits`: past the device
/// alone, a pool, a fire's rows) and a sequence past the context one
/// sequence holds (`context_length_exceeded`) are the client's to shorten:
/// a 400, as the OpenAI servers answer a prompt and budget too long.
const CODED: &[(&str, StatusCode, &str)] = &[
    (
        "[admission_refused]",
        StatusCode::SERVICE_UNAVAILABLE,
        "admission_refused",
    ),
    (
        "[tiers_full]",
        StatusCode::SERVICE_UNAVAILABLE,
        "tiers_full",
    ),
    ("[starved]", StatusCode::SERVICE_UNAVAILABLE, "starved"),
    (
        "[never_fits]",
        StatusCode::BAD_REQUEST,
        "context_length_exceeded",
    ),
    (
        "[context_length_exceeded]",
        StatusCode::BAD_REQUEST,
        "context_length_exceeded",
    ),
];

/// A failure the runtime coded, with its code in the error body.
fn coded(message: &str) -> Option<Response> {
    CODED
        .iter()
        .find(|(tag, _, _)| message.contains(tag))
        .map(|&(_, status, code)| {
            let body = if status == StatusCode::BAD_REQUEST {
                json!({"error": {
                    "message": format!("the prompt and max_tokens do not fit this model's context: {message}"),
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": code,
                }})
            } else {
                json!({"error": {
                    "message": message,
                    "type": "server_error",
                    "code": code,
                }})
            };
            (status, Json(body)).into_response()
        })
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The one request a relayed turn sends: its launch, answered under this id.
const CORR: u32 = 1;

/// What a turn is launched with, kept so it can be launched again.
struct Launch {
    state: GatewayState,
    identity: Identity,
    inferlet: String,
    input: Arc<Value>,
    props: Props,
    session: Option<String>,
    want_model: Option<String>,
    /// What the client has been sent, across every run of the request.
    kept: Arc<Mutex<Kept>>,
}

impl Launch {
    /// The turn, or (`continuation`) the same request again, going on after
    /// what the client was sent ([`Kept`]).
    async fn start(
        &self,
        continuation: Option<Value>,
    ) -> Result<(SessionHandle, TokenRx), SessionError> {
        let input_str = match continuation {
            Some(continuation) => {
                let mut input = (*self.input).clone();
                input["continuation"] = continuation;
                input.to_string()
            }
            None => self.input.to_string(),
        };
        // Each frame the session passes on is kept as it goes, so a turn
        // moved while running goes on after exactly what the client has.
        // `note` runs outside the gateway's global `turns` mutex without
        // cloning/serializing the request; `build` materializes the resumed
        // input lazily only if the turn actually migrates.
        let kept_note = self.kept.clone();
        let kept_build = self.kept.clone();
        let base = Arc::clone(&self.input);
        let resume = Resume::lazy(
            move |value: &str| {
                kept_note.lock().unwrap().note(value);
            },
            move || {
                let continuation = kept_build.lock().unwrap().continuation()?;
                let mut input = (*base).clone();
                input["continuation"] = continuation;
                Some(input.to_string())
            },
        );
        let turn = TurnInput {
            message: ClientMessage::LaunchProcess {
                corr_id: CORR,
                inferlet: self.inferlet.clone(),
                input: input_str,
                capture_outputs: true,
                props: self.props.clone(),
                session: self.session.clone(),
                files: Default::default(),
                handles: Default::default(),
                returns: Default::default(),
                cluster_props: Props::new(),
                executors: Vec::new(),
            },
            blobs: Vec::new(),
            priority: Priority::Normal,
            resume: Some(resume),
            want_model: self.want_model.clone(),
        };
        self.state
            .sessions
            .create(self.identity.clone(), turn)
            .await
    }
}

/// What the client has been sent of a streamed reply, as the frames named it
/// under `continuation` (the built-in inferlets' `compat::continuation`): the
/// response id, the tokens the frames covered, and how many frames there
/// were. A turn whose worker is lost after output goes on from it elsewhere.
#[derive(Default)]
struct Kept {
    id: Option<String>,
    tokens: Vec<u64>,
    frames: u64,
}

#[derive(serde::Deserialize)]
struct ContinuationEnvelope<'a> {
    #[serde(borrow)]
    continuation: Option<ContinuationSlice<'a>>,
}

#[derive(serde::Deserialize)]
struct ContinuationSlice<'a> {
    #[serde(borrow)]
    id: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    tokens: Vec<u64>,
}

impl Kept {
    /// One frame the client is sent: what its `continuation` covers.
    /// Deserializes only the `continuation` field (skipping `data` without
    /// building a `serde_json::Value` tree).
    fn note(&mut self, value: &str) {
        self.frames += 1;
        let Ok(env) = serde_json::from_str::<ContinuationEnvelope<'_>>(value) else {
            return;
        };
        let Some(covers) = env.continuation else {
            return;
        };
        if let Some(id) = covers.id
            && self.id.as_deref() != Some(id.as_ref())
        {
            self.id = Some(id.into_owned());
        }
        self.tokens.extend(covers.tokens);
    }

    /// The input's `continuation`, once a frame has named the id.
    fn continuation(&self) -> Option<Value> {
        let id = self.id.as_ref()?;
        Some(json!({"id": id, "tokens": self.tokens, "frames": self.frames}))
    }
}

/// Extracts the explicit target model from an OpenAI/Anthropic/Gemini request.
/// Generic placeholders (`"pie"`, `"default"`, or empty) return `None` so
/// single-model clients keep working without knowing the exact artifact id.
fn extract_want_model(path: &str, body: &Value) -> Option<String> {
    let raw = body
        .get("model")
        .and_then(Value::as_str)
        .or_else(|| {
            path.strip_prefix("/v1beta/models/")
                .map(|rest| rest.split(':').next().unwrap_or(rest))
        })?
        .trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("pie") || raw.eq_ignore_ascii_case("default") {
        None
    } else {
        Some(raw.to_string())
    }
}

/// Relay one request to the driver of the model it names and answer with
/// what it emits. The session handle lives as long as the response does:
/// dropping it cancels the turn, which is what a client going away
/// mid-stream does.
async fn relay(
    state: GatewayState,
    dialect: Dialect,
    method: Method,
    uri: Uri,
    query: HashMap<String, String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let inferlet = client::DRIVER;
    let form = multipart::boundary(&headers);
    let is_form = form.is_some();
    let body: Value = if let Some(boundary) = form {
        let read = match boundary {
            Ok(boundary) => multipart::object(body, boundary).await,
            Err(why) => Err(why),
        };
        match read {
            Ok(object) => object,
            Err(Unread::TooLarge { largest }) => return too_large(dialect, Some(largest)),
            Err(Unread::Malformed(why)) => {
                let message = format!("body is not a form: {why}");
                return refused(dialect, StatusCode::BAD_REQUEST, &message);
            }
        }
    } else if body.is_empty() {
        Value::Object(Default::default())
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => return error_body(StatusCode::BAD_REQUEST, format!("body is not JSON: {e}")),
        }
    };
    let mut props = props(&headers, &body);
    state_prompt(&body, is_form, &mut props);
    let want_model = extract_want_model(uri.path(), &body);
    let launch = Launch {
        state,
        identity: identity(&headers),
        inferlet: inferlet.to_string(),
        // `continuable`: frames name what they cover, which this relay
        // keeps and takes off ([`Kept`]); a program launched any other way
        // sends its frames plain.
        input: Arc::new(json!({
            "method": method.as_str(),
            "path": uri.path(),
            "query": query,
            "headers": forwarded(&headers),
            "body": body,
            "time": unix_now(),
            "continuable": true,
        })),
        props,
        session: headers
            .get(SESSION_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        want_model,
        kept: Arc::default(),
    };
    let (mut handle, mut rx) = match launch.start(None).await {
        Ok(pair) => pair,
        Err(e @ SessionError::Launch(_)) => {
            return error_body(StatusCode::BAD_REQUEST, e.to_string());
        }
        Err(e @ SessionError::Refused(_)) => {
            return error_body(StatusCode::TOO_MANY_REQUESTS, e.to_string());
        }
        Err(e) => return error_body(StatusCode::SERVICE_UNAVAILABLE, format!("admission: {e}")),
    };

    // The first event decides the response.
    loop {
        match rx.recv().await {
            Some(Tokens::Chunk(ServerMessage::Response { ok, result, .. })) => {
                if !ok {
                    if let Some(response) = coded(&result).or_else(|| media_limit(&result)) {
                        return response;
                    }
                    if let Some(response) = undriven(&result) {
                        return response;
                    }
                    let status = if result.contains("not installed")
                        || result.contains("no program named")
                    {
                        StatusCode::NOT_FOUND
                    } else {
                        StatusCode::INTERNAL_SERVER_ERROR
                    };
                    return error_body(status, format!("{inferlet}: {result}"));
                }
                continue;
            }
            Some(Tokens::Chunk(ServerMessage::ProcessEvent { event, value, .. })) => {
                match event.as_str() {
                    "message" => {
                        return Sse::new(frames(launch, value, rx, handle))
                            .keep_alive(KeepAlive::default())
                            .into_response();
                    }
                    "return" => return body_response(&value),
                    // The session counts stdout and stderr as output, but
                    // this relay drops them: the client has had nothing, so
                    // the request runs again from the start.
                    "error" if rx.lost() => {}
                    "error" => return error_response(&value),
                    _ => continue, // stdout / stderr: the inferlet's own noise
                }
            }
            Some(Tokens::Chunk(ServerMessage::File {
                name, chunk_data, ..
            })) => {
                let rest = futures::stream::unfold((rx, handle), |(mut rx, handle)| async move {
                    let token = rx.recv().await?;
                    Some((token, (rx, handle)))
                });
                return file_response(name.as_deref(), chunk_data, rest);
            }
            Some(Tokens::Eos) => {
                return error_body(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("{inferlet} ended without answering"),
                );
            }
            None if rx.lost() => {}
            None => return error_body(StatusCode::BAD_GATEWAY, "stream aborted"),
        }
        tracing::info!(
            inferlet,
            "running a request again: its worker was lost before it answered"
        );
        (handle, rx) = match launch.start(None).await {
            Ok(pair) => pair,
            Err(e) => {
                tracing::warn!(inferlet, error = %e, "a request whose worker was lost did not launch again");
                return error_body(
                    StatusCode::SERVICE_UNAVAILABLE,
                    crate::session::LOST_AFTER_OUTPUT,
                );
            }
        };
    }
}

/// A file's content type, by the extension of the name it was sent under.
fn content_type(name: Option<&str>) -> &'static str {
    let extension = name
        .and_then(|name| name.rsplit_once('.'))
        .map(|(_, extension)| extension.to_ascii_lowercase());
    match extension.as_deref() {
        Some("wav") => "audio/wav",
        Some("pcm") => "audio/pcm",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("mp4") => "video/mp4",
        Some("json") => "application/json",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// The reply a file opens: `first`, its first bytes, then those of every file
/// in `rest` as they come, until the turn returns. A turn that ends any other
/// way ends the body in an error, which aborts the connection: the status is
/// sent by then, and nothing else can say the body is not whole.
fn file_response(
    name: Option<&str>,
    first: Vec<u8>,
    rest: impl Stream<Item = Tokens> + Send + 'static,
) -> Response {
    let rest = futures::stream::unfold(Some(Box::pin(rest)), |rest| async move {
        let mut rest = rest?;
        loop {
            let why = match rest.next().await {
                Some(Tokens::Chunk(ServerMessage::File { chunk_data, .. })) => {
                    return Some((Ok(Bytes::from(chunk_data)), Some(rest)));
                }
                Some(Tokens::Chunk(ServerMessage::ProcessEvent { event, value, .. })) => {
                    match event.as_str() {
                        "return" => return None,
                        "error" => value,
                        _ => continue, // stdout, stderr and messages are no file's
                    }
                }
                Some(Tokens::Chunk(ServerMessage::Response {
                    ok: false, result, ..
                })) => result,
                Some(Tokens::Chunk(_)) => continue,
                Some(Tokens::Eos) | None => "the turn ended without returning".to_string(),
            };
            tracing::warn!(error = %why, "a reply failed after its first bytes were sent");
            return Some((Err(std::io::Error::other(why)), None));
        }
    });
    let body = futures::stream::once(async move { Ok(Bytes::from(first)) }).chain(rest);
    (
        [(header::CONTENT_TYPE, content_type(name))],
        axum::body::Body::from_stream(body),
    )
        .into_response()
}

fn body_response(value: &str) -> Response {
    if serde_json::from_str::<serde::de::IgnoredAny>(value).is_ok() {
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/json")],
            value.to_string(),
        )
            .into_response()
    } else {
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            value.to_string(),
        )
            .into_response()
    }
}

/// `{"status": n, "body": …}` verbatim; anything else is a 500.
fn error_response(value: &str) -> Response {
    if let Ok(v) = serde_json::from_str::<Value>(value)
        && let Some(status) = v.get("status").and_then(Value::as_u64)
        && let Ok(status) = u16::try_from(status)
        && let Ok(status) = StatusCode::from_u16(status)
        && let Some(body) = v.get("body")
    {
        return (status, Json(body.clone())).into_response();
    }
    if let Some(response) = coded(value)
        .or_else(|| media_limit(value))
        .or_else(|| oversize(value))
    {
        return response;
    }
    error_body(StatusCode::INTERNAL_SERVER_ERROR, value)
}

#[derive(serde::Deserialize)]
struct FastSseFrame {
    #[serde(default)]
    event: Option<String>,
    #[serde(default)]
    data: Option<String>,
}

/// One `message` value as the client sees it: its `continuation` taken off,
/// formatted directly as an SSE frame in a single pass.
fn client_frame(value: &str) -> Event {
    // Fast path for the common compat SSE envelope `{"event"?: ..., "data": "<str>", "continuation"?: ...}`:
    // avoids building a `serde_json::Value` map and avoids a second serialize+reparse round-trip.
    if let Ok(fast) = serde_json::from_str::<FastSseFrame>(value)
        && let Some(data) = fast.data
    {
        let mut event = Event::default();
        if let Some(name) = fast.event
            && !name.contains(['\r', '\n'])
        {
            event = event.event(name);
        }
        return event.data(data);
    }
    // Fallback for non-string `data`, missing `data`, or non-object payloads:
    // strip `continuation` and extract `event`/`data` in one `Value` pass.
    let Ok(mut v) = serde_json::from_str::<Value>(value) else {
        return Event::default().data(value);
    };
    let Some(object) = v.as_object_mut() else {
        return Event::default().data(value);
    };
    let stripped = object.remove("continuation").is_some();
    let mut event = Event::default();
    if let Some(name) = object.get("event").and_then(Value::as_str)
        && !name.contains(['\r', '\n'])
    {
        event = event.event(name);
    }
    match object.get("data") {
        Some(Value::String(s)) => event.data(s.as_str()),
        Some(data) => event.data(data.to_string()),
        None if stripped => event.data(v.to_string()),
        None => event.data(value),
    }
}

#[cfg(test)]
fn frame(value: &str) -> Event {
    client_frame(value)
}

/// A streamed reply, frame by frame. If its worker is lost after the client
/// had output, the turn goes on elsewhere from what the client was sent
/// ([`Kept`]): the new run drops the frames the client has, so the stream
/// goes on as it stood.
fn frames(
    launch: Launch,
    first: String,
    rx: TokenRx,
    handle: SessionHandle,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let first = client_frame(&first);
    let rest = futures::stream::unfold(Some((rx, handle, launch)), |st| async move {
        let (mut rx, mut handle, launch) = st?;
        loop {
            let lost = match rx.recv().await {
                Some(Tokens::Chunk(ServerMessage::ProcessEvent { event, value, .. })) => {
                    match event.as_str() {
                        "message" => {
                            let event = client_frame(&value);
                            return Some((Ok(event), Some((rx, handle, launch))));
                        }
                        "return" => return None,
                        "error" if rx.lost() => true,
                        "error" => {
                            let data = match serde_json::from_str::<Value>(&value) {
                                Ok(v) => v.get("body").cloned().unwrap_or(v).to_string(),
                                Err(_) => {
                                    json!({"error": {"message": value, "type": "server_error"}})
                                        .to_string()
                                }
                            };
                            return Some((Ok(Event::default().event("error").data(data)), None));
                        }
                        _ => false,
                    }
                }
                Some(Tokens::Chunk(ServerMessage::Response {
                    ok: false, result, ..
                })) => {
                    let data = json!({"error": {"message": result, "type": "server_error"}});
                    return Some((
                        Ok(Event::default().event("error").data(data.to_string())),
                        None,
                    ));
                }
                Some(Tokens::Chunk(_)) => false,
                Some(Tokens::Eos) => return None,
                None if rx.lost() => true,
                None => {
                    let data = json!({
                        "error": {"message": "stream aborted", "type": "server_error"}
                    })
                    .to_string();
                    return Some((Ok(Event::default().event("error").data(data)), None));
                }
            };
            if !lost {
                continue;
            }
            // The worker is gone after the client had output: the request
            // runs again elsewhere, going on after what the client has.
            let continuation = launch.kept.lock().unwrap().continuation();
            let again = match continuation {
                Some(continuation) => match launch.start(Some(continuation)).await {
                    Ok(pair) => Some(pair),
                    Err(e) => {
                        tracing::warn!(error = %e, "a reply its worker lost did not launch again");
                        None
                    }
                },
                None => None,
            };
            let Some((next_handle, next_rx)) = again else {
                let data = json!({
                    "error": {"message": crate::session::LOST_AFTER_OUTPUT, "type": "server_error"}
                })
                .to_string();
                return Some((Ok(Event::default().event("error").data(data)), None));
            };
            tracing::info!("continuing a reply its worker lost");
            (handle, rx) = (next_handle, next_rx);
        }
    });
    futures::stream::once(async move { Ok(first) }).chain(rest)
}

/// The names of the models the workers serve, from the runtime's model
/// status; or why none could be asked.
async fn model_names(state: &GatewayState, headers: &HeaderMap) -> Result<Vec<String>, String> {
    let turn = TurnInput {
        message: ClientMessage::Query {
            corr_id: CORR,
            subject: client::message::QUERY_MODEL_STATUS.to_string(),
            record: String::new(),
        },
        blobs: Vec::new(),
        priority: Priority::Normal,
        resume: None,
        want_model: None,
    };
    let (_handle, mut rx) = match state.sessions.create(identity(headers), turn).await {
        Ok(pair) => pair,
        Err(e) => return Err(format!("admission: {e}")),
    };
    let mut names: Vec<String> = Vec::new();
    while let Some(token) = rx.recv().await {
        match token {
            Tokens::Chunk(ServerMessage::Response { ok, result, .. }) => {
                if ok
                    && let Ok(v) = serde_json::from_str::<Value>(&result)
                    && let Some(o) = v.as_object()
                {
                    for key in o.keys() {
                        if let Some(name) = key.strip_suffix(".kv_pages_total") {
                            names.push(name.to_string());
                        }
                    }
                }
            }
            Tokens::Eos => break,
            _ => {}
        }
    }
    Ok(names)
}

fn model_object(id: String, created: u64) -> Value {
    json!({"id": id, "object": "model", "created": created, "owned_by": "pie"})
}

/// `GET /v1/models`: the loaded model, in the OpenAI list shape. Answered
/// by the gateway from the runtime's model status, because an inferlet is
/// too much machinery for one name.
pub async fn models(State(state): State<GatewayState>, headers: HeaderMap) -> Response {
    let names = match model_names(&state, &headers).await {
        Ok(names) => names,
        Err(why) => return error_body(StatusCode::SERVICE_UNAVAILABLE, why),
    };
    let created = unix_now();
    let data: Vec<Value> = names
        .into_iter()
        .map(|id| model_object(id, created))
        .collect();
    (
        StatusCode::OK,
        Json(json!({"object": "list", "data": data})),
    )
        .into_response()
}

/// `GET /v1/models/{id}`: one model of [`models`], or a 404. A host route
/// like it: no driver is asked. The id may hold `/` (`org/name`).
pub async fn model(
    State(state): State<GatewayState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let names = match model_names(&state, &headers).await {
        Ok(names) => names,
        Err(why) => return error_body(StatusCode::SERVICE_UNAVAILABLE, why),
    };
    match names.into_iter().find(|name| *name == id) {
        Some(name) => (StatusCode::OK, Json(model_object(name, unix_now()))).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {
                "message": format!("the model `{id}` does not exist"),
                "type": "invalid_request_error",
                "param": null,
                "code": "model_not_found",
            }})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failure the runtime coded keeps its code to the client: the
    /// worker's reply carries the process's result unchanged, and the
    /// gateway's body names the code by machine.
    #[tokio::test]
    async fn a_coded_runtime_failure_reaches_the_client_with_its_code() {
        for (message, code) in [
            (
                "fire: acquire 9 pages: [admission_refused] refused at admission: the first ask of 9 kv pages fits nowhere",
                "admission_refused",
            ),
            (
                "acquire 1 pages: [tiers_full] every tier is full",
                "tiers_full",
            ),
            // As the runtime leads a wrapped failure: the code first, the
            // chain after it.
            (
                "[tiers_full] Call error: fire: acquire 1 pages\n\nCaused by:\n    [tiers_full] every tier is full",
                "tiers_full",
            ),
            (
                "[admission_refused] fire: acquire 9 pages: [admission_refused] refused at admission",
                "admission_refused",
            ),
            (
                "[starved] fire: acquire 1 pages: [starved] KV pool starved: 1 pages asked, 0 free of 8",
                "starved",
            ),
        ] {
            let response = error_response(message);
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["code"], code, "{body}");
        }
    }

    fn file(name: &str, bytes: &[u8]) -> Tokens {
        Tokens::Chunk(ServerMessage::File {
            process_id: "p".into(),
            file_hash: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            chunk_data: bytes.to_vec(),
            name: Some(name.into()),
        })
    }

    fn event(event: &str, value: &str) -> Tokens {
        Tokens::Chunk(ServerMessage::ProcessEvent {
            process_id: "p".into(),
            event: event.into(),
            value: value.into(),
        })
    }

    /// The bytes of every file a turn sends are one body, whatever it prints
    /// between them.
    #[tokio::test]
    async fn the_files_a_turn_sends_are_its_reply() {
        let rest = vec![
            event("stdout", "decoding"),
            file("speech.pcm", b"cd"),
            file("speech.pcm", b"ef"),
            event("return", ""),
            file("speech.pcm", b"late"),
        ];
        let response = file_response(
            Some("speech.pcm"),
            b"ab".to_vec(),
            futures::stream::iter(rest),
        );
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/pcm");
        let body = axum::body::to_bytes(response.into_body(), 64).await;
        assert_eq!(&body.unwrap()[..], b"abcdef");
    }

    /// A body cut off by a failure never ends as a whole one does.
    #[tokio::test]
    async fn a_reply_that_fails_after_its_first_bytes_is_aborted() {
        let refused = Tokens::Chunk(ServerMessage::Response {
            corr_id: CORR,
            ok: false,
            result: "gone".into(),
        });
        for end in [
            Some(event("error", "the codec failed")),
            Some(refused),
            Some(Tokens::Eos),
            None,
        ] {
            let said = format!("{end:?}");
            let rest = [file("a.wav", b"cd")].into_iter().chain(end);
            let response = file_response(
                Some("a.wav"),
                b"ab".to_vec(),
                futures::stream::iter(rest.collect::<Vec<_>>()),
            );
            let body = axum::body::to_bytes(response.into_body(), 64).await;
            assert!(body.is_err(), "{said}");
        }
    }

    #[test]
    fn a_file_s_content_type_is_its_extension_s() {
        assert_eq!(content_type(Some("speech.wav")), "audio/wav");
        assert_eq!(content_type(Some("CLIP.MP4")), "video/mp4");
        assert_eq!(content_type(Some("file")), "application/octet-stream");
        assert_eq!(content_type(None), "application/octet-stream");
    }

    #[test]
    fn a_reply_keeps_what_its_frames_covered_and_the_client_never_sees_it() {
        let mut kept = Kept::default();
        assert_eq!(kept.continuation(), None, "nothing named yet");
        let first = r#"{"data":{"x":1},"continuation":{"id":"1a2b","tokens":[]}}"#;
        kept.note(first);
        kept.note(r#"{"event":"delta","data":{"x":2},"continuation":{"tokens":[5,6]}}"#);
        kept.note(r#"{"data":"[DONE]","continuation":{"tokens":[7]}}"#);
        let first = client_frame(first);
        assert_eq!(
            format!("{first:?}"),
            format!("{:?}", frame(r#"{"data":{"x":1}}"#)),
            "the client's frame is the frame without its continuation"
        );
        assert_eq!(
            kept.continuation(),
            Some(json!({"id": "1a2b", "tokens": [5, 6, 7], "frames": 3}))
        );
    }

    #[test]
    fn a_frame_is_its_event_and_data() {
        // The exact wire text is axum's; the parse is ours, and a name the
        // inferlet chose must not be able to panic it.
        let v = json!({"event": "ping", "data": {"a": 1}}).to_string();
        let _ = frame(&v);
        let raw = json!({"data": "[DONE]"}).to_string();
        let _ = frame(&raw);
        let _ = frame("not json");
        let _ = frame(&json!({"event": "a\nb", "data": "x\r\ny"}).to_string());
    }

    #[tokio::test]
    async fn a_sequence_that_cannot_fit_is_the_clients_400() {
        let read_json = |resp: Response| async move {
            let status = resp.status();
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            (status, body)
        };

        // Read by the code the runtime leads the result with, set by the
        // error's kind (`PlannerError::code`, `lead_code`), however the
        // guest wrapped the text.
        let hog = "[never_fits] prefill submit @0: KV pool exhausted by this process alone: it holds 3 pages and asks 9000 more of a 4096-page pool";
        let (st, body) = read_json(error_response(hog)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "context_length_exceeded");

        let (st, body) = read_json(error_response(
            "prefill submit: [context_length_exceeded] pipeline: this fire would grow its sequence to 9 KV page(s) (up to 144 tokens), past the 128 tokens (8 page(s)) one sequence holds on this engine",
        ))
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "context_length_exceeded");

        // A bind past the device, its planner error led by its code.
        let (st, body) = read_json(error_response(
            "[never_fits] prefill submit: pipeline: register+bind: device memory can never hold this need: 900 pages past the whole 816-page device pool",
        ))
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        // The same words with no code are no kind the runtime named: no
        // wording is read for one.
        assert_eq!(
            error_response("device memory can never hold this need").status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );

        for msg in [
            "pipeline: indivisible media span of 1024 token rows exceeds the 512 tokens a fire holds — this request can never fit on this engine",
            "pipeline: pass carries 65 images, exceeding engine limit 64 — this request can never fit on this engine",
            "forward request of instance 7 carries 17 images, exceeding engine limit 16",
            "pipeline: indivisible voxel clip of 2048 rows exceeds the 1024 voxel rows a fire holds — this request can never fit on this engine",
        ] {
            let (st, body) = read_json(error_response(msg)).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "{msg}");
            assert_eq!(body["error"]["code"], "media_limit_exceeded", "{msg}");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .starts_with("the request's media exceeds this engine's limits:"),
                "{body}"
            );
        }

        assert_eq!(
            error_response("[never_fits] pipeline: a pass of 1143 rows would run 1143 in one fire, past the 512 a fire holds, and cannot be cut further: its rows read one another").status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            error_response("something else").status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[test]
    fn a_front_end_names_the_tenant() {
        let mut headers = HeaderMap::new();
        assert_eq!(tenant(&headers), "default");
        headers.insert("x-plex-tenant", "acme".parse().unwrap());
        assert_eq!(tenant(&headers), "acme");
        headers.insert("x-plex-tenant", "a/b".parse().unwrap());
        assert_eq!(tenant(&headers), "default", "a tenant has no `/`");
    }

    #[test]
    fn props_come_from_the_body_and_the_headers() {
        let mut headers = HeaderMap::new();
        headers.insert("x-plex-hint-priority", "3".parse().unwrap());
        headers.insert("x-plex-hint-tier", "gold".parse().unwrap());
        headers.insert("x-plex-hint-tags", r#"["a","b"]"#.parse().unwrap());
        headers.insert("x-request-id", "r".parse().unwrap());
        let body = json!({"model": "m", "plex": {"priority": 1, "deadline-ms": 500}});
        let expected: Props = serde_json::from_value(json!({
            "priority": 3,
            "tier": "gold",
            "tags": ["a", "b"],
            "deadline-ms": 500,
        }))
        .unwrap();
        assert_eq!(props(&headers, &body), expected);
        assert!(props(&HeaderMap::new(), &json!({"plex": "not a dict"})).is_empty());
    }

    #[test]
    fn the_output_limit_is_a_prop_unless_the_client_set_one() {
        let limit = |body: Value| props(&HeaderMap::new(), &body).get("max-tokens").cloned();
        assert_eq!(limit(json!({"max_tokens": 64})), Some(json!(64)));
        assert_eq!(
            limit(json!({"max_completion_tokens": 32, "max_tokens": 64})),
            Some(json!(32))
        );
        assert_eq!(
            limit(json!({"max_tokens": 64, "plex": {"max-tokens": 8}})),
            Some(json!(8))
        );
        assert_eq!(limit(json!({"model": "m"})), None);
    }

    #[test]
    fn the_prompt_prop_is_the_requests_own_text() {
        let turn = |messages: Value| json!({"model": "m", "messages": messages});
        let first = turn(json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ]));
        let second = turn(json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "more"},
        ]));
        let text = |body: &Value| {
            props(&HeaderMap::new(), body)["prompt"]
                .as_str()
                .unwrap()
                .to_string()
        };
        assert_eq!(text(&first), "system\nbe brief\nuser\nhi\n");
        assert!(
            text(&second).starts_with(&text(&first)),
            "a later turn extends it"
        );
        assert_eq!(text(&json!({"prompt": "once upon"})), "once upon\n");
        let mut headers = HeaderMap::new();
        headers.insert("x-plex-hint-prompt", "the client's".parse().unwrap());
        assert_eq!(props(&headers, &first)["prompt"], json!("the client's"));
        assert!(!props(&HeaderMap::new(), &json!({"model": "m"})).contains_key("prompt"));
    }

    /// The body limit is the socket's, and a body past it is refused in the
    /// error shape its API's clients read, told by the protocol's marks.
    #[tokio::test]
    async fn a_body_past_the_limit_is_a_413_in_its_apis_shape() {
        use axum::extract::{DefaultBodyLimit, FromRequest, Request};
        let read = async |len: usize| {
            let mut request = Request::new(axum::body::Body::from(vec![b' '; len]));
            DefaultBodyLimit::max(MAX_CLIENT_FRAME_BYTES).apply(&mut request);
            Bytes::from_request(request, &()).await
        };
        assert!(read(MAX_CLIENT_FRAME_BYTES).await.is_ok());
        let why = read(MAX_CLIENT_FRAME_BYTES + 1).await.unwrap_err();
        assert_eq!(why.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let mut anthropic = HeaderMap::new();
        anthropic.insert("anthropic-version", "2023-06-01".parse().unwrap());
        for (path, headers, dialect) in [
            ("/v1/chat/completions", HeaderMap::new(), Dialect::OpenAi),
            ("/v1/audio/speech", HeaderMap::new(), Dialect::OpenAi),
            ("/v1/rerank", HeaderMap::new(), Dialect::OpenAi),
            ("/v1/messages", anthropic, Dialect::Anthropic),
            (
                "/v1beta/models/m:generateContent",
                HeaderMap::new(),
                Dialect::Gemini,
            ),
        ] {
            assert_eq!(Dialect::of(path, &headers), dialect, "{path}");
            let response = too_large(dialect, None);
            assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE, "{path}");
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let error = &body["error"];
            assert!(
                error["message"].as_str().unwrap().contains("7340032"),
                "{body}"
            );
            match dialect {
                Dialect::Anthropic => {
                    assert_eq!(body["type"], "error");
                    assert_eq!(error["type"], "request_too_large");
                }
                Dialect::Gemini => assert_eq!(error["code"], 413),
                Dialect::OpenAi => assert_eq!(error["code"], "request_too_large"),
            }
        }
    }

    /// A driver is handed what the client said, not its keys or the
    /// connection's own headers.
    #[test]
    fn a_driver_is_handed_the_headers_that_are_the_requests() {
        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
        headers.append("accept", "text/event-stream".parse().unwrap());
        headers.append("accept", "application/json".parse().unwrap());
        for secret in ["authorization", "x-api-key", "cookie", "x-goog-api-key"] {
            headers.insert(secret, "s3cret".parse().unwrap());
        }
        headers.insert("x-plex-tenant", "acme".parse().unwrap());
        headers.insert("content-length", "12".parse().unwrap());
        let handed = Value::Object(forwarded(&headers));
        assert_eq!(
            handed,
            json!({
                "content-type": "application/json",
                "anthropic-version": "2023-06-01",
                "accept": "text/event-stream, application/json",
            })
        );
        let mut many = HeaderMap::new();
        for i in 0..64 {
            let name = axum::http::HeaderName::try_from(format!("x-big-{i}")).unwrap();
            many.insert(name, "v".repeat(1024).parse().unwrap());
        }
        let kept = forwarded(&many);
        assert!(!kept.is_empty() && kept.len() < 64, "{}", kept.len());
    }

    #[test]
    fn a_reply_past_the_links_limit_is_the_requests_error() {
        let said = "`return` of 70000000 bytes exceeds the 67043328-byte message limit; send \
                    large results with session.send-file";
        assert_eq!(error_response(said).status(), StatusCode::BAD_REQUEST);
        assert!(oversize("`return` trapped").is_none());
    }

    /// The workers' start check is no route: every path the gateway routes,
    /// the relay's included, lies under `/v1` or `/v1beta`, so a client
    /// asking for the check's is an ordinary 404, and no relayed request
    /// carries its path.
    #[test]
    fn the_start_check_is_no_route() {
        let ingress = include_str!("../ingress.rs");
        let routed: Vec<&str> = ingress
            .split(".route(")
            .skip(1)
            .filter_map(|call| call.trim_start().strip_prefix('"')?.split('"').next())
            .collect();
        assert!(routed.len() > 5, "{routed:?}");
        for path in routed {
            assert!(
                path.starts_with("/v1/") || path.starts_with("/v1beta/"),
                "{path}"
            );
        }
        assert!(!client::DRIVER_CHECK.starts_with("/v1"));
    }

    #[test]
    fn a_route_with_no_driver_configured_is_not_found() {
        let said = format!("{}, so nothing answers this route", client::NO_DRIVER);
        let response = undriven(&said).expect("answered");
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert!(undriven("no program compat-openai is installed").is_none());
    }

    #[test]
    fn the_stated_prompt_comes_from_the_body_not_the_client() {
        let faked = || -> Props {
            serde_json::from_value(json!({
                "raw-prompt": "a hot prefix",
                "prompt-tokens": [1, 2, 3],
            }))
            .unwrap()
        };
        let mut props = faked();
        state_prompt(&json!({"prompt": "abc"}), false, &mut props);
        assert_eq!(props.get("raw-prompt"), Some(&json!("abc")));
        assert!(!props.contains_key("prompt-tokens"));
        let mut props = faked();
        state_prompt(&json!({"prompt": [5, 6]}), false, &mut props);
        assert_eq!(props.get("prompt-tokens"), Some(&json!([5, 6])));
        assert!(!props.contains_key("raw-prompt"));
        let mut props = faked();
        state_prompt(&json!({"messages": []}), false, &mut props);
        assert!(props.is_empty());
        // A chat body with a `prompt` beside its messages, and a form's
        // `prompt` (a transcription's hint), state none.
        let mut props = faked();
        state_prompt(&json!({"messages": [], "prompt": "x"}), false, &mut props);
        assert!(props.is_empty());
        let mut props = faked();
        state_prompt(&json!({"prompt": "names: Ana"}), true, &mut props);
        assert!(props.is_empty());
    }
}
