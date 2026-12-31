//! One chat request in, one reply out, whatever the wire.
//!
//! [`parse_chat`] reads an [`Incoming`] into the [`ChatProtocol`] it speaks
//! and a [`ChatRequest`]. A driver then generates, and formats as it goes:
//! a streamed reply is a [`ChatStream`] per choice fed with what the
//! generation produced, each call answering the [`SseEvent`]s to send now;
//! [`sse_done`] ends the stream once every choice finished. An unstreamed
//! reply is [`emit_json`] over the choices' [`Finished`] outcomes. The
//! frames and bodies are those the API's clients read, byte for byte.

use crate::error::ApiError;
use crate::incoming::Incoming;
use crate::reply::{Finished, Host, Logprob, Token};
use crate::request::{ChatRequest, Role, ToolCall};
use crate::sse::SseEvent;
use crate::{anthropic, gemini, openai};

/// The wire a request came in on, and what its reply is shaped by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatProtocol {
    /// `POST /v1/chat/completions`
    OpenAiChat,
    /// `POST /v1/completions`
    OpenAiCompletions,
    /// `POST /v1/responses`
    OpenAiResponses,
    /// `POST /v1/messages`
    Anthropic,
    /// `POST /v1beta/models/{model}:{generateContent|streamGenerateContent}`
    Gemini {
        /// The model the path names, empty where it names none.
        model: String,
        /// `streamGenerateContent`.
        stream: bool,
        /// Streamed as SSE frames (`alt=sse`); otherwise a stream is the
        /// JSON array of its chunks, returned whole.
        sse: bool,
    },
}

impl ChatProtocol {
    /// The protocol a request's path names: the three OpenAI routes,
    /// Anthropic's `/v1/messages`, Gemini's `/v1beta/models/...`. With no
    /// path (a program run by hand), the body says which OpenAI API it is.
    /// Every one of them is a `POST`: another method is a 405 in its shape.
    pub fn of(incoming: &Incoming) -> Result<Self, ApiError> {
        let protocol = Self::of_path(incoming)?;
        if incoming.is_post() {
            Ok(protocol)
        } else {
            let mut refusal = protocol.invalid(format!(
                "`{}` takes POST, not {}",
                incoming.path, incoming.method
            ));
            refusal.status = 405;
            if let Some(code) = refusal.body.pointer_mut("/error/code")
                && code.is_u64()
            {
                *code = 405.into();
            }
            Err(refusal)
        }
    }

    fn of_path(incoming: &Incoming) -> Result<Self, ApiError> {
        let path = incoming.path.trim_end_matches('/');
        if path == "/v1/messages" {
            return Ok(Self::Anthropic);
        }
        if path.starts_with("/v1beta/") {
            let (model, stream) = gemini::route(&incoming.path)?;
            let sse = stream && incoming.query.get("alt").map(String::as_str) == Some("sse");
            return Ok(Self::Gemini { model, stream, sse });
        }
        Ok(match openai::route(incoming)? {
            openai::Api::ChatCompletions => Self::OpenAiChat,
            openai::Api::Completions => Self::OpenAiCompletions,
            openai::Api::Responses => Self::OpenAiResponses,
        })
    }

    /// A 400 in this protocol's error shape: what a driver answers when its
    /// input does not read (an [`Incoming::parse`] error, say).
    pub fn invalid(&self, message: impl Into<String>) -> ApiError {
        match self {
            Self::OpenAiChat | Self::OpenAiCompletions | Self::OpenAiResponses => {
                ApiError::openai(message, None)
            }
            Self::Anthropic => ApiError::anthropic(message),
            Self::Gemini { .. } => ApiError::gemini(400, "INVALID_ARGUMENT", message),
        }
    }

    /// The model `incoming` names.
    #[must_use]
    pub fn asked<'a>(&'a self, incoming: &'a Incoming) -> Option<&'a str> {
        match self {
            Self::Gemini { model, .. } => Some(model),
            _ => incoming.body.get("model")?.as_str(),
        }
    }

    /// What the request names is not here: a 404 in this protocol's error
    /// shape.
    pub fn not_found(&self, message: impl Into<String>) -> ApiError {
        match self {
            Self::OpenAiChat | Self::OpenAiCompletions | Self::OpenAiResponses => {
                ApiError::openai_no_model(message)
            }
            Self::Anthropic => ApiError::new(
                404,
                serde_json::json!({"type": "error", "error": {"type": "not_found_error", "message": message.into()}}),
            ),
            Self::Gemini { .. } => ApiError::gemini(404, "NOT_FOUND", message),
        }
    }

    /// A failure of the server's own (the host's, a model's load) in this
    /// protocol's error shape: overloaded where the host had no room just
    /// now ([`crate::error::again`]).
    pub fn server(&self, message: impl Into<String>) -> ApiError {
        match self {
            Self::OpenAiChat | Self::OpenAiCompletions | Self::OpenAiResponses => {
                ApiError::openai_server(message)
            }
            Self::Anthropic => ApiError::anthropic_server(message),
            Self::Gemini { .. } => ApiError::gemini_server(message),
        }
    }

    /// What no request to this deployment can be served, by how its server
    /// is set up, in this protocol's error shape: a 501 whose reason the
    /// client reads ([`ApiError::openai_unservable`]).
    pub fn unservable(&self, message: impl Into<String>) -> ApiError {
        match self {
            Self::OpenAiChat | Self::OpenAiCompletions | Self::OpenAiResponses => {
                ApiError::openai_unservable(message)
            }
            Self::Anthropic => ApiError::anthropic_unservable(message),
            Self::Gemini { .. } => ApiError::gemini_unservable(message),
        }
    }

    /// The reply is frames rather than one body.
    pub fn streams(&self, req: &ChatRequest) -> bool {
        match self {
            Self::Gemini { sse, .. } => *sse,
            _ => req.stream,
        }
    }
}

/// The protocol `incoming` speaks and its request.
pub fn parse_chat(incoming: &Incoming) -> Result<(ChatProtocol, ChatRequest), ApiError> {
    let protocol = ChatProtocol::of(incoming)?;
    let req = parse_chat_as(&protocol, incoming)?;
    Ok((protocol, req))
}

/// [`parse_chat`] for a driver that also places the pictures of a system
/// message and of a tool's result: those are read too, where [`parse_chat`]
/// refuses them. An assistant message's are still refused.
pub fn parse_chat_pictured(incoming: &Incoming) -> Result<(ChatProtocol, ChatRequest), ApiError> {
    let protocol = ChatProtocol::of(incoming)?;
    let req = parse_as(&protocol, incoming, Pictures::AllButAssistant)?;
    Ok((protocol, req))
}

/// `incoming`'s request read as `protocol`, whatever its path says: for a
/// driver that serves one protocol whatever route reached it.
pub fn parse_chat_as(
    protocol: &ChatProtocol,
    incoming: &Incoming,
) -> Result<ChatRequest, ApiError> {
    parse_as(protocol, incoming, Pictures::User)
}

/// The messages whose pictures are read; another's are refused.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pictures {
    User,
    AllButAssistant,
}

impl Pictures {
    /// Why a picture in a message of `role` is refused, where it is.
    pub(crate) fn refuse(self, role: Role) -> Option<&'static str> {
        match self {
            Self::User if role != Role::User => Some("only user messages may carry images"),
            Self::AllButAssistant if role == Role::Assistant => {
                Some("an assistant message may carry no images")
            }
            _ => None,
        }
    }
}

fn parse_as(
    protocol: &ChatProtocol,
    incoming: &Incoming,
    pictures: Pictures,
) -> Result<ChatRequest, ApiError> {
    let body = incoming.body.clone();
    match protocol {
        ChatProtocol::OpenAiChat => openai::chat::parse(body, pictures),
        ChatProtocol::OpenAiCompletions => openai::completions::parse(body),
        ChatProtocol::OpenAiResponses => openai::responses::parse(body, pictures),
        ChatProtocol::Anthropic => anthropic::parse(body, pictures),
        ChatProtocol::Gemini { .. } => gemini::parse(&incoming.body, pictures),
    }
}

/// One choice's streamed reply: everything its frames have said so far.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatStream(Inner);

#[derive(Clone, Debug, PartialEq)]
enum Inner {
    OpenAiChat(openai::chat::Stream),
    OpenAiCompletions(openai::completions::Stream),
    OpenAiResponses(openai::responses::Stream),
    Anthropic(anthropic::Stream),
    Gemini(gemini::Stream),
    /// A reply that does not stream frames.
    Silent,
}

impl ChatStream {
    /// The stream of `req`'s choice ([`ChatRequest::choice`]; see
    /// [`ChatRequest::choice_request`]).
    pub fn new(protocol: &ChatProtocol, req: &ChatRequest, host: &Host) -> Self {
        Self(match protocol {
            ChatProtocol::OpenAiChat => Inner::OpenAiChat(openai::chat::Stream::new(req, host)),
            ChatProtocol::OpenAiCompletions => {
                Inner::OpenAiCompletions(openai::completions::Stream::new(req, host))
            }
            ChatProtocol::OpenAiResponses => {
                Inner::OpenAiResponses(openai::responses::Stream::new(host))
            }
            ChatProtocol::Anthropic => Inner::Anthropic(anthropic::Stream::new(host)),
            ChatProtocol::Gemini {
                model, sse: true, ..
            } => Inner::Gemini(gemini::Stream::new(req, host, model)),
            ChatProtocol::Gemini { sse: false, .. } => Inner::Silent,
        })
    }
}

/// What goes out before generation: Anthropic's `message_start` (it states
/// `prompt_tokens`, the rendered prompt's length), the Responses API's
/// `response.created`, or a completion's echo where its scores do not hold
/// it back.
pub fn sse_start(stream: &mut ChatStream, prompt_tokens: usize) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::Anthropic(s) => s.start(prompt_tokens),
        Inner::OpenAiResponses(s) => s.start(),
        Inner::OpenAiCompletions(s) => s.start(),
        Inner::OpenAiChat(_) | Inner::Gemini(_) | Inner::Silent => Vec::new(),
    }
}

/// A stream that fails once open ends with `error` as its API streams one:
/// the error's body as a frame of its own (the chat and completion APIs
/// whose frames carry no event name), the body under an `error` event (the
/// messages API), or the Responses API's `error` event in the stream's
/// sequence. Its status went out with the
/// stream's first frame; the frame says what failed and whether another try
/// may land (an overloaded error), where a stream dropped says nothing.
pub fn sse_error(stream: &mut ChatStream, error: &ApiError) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiResponses(s) => s.error(error),
        Inner::Anthropic(_) => vec![SseEvent::event("error", error.body.clone())],
        Inner::OpenAiChat(_) | Inner::OpenAiCompletions(_) | Inner::Gemini(_) => {
            vec![SseEvent::data(error.body.clone())]
        }
        Inner::Silent => Vec::new(),
    }
}

/// A chunk of the model's reasoning.
pub fn sse_reasoning(stream: &mut ChatStream, text: &str) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.reasoning(text),
        Inner::OpenAiResponses(s) => s.reasoning(text),
        Inner::Anthropic(s) => s.reasoning(text),
        Inner::Gemini(s) => s.reasoning(text),
        // A completion has no place for reasoning.
        Inner::OpenAiCompletions(_) | Inner::Silent => Vec::new(),
    }
}

/// The reasoning block closed.
pub fn sse_reasoning_end(stream: &mut ChatStream) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiResponses(s) => s.reasoning_end(),
        Inner::Anthropic(s) => s.reasoning_end(),
        Inner::OpenAiChat(_) | Inner::OpenAiCompletions(_) | Inner::Gemini(_) | Inner::Silent => {
            Vec::new()
        }
    }
}

/// A chunk of content.
pub fn sse_content(stream: &mut ChatStream, text: &str) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.content(text),
        Inner::OpenAiCompletions(s) => s.content(text),
        Inner::OpenAiResponses(s) => s.content(text),
        Inner::Anthropic(s) => s.content(text),
        Inner::Gemini(s) => s.content(text),
        Inner::Silent => Vec::new(),
    }
}

/// A complete tool call.
pub fn sse_tool_call(stream: &mut ChatStream, call: &ToolCall) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.tool_call(call),
        Inner::OpenAiResponses(s) => s.tool_call(call),
        Inner::Anthropic(s) => s.tool_call(call),
        Inner::Gemini(s) => s.tool_call(call),
        Inner::OpenAiCompletions(_) | Inner::Silent => Vec::new(),
    }
}

/// The logprobs of tokens just sampled, ahead of the text they make: they
/// ride on the next frame.
pub fn sse_logprobs(stream: &mut ChatStream, steps: &[(Token, Logprob)]) {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.logprobs(steps),
        Inner::OpenAiCompletions(s) => s.logprobs(steps),
        _ => {}
    }
}

/// Every prompt token with its logprob (`None` for the first), once, ahead
/// of the first sampled token: a completion's scored echo goes out with it.
pub fn sse_prompt_logprobs(
    stream: &mut ChatStream,
    prompt: &[(Token, Option<Logprob>)],
) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiCompletions(s) => s.prompt_logprobs(prompt),
        _ => Vec::new(),
    }
}

/// The prompt's token ids, once (`return_token_ids`): they ride on the next
/// frame.
pub fn sse_prompt_tokens(stream: &mut ChatStream, prompt: &[u32]) {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.prompt_tokens(prompt),
        Inner::OpenAiCompletions(s) => s.prompt_tokens(prompt),
        _ => {}
    }
}

/// Token ids just sampled (`return_token_ids`): they ride on the next frame.
pub fn sse_tokens(stream: &mut ChatStream, tokens: &[u32]) {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.tokens(tokens),
        Inner::OpenAiCompletions(s) => s.tokens(tokens),
        _ => {}
    }
}

/// The choice ended: its last chunk, or for a one-choice API the frames
/// that end the whole reply.
pub fn sse_finish(stream: &mut ChatStream, outcome: &Finished) -> Vec<SseEvent> {
    match &mut stream.0 {
        Inner::OpenAiChat(s) => s.finish(outcome),
        Inner::OpenAiCompletions(s) => s.finish(outcome),
        Inner::OpenAiResponses(s) => s.finish(outcome),
        Inner::Anthropic(s) => s.finish(outcome),
        Inner::Gemini(s) => s.finish(outcome),
        Inner::Silent => Vec::new(),
    }
}

/// The frames that end a streamed reply once every choice finished:
/// OpenAI's usage chunk (where asked) and `[DONE]`.
pub fn sse_done(
    protocol: &ChatProtocol,
    req: &ChatRequest,
    host: &Host,
    outcomes: &[Finished],
) -> Vec<SseEvent> {
    match protocol {
        ChatProtocol::OpenAiChat => openai::chat::done(req, host, outcomes),
        ChatProtocol::OpenAiCompletions => openai::completions::done(req, host, outcomes),
        ChatProtocol::OpenAiResponses | ChatProtocol::Anthropic | ChatProtocol::Gemini { .. } => {
            Vec::new()
        }
    }
}

/// The reply's body: every choice's outcome for an unstreamed request (one
/// for the APIs that take one), or Gemini's array for a stream not read as
/// SSE. A streamed reply's body is empty.
pub fn emit_json(
    protocol: &ChatProtocol,
    req: &ChatRequest,
    host: &Host,
    outcomes: &[Finished],
) -> String {
    if protocol.streams(req) {
        return String::new();
    }
    let Some(first) = outcomes.first() else {
        return String::new();
    };
    match protocol {
        ChatProtocol::OpenAiChat => openai::chat::body(req, host, outcomes),
        ChatProtocol::OpenAiCompletions => openai::completions::body(req, host, outcomes),
        ChatProtocol::OpenAiResponses => openai::responses::body(host, first),
        ChatProtocol::Anthropic => anthropic::body(host, first),
        ChatProtocol::Gemini { model, stream, .. } => {
            gemini::body(req, host, model, *stream, first)
        }
    }
}
