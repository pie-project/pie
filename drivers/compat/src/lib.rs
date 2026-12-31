//! What every driver shares: the HTTP API codecs, each family's chat
//! formats, and the leaf helpers a driver's turn is made of. Plain data and
//! functions; the codecs make no host calls. A picture given by URL is
//! fetched by [`fetch`], over `wasi:http`, once [`turn::serve`] begins.
//!
//! - [`Incoming`]: the route's request, read once into plain values.
//! - [`parse_chat`]: an OpenAI chat completion, completion or response, an
//!   Anthropic message or a Gemini `generateContent`, as one
//!   [`ChatRequest`] and the [`ChatProtocol`] it came in on; a request that
//!   does not read is an [`ApiError`] in that API's shape.
//! - [`images`]: OpenAI's `/v1/images/generations`, read and answered.
//! - [`embeddings`]: OpenAI's `/v1/embeddings`, read and answered.
//! - [`rerank`]: `/v1/rerank` (Cohere's, Jina's and vLLM's in common), read
//!   and answered, and how a release pairs and scores.
//! - [`ChatStream`] and the `sse_*` functions: a streamed reply's
//!   [`SseEvent`]s, fed what the generation produced. [`emit_json`]: an
//!   unstreamed reply's body. [`ApiError`]: what a driver fails with, in
//!   its request's API shape.
//!
//! What the host knows (the instance's short id, the arrival time, the
//! model's name, a token's text) comes in as plain values: [`Host`],
//! [`Token`]. A request that names no seed leaves [`Sampling::seed`] empty
//! for the driver to draw.
//!
//! Besides the codecs:
//!
//! - [`formats`]: each family's chat formats, the releases' templates a
//!   prompt is written by; [`prompt`] and [`guide`] what a prompt and the
//!   grammar its answer is held to are made of.
//! - [`turn`]: one request served, each choice generated over
//!   [`inferlet::step`] and its reply out, streamed or whole.
//! - [`demux`]: an answer read a token at a time into reasoning, content and
//!   named tool calls; [`tools`]: tool calls as the releases spell them.
//!
//! - [`hear`]: a chat's clip, through the model's own audio readings.
//! - [`seq2seq`]: an encoder-decoder's encode and its decode over the
//!   encoder's rows held as the decoder's memory.
//!
//! Everything here builds natively and for `wasm32-wasip3` alike.

mod anthropic;
pub mod args;
mod chat;
pub mod clean;
pub mod clips;
pub mod demux;
pub mod detect;
pub mod embeddings;
pub mod error;
pub mod fetch;
pub mod formats;
mod gemini;
pub mod guide;
pub mod hear;
pub mod image;
pub mod images;
pub mod incoming;
pub mod look;
pub mod models;
pub mod multipart;
pub mod numbers;
mod openai;
pub mod peak;
pub mod prompt;
pub mod reply;
pub mod request;
pub mod rerank;
pub mod seq2seq;
pub mod sse;
pub mod tagged;
pub mod tools;
pub mod turn;
pub mod vision;
pub mod voices;
pub mod wav;

pub use chat::{
    ChatProtocol, ChatStream, emit_json, parse_chat, parse_chat_as, parse_chat_pictured,
    sse_content, sse_done, sse_error, sse_finish, sse_logprobs, sse_prompt_logprobs,
    sse_prompt_tokens, sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};
pub use error::{ApiError, reply, served};
pub use incoming::Incoming;
pub use reply::{Finish, Finished, Host, Logprob, Token, call_id};
pub use request::{
    ChatRequest, Effort, LogprobsMode, MAX_TOP_LOGPROBS, Message, Options, Pace, Part,
    ResponseFormat, Role, Sampling, Splits, Still, StructuralTag, Structure, Thinking, ToolCall,
    ToolChoice,
};
pub use sse::SseEvent;
