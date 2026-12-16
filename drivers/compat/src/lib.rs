//! What every driver shares: the HTTP API codecs, each family's chat
//! formats, and the leaf helpers a driver's turn is made of. Plain data and
//! functions; the codecs make no host calls.
//!
//! - [`Envelope`]: how the gateway hands a request to a driver.
//! - [`parse_chat`]: an OpenAI chat completion, completion or response, an
//!   Anthropic message or a Gemini `generateContent`, as one
//!   [`ChatRequest`] and the [`ChatProtocol`] it came in on; a request that
//!   does not read is an [`ApiError`] in that API's shape.
//! - [`images`]: OpenAI's `/v1/images/generations`, read and answered.
//! - [`embeddings`]: OpenAI's `/v1/embeddings`, read and answered.
//! - [`ChatStream`] and the `sse_*` functions: a streamed reply's
//!   [`Frame`]s, fed what the generation produced. [`emit_json`]: an
//!   unstreamed reply's body. [`emit_error`]: what a driver fails with.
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
//!   [`inferlet::step`] and its frames out.
//! - [`demux`]: an answer read a token at a time into reasoning, content and
//!   named tool calls; [`tools`]: tool calls as the releases spell them.
//!
//! Everything here builds natively and for `wasm32-wasip3` alike.

mod anthropic;
pub mod args;
mod chat;
pub mod demux;
pub mod formats;
pub mod guide;
pub mod multipart;
pub mod prompt;
pub mod tools;
pub mod turn;
pub mod embeddings;
pub mod envelope;
pub mod error;
pub mod frame;
mod gemini;
pub mod image;
pub mod images;
mod openai;
pub mod reply;
pub mod request;

pub use chat::{
    ChatProtocol, ChatStream, emit_json, parse_chat, parse_chat_as, parse_chat_pictured,
    sse_content, sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs, sse_prompt_tokens,
    sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};
pub use envelope::{Continuation, Envelope};
pub use error::{ApiError, emit_error, is_emitted};
pub use frame::Frame;
pub use reply::{Finish, Finished, Host, Logprob, Token, call_id};
pub use request::{
    ChatRequest, Effort, LogprobsMode, MAX_TOP_LOGPROBS, Message, Options, Part, ResponseFormat,
    Role, Sampling, StructuralTag, Structure, Thinking, ToolCall, ToolChoice,
};
