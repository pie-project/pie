pub mod edge;
pub mod message;
pub mod props;

pub use edge::{GatewayFrame, WorkerFrame};
pub use message::{
    ClientMessage, Files, GrammarSource, HandleErrorCode, HandleKind, HandleName, HandleOp,
    Handles, MAX_WAITING_HANDLE_FRAMES, ProcessInfo, ServerMessage,
};
pub use props::Props;

/// API-compatible HTTP routes → the built-in inferlet that serves each one.
pub const COMPAT_ROUTES: &[(&str, &str)] = &[
    ("/v1/chat/completions", "compat-openai"),
    ("/v1/completions", "compat-openai"),
    ("/v1/responses", "compat-openai"),
    ("/v1/embeddings", "compat-openai"),
    ("/v1/images/generations", "compat-openai"),
    ("/v1/audio/transcriptions", "compat-openai"),
    ("/v1/audio/translations", "compat-openai"),
    ("/v1/messages", "compat-anthropic"),
    ("/v1beta/models/{model}", "compat-gemini"),
];

/// How a worker's answer begins where one of [`COMPAT_ROUTES`] has nothing to
/// run because the model states no driver: the gateway answers it as a 422.
pub const NO_DRIVER: &str = "the model states no driver";

#[cfg(feature = "net")]
pub mod client;
#[cfg(feature = "net")]
pub mod crypto;
#[cfg(feature = "net")]
mod error;
#[cfg(feature = "net")]
mod utils;

#[cfg(feature = "net")]
pub use error::{Error, Result};
