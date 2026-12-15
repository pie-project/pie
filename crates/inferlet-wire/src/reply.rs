//! What a driver hands back to be formatted: how a choice ended, what it
//! said, and the host's values a reply names (its id, time and model).

use crate::request::ToolCall;

/// Why a choice ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    StopSequence,
    Length,
    ToolCalls,
    /// The host stopped it ([`Finished::stop_reason`] says why).
    Abort,
}

/// A token on its own, as the driver's tokenizer spells it: its text (a
/// lone token that only begins a character has U+FFFD in it, which a reply
/// shows as empty) and the bytes it stands for, exact.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub id: u32,
    pub text: String,
    pub bytes: Vec<u8>,
}

impl Token {
    pub fn new(id: u32, text: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            id,
            text: text.into(),
            bytes,
        }
    }

    /// The token's text as vLLM reports it beside a logprob: empty where it
    /// is part of a character it does not finish.
    pub(crate) fn shown(&self) -> String {
        if self.text.contains('\u{fffd}') {
            String::new()
        } else {
            self.text.clone()
        }
    }

    pub(crate) fn label(&self, as_ids: bool) -> String {
        if as_ids {
            format!("token_id:{}", self.id)
        } else {
            self.shown()
        }
    }
}

/// A token's logprob (as the request's logprobs mode scores it), and the
/// likeliest tokens' with theirs, most likely first.
#[derive(Clone, Debug, PartialEq)]
pub struct Logprob {
    pub logprob: f32,
    pub top: Vec<(Token, f32)>,
    /// Where the token ranks among the vocabulary, 1 for the likeliest:
    /// counted for prompt tokens, which were not sampled.
    pub rank: Option<u32>,
}

/// One choice's generation, done.
#[derive(Clone, Debug, PartialEq)]
pub struct Finished {
    pub finish: Finish,
    /// The stop sequence that ended generation, when one did.
    pub stop_sequence: Option<String>,
    /// Why the host stopped it, when it did ([`Finish::Abort`]).
    pub stop_reason: Option<String>,
    pub stop_token: Option<u32>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    /// Every sampled token's logprobs, in order, where the request asked.
    pub logprobs: Vec<(Token, Logprob)>,
    /// Every prompt token with its logprob under the tokens before it
    /// (`None` for the first), the model's prefix among them, where asked.
    pub prompt_logprobs: Vec<(Token, Option<Logprob>)>,
    pub prompt_token_ids: Vec<u32>,
    pub token_ids: Vec<u32>,
}

impl Finished {
    /// A choice that ended as `finish` with `content` and nothing else.
    pub fn new(finish: Finish, content: impl Into<String>) -> Self {
        Self {
            finish,
            stop_sequence: None,
            stop_reason: None,
            stop_token: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            content: content.into(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            prompt_token_ids: Vec::new(),
            token_ids: Vec::new(),
        }
    }
}

/// The host's values a reply carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    /// A short id unique to this process (the instance id's leading
    /// alphanumerics, or a continued turn's id): every id a reply mints is
    /// built on it.
    pub short_id: String,
    /// Unix seconds the request arrived ([`crate::Envelope::time`]).
    pub created: u64,
    /// The model's name; a Gemini path that names one overrides it.
    pub model: String,
    /// How many tokens the model's raw-prompt prefix (such as BOS) takes:
    /// a completion's echo does not spell them.
    pub prefix_tokens: usize,
}

/// The id of the `index`-th tool call choice `choice` made, so streamed
/// chunks and the final body name the same call the same way.
pub fn call_id(short_id: &str, choice: u32, index: usize) -> String {
    match choice {
        0 => format!("call_{short_id}_{index}"),
        _ => format!("call_{short_id}_{choice}_{index}"),
    }
}
