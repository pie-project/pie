use std::sync::Arc;

use tokenizer::Tokenizer;

pub mod atem;
pub mod chatml;
pub mod decode;
pub mod deepseek;
pub mod dots;
pub mod ergo;
pub mod gemma;
pub mod gemma3;
pub mod gigachat;
pub mod glm;
#[cfg(test)]
pub(crate) mod golden;
pub mod harmony;
pub mod hy;
pub mod inkling;
pub mod json;
pub mod kimi;
pub mod kimi3;
pub mod lines;
pub mod llama;
pub mod mimo;
pub mod minimax;
pub mod minimax2;
pub mod mistral;
pub mod phi;
pub mod qwen3_coder;
pub mod qwen4;
pub mod raw;
pub mod spec;

pub use decode::{GenericChatDecoder, NoopReasoningDecoder, NoopToolDecoder};
pub use spec::{FORMATS, Spec, build};

pub struct ToolGrammar {
    pub source: String,
}

/// The id of `marker`, a special token the template marks turns with.
///
/// # Errors
///
/// When the tokenizer's vocabulary has no `marker`.
pub fn special(tokenizer: &Tokenizer, marker: &str) -> Result<u32, String> {
    tokenizer.token_to_id(marker).ok_or_else(|| {
        format!(
            "this tokenizer has no `{marker}`; a template cannot mark a turn with a token its vocabulary does not contain"
        )
    })
}

/// The ids of `markers`, as [`special`] reads each.
///
/// # Errors
///
/// When the tokenizer's vocabulary misses one of them.
pub fn specials<S: AsRef<str>>(tokenizer: &Tokenizer, markers: &[S]) -> Result<Vec<u32>, String> {
    markers
        .iter()
        .map(|marker| special(tokenizer, marker.as_ref()))
        .collect()
}

/// Where a template writes a conversation's leading system message.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SystemPlace {
    /// In a turn of its own ([`Instruct::open`]).
    #[default]
    Turn,
    /// Inside the conversation's first user turn
    /// ([`Instruct::user_with_system`]): Gemma 2 and 3, whose templates have
    /// no system role.
    FirstUser,
    /// Inside the conversation's last message when that is a user turn, and
    /// nowhere otherwise ([`Instruct::user_with_system`]): Mistral's V3
    /// templates, whose vocabulary has no system markers.
    LastUser,
}

#[derive(Debug, Clone)]
pub enum ChatEvent {
    Delta(String),

    Interrupt(u32),

    Done(String),
}

#[derive(Debug, Clone)]
pub enum ReasoningEvent {
    Start,

    Delta(String),

    Complete(String),
}

#[derive(Debug, Clone)]
pub enum ToolEvent {
    None,

    Start,

    Call(String, String),
}

pub trait ChatDecoder: Send {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ChatEvent>;
    fn reset(&mut self);
}

pub trait ReasoningDecoder: Send {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ReasoningEvent>;
    fn reset(&mut self);
    /// The first token is already inside a thinking block, which the cue
    /// opened; no [`ReasoningEvent::Start`] precedes it.
    fn starts_inside(&self) -> bool {
        false
    }
}

pub trait ToolDecoder: Send {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ToolEvent>;
    fn reset(&mut self);
}

pub trait Instruct: Send + Sync {
    fn prefix(&self) -> Vec<u32> {
        Vec::new()
    }

    fn system(&self, msg: &str) -> Vec<u32>;

    fn first_user(&self, msg: &str) -> Vec<u32> {
        self.user(msg)
    }

    fn user(&self, msg: &str) -> Vec<u32>;

    fn system_user(&self, system: &str, user: &str) -> Vec<u32> {
        let mut tokens = self.system(system);
        tokens.extend(self.user(user));
        tokens
    }

    fn assistant(&self, msg: &str) -> Vec<u32>;

    /// Where the template writes a conversation's leading system message:
    /// for [`SystemPlace::Turn`] the caller opens with it ([`Instruct::open`]);
    /// otherwise it writes the user turn [`SystemPlace`] names with
    /// [`Instruct::user_with_system`] and opens with none.
    fn system_place(&self) -> SystemPlace {
        SystemPlace::Turn
    }

    /// A user turn that carries the conversation's system message, as a
    /// template that folds it into one writes them together
    /// ([`Instruct::system_place`]); without the conversation's
    /// [`Instruct::prefix`]. Where the system message has a turn of its own,
    /// that turn then the user's.
    fn user_with_system(&self, system: &str, msg: &str) -> Vec<u32> {
        let mut tokens = self.system(system);
        tokens.extend(self.user(msg));
        tokens
    }

    fn cue(&self) -> Vec<u32>;

    /// The system turn of a request the model answers with thinking, as its
    /// template renders it: the template's reasoning-effort instruction ahead
    /// of `msg`, in a system turn of its own when `msg` is `None`. A template
    /// without one writes [`Instruct::system`], or nothing for `None`.
    fn system_thinking(&self, msg: Option<&str>, _effort: Effort) -> Vec<u32> {
        msg.map(|msg| self.system(msg)).unwrap_or_default()
    }

    /// [`Instruct::cue`] for a turn the model answers without thinking, as
    /// the reference template renders `enable_thinking: false`.
    fn cue_without_thinking(&self) -> Vec<u32> {
        self.cue()
    }

    fn seal(&self) -> Vec<u32>;

    fn equip(&self, _tools: &[String]) -> Vec<u32> {
        Vec::new()
    }

    fn answer(&self, _name: &str, _value: &str) -> Vec<u32> {
        Vec::new()
    }

    /// The system turn a conversation opens with, as the template writes it
    /// from the request's system message, its tools and, for a request the
    /// model answers with thinking, its reasoning effort. The default is
    /// [`Instruct::system_thinking`] (or [`Instruct::system`]), then
    /// [`Instruct::equip`].
    fn open(&self, system: Option<&str>, tools: &[String], effort: Option<Effort>) -> Vec<u32> {
        let mut tokens = match effort {
            Some(effort) => self.system_thinking(system, effort),
            None => system.map(|msg| self.system(msg)).unwrap_or_default(),
        };
        if !tools.is_empty() {
            tokens.extend(self.equip(tools));
        }
        tokens
    }

    /// An earlier assistant turn: `msg`, then the `calls` (name, arguments
    /// JSON) it made in the template's call syntax. `current` is a turn after
    /// the conversation's last user query, which some templates replay with
    /// its reasoning. The default writes each call as a ChatML
    /// `<tool_call>{"name": …, "arguments": …}</tool_call>`.
    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        let mut body = msg.to_string();
        for (name, arguments) in calls {
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&format!(
                "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                json::tojson(&serde_json::Value::String(name.clone())),
                json::retojson(arguments)
            ));
        }
        self.assistant(&body)
    }

    /// Consecutive tool results (name, value), as the template writes them
    /// together. The default is one [`Instruct::answer`] each.
    fn answers(&self, results: &[(String, String)]) -> Vec<u32> {
        results
            .iter()
            .flat_map(|(name, value)| self.answer(name, value))
            .collect()
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder>;

    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder>;

    /// [`Instruct::reasoning_decoder`] for the turn `cue` began: inside a
    /// thinking block from the first token when the cue left one open.
    fn reasoning_decoder_for_cue(&self, _cue: &[u32]) -> Box<dyn ReasoningDecoder> {
        self.reasoning_decoder()
    }

    fn tool_decoder(&self) -> Box<dyn ToolDecoder>;

    fn tool_call_grammar(&self, _tools: &[String]) -> Option<ToolGrammar> {
        None
    }
}

/// The reasoning effort a template names for a thinking request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    /// The template's default when a request names none.
    #[default]
    Xhigh,
    Medium,
    Low,
}

pub type Build = fn(Arc<Tokenizer>) -> Arc<dyn Instruct>;

pub(crate) fn today() -> (i64, i64, i64) {
    #[cfg(not(target_arch = "wasm32"))]
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    #[cfg(target_arch = "wasm32")]
    let since = web_std::time::since_epoch();
    let days = (since.as_secs() / 86_400).cast_signed();
    // Days since 1970-01-01 as a civil date (Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}
