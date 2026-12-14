//! The host boundary compat's prompt and demux cross, served natively by
//! the host's own template (`chat_template::deepseek::DeepSeek`) over the
//! tokenizer at `$DEEPSEEK_TOKENIZER`, with the host glue's queueing (one
//! event a feed, the rest held for the next).

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use chat_template::Instruct;

pub fn tokenizer() -> &'static Arc<tokenizer::Tokenizer> {
    static T: OnceLock<Arc<tokenizer::Tokenizer>> = OnceLock::new();
    T.get_or_init(|| {
        let path = std::env::var("DEEPSEEK_TOKENIZER").expect("DEEPSEEK_TOKENIZER names a tokenizer.json");
        Arc::new(tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect("tokenizer"))
    })
}

pub fn instruct() -> &'static chat_template::deepseek::DeepSeek {
    static I: OnceLock<chat_template::deepseek::DeepSeek> = OnceLock::new();
    I.get_or_init(|| chat_template::deepseek::DeepSeek::try_new(tokenizer().clone()).expect("deepseek template"))
}

pub fn encode(text: &str) -> Vec<u32> {
    tokenizer().encode(text)
}

pub fn decode(tokens: &[u32]) -> String {
    let mut d = tokenizer().decoder(tokenizer::Specials::Keep);
    let mut s = d.feed(tokens);
    s.push_str(&d.finish());
    s
}

pub mod chat {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub enum ReasoningEffort {
        Xhigh,
        Medium,
        Low,
    }

    pub fn prefix() -> Vec<u32> {
        instruct().prefix()
    }
    pub fn system(m: &str) -> Vec<u32> {
        instruct().system(m)
    }
    pub fn user(m: &str) -> Vec<u32> {
        instruct().user(m)
    }
    pub fn first_user(m: &str) -> Vec<u32> {
        instruct().first_user(m)
    }
    pub fn open(system: Option<&str>, tools: &[String], effort: Option<ReasoningEffort>) -> Vec<u32> {
        let effort = effort.map(|e| match e {
            ReasoningEffort::Xhigh => chat_template::Effort::Xhigh,
            ReasoningEffort::Medium => chat_template::Effort::Medium,
            ReasoningEffort::Low => chat_template::Effort::Low,
        });
        instruct().open(system, tools, effort)
    }
    pub fn cue_thinking(think: bool) -> Vec<u32> {
        if think { instruct().cue() } else { instruct().cue_without_thinking() }
    }
    pub fn stop_tokens() -> Vec<u32> {
        instruct().seal()
    }

    pub enum Event {
        Delta(String),
        Interrupt(u32),
        Done(String),
    }

    pub struct Decoder {
        inner: Box<dyn chat_template::ChatDecoder>,
        pending: VecDeque<chat_template::ChatEvent>,
    }

    impl Decoder {
        pub fn new() -> Self {
            Self { inner: instruct().chat_decoder(), pending: VecDeque::new() }
        }
        pub fn feed(&mut self, tokens: &[u32]) -> Result<Event, String> {
            let events = self.inner.feed(tokens);
            self.pending.extend(events);
            Ok(match self.pending.pop_front().unwrap_or(chat_template::ChatEvent::Delta(String::new())) {
                chat_template::ChatEvent::Delta(s) => Event::Delta(s),
                chat_template::ChatEvent::Interrupt(id) => Event::Interrupt(id),
                chat_template::ChatEvent::Done(s) => Event::Done(s),
            })
        }
    }
}

pub mod reasoning {
    use super::*;

    pub enum Event {
        Start,
        Delta(String),
        Complete(String),
    }

    pub struct Decoder {
        inner: Box<dyn chat_template::ReasoningDecoder>,
        pending: VecDeque<chat_template::ReasoningEvent>,
    }

    impl Decoder {
        pub fn for_cue(cue: &[u32]) -> Self {
            Self { inner: instruct().reasoning_decoder_for_cue(cue), pending: VecDeque::new() }
        }
        pub fn starts_inside(&self) -> bool {
            self.inner.starts_inside()
        }
        pub fn feed(&mut self, tokens: &[u32]) -> Result<Event, String> {
            let events = self.inner.feed(tokens);
            self.pending.extend(events);
            Ok(match self.pending.pop_front().unwrap_or(chat_template::ReasoningEvent::Delta(String::new())) {
                chat_template::ReasoningEvent::Start => Event::Start,
                chat_template::ReasoningEvent::Delta(s) => Event::Delta(s),
                chat_template::ReasoningEvent::Complete(s) => Event::Complete(s),
            })
        }
    }
}

pub mod tools {
    use super::*;

    pub struct ToolCall {
        pub name: String,
        pub arguments_json: String,
    }

    pub fn assistant_calls(message: &str, calls: &[ToolCall], current: bool) -> Vec<u32> {
        let calls: Vec<(String, String)> = calls.iter().map(|c| (c.name.clone(), c.arguments_json.clone())).collect();
        instruct().assistant_calls(message, &calls, current)
    }
    pub fn answers(results: &[(String, String)]) -> Vec<u32> {
        instruct().answers(results)
    }

    pub enum Event {
        Start,
        Call(ToolCall),
    }

    pub struct Decoder {
        inner: Box<dyn chat_template::ToolDecoder>,
        pending: VecDeque<chat_template::ToolEvent>,
    }

    impl Decoder {
        pub fn new() -> Self {
            Self { inner: instruct().tool_decoder(), pending: VecDeque::new() }
        }
        pub fn feed(&mut self, tokens: &[u32]) -> Result<Event, String> {
            let events = self.inner.feed(tokens);
            self.pending.extend(events);
            Ok(match self.pending.pop_front().unwrap_or(chat_template::ToolEvent::None) {
                chat_template::ToolEvent::None | chat_template::ToolEvent::Start => Event::Start,
                chat_template::ToolEvent::Call(name, arguments_json) => Event::Call(ToolCall { name, arguments_json }),
            })
        }
    }
}
