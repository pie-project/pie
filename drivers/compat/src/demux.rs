//! An answer read a token at a time: what its tokens read as ([`Event`]),
//! the reader a family's demux is to the generation loop ([`Read`]), and the
//! naming of each tool call the response's way ([`Named`]), over
//! [`inferlet::demux`] or a family's own reader ([`Unnamed`]).

use inferlet::demux::Demux;
use inferlet::guide::Guide;

use crate::{ChatRequest, Finish, Host, ResponseFormat, ToolCall, call_id};

/// What an answer's tokens read as.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A chunk of the model's reasoning.
    Reasoning(String),
    /// The reasoning block closed.
    ReasoningEnd,
    /// A chunk of content.
    Text(String),
    /// A complete tool call.
    ToolCall(ToolCall),
}

/// An answer read a token at a time.
pub trait Read {
    /// What `token` makes of the answer.
    fn feed(&mut self, token: u32) -> Vec<Event>;
    /// The answer ended, `cut` short by a stop sequence or not, its turn
    /// ended as `finish` says: what it held, which goes out where it was not
    /// cut.
    fn finish(&mut self, cut: bool, finish: Option<Finish>) -> Vec<Event>;
    /// What it read as reasoning.
    fn reasoning(&mut self) -> String;
    /// The answer's calls, `sent` the ones that went out: those, where a
    /// reader keeps none of its own.
    fn tool_calls(&mut self, sent: Vec<ToolCall>) -> Vec<ToolCall> {
        sent
    }
}

/// Whether an answer reasons before it answers: the cue opened a thinking
/// block (`opened`), or the model opens its own whatever a request asks
/// (`always`). A raw prompt's marks are its text.
#[must_use]
pub fn reasons_first(req: &ChatRequest, opened: bool, always: bool) -> bool {
    opened || (always && req.raw_prompt.is_none() && req.prompt_tokens.is_none())
}

/// Whether `req`'s grammar holds an answer from its first token: a forced
/// call's, a JSON `response_format`'s. A structural tag waits for its
/// triggers.
#[must_use]
pub fn held_whole(req: &ChatRequest) -> bool {
    req.forces_tool_call()
        || matches!(
            req.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
        )
}

/// `guide` as a choice holds it: a grammar that holds from the first token
/// ([`held_whole`]), over an answer that reasons first ([`reasons_first`]) in
/// a thinking block `close` ends, is held once the block closes (as vLLM
/// holds a guided answer past the reasoning). Any other holds from the first
/// token.
pub fn past_thinking(req: &ChatRequest, guide: Option<Guide>, close: Option<u32>) -> Option<Guide> {
    match close {
        Some(close) if held_whole(req) => guide.map(|guide| guide.past(close)),
        _ => guide,
    }
}

/// What reads an answer into [`inferlet::demux`]'s events, its calls not
/// yet named.
pub trait Unnamed {
    fn feed(&mut self, token: u32) -> Vec<inferlet::demux::Event>;
    /// The answer ended, the turn with it where `stopped` (a stop token):
    /// what was held.
    fn finish(&mut self, stopped: bool) -> Vec<inferlet::demux::Event>;
    /// What it read as reasoning.
    fn reasoning(&mut self) -> String;
}

impl Unnamed for Demux {
    fn feed(&mut self, token: u32) -> Vec<inferlet::demux::Event> {
        Demux::feed(self, token)
    }

    fn finish(&mut self, _stopped: bool) -> Vec<inferlet::demux::Event> {
        Demux::finish(self)
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning_text)
    }
}

/// The calls a reader's call stands for: its name and arguments as read,
/// unless a family writes them otherwise.
pub type Calls = fn(String, String) -> Vec<(String, String)>;

/// [`Calls`] that hold what they read by (the request's tools).
pub type Held = Box<dyn Fn(String, String) -> Vec<(String, String)>>;

/// An [`Unnamed`] reading, each call named as the response's, the calls it
/// reads as `calls` writes them.
pub struct Named<D = Demux, F = Calls> {
    pub demux: D,
    short_id: String,
    choice: u32,
    named: usize,
    calls: F,
}

impl<D: Unnamed> Named<D> {
    /// `demux`'s calls as read, named for `host`'s response and `req`'s
    /// choice.
    pub fn new(demux: D, host: &Host, req: &ChatRequest) -> Self {
        Named::calls(demux, host, req, |name, arguments| vec![(name, arguments)])
    }
}

impl<D: Unnamed, F: Fn(String, String) -> Vec<(String, String)>> Named<D, F> {
    /// As [`Named::new`], each call read as the calls `calls` writes of its
    /// name and arguments: its arguments typed by the request's schemas, or
    /// several calls a span holds.
    pub fn calls(demux: D, host: &Host, req: &ChatRequest, calls: F) -> Self {
        Self {
            demux,
            short_id: host.short_id.clone(),
            choice: req.choice,
            named: 0,
            calls,
        }
    }

    fn read(&mut self, events: Vec<inferlet::demux::Event>) -> Vec<Event> {
        use inferlet::demux::Event as Read;
        let mut read = Vec::new();
        for event in events {
            match event {
                Read::Text(text) => read.push(Event::Text(text)),
                Read::Reasoning(text) => read.push(Event::Reasoning(text)),
                Read::ReasoningEnd => read.push(Event::ReasoningEnd),
                Read::ToolCall { name, arguments } => {
                    for (name, arguments) in (self.calls)(name, arguments) {
                        let id = call_id(&self.short_id, self.choice, self.named);
                        self.named += 1;
                        read.push(Event::ToolCall(ToolCall {
                            id,
                            name,
                            arguments,
                        }));
                    }
                }
            }
        }
        read
    }
}

impl<D: Unnamed, F: Fn(String, String) -> Vec<(String, String)>> Read for Named<D, F> {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        let events = self.demux.feed(token);
        self.read(events)
    }

    fn finish(&mut self, cut: bool, finish: Option<Finish>) -> Vec<Event> {
        if cut {
            return Vec::new();
        }
        let events = self.demux.finish(finish == Some(Finish::Stop));
        self.read(events)
    }

    fn reasoning(&mut self) -> String {
        self.demux.reasoning()
    }
}

#[cfg(test)]
mod tests {
    use inferlet::guide::Hold;

    use super::*;
    use crate::{Message, Role};

    /// Holds an answer to token 0.
    struct Zero;

    impl Hold for Zero {
        fn mask(&self) -> Vec<u32> {
            vec![1]
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            (token == 0).then_some(()).ok_or_else(|| "held".into())
        }

        fn ended(&self) -> bool {
            false
        }
    }

    /// A JSON answer of a model that opens its block itself is free until the
    /// block closes; a completion's is held from its first token.
    #[test]
    fn a_document_is_held_past_the_block_a_model_always_opens() {
        const CLOSE: u32 = 7;
        let guide = |req: &ChatRequest| {
            let close = reasons_first(req, false, true).then_some(CLOSE);
            past_thinking(req, Some(Guide::by(Zero)), close).unwrap()
        };
        let mut chat = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        chat.response_format = ResponseFormat::JsonObject;
        let mut held = guide(&chat);
        assert!(held.mask().is_empty());
        held.accept(5).unwrap();
        held.accept(CLOSE).unwrap();
        assert_eq!(held.mask(), [1]);
        assert!(held.accept(5).is_err());
        let mut raw = ChatRequest::new(Vec::new());
        raw.raw_prompt = Some("hi".into());
        raw.response_format = ResponseFormat::JsonObject;
        assert_eq!(guide(&raw).mask(), [1]);
    }
}
