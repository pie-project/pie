//! The sampled tokens classified into what an API returns
//! ([`inferlet::demux`]), over DeepSeek's markers: a `<think>` block opened
//! by `<think>` and a newline, and calls between `<｜tool▁call▁begin｜>` and
//! `<｜tool▁call▁end｜>`. Each call made is named here, by the response's
//! short id.
//!
//! The content held back where tools can be called is `<tool_call>`, the
//! generic marker the host's demux held for every template: DeepSeek's own
//! call markup streams out as content, as it did.

use crate::{ToolCall, call_id};
pub use inferlet::demux::Text;
use inferlet::demux::{self, Protocol};

use crate::formats::deepseek::{TOOL_CALL_BEGIN, TOOL_CALL_END, parse_call};

const HOLD: &str = "<tool_call>";

pub use crate::turn::Event;

pub struct Demux {
    inner: demux::Demux,
    /// The response's short id and the request's choice, which the
    /// tool-call ids name.
    short_id: String,
    choice: u32,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Demux {
    /// `think` is the block's opening tokens and its closing one, none where
    /// the tokenizer has none: a block the model opens itself (R1 past a
    /// tool's result, whose cue writes none) opens on the first alone; `inside` whether the cue opened one; `tools`
    /// whether the request's tools can be called, and `calls` whether the
    /// model calls any (where it does not, no call is read, but the content
    /// is held back as the host's demux held it).
    pub fn new(
        text: fn() -> Text,
        think: Option<(Vec<u32>, u32)>,
        inside: bool,
        short_id: String,
        choice: u32,
        tools: bool,
        calls: bool,
    ) -> Self {
        // With no tokens to open a block, none is ever closed either.
        let think = think.unwrap_or_default();
        let protocol = Protocol {
            think_open: think.0.into_iter().take(1).collect(),
            think_close: think.1,
            starts_inside: inside,
            call_open: TOOL_CALL_BEGIN.into(),
            call_close: TOOL_CALL_END.into(),
            quoted: false,
            parse: if calls { parse_call } else { |_| None },
            hold: vec![HOLD.into()],
        };
        Self {
            inner: demux::Demux::new(text, protocol, tools),
            short_id,
            choice,
            reasoning_text: String::new(),
            tool_calls: Vec::new(),
        }
    }

    /// A raw prompt's continuation: every token is text.
    pub fn verbatim(&mut self) {
        self.inner.verbatim();
    }

    /// Classify one token. Stop tokens must not be fed.
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let events = self.inner.feed(token);
        self.name(events)
    }

    /// The stream ended: release held content.
    pub fn finish(&mut self) -> Vec<Event> {
        let events = self.inner.finish();
        self.name(events)
    }

    fn name(&mut self, events: Vec<demux::Event>) -> Vec<Event> {
        self.reasoning_text.clone_from(&self.inner.reasoning_text);
        events
            .into_iter()
            .map(|e| match e {
                demux::Event::Reasoning(s) => Event::Reasoning(s),
                demux::Event::ReasoningEnd => Event::ReasoningEnd,
                demux::Event::Text(s) => Event::Text(s),
                demux::Event::ToolCall { name, arguments } => {
                    let call = ToolCall {
                        id: call_id(&self.short_id, self.choice, self.tool_calls.len()),
                        name,
                        arguments,
                    };
                    self.tool_calls.push(call.clone());
                    Event::ToolCall(call)
                }
            })
            .collect()
    }
}

impl crate::turn::Read for Demux {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        Demux::feed(self, token)
    }

    /// What was held: read whether it goes out or not, so the calls and the
    /// reasoning are the whole answer's.
    fn finish(&mut self, _cut: bool, _finish: Option<crate::Finish>) -> Vec<Event> {
        Demux::finish(self)
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning_text)
    }

    fn tool_calls(&mut self, _sent: Vec<ToolCall>) -> Vec<ToolCall> {
        std::mem::take(&mut self.tool_calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the cue left no block open, the model's own `<think>` is no part
    /// of its answer.
    #[test]
    fn a_block_the_model_opens_itself_is_all_reasoning() {
        let text = || {
            Text::new(|token| match token {
                1 => b"<think>".to_vec(),
                2 => b"</think>".to_vec(),
                byte => vec![u8::try_from(byte).unwrap()],
            })
        };
        let open = vec![1, u32::from(b'\n')];
        let mut demux = Demux::new(text, Some((open, 2)), false, String::new(), 0, true, true);
        let bytes = |text: &'static str| text.bytes().map(u32::from);
        let answer = (std::iter::once(1).chain(bytes("\nhm\n")))
            .chain([2])
            .chain(bytes("\n\nYes"));
        let mut events: Vec<Event> = answer.flat_map(|token| demux.feed(token)).collect();
        events.extend(demux.finish());
        let content: String = (events.iter())
            .filter_map(|event| match event {
                Event::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!((&*demux.reasoning_text, &*content), ("hm", "Yes"));
    }
}
