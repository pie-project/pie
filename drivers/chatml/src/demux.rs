//! The sampled tokens classified into what an API returns: a token inside
//! a thinking block is reasoning, a token inside a tool call is a call, and
//! everything else is content.
//!
//! Three decoders see the tokens, as the host's did: one for text, one for
//! `<think>` blocks and one for `<tool_call>`s. Each answers one event a
//! token, the ones a token made past its first waiting for the next, so a
//! stream reads as it read from the host. The start of a call is caught on
//! the content side, by holding back the `<tool_call>` marker so it never
//! streams out as content.

use std::collections::VecDeque;

use inferlet::holdback::HoldBack;
use inferlet::tokenizer::TextDecoder;
use inferlet_wire::{ToolCall, call_id};

use crate::template::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN, parse_call};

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

/// Tokens to text by the bytes `bytes` says each stands for: the model's
/// ([`Text::model`]), or a table's in a test.
pub struct Text {
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
}

impl Text {
    pub fn new(bytes: fn(u32) -> Vec<u8>) -> Self {
        Self {
            bytes,
            decoder: TextDecoder::new(),
        }
    }

    /// Over the model's tokenizer.
    pub fn model() -> Self {
        Self::new(|token| inferlet::model::token_bytes(&[token]).concat())
    }

    fn feed(&mut self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().flat_map(|&t| (self.bytes)(t)).collect();
        if bytes.is_empty() {
            return String::new();
        }
        self.decoder.feed_bytes(&bytes)
    }

    fn finish(&mut self) -> String {
        self.decoder.finish()
    }

    fn reset(&mut self) {
        self.decoder.reset();
    }
}

/// `<think>` blocks: inside one from the first token when the cue left one
/// open.
#[derive(Debug)]
enum Thought {
    Start,
    Delta(String),
    Complete,
}

struct Thinking {
    decoder: Text,
    open: u32,
    close: u32,
    inside: bool,
    pending: VecDeque<Thought>,
}

impl Thinking {
    fn feed(&mut self, token: u32) -> Thought {
        let mut events = Vec::new();
        let mut content: Vec<u32> = Vec::new();
        if self.inside {
            if token == self.close {
                self.decoder.finish();
                self.decoder.reset();
                self.inside = false;
                events.push(Thought::Complete);
            } else {
                content.push(token);
            }
        } else if token == self.open {
            self.inside = true;
            self.decoder.reset();
            events.push(Thought::Start);
        }
        let delta = self.decoder.feed(&content);
        if events.is_empty() || !delta.is_empty() {
            events.push(Thought::Delta(delta));
        }
        self.pending.extend(events);
        self.pending
            .pop_front()
            .unwrap_or(Thought::Delta(String::new()))
    }
}

/// `<tool_call>`s: a call reported once it is complete.
struct Calls {
    decoder: Text,
    accumulated: String,
    inside: bool,
    /// Complete calls not yet answered: one goes out a token.
    pending: VecDeque<Option<(String, String)>>,
}

impl Calls {
    fn feed(&mut self, token: u32) -> Option<(String, String)> {
        let text = self.decoder.feed(&[token]);
        self.accumulated.push_str(&text);
        loop {
            if self.inside {
                // An XML call's values are bare text, where a quote opens no string.
                let Some(at) = self.accumulated.find(TOOL_CALL_CLOSE) else {
                    break;
                };
                let call = self.accumulated[..at].trim().to_string();
                self.accumulated = self.accumulated[at + TOOL_CALL_CLOSE.len()..].to_string();
                self.inside = false;
                if let Some(parsed) = parse_call(&call) {
                    self.pending.push_back(Some(parsed));
                }
            } else {
                let Some(at) = self.accumulated.find(TOOL_CALL_OPEN) else {
                    break;
                };
                self.accumulated = self.accumulated[at + TOOL_CALL_OPEN.len()..].to_string();
                self.inside = true;
                self.pending.push_back(None);
            }
        }
        self.pending.pop_front().flatten()
    }
}

pub struct Demux {
    chat: Text,
    thinking: Thinking,
    calls: Calls,
    in_reasoning: bool,
    /// Drop whitespace at the start of a reasoning block: the template opens
    /// it with a newline.
    reasoning_strip_leading: bool,
    /// Whitespace at the end of the reasoning so far, held until more
    /// reasoning follows it.
    reasoning_held: String,
    in_tool_call: bool,
    tools_on: bool,
    verbatim: bool,
    content_filter: HoldBack,
    /// Drop whitespace at the start of the next content: the template puts
    /// a blank line after a thinking block or a tool call.
    strip_leading: bool,
    /// The response's short id and the request's choice, which the
    /// tool-call ids name.
    short_id: String,
    choice: u32,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Demux {
    /// `inside` is whether the prompt's cue left a thinking block open;
    /// `tools` whether the request's tools can be called.
    pub fn new(
        text: fn() -> Text,
        think: (u32, u32),
        inside: bool,
        short_id: String,
        choice: u32,
        tools: bool,
    ) -> Self {
        let markers = if tools {
            vec![TOOL_CALL_OPEN.to_string()]
        } else {
            Vec::new()
        };
        Self {
            chat: text(),
            thinking: Thinking {
                decoder: text(),
                open: think.0,
                close: think.1,
                inside,
                pending: VecDeque::new(),
            },
            calls: Calls {
                decoder: text(),
                accumulated: String::new(),
                inside: false,
                pending: VecDeque::new(),
            },
            in_reasoning: inside,
            reasoning_strip_leading: true,
            reasoning_held: String::new(),
            in_tool_call: false,
            tools_on: tools,
            verbatim: false,
            content_filter: HoldBack::new(markers),
            strip_leading: true,
            short_id,
            choice,
            reasoning_text: String::new(),
            tool_calls: Vec::new(),
        }
    }

    /// A raw prompt's continuation: every token is text.
    pub fn verbatim(&mut self) {
        self.verbatim = true;
    }

    /// Classify one token. Stop tokens must not be fed: the caller ends the
    /// turn on them and then calls [`Demux::finish`].
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let mut events = Vec::new();
        if self.verbatim {
            let delta = self.chat.feed(&[token]);
            if !delta.is_empty() {
                events.push(Event::Text(delta));
            }
            return events;
        }

        match self.thinking.feed(token) {
            Thought::Start => {
                self.in_reasoning = true;
                self.reasoning_strip_leading = true;
                self.reasoning_held.clear();
                return events;
            }
            Thought::Complete => {
                self.in_reasoning = false;
                self.reasoning_held.clear();
                self.strip_leading = true;
                events.push(Event::ReasoningEnd);
                return events;
            }
            Thought::Delta(delta) if self.in_reasoning => {
                let delta = if self.reasoning_strip_leading {
                    delta.trim_start().to_string()
                } else {
                    delta
                };
                let body = delta.trim_end();
                if body.is_empty() {
                    if !self.reasoning_strip_leading {
                        self.reasoning_held.push_str(&delta);
                    }
                    return events;
                }
                let tail = delta[body.len()..].to_string();
                let text = std::mem::take(&mut self.reasoning_held) + body;
                self.reasoning_held = tail;
                self.reasoning_strip_leading = false;
                self.reasoning_text.push_str(&text);
                events.push(Event::Reasoning(text));
                return events;
            }
            Thought::Delta(_) => {}
        }

        if self.tools_on
            && let Some((name, arguments)) = self.calls.feed(token)
        {
            self.in_tool_call = false;
            self.strip_leading = true;
            self.content_filter.flush();
            let call = ToolCall {
                id: call_id(&self.short_id, self.choice, self.tool_calls.len()),
                name,
                arguments,
            };
            self.tool_calls.push(call.clone());
            events.push(Event::ToolCall(call));
            return events;
        }

        let delta = self.chat.feed(&[token]);
        if self.in_tool_call {
            return events;
        }
        let released = self.content_filter.push(&delta);
        self.emit_text(&released.text, &mut events);
        if released.hit.is_some() {
            self.in_tool_call = true;
        }
        events
    }

    /// The stream ended: release held content.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if !self.in_tool_call {
            let rest = self.content_filter.flush();
            self.emit_text(&rest, &mut events);
        }
        events
    }

    fn emit_text(&mut self, text: &str, events: &mut Vec<Event>) {
        let text = if self.strip_leading {
            let trimmed = text.trim_start();
            if trimmed.is_empty() {
                return;
            }
            self.strip_leading = false;
            trimmed
        } else {
            text
        };
        events.push(Event::Text(text.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(token: u32) -> Vec<u8> {
        let text = match token {
            1 => "<think>",
            2 => "</think>",
            3 => "\nhello\n",
            4 => "\n\n world",
            5 => "<tool_call>",
            6 => "\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n",
            7 => "</tool_call>",
            8 => " <tool",
            _ => "",
        };
        text.as_bytes().to_vec()
    }

    fn demux(tools: bool) -> Demux {
        Demux::new(|| Text::new(bytes), (1, 2), true, "abc".into(), 0, tools)
    }

    /// The events, empty text dropped as the output drops it (the demux
    /// answers it where the host's decoders did).
    fn run(d: &mut Demux, tokens: &[u32]) -> Vec<Event> {
        let mut events: Vec<Event> = tokens.iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish());
        events.retain(|e| *e != Event::Text(String::new()));
        events
    }

    #[test]
    fn reasoning_then_content_then_a_call() {
        let mut d = demux(true);
        let events = run(&mut d, &[3, 2, 4, 5, 6, 7]);
        assert_eq!(
            events,
            vec![
                Event::Reasoning("hello".into()),
                Event::ReasoningEnd,
                Event::Text("world".into()),
                Event::ToolCall(ToolCall {
                    id: "call_abc_0".into(),
                    name: "f".into(),
                    arguments: r#"{"a":"x"}"#.into(),
                }),
            ]
        );
        assert_eq!(d.reasoning_text, "hello");
        assert_eq!(d.tool_calls.len(), 1);
    }

    #[test]
    fn markup_is_content_where_no_tool_can_be_called() {
        let mut d = demux(false);
        let events = run(&mut d, &[2, 8, 4]);
        assert_eq!(
            events,
            vec![
                Event::ReasoningEnd,
                Event::Text("<tool".into()),
                Event::Text("\n\n world".into()),
            ]
        );
    }

    #[test]
    fn a_held_marker_that_never_completes_is_content_at_the_end() {
        let mut d = demux(true);
        let events = run(&mut d, &[2, 8]);
        assert_eq!(
            events,
            vec![Event::ReasoningEnd, Event::Text("<tool".into())]
        );
    }
}
