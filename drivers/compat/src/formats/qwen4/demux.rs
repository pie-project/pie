//! The sampled tokens classified into what an API returns
//! ([`inferlet::demux`]), over Qwen 4's markers: `<think>` blocks and
//! `<tool_call>`s. Each call made is named here, by the response's short id.

use crate::{ToolCall, call_id};
pub use inferlet::demux::Text;
use inferlet::demux::{self, Protocol};

use crate::formats::chatml::python_literals;
use crate::formats::qwen4::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN, parse_call};

pub use crate::turn::Event;

pub struct Demux {
    inner: demux::Demux,
    /// The response's short id and the request's choice, which the
    /// tool-call ids name.
    short_id: String,
    choice: u32,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCall>,
    schemas: Vec<String>,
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
        tools: &[String],
    ) -> Self {
        let protocol = Protocol {
            think_open: vec![think.0],
            think_close: think.1,
            starts_inside: inside,
            call_open: TOOL_CALL_OPEN.into(),
            call_close: TOOL_CALL_CLOSE.into(),
            // A call's values are bare text, where a quote opens no string.
            quoted: false,
            parse: parse_call,
            hold: vec![TOOL_CALL_OPEN.into()],
        };
        Self {
            inner: demux::Demux::new(text, protocol, !tools.is_empty()),
            short_id,
            choice,
            reasoning_text: String::new(),
            tool_calls: Vec::new(),
            schemas: tools.to_vec(),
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
        self.reasoning_text.clone_from(&self.inner.reasoning_text);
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
                    let arguments = crate::tools::xml::typed(&name, &arguments, &self.schemas);
                    let call = ToolCall {
                        id: call_id(&self.short_id, self.choice, self.tool_calls.len()),
                        arguments: python_literals(&self.schemas, &name, &arguments)
                            .unwrap_or(arguments),
                        name,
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

    fn bytes(token: u32) -> Vec<u8> {
        let text = match token {
            2 => "</think>",
            3 => "hello",
            4 => "world",
            5 => "<tool_call>",
            6 => {
                "\n<function=f>\n<parameter=a>\n123\n</parameter>\n<parameter=b>\nTrue\n</parameter>\n</function>\n"
            }
            7 => "</tool_call>",
            _ => "",
        };
        text.as_bytes().to_vec()
    }

    #[test]
    fn a_call_is_named_by_the_short_id() {
        let mut d = Demux::new(
            || Text::new(bytes),
            (1, 2),
            true,
            "abc".into(),
            0,
            &["{}".into()],
        );
        let mut events: Vec<Event> = [3, 2, 4, 5, 6, 7].iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish());
        events.retain(|e| *e != Event::Text(String::new()));
        assert_eq!(
            events.last(),
            Some(&Event::ToolCall(ToolCall {
                id: "call_abc_0".into(),
                name: "f".into(),
                arguments: r#"{"a":123,"b":"True"}"#.into(),
            }))
        );
        assert_eq!(d.reasoning_text, "hello");
        assert_eq!(d.tool_calls.len(), 1);
    }

    #[test]
    fn xml_string_is_read_by_its_schema() {
        let tools = [r#"{"name":"f","parameters":{"properties":{"a":{"type":"string"},"b":{"type":"boolean"}}}}"#.to_string()];
        let mut d = Demux::new(|| Text::new(bytes), (1, 2), false, "x".into(), 0, &tools);
        for token in [5, 6, 7] {
            d.feed(token);
        }
        d.finish();
        assert_eq!(d.tool_calls[0].arguments, r#"{"a":"123","b":true}"#);
    }
}
