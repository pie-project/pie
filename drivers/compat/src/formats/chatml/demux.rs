//! The sampled tokens classified into what an API returns
//! ([`inferlet::demux`]), over ChatML's markers: `<think>` blocks and
//! `<tool_call>`s. Each call made is named here, by the response's short id.

use crate::{ToolCall, call_id};
pub use inferlet::demux::Text;
use inferlet::demux::{self, Protocol};

use crate::formats::chatml::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN, parse_call, parse_json_call};

pub use crate::turn::Event;

pub struct Demux {
    inner: demux::Demux,
    /// The response's short id and the request's choice, which the
    /// tool-call ids name.
    short_id: String,
    choice: u32,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCall>,
    xml: bool,
    schemas: Vec<String>,
}

impl Demux {
    /// `think` is the block's opening and closing tokens, `None` where the
    /// template knows none and every token is content or a call's;
    /// `inside` is whether the prompt's cue left a thinking block open;
    /// `tools` whether the request's tools can be called; `xml` whether
    /// calls are Qwen3-Coder's XML, not Hermes JSON.
    pub fn new(
        text: fn() -> Text,
        think: Option<(u32, u32)>,
        inside: bool,
        short_id: String,
        choice: u32,
        tools: bool,
        xml: bool,
    ) -> Self {
        // With no token to open a block, none is ever closed either.
        let (think_open, think_close) = think.map_or((Vec::new(), 0), |(o, c)| (vec![o], c));
        let protocol = Protocol {
            think_open,
            think_close,
            starts_inside: inside,
            call_open: TOOL_CALL_OPEN.into(),
            call_close: TOOL_CALL_CLOSE.into(),
            // An XML call's values are bare text, where a quote opens no
            // string; a Hermes call's are JSON.
            quoted: !xml,
            parse: if xml {
                |span| parse_call(span.trim())
            } else {
                parse_json_call
            },
            hold: vec![TOOL_CALL_OPEN.into()],
        };
        Self {
            inner: demux::Demux::new(text, protocol, tools),
            short_id,
            choice,
            reasoning_text: String::new(),
            tool_calls: Vec::new(),
            xml,
            schemas: Vec::new(),
        }
    }

    /// Interpret XML values by the schemas.
    pub fn schemas(&mut self, tools: &[String]) {
        self.schemas = tools.to_vec();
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
                    let arguments = if self.xml {
                        crate::tools::xml::typed_python(&name, &arguments, &self.schemas)
                    } else {
                        arguments
                    };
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

    fn bytes(token: u32) -> Vec<u8> {
        let text = match token {
            2 => "</think>",
            3 => "\nhello\n",
            4 => "\n\n world",
            5 => "<tool_call>",
            6 => "\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n",
            7 => "</tool_call>",
            _ => "",
        };
        text.as_bytes().to_vec()
    }

    #[test]
    fn a_call_is_named_by_the_short_id() {
        let mut d = Demux::new(
            || Text::new(bytes),
            Some((1, 2)),
            true,
            "abc".into(),
            0,
            true,
            true,
        );
        let mut events: Vec<Event> = [3, 2, 4, 5, 6, 7].iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish());
        events.retain(|e| *e != Event::Text(String::new()));
        assert_eq!(
            events.last(),
            Some(&Event::ToolCall(ToolCall {
                id: "call_abc_0".into(),
                name: "f".into(),
                arguments: r#"{"a":"x"}"#.into(),
            }))
        );
        assert_eq!(d.reasoning_text, "hello");
        assert_eq!(d.tool_calls.len(), 1);
    }

    #[test]
    fn a_calls_python_literals_are_read_only_where_stated() {
        const LITERAL: fn(u32) -> Vec<u8> = |token| match token {
            6 => b"\n<function=f>\n<parameter=a>\nTrue\n</parameter>\n</function>\n".to_vec(),
            token => bytes(token),
        };
        let tools = [
            r#"{"function":{"name":"f","parameters":{"properties":{"a":{"type":"boolean"}}}}}"#
                .to_string(),
        ];
        for (tools, arguments) in [(&tools[..], r#"{"a":true}"#), (&[], r#"{"a":"True"}"#)] {
            let mut d = Demux::new(
                || Text::new(LITERAL),
                None,
                false,
                "x".into(),
                0,
                true,
                true,
            );
            d.schemas(tools);
            for token in [5, 6, 7] {
                d.feed(token);
            }
            d.finish();
            assert_eq!(d.tool_calls[0].arguments, arguments);
        }
        let lfm = crate::formats::lfm::Variant {
            format: crate::formats::lfm::Format::Lfm3,
        };
        let read = lfm.calls(&String::from_utf8_lossy(&LITERAL(6)), &tools);
        assert_eq!(read, [("f".to_string(), r#"{"a":true}"#.to_string())]);
    }
}
