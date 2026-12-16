//! The sampled tokens classified into what an API returns, by the XTML
//! element they stand in: `think` is reasoning, `response` content, and a
//! `call` in `tools` a call. The tags themselves are never content. Each
//! call made is named here, by the response's short id.

use inferlet::tokenizer::TextDecoder;
use inferlet_wire::{ToolCall, call_id};
use serde_json::Value;

use crate::template::{CLOSE, OPEN, SEP};

pub use chat::serve::Event;

/// The ids of the tokens a tag is written with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Controls {
    pub open: u32,
    pub close: u32,
    pub sep: u32,
}

/// A tag as far as it has come.
#[derive(Debug)]
struct Tag {
    closes: bool,
    text: String,
}

/// A call as far as it has come.
#[derive(Debug, Default)]
struct Call {
    name: String,
    /// Each argument's key, type and text.
    arguments: Vec<(String, String, String)>,
    /// Arguments written as one JSON document.
    json: Option<String>,
}

pub struct Demux {
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
    controls: Controls,
    tag: Option<Tag>,
    /// The elements open, outermost first.
    elements: Vec<String>,
    call: Call,
    /// The request's tools can be called.
    tools: bool,
    /// A `tools` element where no tool can be called: content, tags and all.
    spelled: bool,
    verbatim: bool,
    short_id: String,
    choice: u32,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Demux {
    /// `bytes` is what each token stands for; `thinks` whether the cue
    /// opened `think`, not `response`; `tools` whether the request's tools
    /// can be called.
    pub fn new(
        bytes: fn(u32) -> Vec<u8>,
        controls: Controls,
        thinks: bool,
        short_id: String,
        choice: u32,
        tools: bool,
    ) -> Self {
        let inside = if thinks { "think" } else { "response" };
        Self {
            bytes,
            decoder: TextDecoder::new(),
            controls,
            tag: None,
            elements: vec!["message".into(), inside.into()],
            call: Call::default(),
            tools,
            spelled: false,
            verbatim: false,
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

    /// Classify one token. Stop tokens must not be fed.
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let mut events = Vec::new();
        let Controls { open, close, sep } = self.controls;
        if self.verbatim {
            let text = self.decoder.feed_bytes(&(self.bytes)(token));
            push_text(text, &mut events);
        } else if token == open || token == close {
            self.flush(&mut events);
            self.tag = Some(Tag {
                closes: token == close,
                text: String::new(),
            });
        } else if token == sep && self.tag.is_some() {
            self.flush(&mut events);
            if let Some(tag) = self.tag.take() {
                self.tagged(&tag, &mut events);
            }
        } else {
            let text = self.decoder.feed_bytes(&(self.bytes)(token));
            self.place(&text, &mut events);
        }
        events
    }

    /// The stream ended: release held content. A tag or a call cut short
    /// is dropped.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if self.verbatim {
            push_text(self.decoder.finish(), &mut events);
        } else {
            self.flush(&mut events);
        }
        events
    }

    fn flush(&mut self, events: &mut Vec<Event>) {
        let rest = self.decoder.finish();
        self.place(&rest, events);
    }

    /// `text` where it stands.
    fn place(&mut self, text: &str, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if let Some(tag) = &mut self.tag {
            tag.text.push_str(text);
            return;
        }
        if self.spelled {
            push_text(text.to_string(), events);
            return;
        }
        match self.elements.last().map(String::as_str) {
            Some("think") => {
                self.reasoning_text.push_str(text);
                events.push(Event::Reasoning(text.to_string()));
            }
            Some("argument") => {
                if let Some((_, _, value)) = self.call.arguments.last_mut() {
                    value.push_str(text);
                }
            }
            Some("json") => self
                .call
                .json
                .get_or_insert_with(String::new)
                .push_str(text),
            // Nothing is written between calls, or between arguments.
            Some("tools" | "call") => {}
            _ => push_text(text.to_string(), events),
        }
    }

    /// One tag, complete.
    fn tagged(&mut self, tag: &Tag, events: &mut Vec<Event>) {
        let name = tag.text.split(' ').next().unwrap_or_default();
        if name == "tools" && !tag.closes && !self.tools {
            self.spelled = true;
        }
        if self.spelled {
            let mark = if tag.closes { CLOSE } else { OPEN };
            push_text(format!("{mark}{}{SEP}", tag.text), events);
            if name == "tools" && tag.closes {
                self.spelled = false;
            }
            return;
        }
        if !tag.closes {
            self.elements.push(name.to_string());
            match name {
                "call" => {
                    self.call = Call {
                        name: attribute(&tag.text, "tool").unwrap_or_default(),
                        ..Call::default()
                    };
                }
                "argument" => self.call.arguments.push((
                    attribute(&tag.text, "key").unwrap_or_default(),
                    attribute(&tag.text, "type").unwrap_or_default(),
                    String::new(),
                )),
                _ => {}
            }
            return;
        }
        let Some(at) = self.elements.iter().rposition(|open| open == name) else {
            return;
        };
        let thought = self.elements[at..].iter().any(|open| open == "think");
        self.elements.truncate(at);
        if thought {
            events.push(Event::ReasoningEnd);
        }
        let call = std::mem::take(&mut self.call);
        if name != "call" {
            self.call = call;
        } else if !call.name.is_empty() {
            let call = ToolCall {
                id: call_id(&self.short_id, self.choice, self.tool_calls.len()),
                arguments: call.json.unwrap_or_else(|| object(&call.arguments)),
                name: call.name,
            };
            self.tool_calls.push(call.clone());
            events.push(Event::ToolCall(call));
        }
    }
}

fn push_text(text: String, events: &mut Vec<Event>) {
    if !text.is_empty() {
        events.push(Event::Text(text));
    }
}

/// The value of ` key="…"` in a tag.
fn attribute(tag: &str, key: &str) -> Option<String> {
    let (_, rest) = tag.split_once(&format!(" {key}=\""))?;
    let (value, _) = rest.split_once('"')?;
    Some(value.replace("&quot;", "\"").replace("&amp;", "&"))
}

/// The arguments as a JSON object: a string's text quoted, any other
/// value's as it is, or quoted too where it is no JSON.
fn object(arguments: &[(String, String, String)]) -> String {
    let items: Vec<String> = arguments
        .iter()
        .map(|(key, kind, text)| {
            let key = Value::String(key.clone());
            if kind != "string" && serde_json::from_str::<Value>(text).is_ok() {
                format!("{key}:{}", text.trim())
            } else {
                format!("{key}:{}", Value::String(text.clone()))
            }
        })
        .collect();
    format!("{{{}}}", items.join(","))
}

impl chat::serve::Read for Demux {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        Demux::feed(self, token)
    }

    /// What was held: read whether it goes out or not, so the calls and the
    /// reasoning are the whole answer's.
    fn finish(&mut self, _cut: bool, _finish: Option<inferlet_wire::Finish>) -> Vec<Event> {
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

    const CONTROLS: Controls = Controls {
        open: 1,
        close: 2,
        sep: 3,
    };

    /// `text`'s bytes, each a token past the controls.
    fn tokens(text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let control = [OPEN, CLOSE, SEP].iter().position(|c| rest.starts_with(c));
            if let Some(at) = control {
                out.push(at as u32 + 1);
                rest = &rest[[OPEN, CLOSE, SEP][at].len()..];
            } else {
                let c = rest.chars().next().unwrap();
                out.extend(rest[..c.len_utf8()].bytes().map(|b| u32::from(b) + 10));
                rest = &rest[c.len_utf8()..];
            }
        }
        out
    }

    fn run(thinks: bool, tools: bool, text: &str) -> (Demux, String, usize) {
        let bytes = |t: u32| match t {
            1 => OPEN.into(),
            2 => CLOSE.into(),
            3 => SEP.into(),
            t => vec![(t - 10) as u8],
        };
        let mut d = Demux::new(bytes, CONTROLS, thinks, "id".into(), 0, tools);
        let mut events: Vec<Event> = tokens(text).iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish());
        let ends = events.iter().filter(|e| **e == Event::ReasoningEnd).count();
        let content = events
            .iter()
            .filter_map(|e| match e {
                Event::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        (d, content, ends)
    }

    #[test]
    fn each_element_goes_where_it_belongs() {
        let (d, content, ends) = run(
            true,
            true,
            "Hm, é.<|close|>think<|sep|><|open|>response<|sep|> Let me look.\n<|close|>response<|sep|>\
             <|open|>tools<|sep|>\
             <|open|>call tool=\"a&quot;b\" index=\"1\"<|sep|>\
             <|open|>argument key=\"city\" type=\"string\"<|sep|>3\" é<|close|>argument<|sep|>\
             <|open|>argument key=\"n\" type=\"number\"<|sep|>1e2<|close|>argument<|sep|>\
             <|open|>argument key=\"o\" type=\"object\"<|sep|>{\"k\": [1]}<|close|>argument<|sep|>\
             <|close|>call<|sep|>\
             <|open|>call tool=\"g\" index=\"2\"<|sep|>\
             <|open|>json type=\"object\"<|sep|>{\"x\": 1}<|close|>json<|sep|>\
             <|close|>call<|sep|>\
             <|close|>tools<|sep|><|close|>message<|sep|>",
        );
        assert_eq!(d.reasoning_text, "Hm, é.");
        assert_eq!(ends, 1);
        assert_eq!(content, " Let me look.\n");
        let calls: Vec<(&str, &str)> = d
            .tool_calls
            .iter()
            .map(|c| (c.name.as_str(), c.arguments.as_str()))
            .collect();
        assert_eq!(
            calls,
            [
                ("a\"b", r#"{"city":"3\" é","n":1e2,"o":{"k": [1]}}"#),
                ("g", r#"{"x": 1}"#),
            ]
        );
        assert_ne!(d.tool_calls[0].id, d.tool_calls[1].id);
    }

    #[test]
    fn with_thinking_off_the_answer_starts_at_once() {
        let (d, content, ends) = run(false, false, "4<|close|>response<|sep|><|close|>mess");
        assert_eq!((content.as_str(), ends), ("4", 0));
        assert!(d.reasoning_text.is_empty());
    }

    #[test]
    fn calls_are_content_where_no_tool_can_be_called() {
        let call = "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
                    <|close|>call<|sep|><|close|>tools<|sep|>";
        let text = format!("a<|close|>response<|sep|>{call}<|close|>message<|sep|>");
        let (d, content, _) = run(false, false, &text);
        assert!(d.tool_calls.is_empty());
        assert_eq!(content, format!("a{call}"));
    }

    #[test]
    fn a_call_cut_short_is_dropped() {
        let (d, content, _) = run(
            false,
            true,
            "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
             <|open|>argument key=\"a\" type=\"string\"<|sep|>Par",
        );
        assert!(d.tool_calls.is_empty() && content.is_empty());
    }

    #[test]
    fn a_stand_in_s_character_is_text() {
        let spelled: String = inferlet::stand_in::CHARS.iter().collect();
        let turn = format!(
            "<|close|>think<|sep|><|open|>response<|sep|>{spelled}<|close|>response<|sep|>"
        );
        let (d, content, _) = run(true, true, &turn);
        assert_eq!(content, spelled);
        assert!(d.tool_calls.is_empty());
    }
}
