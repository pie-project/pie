//! The sampled tokens classified into what an API returns
//! ([`inferlet::demux`]), over Gemma 4's markers: a channel between
//! `<|channel>` and `<channel|>`, named `thought` on its first line, and
//! calls between `<|tool_call>` and `<tool_call|>`. Gemma 2 and 3 have
//! neither. Each call made is named here, by the response's short id.

use crate::{ToolCall, call_id};
pub use inferlet::demux::Text;
use inferlet::demux::{self, Protocol};

use crate::formats::gemma::notation::parse_call;
use crate::formats::gemma::{CALL_CLOSE, CALL_OPEN, THOUGHT};

pub use crate::turn::Event;

pub struct Demux {
    inner: demux::Demux,
    /// The channel's name as far as it has come, until it is past.
    label: Option<String>,
    /// The response's short id and the request's choice, which the
    /// tool-call ids name.
    short_id: String,
    choice: u32,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Demux {
    /// `channel` is the tokens that open and close one, where the model has
    /// any; `inside` whether the cue opened one, past its name; `tools`
    /// whether the request's tools can be called.
    pub fn new(
        text: fn() -> Text,
        channel: Option<(u32, u32)>,
        inside: bool,
        short_id: String,
        choice: u32,
        tools: bool,
    ) -> Self {
        let protocol = Protocol {
            think_open: channel.iter().map(|&(open, _)| open).collect(),
            think_close: channel.map_or(0, |(_, close)| close),
            starts_inside: inside,
            call_open: CALL_OPEN.into(),
            call_close: CALL_CLOSE.into(),
            // A string stands between `<|"|>`: a `"` opens none.
            quoted: false,
            parse: parse_call,
            hold: vec![CALL_OPEN.into()],
        };
        Self {
            inner: demux::Demux::new(text, protocol, tools && channel.is_some()),
            label: (!inside).then(String::new),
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
        let mut out = Vec::new();
        for event in events {
            match event {
                demux::Event::Reasoning(text) => {
                    let text = self.past_label(text);
                    if !text.is_empty() {
                        self.reasoning_text.push_str(&text);
                        out.push(Event::Reasoning(text));
                    }
                }
                demux::Event::ReasoningEnd => {
                    self.label = Some(String::new());
                    out.push(Event::ReasoningEnd);
                }
                demux::Event::Text(text) => out.push(Event::Text(text)),
                demux::Event::ToolCall { name, arguments } => {
                    let call = ToolCall {
                        id: call_id(&self.short_id, self.choice, self.tool_calls.len()),
                        name,
                        arguments,
                    };
                    self.tool_calls.push(call.clone());
                    out.push(Event::ToolCall(call));
                }
            }
        }
        out
    }

    /// `text` without the line that names the channel, held while it may
    /// yet be that line.
    fn past_label(&mut self, text: String) -> String {
        let Some(held) = &mut self.label else {
            return text;
        };
        held.push_str(&text);
        if THOUGHT.starts_with(held.as_str()) {
            return String::new();
        }
        let held = self.label.take().unwrap_or_default();
        match held.strip_prefix(THOUGHT) {
            Some(rest) if rest.starts_with('\n') => rest.trim_start().to_string(),
            _ => held,
        }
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

    const PIECES: [&str; 16] = [
        "<|channel>",
        "<channel|>",
        "thought",
        "\n",
        "Two and",
        " two.",
        "4",
        "<|tool_call>",
        "call:f{a:",
        "<|\"|>",
        "x, }\"",
        ",b:[1,true]}",
        "<tool_call|>",
        "tho",
        "ught\nSo",
        "ughts.",
    ];

    fn demux(inside: bool, tools: bool) -> Demux {
        let text = || Text::new(|t| PIECES[t as usize].as_bytes().to_vec());
        Demux::new(text, Some((0, 1)), inside, "id".into(), 0, tools)
    }

    fn run(d: &mut Demux, tokens: &[u32]) -> (String, String) {
        let mut events: Vec<Event> = tokens.iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish());
        let (mut reasoning, mut text) = (String::new(), String::new());
        for event in events {
            match event {
                Event::Reasoning(s) => reasoning.push_str(&s),
                Event::Text(s) => text.push_str(&s),
                _ => {}
            }
        }
        assert_eq!(reasoning, d.reasoning_text);
        (reasoning, text)
    }

    #[test]
    fn a_thought_is_reasoning_without_its_channel_s_name() {
        let want = ("Two and two.".to_string(), "4".to_string());
        assert_eq!(
            run(&mut demux(false, false), &[0, 2, 3, 4, 5, 3, 1, 6]),
            want
        );
        // The cue opened it, its name already written.
        assert_eq!(run(&mut demux(true, false), &[4, 5, 3, 1, 6]), want);
    }

    #[test]
    fn a_name_is_known_however_it_is_split() {
        assert_eq!(run(&mut demux(false, false), &[0, 13, 14, 1]).0, "So");
        assert_eq!(
            run(&mut demux(false, false), &[0, 13, 15, 1]).0,
            "thoughts."
        );
    }

    #[test]
    fn an_empty_thought_is_none() {
        let (reasoning, text) = run(&mut demux(false, false), &[0, 2, 3, 1, 6]);
        assert_eq!((reasoning.as_str(), text.as_str()), ("", "4"));
    }

    #[test]
    fn a_call_is_read_where_tools_can_be_called() {
        let call = [7, 8, 9, 10, 9, 11, 12];
        let mut d = demux(false, true);
        assert_eq!(run(&mut d, &call).1, "");
        assert_eq!(d.tool_calls[0].name, "f");
        assert_eq!(d.tool_calls[0].arguments, r#"{"a":"x, }\"","b":[1,true]}"#);
        let mut d = demux(false, false);
        assert!(run(&mut d, &call).1.starts_with(CALL_OPEN));
        assert!(d.tool_calls.is_empty());
    }

    #[test]
    fn a_stand_in_s_character_is_text() {
        let pieces = inferlet::stand_in::CHARS.map(String::from);
        let want: String = pieces.concat();
        let text = || Text::new(move |t| inferlet::stand_in::CHARS[t as usize].to_string().into());
        let mut d = Demux::new(text, Some((90, 91)), false, "id".into(), 0, true);
        assert_eq!(run(&mut d, &[0, 1, 2, 3]), (String::new(), want));
    }
}
