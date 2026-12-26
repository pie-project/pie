//! The sampled tokens classified into what an API returns. A model's turn is
//! messages, `<|message_model|>{name}<|content_{kind}|>{body}<|end_message|>`,
//! and the kind says what a body is: reasoning, text, or a call. The markers
//! are read by their ids, never by their text, and none is ever part of an
//! event; nor is a header, whose words are a call's name.

use inferlet::demux::Event;
use inferlet::tokenizer::TextDecoder;

use crate::formats::inkling::{self as template, Cue, parse_call};

/// The tokens a turn is framed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    /// `<|message_model|>`
    pub model: u32,
    pub text: u32,
    pub thinking: u32,
    pub call: u32,
    /// `<|end_message|>`
    pub end: u32,
    /// `<|content_model_end_sampling|>`
    pub end_sampling: u32,
}

impl Marks {
    /// Found by their literals through `id`, refused by the one it lacks.
    pub fn find(id: impl Fn(&str) -> Result<u32, String>) -> Result<Self, String> {
        Ok(Self {
            model: id(template::MODEL)?,
            text: id(template::TEXT)?,
            thinking: id(template::THINKING)?,
            call: id(template::CALL)?,
            end: id(template::END)?,
            end_sampling: id(template::END_SAMPLING)?,
        })
    }
}

/// Where in a message the next token stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    /// Ahead of its kind, or between messages.
    Header,
    Thinking,
    Text,
    Call,
}

pub struct Demux {
    marks: Marks,
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
    at: At,
    /// The call being written.
    call: String,
    /// The request's tools can be called.
    tools: bool,
    /// A raw prompt's continuation: every token is text.
    verbatim: bool,
    /// All the reasoning so far.
    pub reasoning_text: String,
}

impl Demux {
    /// The turn `cue` opens, `bytes` saying what each token stands for.
    pub fn new(
        marks: Marks,
        bytes: fn(u32) -> Vec<u8>,
        cue: Cue,
        tools: bool,
        verbatim: bool,
    ) -> Self {
        Self {
            marks,
            bytes,
            decoder: TextDecoder::new(),
            at: if cue == Cue::Answer {
                At::Text
            } else {
                At::Header
            },
            call: String::new(),
            tools,
            verbatim,
            reasoning_text: String::new(),
        }
    }

    /// Classify one token. Stop tokens must not be fed.
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let mut events = Vec::new();
        if !self.verbatim {
            let m = self.marks;
            // A message may open where the last was left unended.
            let next = match token {
                t if t == m.model || t == m.end => Some(At::Header),
                t if t == m.thinking => Some(At::Thinking),
                t if t == m.text => Some(At::Text),
                t if t == m.call => Some(At::Call),
                _ => None,
            };
            if let Some(next) = next {
                self.close(&mut events);
                self.at = next;
                return events;
            }
        }
        let text = self.decoder.feed_bytes(&(self.bytes)(token));
        self.body(text, &mut events);
        events
    }

    /// The generation ended, its last message perhaps cut short.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        self.close(&mut events);
        self.at = At::Header;
        events
    }

    fn body(&mut self, text: String, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if self.verbatim {
            events.push(Event::Text(text));
            return;
        }
        match self.at {
            At::Header => {}
            At::Thinking => {
                self.reasoning_text.push_str(&text);
                events.push(Event::Reasoning(text));
            }
            At::Text => events.push(Event::Text(text)),
            At::Call => self.call.push_str(&text),
        }
    }

    /// The message's body ends here. A call no tool was offered for, or one
    /// that does not read as a call, is the text it is.
    fn close(&mut self, events: &mut Vec<Event>) {
        let rest = self.decoder.finish();
        self.decoder.reset();
        self.body(rest, events);
        match self.at {
            At::Thinking => events.push(Event::ReasoningEnd),
            At::Call => {
                let call = std::mem::take(&mut self.call);
                match parse_call(&call).filter(|_| self.tools) {
                    Some((name, arguments)) => events.push(Event::ToolCall { name, arguments }),
                    None if call.is_empty() => {}
                    None => events.push(Event::Text(call)),
                }
            }
            At::Header | At::Text => {}
        }
    }
}

impl crate::turn::Unnamed for Demux {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        Demux::feed(self, token)
    }

    fn finish(&mut self, _stopped: bool) -> Vec<Event> {
        Demux::finish(self)
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning_text)
    }
}

#[cfg(any(test, feature = "testing"))]
pub mod tests {
    use super::*;

    /// Text is single bytes past 256.
    pub const MARKS: Marks = Marks {
        model: 1,
        text: 2,
        thinking: 3,
        call: 4,
        end: 5,
        end_sampling: 6,
    };

    pub fn bytes(token: u32) -> Vec<u8> {
        match token.checked_sub(256) {
            Some(byte) => vec![u8::try_from(byte).unwrap()],
            None => format!("<|mark_{token}|>").into_bytes(),
        }
    }

    /// `(mark, text)`s as tokens, a mark of 0 being none.
    pub fn tokens(answer: &[(u32, &str)]) -> Vec<u32> {
        let mut out = Vec::new();
        for &(mark, text) in answer {
            out.extend((mark != 0).then_some(mark));
            out.extend(text.bytes().map(|b| 256 + u32::from(b)));
        }
        out
    }

    #[cfg(test)]
    fn read(tools: bool, answer: &[(u32, &str)]) -> Vec<Event> {
        let mut d = Demux::new(MARKS, bytes, Cue::Nothing, tools, false);
        let mut events: Vec<Event> = Vec::new();
        for event in tokens(answer)
            .into_iter()
            .flat_map(|t| d.feed(t))
            .collect::<Vec<_>>()
            .into_iter()
            .chain(d.finish())
        {
            match (events.last_mut(), event) {
                (Some(Event::Text(so_far)), Event::Text(more)) => so_far.push_str(&more),
                (Some(Event::Reasoning(so_far)), Event::Reasoning(more)) => so_far.push_str(&more),
                (_, event) => events.push(event),
            }
        }
        events
    }

    #[cfg(test)]
    fn call(name: &str, arguments: &str) -> Event {
        Event::ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    #[cfg(test)]
    const F: &str = r#"{"name":"f","args":{"a":"é"}}"#;
    #[cfg(test)]
    const G: &str = r#"{"name":"g","args":{}}"#;

    #[test]
    fn a_turn_reads_the_same_whoever_opens_its_first_message() {
        let turn = [
            (3, "why "),
            (5, ""),
            (1, ""),
            (2, " On it.\n"),
            (5, ""),
            (1, "f"),
            (4, F),
            (5, ""),
            (1, "g"),
            (4, G),
            (5, ""),
        ];
        let want = vec![
            Event::Reasoning("why ".into()),
            Event::ReasoningEnd,
            Event::Text(" On it.\n".into()),
            call("f", r#"{"a":"é"}"#),
            call("g", "{}"),
        ];
        assert_eq!(read(true, &turn), want);
        let opened: Vec<_> = [(1, "")].into_iter().chain(turn).collect();
        assert_eq!(read(true, &opened), want);
    }

    #[test]
    fn no_marker_or_header_is_ever_shown() {
        for cut in [
            vec![(1, "")],
            vec![(1, "get_wea")],
            vec![(1, ""), (2, "")],
            vec![(1, ""), (3, ""), (5, ""), (1, "")],
        ] {
            let shown: String = read(true, &cut)
                .into_iter()
                .filter_map(|e| match e {
                    Event::Text(s) | Event::Reasoning(s) => Some(s),
                    _ => None,
                })
                .collect();
            assert_eq!(shown, "", "{cut:?}");
        }
        // A message opened where the last was not ended.
        assert_eq!(
            read(true, &[(1, ""), (2, "a"), (1, "f"), (4, G)]),
            [Event::Text("a".into()), call("g", "{}")]
        );
    }

    #[test]
    fn a_call_none_may_make_is_text() {
        assert_eq!(
            read(false, &[(1, "g"), (4, G), (5, "")]),
            [Event::Text(G.into())]
        );
        assert_eq!(
            read(true, &[(1, "g"), (4, "{\"name\":"), (5, "")]),
            [Event::Text("{\"name\":".into())]
        );
    }

    #[test]
    fn an_answer_the_prompt_opened_is_text_and_a_call_may_follow_it() {
        let mut d = Demux::new(MARKS, bytes, Cue::Answer, true, false);
        let turn = tokens(&[(0, "a"), (5, ""), (1, "g"), (4, G), (5, "")]);
        let events: Vec<Event> = turn.into_iter().flat_map(|t| d.feed(t)).collect();
        assert_eq!(events, [Event::Text("a".into()), call("g", "{}")]);
    }

    #[test]
    fn a_raw_prompts_answer_is_text_throughout() {
        let mut d = Demux::new(MARKS, bytes, Cue::Nothing, false, true);
        let text: String = tokens(&[(1, "hi"), (5, "")])
            .into_iter()
            .flat_map(|t| d.feed(t))
            .map(|e| match e {
                Event::Text(s) => s,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(text, "<|mark_1|>hi<|mark_5|>");
    }
}
