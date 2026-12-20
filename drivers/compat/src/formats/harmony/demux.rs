//! The sampled tokens classified by the message they are in: analysis is
//! reasoning, a message to one of the request's tools is a call, and any
//! other message is content. A message's header (who, to whom, on which
//! channel) is never text.

pub use inferlet::demux::Event;
use inferlet::tokenizer::TextDecoder;

use crate::formats::harmony::NAMESPACE;

/// The tokens that frame messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub start: u32,
    pub channel: u32,
    pub message: u32,
    pub end: u32,
    pub constrain: u32,
    pub call: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Content,
    /// A call to the tool named, its arguments so far.
    Call {
        name: String,
        arguments: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    Header(Vec<u8>),
    Message(Kind),
}

pub struct Demux {
    bytes: fn(u32) -> Vec<u8>,
    marks: Marks,
    /// The request's tools can be called.
    tools: bool,
    /// The decoder of the message's text.
    text: TextDecoder,
    /// `None` is a raw prompt's continuation: every token is content.
    place: Option<Place>,
    pub reasoning_text: String,
}

impl Demux {
    /// The answer begins inside a header: the cue wrote `<|start|>assistant`.
    /// `bytes` are a token's.
    pub fn new(bytes: fn(u32) -> Vec<u8>, marks: Marks, tools: bool, raw: bool) -> Self {
        Self {
            bytes,
            marks,
            tools,
            text: TextDecoder::new(),
            place: (!raw).then(|| Place::Header(Vec::new())),
            reasoning_text: String::new(),
        }
    }

    /// Classify one token. A stop token that ends the turn is not fed.
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let marks = self.marks;
        let mut events = Vec::new();
        match &mut self.place {
            Some(Place::Header(header)) if token == marks.message => {
                let header = std::mem::take(header);
                let kind = self.kind(&String::from_utf8_lossy(&header));
                self.place = Some(Place::Message(kind));
            }
            Some(Place::Header(header)) if token != marks.start && token != marks.end => {
                header.extend((self.bytes)(token));
            }
            Some(_) if token == marks.start || token == marks.end || token == marks.channel => {
                self.close(&mut events);
                // After an end, text with no header of its own is content.
                self.place = Some(match token {
                    t if t == marks.end => Place::Message(Kind::Content),
                    t if t == marks.channel => Place::Header((self.bytes)(token)),
                    _ => Place::Header(Vec::new()),
                });
            }
            _ => {
                let text = self.text.feed_bytes(&(self.bytes)(token));
                self.write(text, &mut events);
            }
        }
        events
    }

    /// The generation ended, and its turn with it where `stopped` (a stop
    /// token): a call the turn ended on is made, one cut short is not.
    pub fn finish(&mut self, stopped: bool) -> Vec<Event> {
        let mut events = Vec::new();
        match &self.place {
            // An answer with no channel at all is still an answer.
            Some(Place::Header(header)) => {
                let text = String::from_utf8_lossy(header);
                if !text.is_empty() && !text.contains("<|channel|>") && !text.contains("to=") {
                    events.push(Event::Text(text.into_owned()));
                }
            }
            Some(Place::Message(Kind::Call { .. })) if !stopped => {}
            _ => self.close(&mut events),
        }
        events
    }

    /// What a message is, by its header.
    fn kind(&self, header: &str) -> Kind {
        let word = |text: &str| {
            let ends = |c: char| c.is_whitespace() || c == '<';
            text.split(ends).next().unwrap_or_default().to_string()
        };
        let called = header
            .split_once("to=")
            .map(|(_, to)| word(to))
            .and_then(|to| to.strip_prefix(NAMESPACE).map(str::to_string))
            .filter(|name| self.tools && !name.is_empty());
        if let Some(name) = called {
            return Kind::Call {
                name,
                arguments: String::new(),
            };
        }
        match header.split_once("<|channel|>") {
            Some((_, channel)) if word(channel) == "analysis" => Kind::Reasoning,
            _ => Kind::Content,
        }
    }

    fn write(&mut self, text: String, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match &mut self.place {
            Some(Place::Message(Kind::Call { arguments, .. })) => arguments.push_str(&text),
            Some(Place::Message(Kind::Reasoning)) => {
                self.reasoning_text.push_str(&text);
                events.push(Event::Reasoning(text));
            }
            _ => events.push(Event::Text(text)),
        }
    }

    /// The message ended.
    fn close(&mut self, events: &mut Vec<Event>) {
        let rest = self.text.finish();
        self.write(rest, events);
        match &self.place {
            Some(Place::Message(Kind::Reasoning)) => events.push(Event::ReasoningEnd),
            Some(Place::Message(Kind::Call { name, arguments })) => {
                let arguments = match arguments.trim() {
                    "" => "{}",
                    arguments => arguments,
                };
                events.push(Event::ToolCall {
                    name: name.clone(),
                    arguments: arguments.into(),
                });
            }
            _ => {}
        }
    }
}

impl crate::turn::Unnamed for Demux {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        Demux::feed(self, token)
    }

    fn finish(&mut self, stopped: bool) -> Vec<Event> {
        Demux::finish(self, stopped)
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning_text)
    }
}

#[cfg(any(test, feature = "testing"))]
pub mod tests {
    use super::*;

    pub const MARKS: Marks = Marks {
        start: 1,
        channel: 2,
        message: 3,
        end: 4,
        constrain: 5,
        call: 6,
    };
    const LITERALS: [&str; 6] = [
        "<|start|>",
        "<|channel|>",
        "<|message|>",
        "<|end|>",
        "<|constrain|>",
        "<|call|>",
    ];

    /// A marker's literal, and past 256 a byte.
    pub fn bytes(token: u32) -> Vec<u8> {
        match token {
            1..=6 => LITERALS[token as usize - 1].into(),
            _ => vec![u8::try_from(token - 256).unwrap()],
        }
    }

    /// `text` as those tokens.
    pub fn tokens(mut text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        while !text.is_empty() {
            if let Some(at) = LITERALS.iter().position(|l| text.starts_with(l)) {
                out.push(at as u32 + 1);
                text = &text[LITERALS[at].len()..];
            } else {
                let c = text.chars().next().unwrap();
                out.extend(c.to_string().bytes().map(|b| 256 + u32::from(b)));
                text = &text[c.len_utf8()..];
            }
        }
        out
    }

    #[cfg(test)]
    /// The events, each kind's chunks joined.
    fn read(answer: &str, tools: bool, raw: bool, stopped: bool) -> Vec<Event> {
        let mut d = Demux::new(bytes, MARKS, tools, raw);
        let mut events: Vec<Event> = tokens(answer).iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish(stopped));
        events.into_iter().fold(Vec::new(), |mut out, e| {
            match (out.last_mut(), e) {
                (Some(Event::Text(a)), Event::Text(b))
                | (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(&b),
                (_, e) => out.push(e),
            }
            out
        })
    }

    #[cfg(test)]
    fn call(arguments: &str) -> Event {
        Event::ToolCall {
            name: "f".into(),
            arguments: arguments.into(),
        }
    }

    #[cfg(test)]
    const THOUGHT: &str = "<|channel|>analysis<|message|>why é<|end|><|start|>assistant";

    #[test]
    fn analysis_is_reasoning_and_final_is_content() {
        let answer = format!("{THOUGHT}<|channel|>final<|message|>4 é");
        assert_eq!(
            read(&answer, true, false, true),
            [
                Event::Reasoning("why é".into()),
                Event::ReasoningEnd,
                Event::Text("4 é".into())
            ]
        );
    }

    #[test]
    fn a_call_is_read_wherever_its_header_names_the_tool() {
        for header in [
            "<|channel|>commentary to=functions.f <|constrain|>json<|message|>",
            " to=functions.f<|channel|>commentary json<|message|>",
            "<|channel|>analysis to=functions.f<|message|>",
        ] {
            let answer = format!("{THOUGHT}{header}{{\"a\": 1}}");
            let events = read(&answer, true, false, true);
            assert_eq!(events[2..], [call("{\"a\": 1}")], "{header}");
            // Cut short by the token limit, it is no call.
            assert_eq!(read(&answer, true, false, false).len(), 2, "{header}");
        }
        let two = "<|channel|>commentary<|message|>On it.<|end|><|start|>assistant to=functions.f\
                   <|channel|>commentary json<|message|><|start|>assistant<|channel|>final\
                   <|message|>done";
        assert_eq!(
            read(two, true, false, true),
            [
                Event::Text("On it.".into()),
                call("{}"),
                Event::Text("done".into())
            ]
        );
    }

    #[test]
    fn a_message_to_a_tool_the_request_has_not_is_content() {
        let answer = "<|channel|>commentary to=functions.f<|message|>x";
        assert_eq!(read(answer, false, false, true), [Event::Text("x".into())]);
    }

    #[test]
    fn text_with_no_channel_is_content() {
        assert_eq!(read("hi", true, false, false), [Event::Text("hi".into())]);
        // A header cut short is not.
        assert!(read("<|channel|>ana", true, false, false).is_empty());
        let raw = "a<|channel|>final<|message|>b";
        assert_eq!(read(raw, true, true, true), [Event::Text(raw.into())]);
    }
}
