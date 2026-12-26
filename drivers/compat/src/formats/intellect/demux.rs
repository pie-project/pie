//! The sampled tokens classified by the tags they stand between, which are
//! read by their ids: outside them the model reasons, a user element's
//! content is what it says, a tool element is a call.

use inferlet::demux::Event;
use inferlet::tokenizer::TextDecoder;
use serde_json::{Map, Value};

use super::{ARG, CONTENT, NAME, RETURN, TOOL, USER};
use crate::turn::Unnamed;

/// The tokens a turn is written with, each element's opening and closing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub user: [u32; 2],
    pub tool: [u32; 2],
    pub name: [u32; 2],
    pub content: [u32; 2],
    pub arg: [u32; 2],
    pub end: u32,
}

impl Marks {
    /// Found by their literals through `id`, refused by the one it lacks.
    pub fn find(id: impl Fn(&str) -> Result<u32, String>) -> Result<Self, String> {
        let both = |[open, close]: [&str; 2]| Ok::<_, String>([id(open)?, id(close)?]);
        Ok(Self {
            user: both(USER)?,
            tool: both(TOOL)?,
            name: both(NAME)?,
            content: both(CONTENT)?,
            arg: both(ARG)?,
            end: id(RETURN)?,
        })
    }
}

/// The element the next token stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum In {
    Reasoning,
    User,
    /// A user element's content.
    Said,
    Tool,
    Arg,
}

pub struct Demux {
    marks: Marks,
    /// What each token stands for.
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
    at: In,
    /// Reasoning went out that no element has ended.
    reasoned: bool,
    /// The text of the call's field being written.
    field: String,
    name: String,
    key: String,
    arguments: Map<String, Value>,
    /// A raw prompt's continuation: every token is text.
    verbatim: bool,
    reasoning: String,
}

impl Demux {
    pub fn new(marks: Marks, bytes: fn(u32) -> Vec<u8>, verbatim: bool) -> Self {
        Self {
            marks,
            bytes,
            decoder: TextDecoder::new(),
            at: In::Reasoning,
            reasoned: false,
            field: String::new(),
            name: String::new(),
            key: String::new(),
            arguments: Map::new(),
            verbatim,
            reasoning: String::new(),
        }
    }

    /// `text` of the element the token before it stood in.
    fn text(&mut self, text: String, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match self.at {
            _ if self.verbatim => events.push(Event::Text(text)),
            In::Reasoning => {
                self.reasoned = true;
                self.reasoning.push_str(&text);
                events.push(Event::Reasoning(text));
            }
            In::Said => events.push(Event::Text(text)),
            In::User => {}
            In::Tool | In::Arg => self.field.push_str(&text),
        }
    }

    /// Past the tag `token`, if it is one.
    fn tag(&mut self, token: u32, events: &mut Vec<Event>) -> bool {
        let m = self.marks;
        let tags = [m.user, m.tool, m.name, m.content, m.arg];
        if self.verbatim || !tags.iter().flatten().any(|&tag| tag == token) {
            return false;
        }
        let rest = self.decoder.finish();
        self.decoder.reset();
        self.text(rest, events);
        let field = std::mem::take(&mut self.field);
        self.at = match (self.at, token) {
            (In::Reasoning, t) if t == m.user[0] || t == m.tool[0] => {
                if std::mem::take(&mut self.reasoned) {
                    events.push(Event::ReasoningEnd);
                }
                if t == m.user[0] { In::User } else { In::Tool }
            }
            (In::User, t) if t == m.content[0] => In::Said,
            (In::Said, t) if t == m.content[1] => In::User,
            (In::User | In::Said, t) if t == m.user[1] => In::Reasoning,
            (In::Tool, t) if t == m.name[1] => {
                self.name = field;
                In::Tool
            }
            (In::Tool, t) if t == m.arg[0] => In::Arg,
            (In::Arg, t) if t == m.name[1] => {
                self.key = field;
                In::Arg
            }
            (In::Arg, t) if t == m.content[1] => {
                let key = std::mem::take(&mut self.key);
                self.arguments.insert(key, Value::String(field));
                In::Arg
            }
            (In::Arg, t) if t == m.arg[1] => In::Tool,
            (In::Tool | In::Arg, t) if t == m.tool[1] => {
                let name = std::mem::take(&mut self.name);
                let arguments = Value::Object(std::mem::take(&mut self.arguments)).to_string();
                if !name.is_empty() {
                    events.push(Event::ToolCall { name, arguments });
                }
                In::Reasoning
            }
            (at, _) => at,
        };
        true
    }
}

impl Unnamed for Demux {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        let mut events = Vec::new();
        if !self.tag(token, &mut events) {
            let text = self.decoder.feed_bytes(&(self.bytes)(token));
            self.text(text, &mut events);
        }
        events
    }

    fn finish(&mut self, _stopped: bool) -> Vec<Event> {
        let mut events = Vec::new();
        let rest = self.decoder.finish();
        self.text(rest, &mut events);
        events
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKS: Marks = Marks {
        user: [1, 2],
        tool: [3, 4],
        name: [5, 6],
        content: [7, 8],
        arg: [9, 10],
        end: 11,
    };

    /// Every token past the marks a character.
    fn bytes(token: u32) -> Vec<u8> {
        vec![token as u8]
    }

    #[test]
    fn text_outside_the_tags_is_reasoning_and_a_call_s_values_are_as_written() {
        let mut turn = vec![u32::from(b'r')];
        turn.extend([1, 7, u32::from(b'h'), 8, 2]);
        turn.extend([3, 5, u32::from(b'f'), 6, 7]);
        for value in *b"1<" {
            turn.extend([9, 5, u32::from(value) + 1, 6, 7, u32::from(value), 8, 10]);
        }
        turn.extend([8, 4]);
        let mut demux = Demux::new(MARKS, bytes, false);
        let events: Vec<Event> = turn.iter().flat_map(|&t| demux.feed(t)).collect();
        assert_eq!(
            events,
            [
                Event::Reasoning("r".into()),
                Event::ReasoningEnd,
                Event::Text("h".into()),
                Event::ToolCall {
                    name: "f".into(),
                    arguments: r#"{"2":"1","=":"<"}"#.into(),
                },
            ]
        );
    }
}
