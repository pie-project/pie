//! What a held answer must write next: the messages of a forced call, or the
//! one of a formatted text, marker by marker. A marker is a special token,
//! which no grammar's mask allows, so it is held by its id and a grammar
//! holds only what stands between two. Plain state: the driver masks by what
//! [`Framing::need`] says and tells it the token taken.

use serde_json::Value;

use crate::formats::inkling::{Cue, demux::Marks};

/// What may come next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Need {
    /// One of these tokens.
    Tokens(Vec<u32>),
    /// Text a grammar holds, up to the token that ends it.
    Text { what: Held, until: u32 },
    /// Nothing: the turn is whole.
    Nothing,
}

/// Which grammar holds a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// The response format's.
    Answer,
    /// A tool's name ([`names_grammar`]).
    Name,
    /// The call to the tool of this index ([`call_grammar`]).
    Call(usize),
}

/// A held answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Answer,
    /// Calls to the tools of these names: `one`, or at least one.
    Calls {
        names: Vec<String>,
        one: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    Open,
    /// The message's kind, of a text.
    Content,
    Text(Held),
    /// Past a call: another, or the turn's end.
    Between,
    Done,
}

#[derive(Clone, Debug)]
pub struct Framing {
    marks: Marks,
    kind: Kind,
    at: At,
}

impl Framing {
    /// `cue` is what the prompt ends on: an answer's text, for no call.
    pub fn new(marks: Marks, kind: Kind, cue: Cue) -> Self {
        let mut frame = Self {
            marks,
            kind,
            at: At::Open,
        };
        match cue {
            Cue::Nothing => {}
            Cue::Message => frame.at = frame.header(),
            Cue::Answer => frame.at = At::Text(Held::Answer),
        }
        frame
    }

    /// What follows the model's marker.
    fn header(&self) -> At {
        match self.kind {
            Kind::Answer => At::Content,
            Kind::Calls { .. } => At::Text(Held::Name),
        }
    }

    pub fn need(&self) -> Need {
        let m = self.marks;
        match self.at {
            At::Open => Need::Tokens(vec![m.model]),
            At::Content => Need::Tokens(vec![m.text]),
            At::Text(what) => Need::Text {
                what,
                until: if what == Held::Name { m.call } else { m.end },
            },
            At::Between => Need::Tokens(vec![m.model, m.end_sampling]),
            At::Done => Need::Nothing,
        }
    }

    /// Past one of the tokens [`Framing::need`] named: `text` is what was
    /// written ahead of the one that ends a text.
    pub fn take(&mut self, token: u32, text: &str) -> Result<(), String> {
        self.at = match (self.need(), self.at) {
            (Need::Tokens(allowed), _) if !allowed.contains(&token) => {
                return Err(format!("token {token} is none of {allowed:?}"));
            }
            (Need::Text { until, .. }, _) if until != token => {
                return Err(format!("token {token} does not end a text"));
            }
            (_, At::Open) => self.header(),
            (_, At::Content) => At::Text(Held::Answer),
            (_, At::Between) if token == self.marks.model => self.header(),
            (_, At::Text(Held::Name)) => {
                let Kind::Calls { names, .. } = &self.kind else {
                    return Err("an answer names no tool".into());
                };
                let tool = names.iter().position(|name| name == text);
                At::Text(Held::Call(
                    tool.ok_or_else(|| format!("no tool is named {text:?}"))?,
                ))
            }
            (_, At::Text(Held::Call(_))) if matches!(self.kind, Kind::Calls { one: false, .. }) => {
                At::Between
            }
            _ => At::Done,
        };
        Ok(())
    }
}

/// `name`'s text in an EBNF literal.
fn literal(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

/// A header's words: one of the tools' names.
pub fn names_grammar(names: &[String]) -> String {
    let names: Vec<String> = names
        .iter()
        .map(|name| format!("\"{}\"", literal(name)))
        .collect();
    format!("root ::= {}", names.join(" | "))
}

/// The body of a call to `name`.
pub fn call_grammar(name: &str) -> String {
    let name = literal(&Value::String(name.into()).to_string());
    format!(
        r#"root ::= "{{\"name\":{name},\"args\":" object "}}"
object ::= "{{" ws (pair ("," ws pair)*)? "}}"
pair ::= string ws ":" ws value ws
value ::= string | number | object | array | "true" | "false" | "null"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
array ::= "[" ws (value ws ("," ws value ws)*)? "]"
ws ::= [ \t\n\r]{{0,20}}"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::inkling::demux::tests::MARKS;

    #[test]
    fn a_held_answer_starts_where_the_prompt_leaves_it() {
        let text = Need::Text {
            what: Held::Answer,
            until: MARKS.end,
        };
        for (cue, ahead) in [
            (Cue::Nothing, &[MARKS.model, MARKS.text][..]),
            (Cue::Message, &[MARKS.text]),
            (Cue::Answer, &[]),
        ] {
            let mut frame = Framing::new(MARKS, Kind::Answer, cue);
            for &mark in ahead {
                assert_eq!(frame.need(), Need::Tokens(vec![mark]), "{cue:?}");
                frame.take(mark, "").unwrap();
            }
            assert_eq!(frame.need(), text, "{cue:?}");
            frame.take(MARKS.end, "{}").unwrap();
            assert_eq!(frame.need(), Need::Nothing, "{cue:?}");
        }
    }
}
