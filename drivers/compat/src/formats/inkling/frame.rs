//! What a held answer must write next: the messages of a forced call, or the
//! one of a formatted text, marker by marker. A marker is a special token,
//! which no grammar's mask allows, so it is held by its id and a grammar
//! holds only what stands between two. Plain state: the driver masks by what
//! [`Framing::need`] says and tells it the token taken.

use serde_json::Value;

use crate::formats::inkling::demux::Marks;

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
    /// `opened` is whether the prompt ends on the model's marker.
    pub fn new(marks: Marks, kind: Kind, opened: bool) -> Self {
        let mut frame = Self {
            marks,
            kind,
            at: At::Open,
        };
        if opened {
            frame.at = frame.header();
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
    use inferlet::guide::{Guide, Hold, check_cuts};

    use super::*;
    use crate::formats::inkling::demux::tests::MARKS as M;

    fn calls(one: bool, opened: bool) -> Framing {
        let names = vec!["f".into(), "g".into()];
        Framing::new(M, Kind::Calls { names, one }, opened)
    }

    #[test]
    fn a_forced_call_is_one_message_or_several() {
        for opened in [true, false] {
            let mut f = calls(false, opened);
            if !opened {
                assert_eq!(f.need(), Need::Tokens(vec![M.model]));
                f.take(M.model, "").unwrap();
            }
            for (name, at) in [("g", 1), ("f", 0)] {
                let what = Held::Name;
                assert_eq!(
                    f.need(),
                    Need::Text {
                        what,
                        until: M.call
                    }
                );
                assert!(f.clone().take(M.end, name).is_err());
                assert!(f.clone().take(M.call, "h").is_err());
                f.take(M.call, name).unwrap();
                let what = Held::Call(at);
                assert_eq!(f.need(), Need::Text { what, until: M.end });
                f.take(M.end, "{}").unwrap();
                assert_eq!(f.need(), Need::Tokens(vec![M.model, M.end_sampling]));
                if at == 1 {
                    f.take(M.model, "").unwrap();
                }
            }
            f.take(M.end_sampling, "").unwrap();
            assert_eq!(f.need(), Need::Nothing);
        }
        let mut f = calls(true, true);
        f.take(M.call, "f").unwrap();
        f.take(M.end, "{}").unwrap();
        assert_eq!(f.need(), Need::Nothing);
    }

    /// The frame by itself, the token 1 the name `g`, what it needs its mask.
    struct Frame(Framing, String);

    impl Hold for Frame {
        fn mask(&self) -> Vec<u32> {
            match self.0.need() {
                Need::Tokens(allowed) => allowed,
                Need::Text { what, until } => vec![
                    until,
                    match what {
                        Held::Answer => 0,
                        Held::Name => 1,
                        Held::Call(at) => 2 + u32::try_from(at).unwrap(),
                    },
                ],
                Need::Nothing => Vec::new(),
            }
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            if matches!(self.0.need(), Need::Text { until, .. } if until != token) {
                self.1.push(if token == 1 { 'g' } else { 'x' });
                return Ok(());
            }
            self.0.take(token, &std::mem::take(&mut self.1))
        }

        fn ended(&self) -> bool {
            self.0.need() == Need::Nothing
        }
    }

    #[test]
    fn a_turn_cut_at_a_marker_or_within_a_message_goes_on_where_it_stood() {
        let guide = |frame: Framing| Guide::by(Frame(frame, String::new()));
        let call = [1, M.call, 2, 2, M.end];
        check_cuts(|| guide(calls(true, true)), &call);
        let turn = [&call[..], &[M.model], &call, &[M.end_sampling]].concat();
        check_cuts(|| guide(calls(false, true)), &turn);
        check_cuts(
            || guide(Framing::new(M, Kind::Answer, false)),
            &[M.model, M.text, 2, 2, M.end],
        );
    }

    #[test]
    fn a_formatted_answer_is_one_text_message() {
        let mut f = Framing::new(M, Kind::Answer, false);
        assert!(f.take(M.text, "").is_err());
        f.take(M.model, "").unwrap();
        assert_eq!(f.need(), Need::Tokens(vec![M.text]));
        f.take(M.text, "").unwrap();
        let what = Held::Answer;
        assert_eq!(f.need(), Need::Text { what, until: M.end });
        f.take(M.end, "{}").unwrap();
        assert_eq!(f.need(), Need::Nothing);
    }
}
