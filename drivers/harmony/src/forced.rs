//! What holds an answer to a call, or to a JSON document. A harmony message
//! is framed by special tokens, which no grammar's mask allows (it would
//! have the model spell them in ordinary ones), so the frame is held by its
//! ids ([`Walk`]) and grammars hold what is text: the header's words, and
//! the message itself.
//!
//! The model may think first: one analysis message, free, and after it the
//! answer.

use inferlet::grammar::{Grammar, Matcher};
use inferlet::guide::Hold;
use inferlet_wire::ChatRequest;

use crate::demux::Marks;
use crate::template::{NAMESPACE, signatures};

/// The ids the frame is held by.
#[derive(Clone, Debug)]
pub struct Tokens {
    pub marks: Marks,
    /// The model's stop tokens.
    pub stops: Vec<u32>,
    /// What `assistant` and `json` encode to.
    pub assistant: Vec<u32>,
    pub json: Vec<u32>,
}

/// Where a held answer stands.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    /// A message's header opens on its channel; `thought` is past analysis.
    Open { thought: bool },
    /// The header's words so far.
    Header { thought: bool, text: String },
    /// These tokens, last first, then that place.
    Fixed(Vec<u32>, Box<Place>),
    /// Inside the analysis.
    Thinking,
    /// Inside the message held, by the grammar of that index.
    Body(usize),
    /// Past a stop token: nothing may follow.
    Ended,
}

/// What may come next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allowed {
    One(u32),
    /// What the header's grammar allows: the one with analysis in it, or
    /// the one without.
    Header {
        thought: bool,
    },
    /// Any but the tokens that would leave the analysis for another message.
    Thought,
    /// What the message's grammar allows.
    Body(usize),
    Nothing,
}

/// The way through an answer's messages.
#[derive(Clone, Debug)]
pub struct Walk {
    tokens: Tokens,
    /// The tools that may be called; none where the final message is held.
    names: Vec<String>,
    place: Place,
}

impl Walk {
    pub fn new(tokens: Tokens, names: Vec<String>) -> Self {
        Self {
            tokens,
            names,
            place: Place::Open { thought: false },
        }
    }

    /// The header's words: the analysis' where it is not past, and the
    /// answer's. A call's end at `<|constrain|>`.
    pub fn header(&self, thought: bool) -> String {
        let answer = if self.names.is_empty() {
            r#""final""#.to_string()
        } else {
            let names: Vec<String> = self
                .names
                .iter()
                .map(|name| serde_json::Value::String(name.clone()).to_string())
                .collect();
            format!(r#""commentary to={NAMESPACE}" ({}) " ""#, names.join(" | "))
        };
        if thought {
            format!("root ::= {answer}")
        } else {
            format!("root ::= \"analysis\" | {answer}")
        }
    }

    pub fn allowed(&self) -> Allowed {
        let marks = &self.tokens.marks;
        match &self.place {
            Place::Open { .. } => Allowed::One(marks.channel),
            Place::Header { text, .. } if text == "analysis" || text == "final" => {
                Allowed::One(marks.message)
            }
            Place::Header { thought, .. } => Allowed::Header { thought: *thought },
            Place::Fixed(rest, _) => rest.last().map_or(Allowed::Nothing, |&t| Allowed::One(t)),
            Place::Thinking => Allowed::Thought,
            Place::Body(at) => Allowed::Body(*at),
            Place::Ended => Allowed::Nothing,
        }
    }

    /// What the analysis may not hold: what would leave it for another
    /// message, or end the turn.
    fn leaves_thought(&self) -> Vec<u32> {
        let marks = &self.tokens.marks;
        let mut out = vec![marks.start, marks.channel, marks.message, marks.constrain];
        out.extend(&self.tokens.stops);
        out
    }

    /// Past `token`, which spells `text`.
    pub fn accept(&mut self, token: u32, text: &[u8]) -> Result<(), String> {
        let marks = self.tokens.marks;
        let refused = || format!("token {token} is not one a held answer may go on with");
        let place = std::mem::replace(&mut self.place, Place::Ended);
        self.place = match place {
            Place::Open { thought } if token == marks.channel => Place::Header {
                thought,
                text: String::new(),
            },
            Place::Header { text, .. } if token == marks.message => match text.as_str() {
                "analysis" => Place::Thinking,
                "final" => Place::Body(0),
                _ => return Err(refused()),
            },
            Place::Header { text, .. } if token == marks.constrain => {
                let name = text
                    .split_once(NAMESPACE)
                    .map(|(_, name)| name.trim_end())
                    .ok_or_else(refused)?;
                let at = self.names.iter().position(|n| n == name);
                let mut rest = vec![marks.message];
                rest.extend(self.tokens.json.iter().rev());
                Place::Fixed(rest, Box::new(Place::Body(at.ok_or_else(refused)?)))
            }
            Place::Header {
                thought,
                text: mut words,
            } => {
                words.push_str(std::str::from_utf8(text).map_err(|_| refused())?);
                Place::Header {
                    thought,
                    text: words,
                }
            }
            Place::Fixed(mut rest, then) if rest.last() == Some(&token) => {
                rest.pop();
                if rest.is_empty() {
                    *then
                } else {
                    Place::Fixed(rest, then)
                }
            }
            Place::Thinking if token == marks.end => {
                let mut rest: Vec<u32> = self.tokens.assistant.iter().rev().copied().collect();
                rest.push(marks.start);
                Place::Fixed(rest, Box::new(Place::Open { thought: true }))
            }
            Place::Thinking if !self.leaves_thought().contains(&token) => Place::Thinking,
            Place::Body(_) if self.tokens.stops.contains(&token) => Place::Ended,
            Place::Body(at) => Place::Body(at),
            _ => return Err(refused()),
        };
        Ok(())
    }

    /// A stop token ended the answer.
    pub fn ended(&self) -> bool {
        self.place == Place::Ended
    }
}

/// The schema a forced call's arguments keep, by tool.
pub fn callable(req: &ChatRequest) -> Result<Vec<(String, serde_json::Value)>, String> {
    let tools = req.callable_tools();
    if tools.is_empty() {
        return Err("tool_choice names a tool that is not in `tools`".into());
    }
    let tools = signatures(&tools);
    if tools.is_empty() {
        return Err("tool_choice forces a call, but no tool in `tools` has a name".into());
    }
    Ok(tools)
}

pub struct Forced {
    walk: Walk,
    /// The header's grammar with analysis in it, and without.
    headers: [Matcher; 2],
    bodies: Vec<Matcher>,
    /// A mask's width, in words.
    words: usize,
}

impl Forced {
    /// A call to one of `tools`, its arguments by its schema.
    pub fn call(tokens: Tokens, tools: &[(String, serde_json::Value)]) -> Result<Self, String> {
        let bodies = tools
            .iter()
            .map(|(name, schema)| {
                Grammar::from_json_schema(&schema.to_string())
                    .map(|g| Matcher::new(&g, &[tokens.marks.call]))
                    .map_err(|e| format!("the schema of `{name}`: {e:?}"))
            })
            .collect::<Result<_, _>>()?;
        let names = tools.iter().map(|(name, _)| name.clone()).collect();
        Self::new(Walk::new(tokens, names), bodies)
    }

    /// A final message that keeps `grammar`.
    pub fn answer(tokens: Tokens, grammar: &Grammar) -> Result<Self, String> {
        let body = Matcher::new(grammar, &tokens.stops);
        Self::new(Walk::new(tokens, Vec::new()), vec![body])
    }

    fn new(walk: Walk, bodies: Vec<Matcher>) -> Result<Self, String> {
        let constrain = walk.tokens.marks.constrain;
        let header = |thought| {
            Grammar::from_ebnf(&walk.header(thought))
                .map(|g| Matcher::new(&g, &[constrain]))
                .map_err(|e| format!("tool grammar: {e:?}"))
        };
        let headers = [header(false)?, header(true)?];
        Ok(Self {
            words: headers[0].mask().len(),
            walk,
            headers,
            bodies,
        })
    }
}

impl Hold for Forced {
    fn mask(&self) -> Vec<u32> {
        let mut none = vec![0u32; self.words];
        match self.walk.allowed() {
            Allowed::Header { thought } => self.headers[usize::from(thought)].mask(),
            Allowed::Body(at) => self.bodies[at].mask(),
            Allowed::One(id) => {
                none[id as usize / 32] |= 1 << (id % 32);
                none
            }
            Allowed::Thought => {
                let mut any = vec![u32::MAX; self.words];
                for id in self.walk.leaves_thought() {
                    any[id as usize / 32] &= !(1 << (id % 32));
                }
                any
            }
            Allowed::Nothing => none,
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        let held = match self.walk.allowed() {
            Allowed::Header { thought } => Some(&self.headers[usize::from(thought)]),
            Allowed::Body(at) => Some(&self.bodies[at]),
            _ => None,
        };
        if let Some(matcher) = held {
            matcher
                .accept_tokens(&[token])
                .map_err(|e| format!("token {token} rejected: {e:?}"))?;
        }
        let text = inferlet::model::token_bytes(&[token]).concat();
        self.walk.accept(token, &text)
    }

    /// A stop token ended the answer.
    fn ended(&self) -> bool {
        self.walk.ended()
    }
}

#[cfg(test)]
mod tests {
    use inferlet::guide::{Guide, check_cuts};

    use super::*;
    use crate::demux::tests::{MARKS, bytes, tokens};

    fn walk(names: &[&str]) -> Walk {
        let held = Tokens {
            marks: MARKS,
            stops: vec![MARKS.call, 7],
            assistant: tokens("assistant"),
            json: tokens("json"),
        };
        Walk::new(held, names.iter().map(|n| (*n).to_string()).collect())
    }

    /// Where `answer` leads; its first token that does not follow is an error.
    fn go(mut w: Walk, answer: &str, stop: Option<u32>) -> Result<Walk, String> {
        for t in tokens(answer).into_iter().chain(stop) {
            if let Allowed::One(only) = w.allowed()
                && only != t
            {
                return Err(format!("{t}, not {only}"));
            }
            let text = if t == 7 { Vec::new() } else { bytes(t) };
            w.accept(t, &text)?;
        }
        Ok(w)
    }

    const THOUGHT: &str = "<|channel|>analysis<|message|>why<|end|><|start|>assistant";
    const CALL: &str = "<|channel|>commentary to=functions.ab <|constrain|>json<|message|>";

    #[test]
    fn a_forced_call_is_a_call_with_or_without_a_thought_before_it() {
        for answer in [CALL.to_string(), format!("{THOUGHT}{CALL}")] {
            let w = go(walk(&["a", "ab"]), &answer, None).unwrap();
            assert_eq!(w.allowed(), Allowed::Body(1));
            let w = go(w, "{}", Some(MARKS.call)).unwrap();
            assert!(w.ended() && w.allowed() == Allowed::Nothing);
        }
    }

    #[test]
    fn a_held_answer_is_the_final_message() {
        let w = go(
            walk(&[]),
            &format!("{THOUGHT}<|channel|>final<|message|>"),
            None,
        )
        .unwrap();
        assert_eq!(w.allowed(), Allowed::Body(0));
        assert!(go(w, "1", Some(7)).unwrap().ended());
    }

    /// The answer's frame by itself, what it allows its mask.
    struct Frame(Walk);

    impl Hold for Frame {
        fn mask(&self) -> Vec<u32> {
            match self.0.allowed() {
                Allowed::One(id) => vec![0, id],
                Allowed::Header { thought } => vec![1, u32::from(thought)],
                Allowed::Thought => vec![2],
                Allowed::Body(at) => vec![3, u32::try_from(at).unwrap()],
                Allowed::Nothing => vec![4],
            }
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            let text = if token == 7 { Vec::new() } else { bytes(token) };
            self.0.accept(token, &text)
        }

        fn ended(&self) -> bool {
            self.0.ended()
        }
    }

    #[test]
    fn a_turn_cut_at_a_marker_or_within_a_message_goes_on_where_it_stood() {
        let call = [tokens(&format!("{THOUGHT}{CALL}{{}}")), vec![MARKS.call]].concat();
        check_cuts(|| Guide::by(Frame(walk(&["a", "ab"]))), &call);
        let answer = format!("{THOUGHT}<|channel|>final<|message|>1");
        let answer = [tokens(&answer), vec![7]].concat();
        check_cuts(|| Guide::by(Frame(walk(&[]))), &answer);
    }

    #[test]
    fn nothing_else_follows() {
        for (answer, stop) in [
            ("text", None),
            ("", Some(7)),
            // The turn may not end, nor another message open, in the thought.
            ("<|channel|>analysis<|message|>why", Some(7)),
            ("<|channel|>analysis<|message|>why<|channel|>", None),
            ("<|channel|>commentary to=functions.c <|constrain|>", None),
            ("<|channel|>commentary to=functions.a <|message|>", None),
        ] {
            assert!(go(walk(&["a"]), answer, stop).is_err(), "{answer}");
        }
    }

    #[test]
    fn the_headers_words_are_the_tools_names() {
        let w = walk(&["a", "b"]);
        assert_eq!(
            w.header(true),
            r#"root ::= "commentary to=functions." ("a" | "b") " ""#
        );
        assert_eq!(walk(&[]).header(false), r#"root ::= "analysis" | "final""#);
    }
}
