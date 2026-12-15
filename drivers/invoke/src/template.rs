//! The chat templates of four releases whose calls are elements that name a
//! tool around elements that name its arguments ([`crate::calls`]). Each
//! writes its turns its own way, in a module of its own; a model's
//! `driver_args` say which is its ([`Format`]).

use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Message, Role, Thinking};
use serde_json::{Map, Value};

use crate::{calls, dots, ernie, gigachat, marked, minicpm};

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// dots3.
    Dots,
    /// ERNIE 5.5.
    Ernie,
    /// GigaChat 4.
    GigaChat,
    /// MiniCPM5.
    MiniCpm,
}

const FORMATS: &str = "\"dots\", \"ernie\", \"gigachat\" or \"minicpm\"";

impl Format {
    /// The form `driver_args.format` states. It has no default: one
    /// release's template is wrong for another's model. A key this driver
    /// does not read, or a value it cannot, is refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let empty = Map::new();
        let args = match args {
            Value::Null => &empty,
            Value::Object(args) => args,
            other => {
                return Err(format!(
                    "the invoke driver's `driver_args` is a table, not {other}"
                ));
            }
        };
        if let Some(other) = args.keys().find(|key| *key != "format") {
            return Err(format!(
                "the invoke driver reads `format` from `driver_args`, not `{other}`"
            ));
        }
        let Some(format) = args.get("format") else {
            return Err(format!(
                "the invoke driver needs `driver_args.format`: {FORMATS}"
            ));
        };
        match format.as_str() {
            Some("dots") => Ok(Self::Dots),
            Some("ernie") => Ok(Self::Ernie),
            Some("gigachat") => Ok(Self::GigaChat),
            Some("minicpm") => Ok(Self::MiniCpm),
            _ => Err(format!("`driver_args.format` is {FORMATS}, not {format}")),
        }
    }

    /// The literals of the tokens that end the model's turn (each release's
    /// `generation_config.json`).
    pub fn stops(self) -> &'static [&'static str] {
        match self {
            Self::Dots => &["<|endofassistant|>", "<|endoftext|>"],
            Self::Ernie => &["<|ernie:im_end|>", "<|ERNIE_MASK|>"],
            Self::GigaChat => &["</s>"],
            Self::MiniCpm => &["<|im_end|>", "</s>"],
        }
    }

    /// The token the release's tokenizer puts ahead of a text.
    pub fn bos(self) -> Option<&'static str> {
        match self {
            Self::Dots => None,
            Self::Ernie => Some(ernie::BOS),
            Self::GigaChat => Some(gigachat::BOS),
            Self::MiniCpm => Some(minicpm::BOS),
        }
    }

    /// What opens and closes a thinking block.
    pub fn think(self) -> (&'static str, &'static str) {
        match self {
            Self::Ernie => ("<ernie:think>", "</ernie:think>"),
            _ => ("<think>", "</think>"),
        }
    }

    /// Whether the cue leaves the generation inside a thinking block.
    pub fn cue_opens(self, req: &ChatRequest) -> bool {
        let on = req.thinking != Thinking::Disabled;
        match self {
            // The model opens its own.
            Self::Dots => false,
            Self::Ernie | Self::MiniCpm => on,
            Self::GigaChat => on && gigachat::cues(req),
        }
    }

    /// The conversation and the cue.
    pub fn write(self, req: &ChatRequest) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("the invoke driver serves language models, which take no pictures".into());
        }
        match self {
            Self::Dots => dots::write(req),
            Self::Ernie => ernie::write(req),
            Self::GigaChat => gigachat::write(req),
            Self::MiniCpm => minicpm::write(req),
        }
    }

    /// How an answer's calls are read: the first of them ends its content.
    pub fn turn_calls(self) -> TurnCalls {
        fn dots(text: &str) -> Option<CallList> {
            calls::read(text, &dots::SHAPE)
        }
        fn ernie(text: &str) -> Option<CallList> {
            calls::read(text, &ernie::SHAPE)
        }
        fn gigachat(text: &str) -> Option<CallList> {
            calls::read(text, &gigachat::SHAPE)
        }
        // Its calls have no block around them: the first one's tag is the
        // marker.
        fn minicpm(text: &str) -> Option<CallList> {
            calls::read(&format!("{}{text}", minicpm::CALLS), &minicpm::SHAPE)
        }
        let (marker, parse): (_, fn(&str) -> Option<CallList>) = match self {
            Self::Dots => (dots::CALLS, dots),
            Self::Ernie => (ernie::CALLS, ernie),
            Self::GigaChat => (gigachat::CALLS, gigachat),
            Self::MiniCpm => (minicpm::CALLS, minicpm),
        };
        TurnCalls {
            opens: Opens::Marker(marker.into()),
            parse,
        }
    }

    /// A call's arguments: GigaChat's say what they are, the others' are
    /// read by the tool's schema.
    pub fn typed(self, name: &str, arguments: String, tools: &[String]) -> String {
        match self {
            Self::GigaChat => arguments,
            _ => calls::typed(name, &arguments, tools),
        }
    }

    /// What a forced call to one of `tools` is held to; `None` where none
    /// has a name.
    pub fn forced(self, tools: &[String], one: bool) -> Option<Forced> {
        let names = calls::names(tools)?;
        let grammar = match self {
            Self::Dots => dots::grammar(&names, one),
            Self::Ernie => ernie::grammar(&names, one),
            Self::GigaChat => gigachat::grammar(&names, one),
            Self::MiniCpm => return Some(Forced::Marked(marked::grammars(&names))),
        };
        Some(Forced::Text(format!("{grammar}{}", calls::RULES)))
    }
}

/// How forced calls are held.
pub enum Forced {
    /// By one grammar, all of a call being text.
    Text(String),
    /// By [`marked::Marked`], its tags being special tokens.
    Marked([String; 3]),
}

/// The system message a conversation starts with, and what follows it.
pub fn split_system(req: &ChatRequest) -> (Option<&str>, &[Message]) {
    match req.messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (Some(&first.content), rest),
        _ => (None, &req.messages),
    }
}

/// An assistant turn's reasoning and content, the reasoning read out of the
/// content where that spells it.
pub fn reasoned(m: &Message) -> (&str, &str) {
    let (Some((before, _)), Some((_, rest))) = (
        m.content.split_once("</think>"),
        m.content.rsplit_once("</think>"),
    ) else {
        return (&m.reasoning, &m.content);
    };
    if !m.reasoning.is_empty() {
        return (&m.reasoning, &m.content);
    }
    let before = before.trim_end_matches('\n');
    let reasoning = before
        .rsplit_once("<think>")
        .map_or(before, |(_, after)| after);
    (
        reasoning.trim_start_matches('\n'),
        rest.trim_start_matches('\n'),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferlet_wire::ToolCall;
    use serde_json::json;

    const ALL: [Format; 4] = [
        Format::Dots,
        Format::Ernie,
        Format::GigaChat,
        Format::MiniCpm,
    ];

    #[test]
    fn a_format_is_read_from_driver_args_and_refused_by_name() {
        let of = |args: Value| Format::of_args(&args);
        assert_eq!(of(json!({"format": "ernie"})), Ok(Format::Ernie));
        for none in [json!({}), Value::Null] {
            assert!(of(none).unwrap_err().contains("needs `driver_args.format`"));
        }
        assert!(of(json!({"format": "m2"})).unwrap_err().contains("\"m2\""));
        assert!(of(json!({"think": 1})).unwrap_err().contains("`think`"));
        assert!(of(json!([1])).unwrap_err().contains("table"));
    }

    fn call(id: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "f".into(),
            arguments: arguments.into(),
        }
    }

    /// What a past turn writes is read back as the calls it was written from.
    #[test]
    fn a_call_reads_back_as_it_was_written() {
        let tools = [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}, "n": {"type": "integer"}}}}})
            .to_string(),
        ];
        let arguments = r#"{"a":"02\n<1> & ","m":[1,{"x":"<b>"}],"n":3,"o":true}"#;
        for format in ALL {
            let mut m = Message::text(Role::Assistant, "Sure.");
            m.tool_calls = vec![call("", arguments), call("", "{}")];
            let req = ChatRequest::new(vec![Message::text(Role::User, "Go"), m]);
            let text = format.write(&req).unwrap().text();
            let turn = format.turn_calls();
            let Opens::Marker(marker) = turn.opens else {
                panic!("no marker");
            };
            let (_, calls) = text
                .split_once(&format!("{marker}\n"))
                .or_else(|| text.split_once(&marker))
                .unwrap();
            let calls: Vec<String> = (turn.parse)(calls)
                .unwrap()
                .into_iter()
                .map(|(name, arguments)| format.typed(&name, arguments, &tools))
                .collect();
            assert_eq!(calls, [arguments, "{}"], "{format:?}");
        }
    }

    #[test]
    fn what_a_template_cannot_hold_is_refused() {
        let mut picture = Message::text(Role::User, "what?");
        picture.images = vec![vec![0]];
        let mut listed = Message::text(Role::Assistant, "");
        listed.tool_calls.push(call("", "[1]"));
        for format in ALL {
            for (m, why) in [(&picture, "pictures"), (&listed, "`f`")] {
                let refused = format.write(&ChatRequest::new(vec![m.clone()]));
                assert!(refused.unwrap_err().contains(why), "{format:?}");
            }
        }
    }

    #[test]
    fn gigachats_results_answer_its_calls_one_by_one() {
        let result = |id: &str| {
            let mut m = Message::text(Role::Tool, id);
            m.tool_call_id = Some(id.into());
            m
        };
        let write = |calls: &[&str], results: &[&str]| {
            let mut m = Message::text(Role::Assistant, "");
            m.tool_calls = calls.iter().map(|id| call(id, "{}")).collect();
            let mut messages = vec![m];
            messages.extend(results.iter().map(|id| result(id)));
            let written = Format::GigaChat.write(&ChatRequest::new(messages));
            written.map(|p| p.text())
        };
        let text = write(&["a", "b"], &["b", "a"]).unwrap();
        assert!(text.contains(">a</function_response>\n<function_response name=\"f\">b<"));
        assert!(write(&["", ""], &["", ""]).is_ok());
        for (calls, results) in [
            (&["a", "b"][..], &["a"][..]),
            (&["a", "b"], &["a", "a"]),
            (&["a", "a"], &["a", "a"]),
            (&["a", ""], &["a", ""]),
            (&["a"], &["c"]),
            (&["a"], &["a", "b"]),
            (&[], &["a"]),
        ] {
            assert!(write(calls, results).is_err(), "{calls:?} {results:?}");
        }
    }
}
