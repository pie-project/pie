//! The chat templates of four releases whose calls are elements that name a
//! tool around elements that name its arguments ([`calls`]). Each
//! writes its turns its own way, in a module of its own; a route's
//! `args` say which is its ([`Format`]).

use crate::tools::schema;
pub use crate::tools::xml as calls;
pub mod dots;
pub mod ernie;
pub mod gigachat;
pub mod marked;
pub mod minicpm;
pub mod typescript;

use crate::args::Args;
use crate::{ChatRequest, Message, Role, Thinking};
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::{Pieces, Span};
use serde_json::Value;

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

/// What a model's `format` names.
const FORMATS: &[(&str, Format)] = &[
    ("dots", Format::Dots),
    ("ernie", Format::Ernie),
    ("gigachat", Format::GigaChat),
    ("minicpm", Format::MiniCpm),
];

impl Format {
    /// The form the model's `format` names; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let args = Args::of("invoke", model, args)?;
        let format = args.format(FORMATS)?;
        args.finish()?;
        Ok(format)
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

    /// The conversation and the cue, `spans` each message's pictures and
    /// `sounds` its clips.
    pub fn write(
        self,
        req: &ChatRequest,
        spans: &[Vec<Span>],
        sounds: &[Vec<Span>],
    ) -> Result<Pieces, String> {
        let media = |m: &Message| !m.images.is_empty() || !m.clips.is_empty();
        if self != Self::Dots && req.messages.iter().any(media) {
            return Err("this model takes no pictures and no clips".into());
        }
        match self {
            Self::Dots => dots::write(req, spans, sounds),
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
            parse: std::rc::Rc::new(parse),
        }
    }

    /// A call's arguments: GigaChat's say what they are, the others' are
    /// read by the tool's schema.
    pub fn typed(self, name: &str, arguments: String, tools: &[String]) -> String {
        match self {
            Self::GigaChat => arguments,
            _ => schema::typed(name, &arguments, tools),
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
