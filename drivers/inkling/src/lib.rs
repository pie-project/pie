//! The Inkling driver: Inkling, Inkling-Small and Inkling 2 chat over the
//! OpenAI, Anthropic and Gemini APIs. Every part of a turn is a message of
//! its own, framed by special tokens ([`template`]); the deployment's
//! `driver_args` say which of two forms the release writes.
//!
//! Its model is a [`Family`] to [`chat::serve`], which serves each request:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by its [`demux`].

pub mod demux;
pub mod frame;
pub mod prompt;
pub use chat::formats::inkling as template;

use chat::serve::{Family, Named, Opened};

use inferlet::grammar::{Grammar, Matcher};
use inferlet::guide::{Guide, Hold};
use inferlet::tokenizer::token_id;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::demux::{Demux, Marks};
use crate::frame::{Framing, Held, Kind, Need};
use crate::template::{Format, STOPS};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// What the template says of the loaded model.
struct Model {
    format: Format,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The tokens its messages are framed with.
    marks: Marks,
}

impl Model {
    fn of(driver_args: &serde_json::Value) -> Result<Self, String> {
        Self::find(driver_args, token_id)
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        driver_args: &serde_json::Value,
        id: impl Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the Inkling driver serves models whose \
                     tokenizer frames messages with it"
                )
            })
        };
        Ok(Self {
            format: Format::of_args(driver_args)?,
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            marks: Marks::find(id)?,
        })
    }
}

/// A held answer's messages ([`frame`]), with the grammars they need.
struct Framed {
    frame: Framing,
    /// The format's alone, or the tools' names and then each one's call.
    grammars: Vec<Grammar>,
    /// What holds the text now being written, and its tokens so far.
    matcher: Option<Matcher>,
    written: Vec<u32>,
    /// The words of a mask.
    words: usize,
}

impl Framed {
    fn new(frame: Framing, grammars: Vec<Grammar>, stop: u32) -> Result<Self, String> {
        let first = grammars.first().ok_or("an answer is held to no grammar")?;
        let words = Matcher::new(first, &[stop]).mask().len();
        let mut framed = Self {
            frame,
            grammars,
            matcher: None,
            written: Vec::new(),
            words,
        };
        framed.hold();
        Ok(framed)
    }

    /// The matcher of the text that comes next, if one does.
    fn hold(&mut self) {
        self.written.clear();
        self.matcher = match self.frame.need() {
            Need::Text { what, until } => {
                let at = match what {
                    Held::Answer | Held::Name => 0,
                    Held::Call(tool) => 1 + tool,
                };
                Some(Matcher::new(&self.grammars[at], &[until]))
            }
            Need::Tokens(_) | Need::Nothing => None,
        };
    }
}

impl Hold for Framed {
    fn mask(&self) -> Vec<u32> {
        match (&self.matcher, self.frame.need()) {
            (Some(matcher), _) => matcher.mask(),
            (None, Need::Tokens(allowed)) => only(&allowed, self.words),
            (None, _) => Vec::new(),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        if let Some(matcher) = &self.matcher {
            matcher
                .accept_tokens(&[token])
                .map_err(|e| format!("token {token} rejected: {e:?}"))?;
            if !matches!(self.frame.need(), Need::Text { until, .. } if until == token) {
                self.written.push(token);
                return Ok(());
            }
        }
        let text = if self.written.is_empty() {
            String::new()
        } else {
            inferlet::model::decode(&self.written).map_err(|e| format!("{e:?}"))?
        };
        self.frame.take(token, &text)?;
        self.hold();
        Ok(())
    }

    fn ended(&self) -> bool {
        self.frame.need() == Need::Nothing
    }
}

/// A packed bitmask of `words` words that allows `ids` alone.
fn only(ids: &[u32], words: usize) -> Vec<u32> {
    let mut mask = vec![0; words];
    for &id in ids {
        mask[id as usize / 32] |= 1 << (id % 32);
    }
    mask
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.stops.as_slice();
    let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
    let framed = |kind, grammars| {
        let frame = Framing::new(model.marks, kind, model.format.cues());
        Framed::new(frame, grammars, model.marks.end).map(|framed| Some(Guide::by(framed)))
    };
    if req.forces_tool_call() {
        if req.response_format != ResponseFormat::Text {
            return Err(
                "a forced tool call and a response_format cannot both constrain one response"
                    .into(),
            );
        }
        let names: Vec<String> = req
            .callable_tools()
            .iter()
            .filter_map(|tool| {
                let tool: serde_json::Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"].as_str();
                name.or_else(|| tool["name"].as_str()).map(str::to_string)
            })
            .collect();
        if names.is_empty() {
            return Err("tool_choice forces a call to no tool in `tools`".into());
        }
        let grammars = std::iter::once(frame::names_grammar(&names))
            .chain(names.iter().map(|name| frame::call_grammar(name)))
            .map(|source| Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}")))
            .collect::<Result<_, _>>()?;
        // A tool named is called once; `required` may call several times.
        let one = matches!(req.tool_choice, ToolChoice::Named(_));
        return framed(Kind::Calls { names, one }, grammars);
    }
    let grammar = match &req.response_format {
        ResponseFormat::Text => return Ok(None),
        ResponseFormat::StructuralTag(tag) => {
            tag.validate()?;
            let structures = tag
                .structures
                .iter()
                .map(|s| trigger::Structure {
                    begin: s.begin.clone(),
                    schema: s.schema.clone(),
                    end: s.end.clone(),
                })
                .collect();
            // A grammar could end where a message or the turn could.
            let mut ends = stops.to_vec();
            ends.push(model.marks.end);
            let tag = Trigger::new(structures, tag.triggers.clone(), ends);
            return Ok(Some(Guide::by(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    if !raw {
        return framed(Kind::Answer, vec![grammar]);
    }
    Ok(Some(Guide::whole(&grammar, stops)))
}

impl Family for Model {
    type Read = Named<Demux>;

    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        Self::of(&envelope.driver_args)
    }

    fn stops(&self) -> &[u32] {
        &self.stops
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Demux>>, String> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, self).map_err(invalid)?;
        let prompt = prompt::build(req, self.format).map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let callable = !req.callable_tools().is_empty();
        let bytes = |token| inferlet::model::token_bytes(&[token]).concat();
        let demux = Demux::new(self.marks, bytes, callable, raw);
        Ok(Opened {
            prompt,
            guide,
            read: Named::new(demux, host, req),
        })
    }
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::tests::{MARKS, bytes, tokens};
    use inferlet::demux::Event;
    use inferlet_wire::{ChatStream, sse_content, sse_reasoning};
    use serde_json::json;

    /// The request a reply over an answer answers: one that can call `f`.
    fn request(streamed: bool) -> ChatRequest {
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![json!({"function": {"name": "f"}}).to_string()];
        req.stream = streamed;
        req
    }

    /// A reply over `answer`, whole: its content, reasoning and calls.
    fn reply(answer: &[u32]) -> chat::serve::Answer {
        let req = request(false);
        let read = |host: &Host| Named::new(Demux::new(MARKS, bytes, true, false), host, &req);
        chat::serve::answer(&req, read, answer.iter().copied(), None)
    }

    /// The frames a streamed reply over `answer` sends of its text.
    fn frames(answer: &[u32]) -> String {
        let req = request(true);
        let host = Host {
            short_id: "x".into(),
            created: 0,
            model: "m".into(),
            prefix_tokens: 0,
        };
        let mut stream = ChatStream::new(&ChatProtocol::OpenAiChat, &req, &host);
        let mut demux = Demux::new(MARKS, bytes, true, false);
        let mut frames = String::new();
        for &token in answer {
            for event in demux.feed(token) {
                frames.push_str(&format!(
                    "{:?}",
                    match event {
                        Event::Text(s) => sse_content(&mut stream, &s),
                        Event::Reasoning(s) => sse_reasoning(&mut stream, &s),
                        _ => Vec::new(),
                    }
                ));
            }
        }
        frames
    }

    #[test]
    fn the_models_own_opener_is_taken_and_never_shown() {
        let answer = tokens(&[
            (1, ""),
            (3, "why"),
            (5, ""),
            (1, ""),
            (2, "On it."),
            (5, ""),
            (1, "f"),
            (4, r#"{"name":"f","args":{"a":1}}"#),
            (5, ""),
        ]);
        // Inkling's prompt already holds the first token; Inkling 2's does not.
        for answer in [&answer[..], &answer[1..]] {
            let out = reply(answer);
            assert_eq!(out.content, "On it.");
            assert_eq!(out.reasoning, "why");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.id.as_str(), c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("call_x_0", "f", r#"{"a":1}"#)]);
            let frames = frames(answer);
            assert!(frames.contains("reasoning") && !frames.contains("mark_"));
        }
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "inkling"});
        for lacks in [STOPS[0], template::MODEL, template::CALL] {
            let Err(refused) = Model::find(&args, |t| (t != lacks).then_some(7)) else {
                panic!("found");
            };
            assert!(refused.contains(lacks), "{refused}");
        }
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }

    #[test]
    fn a_mask_of_tokens_allows_them_alone() {
        assert_eq!(only(&[1, 33, 34], 2), [2, 6]);
    }
}
