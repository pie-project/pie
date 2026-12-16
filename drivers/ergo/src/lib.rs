//! The Ergo driver: Ergo chat over the OpenAI, Anthropic and Gemini APIs, in
//! its release's template ([`template`]).
//!
//! Its model is a [`Family`] to [`chat::serve`], which serves each request:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by [`inferlet::demux`].

pub mod prompt;
pub mod template;

use chat::serve::{Family, Named, Opened, past_thinking};

use inferlet::demux::{Demux, Protocol, Text};
use inferlet::grammar::{Grammar, Matcher};
use inferlet::guide::{Guide, Hold};
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::template::{self as form, STOPS};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// What the template says of the loaded model.
struct Model {
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The tokens that open and close a thinking block.
    think: (u32, u32),
    /// The tokens that open and close a call.
    call: (u32, u32),
}

impl Model {
    fn of(driver_args: &serde_json::Value) -> Result<Self, String> {
        Self::find(driver_args, inferlet::tokenizer::token_id)
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        driver_args: &serde_json::Value,
        id: impl Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the Ergo driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        form::check_args(driver_args)?;
        Ok(Self {
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            think: (id(form::THINK)?, id(form::THINK_END)?),
            call: (id(form::CALL)?, id(form::CALL_END)?),
        })
    }
}

/// Forced calls under way. The tokens around one are special, which no
/// grammar's mask allows: they are held by id, and a grammar holds the call.
struct Calls {
    calls: form::Calls,
    grammar: Grammar,
    /// What holds the call now being written.
    matcher: Option<Matcher>,
    /// The words of a mask.
    words: usize,
}

impl Calls {
    fn new(grammar: Grammar, calls: form::Calls) -> Self {
        let words = Matcher::new(&grammar, &[calls.close]).mask().len();
        Self {
            calls,
            grammar,
            matcher: None,
            words,
        }
    }
}

impl Hold for Calls {
    fn mask(&self) -> Vec<u32> {
        match &self.matcher {
            Some(matcher) => matcher.mask(),
            None => only(&self.calls.allowed(), self.words),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        if let Some(matcher) = &self.matcher {
            matcher
                .accept_tokens(&[token])
                .map_err(|e| format!("token {token} rejected: {e:?}"))?;
            if token != self.calls.close {
                return Ok(());
            }
        }
        self.calls.take(token)?;
        self.matcher = (self.calls.at == form::At::Inside)
            .then(|| Matcher::new(&self.grammar, &[self.calls.close]));
        Ok(())
    }

    fn ended(&self) -> bool {
        self.calls.at == form::At::Ended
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
    let forced = req.forces_tool_call();
    let formatted = req.response_format != ResponseFormat::Text;
    if forced && formatted {
        return Err(
            "a forced tool call and a response_format cannot both constrain one response".into(),
        );
    }
    if forced {
        let callable = req.callable_tools();
        if callable.is_empty() {
            return Err("tool_choice names a tool that is not in `tools`".into());
        }
        // A tool named is called once; `required` may call several times.
        let one = matches!(req.tool_choice, ToolChoice::Named(_));
        let source = form::tool_call_grammar(&callable)
            .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
        let grammar = Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}"))?;
        let calls = form::Calls::new(model.call, stops.to_vec(), one);
        return Ok(Some(Guide::by(Calls::new(grammar, calls))));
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
            // A grammar could end where the turn could: at a stop token
            // (the host's list named each stop twice, as its stops and its seal).
            let mut ends = stops.to_vec();
            ends.extend(stops);
            let tag = Trigger::new(structures, tag.triggers.clone(), ends);
            return Ok(Some(Guide::by(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    Ok(Some(Guide::whole(&grammar, stops)))
}

impl Family for Model {
    type Read = Named;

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
    ) -> Result<Opened<Named>, String> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, self).map_err(invalid)?;
        let prompt = prompt::build(req).map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let thinking = !raw && form::cue_opens(req);
        let guide = past_thinking(req, guide, thinking.then_some(self.think.1));
        let callable = !req.callable_tools().is_empty();
        let mut demux = demux(Text::model, self, thinking, callable);
        if raw {
            demux.verbatim();
        }
        let read = Named::new(demux, host, req);
        Ok(Opened {
            prompt,
            guide,
            read,
        })
    }
}

/// What reads the answer: a thinking block, and one block of calls that ends
/// the turn.
fn demux(text: fn() -> Text, model: &Model, thinking: bool, tools: bool) -> Demux {
    let protocol = Protocol {
        think_open: vec![model.think.0],
        think_close: model.think.1,
        starts_inside: thinking,
        call_open: String::new(),
        call_close: String::new(),
        quoted: false,
        parse: |_| None,
        hold: Vec::new(),
    };
    let mut demux = Demux::new(text, protocol, tools);
    demux.turn_calls(form::turn_calls());
    demux
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// An answer read: a block's tokens are 1 and 2, its text single bytes
    /// past 256.
    fn read(thinking: bool, answer: &[(u32, &str)]) -> chat::serve::Answer {
        let model = Model {
            stops: vec![3],
            think: (1, 2),
            call: (4, 5),
        };
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![
            json!({"function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}}}}})
            .to_string(),
        ];
        let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
        let demux = demux(text, &model, thinking, true);
        let mut tokens = Vec::new();
        for &(token, text) in answer {
            if token != 0 {
                tokens.push(token);
            }
            for byte in text.bytes() {
                tokens.push(256 + u32::from(byte));
            }
        }
        chat::serve::answer(&req, |host| Named::new(demux, host, &req), tokens, None)
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let calls = "On it.<ctrl3>{\"name\":\"f\",\"arguments\":{\"a\":\"<ctrl4>\"}}<ctrl4><ctrl3>{\"name\":\"f\",\"arguments\":{}}<ctrl4>";
        for out in [
            read(true, &[(0, "why"), (2, calls)]),
            read(false, &[(0, calls)]),
        ] {
            assert_eq!(out.content, "On it.");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"<ctrl4>"}"#), ("f", "{}")]);
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
        let out = read(true, &[(0, "why"), (2, "Hi.")]);
        assert_eq!(out.reasoning, "why");
        assert_eq!(out.content, "Hi.");
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        for lacks in [STOPS[0], form::THINK, form::CALL] {
            let Err(refused) = Model::find(&json!({}), |t| (t != lacks).then_some(7)) else {
                panic!("found");
            };
            assert!(refused.contains(lacks), "{refused}");
        }
        assert!(Model::find(&json!({}), |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
