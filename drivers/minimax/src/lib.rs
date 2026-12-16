//! The MiniMax driver: MiniMax-M2 to M3.1 chat over the OpenAI, Anthropic and
//! Gemini APIs. The releases' templates are three forms, and each tells its
//! model what it is; the deployment's `driver_args` say both
//! ([`template::Variant`]).
//!
//! Its model is a [`Family`] to [`chat::serve`], which serves each request:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by [`inferlet::demux`].

pub mod prompt;
pub use chat::formats::minimax as template;

use chat::serve::{Family, Held, Named, Opened, Unnamed, past_thinking};

use inferlet::demux::{Demux, Event, Protocol, Text};
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::template::{self as form, STOPS, Variant};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// What the template says of the loaded model.
struct Model {
    variant: Variant,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The tokens that open and close a thinking block.
    think: (u32, u32),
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
                    "this tokenizer has no `{literal}`; the MiniMax driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let variant = Variant::of_args(driver_args)?;
        let (open, close) = variant.think();
        Ok(Self {
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            think: (id(open)?, id(close)?),
            variant,
        })
    }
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
        let source = model
            .variant
            .tool_call_grammar(&callable, one)
            .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
        let grammar = Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}"))?;
        return Ok(Some(Guide::whole(&grammar, stops)));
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
    type Read = Named<Unopened, Held>;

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
    ) -> Result<Opened<Named<Unopened, Held>>, String> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, self).map_err(invalid)?;
        let prompt = prompt::build(req, &self.variant).map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let thinking = !raw && self.variant.cue_opens(req);
        let guide = past_thinking(req, guide, thinking.then_some(self.think.1));
        let callable = !req.callable_tools().is_empty();
        let mut demux = demux(Text::model, self, thinking, callable);
        if raw {
            demux.verbatim();
        }
        let read = reader(demux, (!raw).then_some(self.think), thinking, host, req);
        Ok(Opened {
            prompt,
            guide,
            read,
        })
    }
}

/// The answer's demux, past the thinking block's close where no block is
/// open: M3 answers a cue that opens none by closing it, which is no
/// content.
struct Unopened {
    demux: Demux,
    /// The block's tokens, `None` for a raw prompt, whose answer is text
    /// throughout, and whether the block is open.
    think: Option<(u32, u32)>,
    inside: bool,
}

impl Unnamed for Unopened {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        if let Some((open, close)) = self.think {
            if token == close && !std::mem::take(&mut self.inside) {
                return Vec::new();
            }
            self.inside |= token == open;
        }
        self.demux.feed(token)
    }

    fn finish(&mut self, _stopped: bool) -> Vec<Event> {
        self.demux.finish()
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.demux.reasoning_text)
    }
}

/// The answer `demux` reads past an unopened block's close, each call's
/// arguments typed by the request's tools' schemas.
fn reader(
    demux: Demux,
    think: Option<(u32, u32)>,
    inside: bool,
    host: &Host,
    req: &ChatRequest,
) -> Named<Unopened, Held> {
    let tools = req.tools.clone();
    let calls: Held = Box::new(move |name, arguments| {
        let arguments = form::typed(&name, &arguments, &tools);
        vec![(name, arguments)]
    });
    let demux = Unopened {
        demux,
        think,
        inside,
    };
    Named::calls(demux, host, req, calls)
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
    demux.turn_calls(model.variant.turn_calls());
    demux
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The model's tokens; an answer's text is single bytes past 256.
    const THINK: (u32, u32) = (1, 2);

    fn read(format: &str, thinking: bool, answer: &[(u32, &str)]) -> chat::serve::Answer {
        let variant = json!({"format": format, "identity": ""});
        let model = Model {
            variant: Variant::of_args(&variant).unwrap(),
            stops: vec![3],
            think: THINK,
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
        let read = |host: &Host| reader(demux, Some(THINK), thinking, host, &req);
        chat::serve::answer(&req, read, tokens, None)
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let m2 = "\n\nOn it.\n<minimax:tool_call>\n<invoke name=\"f\">\n<parameter name=\"a\">1</parameter>\n</invoke>\n<invoke name=\"f\">\n</invoke>\n</minimax:tool_call>";
        let m3 = "On it.]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">]<]minimax[>[<a>1]<]minimax[>[</a>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"f\">]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
        for out in [
            read("m25", true, &[(0, "why\n"), (2, m2)]),
            read("m3", true, &[(0, "why"), (2, m3)]),
            read("m3", false, &[(1, "why"), (2, m3)]),
            read("m3p1", false, &[(1, "why"), (2, m3)]),
        ] {
            assert_eq!(out.reasoning, "why");
            assert_eq!(out.content.trim_end(), "On it.");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"1"}"#), ("f", "{}")]);
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
    }

    #[test]
    fn a_block_closed_before_it_opens_is_no_content() {
        let out = read("m3", false, &[(2, "Hi.")]);
        assert_eq!((out.content.as_str(), out.reasoning.as_str()), ("Hi.", ""));
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "m25"});
        let Err(refused) = Model::find(&args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
