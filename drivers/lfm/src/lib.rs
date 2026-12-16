//! The LFM driver: Liquid AI's LFM2, LFM2.5 and LFM3 chat over the OpenAI,
//! Anthropic and Gemini APIs. The releases' templates are three forms, and
//! the deployment's `driver_args` say which ([`template::Variant`]).
//!
//! Its model is a [`Family`] to [`chat::serve`], which serves each request:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by [`inferlet::demux`].

pub mod prompt;
pub use chat::formats::lfm as template;
pub use chat::formats::lfm::pythonic;

use chat::serve::{Family, Held, Named, Opened, past_thinking};

use inferlet::demux::{Demux, Protocol, Text};
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::template::{STOPS, Variant};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// How many tokens [`prompt::build`] puts ahead of a completion's text.
fn prefix_tokens(req: &ChatRequest, model: &Model) -> usize {
    match (&req.raw_prompt, model.bos) {
        (Some(raw), Some(bos)) => usize::from(inferlet::model::encode(raw).first() != Some(&bos)),
        _ => 0,
    }
}

/// What the template says of the loaded model.
struct Model {
    variant: Variant,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The tokens that open and close a thinking block, where it thinks.
    think: Option<(u32, u32)>,
    /// The token its tokenizer opens a text on, if any.
    bos: Option<u32>,
}

impl Model {
    fn of(driver_args: &serde_json::Value) -> Result<Self, String> {
        let mut model = Self::find(driver_args, inferlet::tokenizer::token_id)?;
        model.bos = inferlet::model::role("bos");
        Ok(model)
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        driver_args: &serde_json::Value,
        id: impl Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the LFM driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let variant = Variant::of_args(driver_args)?;
        let (open, close) = (template::THINK_OPEN, template::THINK_CLOSE);
        Ok(Self {
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            think: if variant.thinks() {
                Some((id(open)?, id(close)?))
            } else {
                None
            },
            bos: None,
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
    type Read = Named<Demux, Held>;

    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        Self::of(&envelope.driver_args)
    }

    fn prefix_tokens(&self, req: &ChatRequest) -> usize {
        prefix_tokens(req, self)
    }

    fn stops(&self) -> &[u32] {
        &self.stops
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Demux, Held>>, String> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, self).map_err(invalid)?;
        let prompt = prompt::build(req, &self.variant, self.bos).map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let thinking = !raw && self.variant.cue_opens(req);
        let close = self.think.map(|(_, close)| close).filter(|_| thinking);
        let guide = past_thinking(req, guide, close);
        let callable = !req.callable_tools().is_empty();
        let mut demux = demux(Text::model, self, thinking, callable);
        if raw {
            demux.verbatim();
        }
        let read = reader(demux, self.variant, host, req);
        Ok(Opened {
            prompt,
            guide,
            read,
        })
    }
}

/// The answer `demux` reads, each span between call marks the calls
/// `variant` reads in it.
fn reader(demux: Demux, variant: Variant, host: &Host, req: &ChatRequest) -> Named<Demux, Held> {
    let tools = req.tools.clone();
    let calls: Held = Box::new(move |_, span| variant.calls(&span, &tools));
    Named::calls(demux, host, req, calls)
}

/// What reads the answer: a thinking block, and calls between their tokens.
fn demux(text: fn() -> Text, model: &Model, thinking: bool, tools: bool) -> Demux {
    let (open, close) = model.variant.call_marks();
    let protocol = Protocol {
        think_open: model.think.iter().map(|think| think.0).collect(),
        think_close: model.think.map_or(0, |think| think.1),
        starts_inside: thinking,
        call_open: open.into(),
        call_close: close.into(),
        quoted: false,
        // Several calls may stand between the marks: [`Output`] reads them.
        parse: |span| Some((String::new(), span.to_string())),
        hold: vec![open.into()],
    };
    Demux::new(text, protocol, tools)
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let python = "<|tool_call_start|>[f(a='1'), g()]<|tool_call_end|>";
        let xml = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n\
                   </tool_call>\n\n<tool_call>\n<function=g>\n</function>\n</tool_call>";
        for (format, calls) in [("lfm2", python), ("lfm25", python), ("lfm3", xml)] {
            let variant = Variant::of_args(&json!({ "format": format })).unwrap();
            let model = Model {
                variant,
                stops: vec![3],
                think: variant.thinks().then_some((1, 2)),
                bos: None,
            };
            // An answer's text is single bytes past 256.
            let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
            let demux = demux(text, &model, variant.thinks(), true);
            let mut req = ChatRequest::new(Vec::new());
            req.tools = vec![
                json!({"function": {"name": "f", "parameters": {
                "properties": {"a": {"type": "string"}}}}})
                .to_string(),
            ];
            let mut tokens = Vec::new();
            let bytes = |text: &str| text.bytes().map(|b| 256 + u32::from(b)).collect::<Vec<_>>();
            let mut answer = Vec::new();
            if variant.thinks() {
                answer.extend(bytes("why"));
                answer.push(2);
            }
            answer.extend(bytes(&format!("On it.{calls}")));
            for token in answer {
                tokens.push(token);
            }
            let out = chat::serve::answer(
                &req,
                |host| reader(demux, variant, host, &req),
                tokens,
                None,
            );
            let why = if variant.thinks() { "why" } else { "" };
            assert_eq!(out.reasoning, why, "{format}");
            assert_eq!(out.content, "On it.", "{format}");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"1"}"#), ("g", "{}")], "{format}");
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
    }
    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "lfm3"});
        let Err(refused) = Model::find(&args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
