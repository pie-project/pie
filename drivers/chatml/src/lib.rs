//! The ChatML driver: Qwen 3.5–3.8 and Qwen3-Next chat over the OpenAI,
//! Anthropic and Gemini APIs. Where those releases' templates differ, the
//! deployment's `driver_args` name the variant ([`template::Variant`]).
//!
//! Its template is a [`Family`] to [`chat::serve`], which serves each
//! request: the prompt is the ChatML template's ([`template`], [`prompt`]),
//! the answer read by its [`demux`].

pub mod demux;
pub use chat::formats::chatml as template;
pub use chat::formats::chatml::prompt;

use chat::serve::{Family, Opened, past_thinking};
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::demux::{Demux, Text};
use crate::template::{Specials, Template, ToolSyntax, Variant, tool_call_grammar};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, stops: [u32; 2], xml: bool) -> Result<Option<Guide>, String> {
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
        let source = tool_call_grammar(&callable, xml, one)
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}"))?;
        return Ok(Some(Guide::whole(&grammar, &stops)));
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
    Ok(Some(Guide::whole(&grammar, &stops)))
}

/// The deployment's template, and the tokens that end its turn.
struct Model {
    t: Template,
    stops: [u32; 2],
}

impl Family for Model {
    type Read = Demux;

    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The deployment's variant of the template: its config, never the model.
        let mut t = Variant::of_args(&envelope.driver_args).and_then(|variant| {
            Template::new(
                inferlet::pieces::encode_marked,
                Specials::of_model()?,
                variant,
            )
        })?;
        t.bos = inferlet::model::role("bos");
        let stops = t.specials.stops();
        Ok(Self { t, stops })
    }

    fn stops(&self) -> &[u32] {
        &self.stops
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Demux>, String> {
        let t = &self.t;
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, self.stops, t.variant.tools.xml_calls()).map_err(invalid)?;
        let prompt = prompt::build(req, t).map_err(invalid)?;
        let close = t.think.filter(|_| prompt.thinking).map(|(_, close)| close);
        let guide = past_thinking(req, guide, close);
        let mut demux = Demux::new(
            Text::model,
            t.think,
            prompt.thinking,
            host.short_id.clone(),
            req.choice,
            !req.callable_tools().is_empty(),
            t.variant.tools.xml_calls(),
        );
        if t.variant.tools == ToolSyntax::Coder {
            demux.python(&req.callable_tools());
        }
        if req.raw_prompt.is_some() || req.prompt_tokens.is_some() {
            demux.verbatim();
        }
        Ok(Opened {
            prompt: chat::prompt::Prompt {
                tokens: prompt.tokens,
                images: prompt.images,
                ends: prompt.ends,
            },
            guide,
            read: demux,
        })
    }
}

#[cfg(test)]
mod golden;
#[cfg(test)]
mod typed_markers;
