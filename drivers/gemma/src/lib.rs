//! The Gemma driver: Gemma 2, 3 and 4 chat over the OpenAI, Anthropic and
//! Gemini APIs. Which of their templates a model's is, the deployment's
//! `driver_args` say ([`template::Variant`]).
//!
//! Its model is a [`Family`] to [`chat::serve`], which serves each request:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by its [`demux`].

pub mod demux;
pub use chat::formats::gemma::notation;
pub mod prompt;
pub use chat::formats::gemma as template;

use chat::serve::{Family, Opened, past_thinking};
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::stand_in::StandIns;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::demux::{Demux, Text};
use crate::template::{BOS, CHANNEL_CLOSE, CHANNEL_OPEN, Variant};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// What the template says of the loaded model.
struct Model {
    variant: Variant,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    bos: u32,
    /// The tokens that open and close a channel of thought, where the model
    /// has any.
    channel: Option<(u32, u32)>,
    /// The special tokens of a call, as its grammar writes them.
    stand_ins: StandIns,
}

impl Model {
    fn of(driver_args: &serde_json::Value) -> Result<Self, String> {
        let id = |literal: &str| {
            inferlet::tokenizer::token_id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the Gemma driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let variant = Variant::of_args(driver_args)?;
        let stops = variant.stops().iter().map(|stop| id(stop));
        let (channel, stand_ins) = if variant.has_channels() {
            let special = Variant::stood_in()
                .map(id)
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            (
                Some((id(CHANNEL_OPEN)?, id(CHANNEL_CLOSE)?)),
                StandIns::of_model(&special)?,
            )
        } else {
            (None, StandIns::default())
        };
        Ok(Self {
            stops: stops.collect::<Result<_, _>>()?,
            bos: id(BOS)?,
            channel,
            stand_ins,
            variant,
        })
    }
}

/// How many tokens [`prompt::build`] puts ahead of a completion's text.
fn prefix_tokens(req: &ChatRequest, model: &Model) -> usize {
    req.raw_prompt.as_ref().map_or(0, |raw| {
        usize::from(inferlet::model::encode(raw).first() != Some(&model.bos))
    })
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.stops.as_slice();
    if req.forces_tool_call() {
        if req.response_format != ResponseFormat::Text {
            return Err(
                "a forced tool call and a response_format cannot both constrain one response"
                    .into(),
            );
        }
        let callable = req.callable_tools();
        if callable.is_empty() {
            return Err("tool_choice names a tool that is not in `tools`".into());
        }
        // A tool named is called once; `required` may call several times.
        let one = matches!(req.tool_choice, ToolChoice::Named(_));
        let source = model
            .variant
            .tool_call_grammar(&callable, one)?
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}"))?;
        return Ok(Some(Guide::standing_in(
            &grammar,
            stops,
            model.stand_ins.clone(),
        )));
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
    type Read = Demux;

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
    ) -> Result<Opened<Demux>, String> {
        // A grammar that cannot be built is the request's mistake, a 400 in
        // its protocol's shape; what the template cannot hold is too.
        let guide = guide(req, self).map_err(|e| emit_error(protocol.invalid(e)))?;
        let prompt = prompt::build(req, &self.variant, self.bos)
            .map_err(|e| emit_error(protocol.invalid(e)))?;
        let close = self
            .channel
            .filter(|_| prompt.thinking)
            .map(|(_, close)| close);
        let guide = past_thinking(req, guide, close);
        let mut demux = Demux::new(
            Text::model,
            self.channel,
            prompt.thinking,
            host.short_id.clone(),
            req.choice,
            !req.callable_tools().is_empty(),
        );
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
