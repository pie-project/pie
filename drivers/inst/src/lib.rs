//! The `[INST]` driver: Llama 2 chat and the Mistral releases over the
//! OpenAI, Anthropic and Gemini APIs. Which of their templates a model's is,
//! the deployment's `driver_args` say ([`template::Variant`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by [`inferlet::demux`].

pub use compat::formats::inst::ids;
pub mod prompt;
use compat::formats::inst as template;
pub use compat::formats::inst::system;

use compat::turn::{Named, Opened};
use inferlet::demux::{Demux, Protocol, Text};
use inferlet::guide::Guide;
use compat::{ChatProtocol, ChatRequest, Envelope, Host, emit_error};

use crate::template::{BOS, Variant};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    let (call, model) = match compat::turn::open(&input, false, Model::load)? {
        compat::turn::Opening::Answered(answer) => return Ok(answer),
        compat::turn::Opening::Request(call, model) => (call, model),
    };
    let prefix = model.prefix_tokens(&call.req);
    compat::turn::serve(call, prefix, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    })
    .await
}

/// What the template says of the loaded model.
struct Model {
    variant: Variant,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The token its calls open on, where its template has any.
    calls: Option<u32>,
    bos: u32,
    /// When the request arrived, in unix seconds.
    time: u64,
}

impl Model {
    fn of(driver_args: &serde_json::Value, time: u64) -> Result<Self, String> {
        let id = |literal: &str| {
            inferlet::tokenizer::token_id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the `[INST]` driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let variant = Variant::of_args(driver_args)?;
        let stops = variant.stops().iter().map(|stop| id(stop));
        Ok(Self {
            stops: stops.collect::<Result<_, _>>()?,
            calls: variant.call_marker().map(id).transpose()?,
            bos: id(BOS)?,
            variant,
            time,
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
    compat::guide::guide(req, stops, |callable, one| {
        let source = model
            .variant
            .tool_call_grammar(callable, one)
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = compat::guide::calls(&source)?;
        Ok(Guide::whole(&grammar, stops).opening(model.calls))
    })
}

impl Model {
    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The deployment's variant of the template: its config, never the model.
        Self::of(&envelope.driver_args, envelope.time)
    }

    fn prefix_tokens(&self, req: &ChatRequest) -> usize {
        prefix_tokens(req, self)
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named>, String> {
        // A grammar that cannot be built is the request's mistake, a 400 in
        // its protocol's shape; what the template cannot hold is too.
        let guide = guide(req, self).map_err(|e| emit_error(protocol.invalid(e)))?;
        let prompt = prompt::build(req, &self.variant, self.time, self.bos)
            .map_err(|e| emit_error(protocol.invalid(e)))?;
        // No thinking block, and calls that run to the turn's end.
        let protocol = Protocol {
            think_open: Vec::new(),
            think_close: 0,
            starts_inside: false,
            call_open: String::new(),
            call_close: String::new(),
            quoted: false,
            parse: |_| None,
            hold: Vec::new(),
        };
        let mut demux = Demux::new(Text::model, protocol, !req.callable_tools().is_empty());
        demux.turn_calls(self.variant.turn_calls());
        if req.raw_prompt.is_some() || req.prompt_tokens.is_some() {
            demux.verbatim();
        }
        Ok(Opened {
            prompt,
            guide,
            read: Named::new(demux, host, req),
        })
    }
}

#[cfg(test)]
mod golden;
