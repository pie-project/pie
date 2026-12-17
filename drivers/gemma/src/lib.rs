//! The Gemma driver: Gemma 2, 3 and 4 chat over the OpenAI, Anthropic and
//! Gemini APIs. Which of their templates a model's is, the deployment's
//! `driver_args` say ([`template::Variant`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by its [`demux`].

pub use compat::formats::gemma::demux;
pub use compat::formats::gemma::notation;
pub mod prompt;
pub use compat::formats::gemma as template;

use compat::turn::{Opened, past_thinking};
use compat::{ChatProtocol, ChatRequest, Host, emit_error};
use inferlet::guide::Guide;
use inferlet::stand_in::StandIns;

use crate::demux::{Demux, Text};
use crate::template::{BOS, CHANNEL_CLOSE, CHANNEL_OPEN, Variant};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load)?;
    let prefix = model.prefix_tokens(&call.req);
    let reply = compat::turn::serve(call, prefix, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// What the template says of the loaded model.
struct Model {
    variant: Variant,
    /// How it reads a picture, where it does.
    vision: Option<compat::vision::Vision>,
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
            vision: compat::vision::Vision::of(driver_args)?,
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
            .tool_call_grammar(callable, one)?
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = compat::guide::calls(&source)?;
        Ok(Guide::standing_in(&grammar, stops, model.stand_ins.clone()))
    })
}

impl Model {
    fn load(args: &serde_json::Value, _time: u64) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        Self::of(args)
    }

    fn prefix_tokens(&self, req: &ChatRequest) -> usize {
        prefix_tokens(req, self)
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
        let prompt = prompt::build(req, &self.variant, self.vision.as_ref(), self.bos)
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
            prompt: compat::prompt::Prompt {
                tokens: prompt.tokens,
                images: prompt.images,
                at: prompt.at,
                ends: prompt.ends,
            },
            guide,
            read: demux,
        })
    }
}

#[cfg(test)]
mod golden;
