//! The `[INST]` driver: Llama 2 chat and the Mistral releases over the
//! OpenAI, Anthropic and Gemini APIs. Which of their templates a model's is,
//! the route's `args` say ([`template::Variant`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`]), the answer read
//! by [`inferlet::demux`].

use compat::formats::inst as template;
pub use compat::formats::inst::ids;
pub use compat::formats::inst::system;

use compat::turn::{Named, Opened};
use compat::{ApiError, ChatProtocol, ChatRequest, Host};
use inferlet::demux::{Demux, Protocol, Text};
use inferlet::guide::Guide;
use inferlet::stand_in::StandIns;

use crate::template::{BOS, Variant};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load).await?;
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// What the template says of the loaded model.
struct Model {
    variant: Variant,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The token its calls open on, where its template has any.
    calls: Option<u32>,
    /// The tokens that open and close its reasoning, where it has any.
    think: Option<(u32, u32)>,
    /// The special tokens its call grammar writes by stand-ins.
    stood_in: Vec<u32>,
    bos: u32,
    /// When the request arrived, in unix seconds.
    time: u64,
}

impl Model {
    fn of(args: &serde_json::Value, time: u64) -> Result<Self, String> {
        let id = |literal: &str| {
            inferlet::tokenizer::token_id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the `[INST]` driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let variant = Variant::stated(&inferlet::meta::meta_value()?, args)?;
        let stops = variant.stops().iter().map(|stop| id(stop));
        Ok(Self {
            stops: stops.collect::<Result<_, _>>()?,
            calls: variant.call_marker().map(id).transpose()?,
            think: match variant.think() {
                Some((open, close)) => Some((id(open)?, id(close)?)),
                None => None,
            },
            stood_in: variant
                .stood_in()
                .iter()
                .map(|t| id(t))
                .collect::<Result<_, _>>()?,
            bos: id(BOS)?,
            variant,
            time,
        })
    }
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.stops.as_slice();
    let guide = compat::guide::guide(req, stops, |callable, one| {
        let source = model
            .variant
            .tool_call_grammar(callable, one)
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = compat::guide::calls(&source)?;
        if model.stood_in.is_empty() {
            return Ok(Guide::whole(&grammar, stops).opening(model.calls));
        }
        let stand_ins = StandIns::of_model(&model.stood_in)?;
        Ok(Guide::standing_in(&grammar, stops, stand_ins))
    })?;
    // The model opens its reasoning itself: a JSON document is held once
    // the block closes. A forced call's grammar holds the block itself.
    Ok(match model.think {
        Some((_, close)) if !req.forces_tool_call() => {
            compat::demux::past_thinking(req, guide, Some(close))
        }
        _ => guide,
    })
}

impl Model {
    fn load(args: &serde_json::Value, time: u64) -> Result<Self, String> {
        // The release's form of the template, as the model's meta states it and its route's
        // `args` override it: never the request's.
        Self::of(args, time)
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named>, ApiError> {
        // A grammar that cannot be built is the request's mistake, a 400 in
        // its protocol's shape; what the template cannot hold is too.
        let guide = guide(req, self).map_err(|e| protocol.invalid(e))?;
        // A completion's text after the model's bos; the releases' pictures
        // are none the driver reads.
        let text =
            |raw: &str| compat::prompt::after_bos(raw, Some(self.bos), inferlet::model::encode);
        let prompt = compat::prompt::build(req, text, |images| {
            let spans = compat::prompt::pictures(None, req, images)?;
            self.variant.write(req, self.time, &spans)
        })
        .map_err(|e| protocol.invalid(e))?;
        // A thinking block the model opens, where it has one, and calls
        // that run to the turn's end.
        let (think_open, think_close) = match self.think {
            Some((open, close)) => (vec![open], close),
            None => (Vec::new(), 0),
        };
        let protocol = Protocol {
            think_open,
            think_close,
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
