//! The ChatML driver: Qwen 3.5–3.8 and Qwen3-Next chat over the OpenAI,
//! Anthropic and Gemini APIs. Where those releases' templates differ, the
//! deployment's `driver_args` name the variant ([`template::Variant`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the ChatML template's ([`template`], [`prompt`]),
//! the answer read by its [`demux`].

pub use compat::formats::chatml as template;
pub use compat::formats::chatml::demux;
pub use compat::formats::chatml::prompt;

use compat::turn::{Opened, past_thinking};
use compat::{ChatProtocol, ChatRequest, Host, emit_error};
use inferlet::guide::Guide;

use crate::demux::{Demux, Text};
use crate::template::{Specials, Template, ToolSyntax, Variant, tool_call_grammar};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load)?;
    let prefix = 0;
    let reply = compat::turn::serve(call, prefix, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, stops: [u32; 2], xml: bool) -> Result<Option<Guide>, String> {
    compat::guide::guide(req, &stops, |callable, one| {
        let source = tool_call_grammar(callable, xml, one)
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = compat::guide::calls(&source)?;
        Ok(Guide::whole(&grammar, &stops))
    })
}

/// The deployment's template, and the tokens that end its turn.
struct Model {
    t: Template,
    stops: [u32; 2],
    /// How it reads a picture, where it does.
    vision: Option<compat::vision::Vision>,
}

impl Model {
    fn load(args: &serde_json::Value, _time: u64) -> Result<Self, String> {
        // The deployment's variant of the template: its config, never the model.
        let mut t = Variant::of_args(args).and_then(|variant| {
            Template::new(
                inferlet::pieces::encode_marked,
                Specials::of_model()?,
                variant,
            )
        })?;
        t.bos = inferlet::model::role("bos");
        let stops = t.specials.stops();
        let vision = compat::vision::Vision::of(args)?;
        Ok(Self { t, stops, vision })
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
        let prompt = prompt::build(req, t, self.vision.as_ref()).map_err(invalid)?;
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
#[cfg(test)]
mod typed_markers;
