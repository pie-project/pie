//! The ChatML driver: Qwen 3.5–3.8 and Qwen3-Next chat over the OpenAI,
//! Anthropic and Gemini APIs. Where those releases' templates differ, the
//! deployment's `driver_args` name the variant ([`template::Variant`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the ChatML template's ([`template`], [`prompt`]),
//! the answer read by its [`demux`].

pub use compat::formats::chatml::demux;
pub use compat::formats::chatml as template;
pub use compat::formats::chatml::prompt;

use compat::turn::{Opened, past_thinking};
use inferlet::guide::Guide;
use compat::{ChatProtocol, ChatRequest, Envelope, Host, emit_error};

use crate::demux::{Demux, Text};
use crate::template::{Specials, Template, ToolSyntax, Variant, tool_call_grammar};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    let (call, model) = match compat::turn::open(&input, false, Model::load)? {
        compat::turn::Opening::Answered(answer) => return Ok(answer),
        compat::turn::Opening::Request(call, model) => (call, model),
    };
    let prefix = 0;
    compat::turn::serve(call, prefix, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    })
    .await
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
}

impl Model {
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
            prompt: compat::prompt::Prompt {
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
