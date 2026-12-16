//! The Qwen 4 driver: chat in Qwen 4's own turn protocol over the OpenAI,
//! Anthropic and Gemini APIs. The protocol is the release's
//! `encoding_qwen4.py`, and it has no variants: `driver_args` states nothing.
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is written as the release's encoder writes it ([`template`],
//! [`prompt`]), the answer read by its [`demux`].

pub use compat::formats::qwen4::demux;
pub use compat::formats::qwen4::forced;
pub use compat::formats::qwen4::prompt;
pub use compat::formats::qwen4 as template;

use compat::turn::{Opened, past_thinking};

use inferlet::guide::Guide;
use compat::{ChatProtocol, ChatRequest, Envelope, Host, emit_error};
use serde_json::Value;

use crate::demux::{Demux, Text};
use crate::forced::Forced;
use crate::template::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN, call_grammar};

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

/// Refuses `driver_args` that state anything: this driver reads none.
fn no_args(args: &Value) -> Result<(), String> {
    match args.as_object() {
        None if args.is_null() => Ok(()),
        Some(args) if args.is_empty() => Ok(()),
        _ => Err(format!(
            "the Qwen 4 driver reads no `driver_args`, not {args}"
        )),
    }
}

/// The control tokens an answer is read by.
#[derive(Clone, Copy, Debug)]
struct Specials {
    im_end: u32,
    endoftext: u32,
    think_open: u32,
    think_close: u32,
    call_open: u32,
    call_close: u32,
}

impl Specials {
    /// The model's, found by their literals.
    fn of_model() -> Result<Self, String> {
        Self::find(inferlet::tokenizer::token_id)
    }

    fn find(id: impl Fn(&str) -> Option<u32>) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!("this tokenizer has no `{literal}`, which Qwen 4's protocol is read by")
            })
        };
        Ok(Self {
            im_end: id("<|im_end|>")?,
            endoftext: id("<|endoftext|>")?,
            think_open: id("<think>")?,
            think_close: id("</think>")?,
            call_open: id(TOOL_CALL_OPEN)?,
            call_close: id(TOOL_CALL_CLOSE)?,
        })
    }

    /// The tokens that end the model's turn.
    fn stops(self) -> [u32; 2] {
        [self.im_end, self.endoftext]
    }
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, specials: Specials) -> Result<Option<Guide>, String> {
    let stops = specials.stops();
    compat::guide::guide(req, &stops, |callable, one| {
        let source = call_grammar(callable)
            .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
        let grammar = compat::guide::calls(&source)?;
        let tokens = forced::Tokens {
            open: specials.call_open,
            close: specials.call_close,
            stops,
            one,
        };
        Ok(Guide::by(Forced::new(&grammar, tokens)))
    })
}

/// The model's special tokens, and the ones that end its turn.
struct Model {
    specials: Specials,
    stops: Vec<u32>,
}

impl Model {
    fn load(envelope: &Envelope) -> Result<Self, String> {
        no_args(&envelope.driver_args)?;
        let specials = Specials::of_model()?;
        Ok(Self {
            stops: specials.stops().to_vec(),
            specials,
        })
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Demux>, String> {
        let specials = self.specials;
        // A grammar that cannot be built and a conversation Qwen 4's protocol
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, specials).map_err(invalid)?;
        let prompt = prompt::build(req, inferlet::pieces::encode_marked).map_err(invalid)?;
        let thinking = prompt::thinks(req);
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let close = (thinking && !raw).then_some(specials.think_close);
        let guide = past_thinking(req, guide, close);
        let mut demux = Demux::new(
            Text::model,
            (specials.think_open, specials.think_close),
            thinking,
            host.short_id.clone(),
            req.choice,
            !req.callable_tools().is_empty(),
        );
        if raw {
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
