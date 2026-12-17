//! The DeepSeek driver: chat in DeepSeek's turn protocol (R1 and its
//! distills) over the OpenAI, Anthropic and Gemini APIs.
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the DeepSeek template's ([`template`], [`prompt`]),
//! the answer read by its [`demux`].

pub use compat::formats::deepseek as template;
pub use compat::formats::deepseek::demux;
pub use compat::formats::deepseek::prompt;

use compat::turn::Opened;
use compat::{ChatProtocol, ChatRequest, Host, ResponseFormat, emit_error};
use inferlet::guide::Guide;
use inferlet::tokenizer::token_id;

use crate::demux::{Demux, Text};
use crate::template::{Specials, Template, Variant, tool_call_grammar};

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

/// The grammar a request holds the output to, live.
/// `calls` is whether the model calls tools at all.
fn guide(req: &ChatRequest, stops: &[u32], calls: bool) -> Result<Option<Guide>, String> {
    compat::guide::guide(req, stops, |callable, one| {
        let source = calls
            .then(|| tool_call_grammar(callable, one))
            .flatten()
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        let grammar = compat::guide::calls(&source)?;
        Ok(Guide::whole(&grammar, stops))
    })
}

/// The release's template, and the tokens that end its turn.
struct Model {
    t: Template,
    stops: Vec<u32>,
}

impl Model {
    fn load(args: &serde_json::Value, _time: u64) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        let t = Variant::of_args(args).and_then(|variant| {
            Template::new(inferlet::model::encode, Specials::of_model()?, variant)
        })?;
        let stops = t.specials.stops();
        Ok(Self { t, stops })
    }

    /// The BOS a raw prompt opens on.
    fn prefix_tokens(&self, _req: &ChatRequest) -> usize {
        self.t.prefix().len()
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Demux>, String> {
        let t = &self.t;
        // A grammar that cannot be built is the request's mistake, a 400 in
        // its protocol's shape.
        let mut matcher = prompt::tools_written(req, t)
            .and_then(|()| guide(req, &self.stops, t.calls_tools()))
            .map_err(|e| emit_error(protocol.invalid(e)))?;
        let prompt = prompt::build(req, t)?;
        // A grammar that holds from the first token (a forced call, a JSON
        // response_format) past a cue that opened a thinking block: the model
        // reasons first, and the answer is held once the block closes. A
        // structural tag waits for its own triggers.
        let whole = req.forces_tool_call()
            || matches!(
                req.response_format,
                ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
            );
        if whole
            && prompt.thinking
            && let Some((_, close)) = t.think
        {
            matcher = matcher.map(|guide| guide.past(close));
            // R1 writes two newlines after the block. Kept from them, it opens
            // its answer with them where the grammar can and runs a bare number
            // on where it cannot. The demux drops
            // them; a raw prompt's text is kept whole, so it has none.
            let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
            if !raw && !req.forces_tool_call() {
                let lines = [("\n", 1), ("\n\n", 2)]
                    .into_iter()
                    .filter_map(|(text, n)| Some((token_id(text)?, n)))
                    .collect();
                matcher = matcher.map(|guide| guide.after_lines(lines, 2));
            }
        }
        let mut demux = Demux::new(
            Text::model,
            t.think.clone(),
            prompt.thinking,
            host.short_id.clone(),
            req.choice,
            !req.callable_tools().is_empty(),
            t.calls_tools(),
        );
        if req.raw_prompt.is_some() || req.prompt_tokens.is_some() {
            demux.verbatim();
        }
        Ok(Opened {
            prompt: compat::prompt::Prompt {
                tokens: prompt.tokens,
                images: Vec::new(),
                at: Vec::new(),
                ends: prompt.ends,
            },
            guide: matcher,
            read: demux,
        })
    }
}

#[cfg(test)]
mod golden;
