//! The DeepSeek driver: chat in DeepSeek's turn protocol (R1 and its
//! distills) over the OpenAI, Anthropic and Gemini APIs.
//!
//! Its template is a [`Family`] to [`chat::serve`], which serves each
//! request: the prompt is the DeepSeek template's ([`template`], [`prompt`]),
//! the answer read by its [`demux`].

pub mod demux;
pub use chat::formats::deepseek as template;
pub use chat::formats::deepseek::prompt;

use chat::serve::{Family, Opened};
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::tokenizer::token_id;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Host, ResponseFormat, ToolChoice, emit_error,
};

use crate::demux::{Demux, Text};
use crate::template::{Specials, Template, Variant, tool_call_grammar};

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// The grammar a request holds the output to, live.
/// `calls` is whether the model calls tools at all.
fn guide(req: &ChatRequest, stops: &[u32], calls: bool) -> Result<Option<Guide>, String> {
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
        let source = calls
            .then(|| tool_call_grammar(&callable, one))
            .flatten()
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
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
            ends.extend_from_slice(stops);
            let tag = Trigger::new(structures, tag.triggers.clone(), ends);
            return Ok(Some(Guide::by(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    Ok(Some(Guide::whole(&grammar, stops)))
}

/// The release's template, and the tokens that end its turn.
struct Model {
    t: Template,
    stops: Vec<u32>,
}

impl Family for Model {
    type Read = Demux;

    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        let t = Variant::of_args(&envelope.driver_args).and_then(|variant| {
            Template::new(inferlet::model::encode, Specials::of_model()?, variant)
        })?;
        let stops = t.specials.stops();
        Ok(Self { t, stops })
    }

    /// The BOS a raw prompt opens on.
    fn prefix_tokens(&self, _req: &ChatRequest) -> usize {
        self.t.prefix().len()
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
            prompt: chat::prompt::Prompt {
                tokens: prompt.tokens,
                images: prompt.images,
                ends: prompt.ends,
            },
            guide: matcher,
            read: demux,
        })
    }
}

#[cfg(test)]
mod golden;
