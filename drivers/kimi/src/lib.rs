//! The Kimi driver: Kimi K3 and K3.1 chat over the OpenAI, Anthropic and
//! Gemini APIs.
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by its [`demux`].

pub use compat::formats::kimi::demux;
pub mod prompt;
pub use compat::formats::kimi::segments;
pub use compat::formats::kimi as template;

use compat::turn::{Opened};

use compat::guide::Format;
use inferlet::guide::Guide;
use inferlet::stand_in::StandIns;
use compat::{ChatProtocol, ChatRequest, Envelope, Host, emit_error};

use crate::demux::{Controls, Demux};
use crate::segments::Vocabulary;
use crate::template::{CLOSE, OPEN, SEP, STOOD_IN, STOPS};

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

/// What the template says of the loaded model.
struct Model {
    /// The tokens that end its turn.
    stops: Vec<u32>,
    controls: Controls,
    vocabulary: Vocabulary,
    /// The special tokens of a tag, as a grammar writes them.
    stand_ins: StandIns,
}

impl Model {
    fn of(driver_args: &serde_json::Value) -> Result<Self, String> {
        template::check_args(driver_args)?;
        let id = |literal: &str| {
            inferlet::tokenizer::token_id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the Kimi driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let controls = Controls {
            open: id(OPEN)?,
            close: id(CLOSE)?,
            sep: id(SEP)?,
        };
        let special = inferlet::model::special_tokens().into_iter();
        let mut literals: Vec<String> = special
            .filter_map(|token| String::from_utf8(token.bytes).ok())
            .collect();
        // A release's config does not call these three special.
        literals.extend(STOOD_IN.map(String::from));
        Ok(Self {
            stops: STOPS
                .iter()
                .map(|stop| id(stop))
                .collect::<Result<_, _>>()?,
            controls,
            vocabulary: Vocabulary {
                encode: inferlet::model::encode,
                control: inferlet::tokenizer::token_id,
                controls: literals,
            },
            stand_ins: StandIns::of_model(&[controls.open, controls.close, controls.sep])?,
        })
    }
}

/// The grammar a request holds the output to, live. `opens` is the element
/// the cue opened, none after a raw prompt: whether it is `think`.
fn guide(req: &ChatRequest, model: &Model, opens: Option<bool>) -> Result<Option<Guide>, String> {
    let forced = compat::guide::forced(req)?;
    let calls = forced.is_some();
    let (grammar, stops, stand_ins) = if let Some(forced) = forced {
        let source = template::tool_call_grammar(forced.tools()?, forced.one)?
            .ok_or("tool_choice forces a call, but no tool has a name")?;
        let grammar = compat::guide::calls(&source)?;
        (grammar, model.stops.clone(), model.stand_ins.clone())
    } else {
        let grammar = match compat::guide::format(req)? {
            Format::Text => return Ok(None),
            // A grammar could end where the turn could: at a stop token.
            Format::Tag(tag) => return Ok(Some(compat::guide::tag(tag, model.stops.clone()))),
            Format::Document(grammar) => grammar,
        };
        // The document ends where the element it stands in closes; a raw
        // prompt's stands in none, and ends where the turn does.
        // The tags' tokens are not marked special, so the grammar is kept
        // from spelling them; its stops the matcher knows by their ids.
        let Controls { open, close, sep } = model.controls;
        let (stops, barred) = match opens {
            Some(_) => (vec![close], vec![open, sep]),
            None => (model.stops.clone(), vec![open, close, sep]),
        };
        (grammar, stops, StandIns::barring(barred))
    };
    let scaffold = match opens {
        Some(thinks) => {
            template::scaffold(thinks, calls)
                .encode(&model.vocabulary)?
                .tokens
        }
        None => Vec::new(),
    };
    let guide = Guide::standing_in(&grammar, &stops, stand_ins).opening(scaffold);
    Ok(Some(if opens == Some(true) {
        guide.past(model.controls.close)
    } else {
        guide
    }))
}

impl Model {
    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        Self::of(&envelope.driver_args)
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Demux>, String> {
        // A grammar that cannot be built, or a conversation the template
        // cannot hold, is the request's mistake, a 400 in its protocol's
        // shape.
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let prompt =
            prompt::build(req, &self.vocabulary).map_err(|e| emit_error(protocol.invalid(e)))?;
        let guide = guide(req, self, (!raw).then_some(prompt.thinking))
            .map_err(|e| emit_error(protocol.invalid(e)))?;
        let mut demux = Demux::new(
            |token| inferlet::model::token_bytes(&[token]).concat(),
            self.controls,
            prompt.thinking,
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
                images: Vec::new(),
                ends: prompt.ends,
            },
            guide,
            read: demux,
        })
    }
}

#[cfg(test)]
mod golden;
