//! The harmony driver: gpt-oss chat over the OpenAI, Anthropic and Gemini
//! APIs.
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`]), the answer read
//! by the message each token is in ([`demux`]).

pub use compat::formats::harmony as template;
pub use compat::formats::harmony::demux;
pub use compat::formats::harmony::forced;

use compat::guide::Format;
use compat::turn::{Named, Opened};
use compat::{ApiError, ChatProtocol, ChatRequest, Host};
use inferlet::guide::Guide;

use crate::demux::{Demux, Marks};
use crate::forced::{Forced, Tokens};
use crate::template::STOPS;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load)?;
    let reply = compat::turn::serve(call, &model.tokens.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// What the template says of the loaded model.
struct Model {
    tokens: Tokens,
    /// The day the system message states.
    time: u64,
}

impl Model {
    fn of(args: &serde_json::Value, time: u64) -> Result<Self, String> {
        template::read_args(args)?;
        Ok(Self {
            tokens: Self::find(inferlet::tokenizer::token_id, inferlet::model::encode)?,
            time,
        })
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        id: impl Fn(&str) -> Option<u32>,
        encode: impl Fn(&str) -> Vec<u32>,
    ) -> Result<Tokens, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the harmony driver serves models whose \
                     tokenizer marks messages with it"
                )
            })
        };
        Ok(Tokens {
            marks: Marks {
                start: id("<|start|>")?,
                channel: id("<|channel|>")?,
                message: id("<|message|>")?,
                end: id("<|end|>")?,
                constrain: id("<|constrain|>")?,
                call: id("<|call|>")?,
            },
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            assistant: encode("assistant"),
            json: encode("json"),
        })
    }
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.tokens.stops.as_slice();
    if let Some(call) = compat::guide::forced(req)? {
        // `<|call|>` ends the turn, so a forced answer is one call.
        let held = Forced::call(model.tokens.clone(), &forced::callable(call.tools()?)?)?;
        return Ok(Some(Guide::by(held)));
    }
    let grammar = match compat::guide::format(req)? {
        Format::Text => return Ok(None),
        // A grammar could end where the turn could: at a stop token (the
        // host's list named each stop twice, as its stops and its seal).
        Format::Tag(tag) => return Ok(Some(compat::guide::tag(tag, [stops, stops].concat()))),
        Format::Document(grammar) => grammar,
    };
    // A completion's text is the document; a chat's final message is.
    if req.raw_prompt.is_some() || req.prompt_tokens.is_some() {
        return Ok(Some(Guide::whole(&grammar, stops)));
    }
    let held = Forced::answer(model.tokens.clone(), &grammar)?;
    Ok(Some(Guide::by(held)))
}

impl Model {
    fn load(args: &serde_json::Value, time: u64) -> Result<Self, String> {
        Self::of(args, time)
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Demux>>, ApiError> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| protocol.invalid(e);
        let guide = guide(req, self).map_err(invalid)?;
        let prompt = compat::prompt::build(req, compat::prompt::as_is, |_| {
            template::write(req, self.time)
        })
        .map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let callable = !req.callable_tools().is_empty();
        let bytes = |token| inferlet::model::token_bytes(&[token]).concat();
        let demux = Demux::new(bytes, self.tokens.marks, callable, raw);
        Ok(Opened {
            prompt,
            guide,
            read: Named::new(demux, host, req),
        })
    }
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_that_ends_on_a_call_makes_it() {
        use compat::Finish;
        use compat::turn::{Event, Read};

        let read = |finish| {
            let demux = Demux::new(demux::tests::bytes, demux::tests::MARKS, true, false);
            let host = compat::Host {
                short_id: "x".into(),
                created: 0,
                model: String::new(),
                prefix_tokens: 0,
            };
            let mut read = Named::new(demux, &host, &ChatRequest::new(Vec::new()));
            let answer = "<|channel|>analysis<|message|>why<|end|><|start|>assistant<|channel|>\
                          commentary to=functions.f <|constrain|>json<|message|>{\"a\":1}";
            let mut events = Vec::new();
            for token in demux::tests::tokens(answer) {
                events.extend(read.feed(token));
            }
            events.extend(read.finish(false, finish));
            (read.reasoning(), events)
        };
        let calls = |events: &[Event]| -> Vec<(String, String)> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::ToolCall(call) => Some((call.name.clone(), call.arguments.clone())),
                    Event::Text(text) => panic!("content: {text}"),
                    _ => None,
                })
                .collect()
        };
        let (reasoning, events) = read(Some(Finish::Stop));
        assert_eq!(reasoning, "why");
        assert_eq!(calls(&events), [("f".into(), r#"{"a":1}"#.into())]);
        assert!(calls(&read(None).1).is_empty());
    }

    #[test]
    fn a_tokenizer_without_the_formats_tokens_is_refused_by_the_one_it_lacks() {
        let encode = |_: &str| vec![7];
        let lacks = |t: &str| (t != "<|constrain|>").then_some(7);
        let refused = Model::find(lacks, encode).unwrap_err();
        assert!(refused.contains("<|constrain|>"), "{refused}");
        assert!(Model::find(|_| Some(7), encode).is_ok());
    }
}
