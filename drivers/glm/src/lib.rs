//! The GLM driver: GLM-4.5 to 5.3 chat over the OpenAI, Anthropic and Gemini
//! APIs. The releases' templates are four forms, and the deployment's
//! `driver_args` say which ([`template::Variant`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`], [`prompt`]), the answer read
//! by [`inferlet::demux`].

pub mod prompt;
pub use compat::formats::glm as template;

use compat::turn::{Held, Named, Opened, past_thinking};

use compat::{ChatProtocol, ChatRequest, Host, emit_error};
use inferlet::demux::{Demux, Protocol, Text};
use inferlet::guide::Guide;

use crate::template::{self as form, STOPS, Variant};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, true, Model::load)?;
    let prefix = 0;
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
    /// The tokens that open and close a thinking block.
    think: (u32, u32),
}

impl Model {
    fn of(driver_args: &serde_json::Value) -> Result<Self, String> {
        Self::find(driver_args, inferlet::tokenizer::token_id)
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        driver_args: &serde_json::Value,
        id: impl Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the GLM driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let variant = Variant::of_args(driver_args)?;
        let (open, close) = (form::THINK_OPEN, form::THINK_CLOSE);
        Ok(Self {
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            think: (id(open)?, id(close)?),
            variant,
            vision: compat::vision::Vision::of(driver_args)?,
        })
    }
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.stops.as_slice();
    compat::guide::guide(req, stops, |callable, one| {
        let source = model
            .variant
            .tool_call_grammar(callable, one)
            .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
        let grammar = compat::guide::calls(&source)?;
        Ok(Guide::whole(&grammar, stops))
    })
}

impl Model {
    fn load(args: &serde_json::Value, _time: u64) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the request's.
        Self::of(args)
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Demux, Held>>, String> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| emit_error(protocol.invalid(e));
        let guide = guide(req, self).map_err(invalid)?;
        let prompt = prompt::build(req, &self.variant, self.vision.as_ref()).map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let thinking = !raw && self.variant.cue_opens(req);
        let guide = past_thinking(req, guide, thinking.then_some(self.think.1));
        let callable = !req.callable_tools().is_empty();
        let mut demux = demux(Text::model, self, thinking, callable);
        if raw {
            demux.verbatim();
        }
        let read = reader(demux, host, req);
        Ok(Opened {
            prompt,
            guide,
            read,
        })
    }
}

/// The answer `demux` reads, each call's arguments typed by the request's
/// tools' schemas.
fn reader(demux: Demux, host: &Host, req: &ChatRequest) -> Named<Demux, Held> {
    let tools = req.tools.clone();
    let calls: Held = Box::new(move |name, arguments| {
        let arguments = form::typed(&name, &arguments, &tools);
        vec![(name, arguments)]
    });
    Named::calls(demux, host, req, calls)
}

/// What reads the answer: a thinking block, and calls between their tokens.
fn demux(text: fn() -> Text, model: &Model, thinking: bool, tools: bool) -> Demux {
    let protocol = Protocol {
        think_open: vec![model.think.0],
        think_close: model.think.1,
        starts_inside: thinking,
        call_open: form::TOOL_CALL_OPEN.into(),
        call_close: form::TOOL_CALL_CLOSE.into(),
        quoted: false,
        parse: form::parse_call,
        hold: vec![form::TOOL_CALL_OPEN.into()],
    };
    Demux::new(text, protocol, tools)
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The model's tokens; an answer's text is single bytes past 256.
    const THINK: (u32, u32) = (1, 2);

    fn read(format: &str, thinking: bool, answer: &[(u32, &str)]) -> compat::turn::Answer {
        let model = Model {
            variant: Variant::of_args(&json!({ "format": format })).unwrap(),
            vision: None,
            stops: vec![3],
            think: THINK,
        };
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![
            json!({"function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}}}}})
            .to_string(),
        ];
        let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
        let demux = demux(text, &model, thinking, true);
        let mut tokens = Vec::new();
        for &(token, text) in answer {
            if token != 0 {
                tokens.push(token);
            }
            for byte in text.bytes() {
                tokens.push(256 + u32::from(byte));
            }
        }
        compat::turn::answer(&req, |host| reader(demux, host, &req), tokens, None)
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let lines = "\nOn it.\n<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call>\n<tool_call>f\n</tool_call>";
        let tight = "On it.<tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call><tool_call>f</tool_call>";
        for out in [
            read("glm45", false, &[(0, "\n"), (1, "why"), (2, lines)]),
            read("glm47", true, &[(0, "why"), (2, tight)]),
        ] {
            assert_eq!(out.reasoning, "why");
            assert_eq!(out.content.trim_end(), "On it.");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"1"}"#), ("f", "{}")]);
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "glm47"});
        let Err(refused) = Model::find(&args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
