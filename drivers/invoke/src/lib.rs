//! The invoke driver: dots3, ERNIE 5.5, GigaChat 4 and MiniCPM5 chat over the
//! OpenAI, Anthropic and Gemini APIs. The releases share how a call is
//! spelled, an element that names the tool around one for each argument
//! ([`calls`]); each writes its prompt its own way, and the route's
//! `args` say whose ([`template::Format`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`]), the answer read
//! by [`inferlet::demux`].

pub use compat::formats::invoke as template;
pub use compat::formats::invoke::calls;
pub use compat::formats::invoke::dots;
pub use compat::formats::invoke::ernie;
pub use compat::formats::invoke::gigachat;
pub use compat::formats::invoke::marked;
pub use compat::formats::invoke::minicpm;
pub use compat::formats::invoke::typescript;

use compat::turn::{Held, Named, Opened, past_thinking};

use compat::{ApiError, ChatProtocol, ChatRequest, Host};
use inferlet::demux::{Demux, Protocol, Text};
use inferlet::grammar::{Grammar, Matcher};
use inferlet::guide::{Guide, Hold};

use crate::marked::{Marked, Need, Tags};
use crate::template::{Forced, Format};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load)?;
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// What the template says of the loaded model.
struct Model {
    format: Format,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The tokens that open and close a thinking block.
    think: (u32, u32),
    /// The tokens its calls' tags are, where they are tokens no grammar's
    /// mask allows.
    tags: Option<Tags>,
}

impl Model {
    fn of(args: &serde_json::Value) -> Result<Self, String> {
        Self::find(args, inferlet::tokenizer::token_id)
    }

    /// Its tokens found by their literals through `id`.
    fn find(args: &serde_json::Value, id: impl Fn(&str) -> Option<u32>) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the invoke driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let format = Format::of_args(args)?;
        let (open, close) = format.think();
        Ok(Self {
            stops: format
                .stops()
                .iter()
                .map(|s| id(s))
                .collect::<Result<_, _>>()?,
            think: (id(open)?, id(close)?),
            tags: match format {
                Format::MiniCpm => Some(Tags {
                    function: id(minicpm::FUNCTION)?,
                    function_end: id(minicpm::FUNCTION_END)?,
                    param: id(minicpm::PARAM)?,
                    param_end: id(minicpm::PARAM_END)?,
                }),
                _ => None,
            },
            format,
        })
    }
}

/// Forced calls under way ([`marked`]), with the grammars between the tags.
struct MarkedCalls {
    marked: Marked,
    grammars: Vec<Grammar>,
    /// What holds the text now being written.
    matcher: Option<Matcher>,
    /// The words of a mask.
    words: usize,
    /// The model's stops, and whether one ended the turn.
    stops: Vec<u32>,
    ended: bool,
}

impl MarkedCalls {
    fn new(sources: &[String], tags: Tags, stops: &[u32], one: bool) -> Result<Self, String> {
        let grammars = sources
            .iter()
            .map(|source| compat::guide::calls(source))
            .collect::<Result<Vec<_>, _>>()?;
        let mut calls = Self {
            marked: Marked::new(tags, stops.to_vec(), one),
            grammars,
            matcher: None,
            words: 0,
            stops: stops.to_vec(),
            ended: false,
        };
        calls.hold();
        // A call starts in a text, whose grammar's mask says how long one is.
        calls.words = calls.matcher.as_ref().map_or(0, |m| m.mask().len());
        Ok(calls)
    }

    fn hold(&mut self) {
        self.matcher = match self.marked.need() {
            Need::Text { what, until } => Some(Matcher::new(&self.grammars[what as usize], &until)),
            Need::Tokens(_) => None,
        };
    }
}

impl Hold for MarkedCalls {
    fn mask(&self) -> Vec<u32> {
        match (&self.matcher, self.marked.need()) {
            (Some(matcher), _) => matcher.mask(),
            (None, Need::Tokens(allowed) | Need::Text { until: allowed, .. }) => {
                only(&allowed, self.words)
            }
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        if let Some(matcher) = &self.matcher {
            matcher
                .accept_tokens(&[token])
                .map_err(|e| format!("token {token} rejected: {e:?}"))?;
            if !matches!(self.marked.need(), Need::Text { until, .. } if until.contains(&token)) {
                return Ok(());
            }
        }
        self.marked.take(token)?;
        self.ended = self.stops.contains(&token);
        self.hold();
        Ok(())
    }

    fn ended(&self) -> bool {
        self.ended
    }
}

/// A packed bitmask of `words` words that allows `ids` alone.
fn only(ids: &[u32], words: usize) -> Vec<u32> {
    let mut mask = vec![0; words];
    for &id in ids {
        mask[id as usize / 32] |= 1 << (id % 32);
    }
    mask
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.stops.as_slice();
    compat::guide::guide(req, stops, |callable, one| {
        let forced = model
            .format
            .forced(callable, one)
            .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
        let source = match (forced, model.tags) {
            (Forced::Text(source), _) => source,
            (Forced::Marked(sources), Some(tags)) => {
                let calls = MarkedCalls::new(&sources, tags, stops, one)?;
                return Ok(Guide::by(calls));
            }
            (Forced::Marked(_), None) => {
                return Err("this model's calls have no tokens to hold them by".into());
            }
        };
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
    ) -> Result<Opened<Named<Demux, Held>>, ApiError> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| protocol.invalid(e);
        let guide = guide(req, self).map_err(invalid)?;
        // As the release's tokenizer encodes a text: past its first token,
        // where it has one.
        let bos = self.format.bos().and_then(inferlet::tokenizer::token_id);
        let text = |raw: &str| compat::prompt::after_bos(raw, bos, inferlet::model::encode);
        let prompt =
            compat::prompt::build(req, text, |_| self.format.write(req)).map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let thinking = !raw && self.format.cue_opens(req);
        let guide = past_thinking(req, guide, thinking.then_some(self.think.1));
        let callable = !req.callable_tools().is_empty();
        let mut demux = demux(Text::model, self, thinking, callable);
        if raw {
            demux.verbatim();
        }
        let read = reader(demux, self.format, host, req);
        Ok(Opened {
            prompt,
            guide,
            read,
        })
    }
}

/// The answer `demux` reads, each call's arguments typed by `format` and the
/// request's tools' schemas.
fn reader(demux: Demux, format: Format, host: &Host, req: &ChatRequest) -> Named<Demux, Held> {
    let tools = req.tools.clone();
    let calls: Held = Box::new(move |name, arguments| {
        let arguments = format.typed(&name, arguments, &tools);
        vec![(name, arguments)]
    });
    Named::calls(demux, host, req, calls)
}

/// What reads the answer: a thinking block, and one block of calls that ends
/// the turn.
fn demux(text: fn() -> Text, model: &Model, thinking: bool, tools: bool) -> Demux {
    let protocol = Protocol {
        think_open: vec![model.think.0],
        think_close: model.think.1,
        starts_inside: thinking,
        call_open: String::new(),
        call_close: String::new(),
        quoted: false,
        parse: |_| None,
        hold: Vec::new(),
    };
    let mut demux = Demux::new(text, protocol, tools);
    demux.turn_calls(model.format.turn_calls());
    demux
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model(format: Format) -> Model {
        Model {
            format,
            stops: vec![3],
            think: (1, 2),
            tags: None,
        }
    }

    /// An answer read: the model's tokens by number, its text single bytes
    /// past 256.
    fn read(format: Format, thinking: bool, answer: &[(u32, &str)]) -> compat::turn::Answer {
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![
            json!({"function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}}}}})
            .to_string(),
        ];
        let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
        let demux = demux(text, &model(format), thinking, true);
        let mut tokens = Vec::new();
        for &(token, text) in answer {
            if token != 0 {
                tokens.push(token);
            }
            for byte in text.bytes() {
                tokens.push(256 + u32::from(byte));
            }
        }
        compat::turn::answer(&req, |host| reader(demux, format, host, &req), tokens, None)
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let dots = "\n\nOn it.\n<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\n1\n</parameter>\n</invoke>\n</dots_function_call>\n<dots_function_call>\n<invoke name=\"f\">\n</invoke>\n</dots_function_call>";
        let ernie = "On it.<ernie:tool_call>\n<invoke name=\"f\"><parameter name=\"a\">1</parameter></invoke>\n<invoke name=\"f\"></invoke>\n</ernie:tool_call>";
        let gigachat = "\n\nOn it.\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"f\">\n<｜GCML｜parameter name=\"a\" string=\"true\">1</｜GCML｜parameter>\n</｜GCML｜invoke>\n<｜GCML｜invoke name=\"f\">\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
        let minicpm = "\n\nOn it.\n<function name=\"f\"><param name=\"a\"><![CDATA[1]]></param></function>\n<function name=\"f\"></function>";
        for (format, out) in [
            (
                Format::Dots,
                read(Format::Dots, false, &[(1, "\nwhy\n"), (2, dots)]),
            ),
            (
                Format::Ernie,
                read(Format::Ernie, true, &[(0, "why\n"), (2, ernie)]),
            ),
            (
                Format::GigaChat,
                read(Format::GigaChat, true, &[(0, "why"), (2, gigachat)]),
            ),
            (
                Format::MiniCpm,
                read(Format::MiniCpm, true, &[(0, "why\n"), (2, minicpm)]),
            ),
        ] {
            assert_eq!(out.reasoning, "why");
            assert_eq!(out.content.trim_end(), "On it.", "{format:?}");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            let want = [("f", r#"{"a":"1"}"#), ("f", "{}")];
            assert_eq!(calls, want, "{format:?}");
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "minicpm"});
        for lacks in ["<|im_end|>", "</think>", minicpm::PARAM] {
            let Err(refused) = Model::find(&args, |t| (t != lacks).then_some(7)) else {
                panic!("found");
            };
            assert!(refused.contains(lacks), "{refused}");
        }
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
