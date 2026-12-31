//! The driver of a family whose answer is a thinking block between two
//! tokens and tool calls between tags (or one block of them that ends the
//! turn): GLM, MiMo, Nemotron, Hunyuan, MiniMax and LFM. A family states
//! what is its own ([`Family`]); [`serve`] does the rest, a turn served by
//! [`crate::turn`].

use inferlet::demux::{Demux, Event, Protocol, Text, TurnCalls};
use inferlet::guide::Guide;
use inferlet::media;
use inferlet::pieces::Pieces;
use serde_json::Value;

use crate::turn::{Held, Named, Opened, Unnamed, past_thinking};
use crate::{ApiError, ChatProtocol, ChatRequest, Host};

/// What reads one call's name and arguments out of the text between its
/// tags.
pub type Parse = fn(&str) -> Option<(String, String)>;

/// How a family's answer spells its calls.
#[derive(Clone)]
pub enum CallSyntax {
    /// Each call between `open` and `close`, its name and arguments read by
    /// `parse`.
    Tagged {
        open: &'static str,
        close: &'static str,
        parse: Parse,
    },
    /// One block of calls that ends the turn.
    Turn(TurnCalls),
}

/// What a family states of itself: its template, as the route's `args`
/// name it, and how its answer reads.
pub trait Family: Clone + 'static {
    /// The driver's name, as a refusal names it.
    const DRIVER: &'static str;
    /// The literals of the tokens that end the model's turn.
    const STOPS: &'static [&'static str];

    /// [`Self::STOPS`], where every release of the family spells them so.
    fn stops(&self) -> &'static [&'static str] {
        Self::STOPS
    }

    /// The literal of the token that opens its calls, where one ends the
    /// thinking block it stands in.
    fn calls_end_thinking(&self) -> Option<&'static str> {
        None
    }
    /// The template places a system message's and a tool result's pictures
    /// too, not a user's alone.
    const PICTURED: bool = false;
    /// A completion's text opens on the tokenizer's bos, where it has one;
    /// otherwise it is put as it came.
    const OPENS_ON_BOS: bool = false;

    /// The template the model's meta `model` states, under the fields its
    /// route's `args` state; what the driver does not read is refused by
    /// name.
    ///
    /// # Errors
    ///
    /// A format the model states that the driver does not hold, or `args`
    /// the driver does not read.
    fn stated(model: &Value, args: &Value) -> Result<Self, String>;

    /// The literals that open and close a thinking block; `None` for a
    /// release that thinks in none.
    fn think(&self) -> Option<(&'static str, &'static str)>;

    /// Whether the cue leaves the generation inside a thinking block.
    fn cue_opens(&self, req: &ChatRequest) -> bool;

    /// The conversation and the cue, each picture it reads kept in
    /// `images`.
    ///
    /// # Errors
    ///
    /// What the template cannot hold.
    fn write(&self, req: &ChatRequest, images: &mut Vec<media::Picture>) -> Result<Pieces, String>;

    /// The grammar a forced call is held to: calls to the tools named.
    fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String>;

    /// How the answer spells its calls.
    fn calls(&self) -> CallSyntax;

    /// The calls one read call stands for, its arguments typed by the
    /// request's `tools`.
    fn held(&self, name: String, arguments: String, tools: &[String]) -> Vec<(String, String)>;

    /// A close of the thinking block where none is open is no content: the
    /// release answers a cue that opens none by closing it.
    fn closes_unopened(&self) -> bool {
        false
    }
}

/// A request served by the family `F`, its model loaded from `args`.
pub async fn serve<F: Family>(req: inferlet::Request, args: Value) -> inferlet::Response {
    let (call, model) = match crate::turn::open(&req, &args, F::PICTURED, Model::<F>::load).await {
        Ok(opened) => opened,
        Err(answered) => return answered,
    };
    crate::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    })
    .await
}

/// What the template says of the loaded model.
pub struct Model<F> {
    pub family: F,
    /// The tokens that end its turn.
    pub stops: Vec<u32>,
    /// The tokens that open and close a thinking block, where it thinks.
    pub think: Option<(u32, u32)>,
    /// The token that opens its calls, and ends its thinking.
    pub calls_open: Option<u32>,
    /// The token a completion's text opens on, where it opens on one.
    pub bos: Option<u32>,
}

impl<F: Family> Model<F> {
    fn load(args: &Value, _time: u64) -> Result<Self, String> {
        // The release's form of the template: its model's fact, never the
        // request's.
        let meta = inferlet::meta::meta_value()?;
        let mut model = Self::find(&meta, args, inferlet::tokenizer::token_id)?;
        if F::OPENS_ON_BOS {
            model.bos = inferlet::model::role("bos");
        }
        Ok(model)
    }

    /// The model its meta `meta` and its route's `args` state, its tokens
    /// found by their literals through `id`.
    ///
    /// # Errors
    ///
    /// `args` the family refuses, or a token the tokenizer lacks.
    pub fn find(
        meta: &Value,
        args: &Value,
        id: impl Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the {} driver serves models whose \
                     tokenizer marks turns with it",
                    F::DRIVER
                )
            })
        };
        let family = F::stated(meta, args)?;
        let think = match family.think() {
            Some((open, close)) => Some((id(open)?, id(close)?)),
            None => None,
        };
        Ok(Self {
            stops: (family.stops().iter().map(|s| id(s))).collect::<Result<_, _>>()?,
            think,
            calls_open: family.calls_end_thinking().map(id).transpose()?,
            family,
            bos: None,
        })
    }

    /// The grammar a request holds the output to, live.
    fn guide(&self, req: &ChatRequest) -> Result<Option<Guide>, String> {
        let stops = self.stops.as_slice();
        crate::guide::guide(req, stops, |callable, one| {
            let source = self
                .family
                .tool_call_grammar(callable, one)
                .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
            let grammar = crate::guide::calls(&source)?;
            Ok(Guide::whole(&grammar, stops))
        })
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Unopened, Held>>, ApiError> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| protocol.invalid(e);
        let guide = self.guide(req).map_err(invalid)?;
        let text = |raw: &str| {
            if F::OPENS_ON_BOS {
                crate::prompt::after_bos(raw, self.bos, inferlet::model::encode)
            } else {
                crate::prompt::as_is(raw)
            }
        };
        let prompt = crate::prompt::build(req, text, |images| self.family.write(req, images))
            .map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let thinking = !raw && self.family.cue_opens(req);
        let close = self.think.map(|(_, close)| close).filter(|_| thinking);
        let guide = past_thinking(req, guide, close);
        let callable = !req.callable_tools().is_empty();
        let mut demux = self.demux(Text::model, thinking, callable);
        if raw {
            demux.verbatim();
        }
        // A raw prompt's answer is text throughout.
        let unopened = self.think.filter(|_| !raw && self.family.closes_unopened());
        let read = self.reader(demux, unopened, thinking, host, req);
        Ok(Opened {
            prompt,
            guide,
            read,
        })
    }

    /// What reads the answer: a thinking block, and its calls.
    pub fn demux(&self, text: fn() -> Text, thinking: bool, tools: bool) -> Demux {
        let syntax = self.family.calls();
        let (open, close, parse): (&str, &str, Parse) = match &syntax {
            CallSyntax::Tagged { open, close, parse } => (open, close, *parse),
            CallSyntax::Turn(_) => ("", "", |_| None),
        };
        let protocol = Protocol {
            think_open: self.think.iter().map(|think| think.0).collect(),
            think_close: self.think.map_or(0, |think| think.1),
            starts_inside: thinking,
            call_open: open.into(),
            call_close: close.into(),
            quoted: false,
            parse,
            hold: if open.is_empty() {
                Vec::new()
            } else {
                vec![open.into()]
            },
        };
        let mut demux = Demux::new(text, protocol, tools);
        if let CallSyntax::Turn(calls) = syntax {
            demux.turn_calls(calls);
        }
        if let Some(token) = self.calls_open.filter(|_| tools) {
            demux.calls_end_thinking(token);
        }
        demux
    }

    /// The answer `demux` reads, past a close of the block `unopened` names
    /// where none is open (`inside`, the cue opened one), each call as the
    /// family holds it by the request's tools.
    pub fn reader(
        &self,
        demux: Demux,
        unopened: Option<(u32, u32)>,
        inside: bool,
        host: &Host,
        req: &ChatRequest,
    ) -> Named<Unopened, Held> {
        let tools = req.tools.clone();
        let family = self.family.clone();
        let calls: Held = Box::new(move |name, arguments| family.held(name, arguments, &tools));
        let demux = Unopened {
            demux,
            think: unopened,
            inside,
        };
        Named::calls(demux, host, req, calls)
    }
}

/// An answer's demux, a close of the thinking block where none is open
/// dropped ([`Family::closes_unopened`]).
pub struct Unopened {
    demux: Demux,
    /// The block's tokens, where such a close is dropped, and whether the
    /// block is open.
    think: Option<(u32, u32)>,
    inside: bool,
}

impl Unnamed for Unopened {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        if let Some((open, close)) = self.think {
            if token == close && !std::mem::take(&mut self.inside) {
                return Vec::new();
            }
            self.inside |= token == open;
        }
        self.demux.feed(token)
    }

    fn finish(&mut self, _stopped: bool) -> Vec<Event> {
        self.demux.finish()
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.demux.reasoning_text)
    }
}

/// [`Family::held`] for a family whose call is one call: its arguments
/// typed by `typed`.
pub fn one(
    typed: fn(&str, &str, &[String]) -> String,
    name: String,
    arguments: &str,
    tools: &[String],
) -> Vec<(String, String)> {
    let arguments = typed(&name, arguments, tools);
    vec![(name, arguments)]
}
