//! The INTELLECT driver: INTELLECT-4 chat over the OpenAI, Anthropic and
//! Gemini APIs, every part of a turn between tags that are tokens
//! ([`template`]).
//!
//! Its `main` reads each request and serves it by [`compat::turn`]: the
//! prompt is the format's ([`template`]), the answer read by its
//! [`demux`](template::demux).

pub use compat::formats::intellect as template;

use compat::guide::Format as Answer;
use compat::turn::{Held, Named, Opened};
use compat::{ApiError, ChatProtocol, ChatRequest, Host};
use inferlet::grammar::{Grammar, Matcher};
use inferlet::guide::{Guide, Hold};
use inferlet::tokenizer::token_id;

use crate::template::STOPS;
use crate::template::demux::{Demux, Marks};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load).await?;
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// The tokens of the loaded model's turns.
struct Model {
    stops: Vec<u32>,
    marks: Marks,
}

/// Where a held answer stands.
#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    /// The model reasons, till the element the answer is held in opens.
    Free,
    /// One of the tokens [`Framed::next`] holds.
    Tag,
    /// Text under a grammar, till the tag that closes it.
    Text,
    Ended,
}

/// An answer held between its tags: a document in a user element, or calls
/// in tool elements.
struct Framed {
    marks: Marks,
    /// The document's, or the tools' names, an argument's name and its value.
    grammars: Vec<Grammar>,
    calls: bool,
    /// One call alone.
    one: bool,
    at: At,
    /// The tags that may come next.
    next: Vec<u32>,
    /// What holds the text now being written, and the tag it closes on.
    text: Option<(Matcher, u32)>,
    /// Inside an argument.
    arg: bool,
    /// The words of a mask.
    words: usize,
}

impl Framed {
    fn new(marks: Marks, grammars: Vec<Grammar>, calls: bool, one: bool) -> Self {
        let words = Matcher::new(&grammars[0], &[marks.end]).mask().len();
        Self {
            marks,
            grammars,
            calls,
            one,
            at: At::Free,
            next: Vec::new(),
            text: None,
            arg: false,
            words,
        }
    }

    fn tags(&mut self, next: &[u32]) {
        self.at = At::Tag;
        self.next = next.to_vec();
        self.text = None;
    }

    fn held(&mut self, grammar: usize, close: u32) {
        self.at = At::Text;
        self.text = Some((Matcher::new(&self.grammars[grammar], &[close]), close));
    }

    /// Past the tag `token`.
    fn past(&mut self, token: u32) {
        let m = self.marks;
        match token {
            t if t == m.end => self.at = At::Ended,
            t if t == m.user[0] => self.tags(&[m.content[0]]),
            t if t == m.user[1] => self.tags(&[m.end]),
            t if t == m.tool[0] => self.tags(&[m.name[0]]),
            t if t == m.tool[1] && self.one => self.tags(&[m.end]),
            t if t == m.tool[1] => self.tags(&[m.tool[0], m.end]),
            t if t == m.name[0] => self.held(usize::from(self.arg), m.name[1]),
            t if t == m.name[1] => self.tags(&[m.content[0]]),
            t if t == m.arg[0] => {
                self.arg = true;
                self.tags(&[m.name[0]]);
            }
            t if t == m.arg[1] => {
                self.arg = false;
                self.tags(&[m.arg[0], m.content[1]]);
            }
            t if t == m.content[0] && !self.calls => self.held(0, m.content[1]),
            t if t == m.content[0] && self.arg => self.held(2, m.content[1]),
            t if t == m.content[0] => self.tags(&[m.arg[0], m.content[1]]),
            _ if !self.calls => self.tags(&[m.user[1]]),
            _ if self.arg => self.tags(&[m.arg[1]]),
            _ => self.tags(&[m.tool[1]]),
        }
    }
}

impl Hold for Framed {
    fn mask(&self) -> Vec<u32> {
        match (&self.text, self.at) {
            (Some((matcher, _)), _) => matcher.mask(),
            (None, At::Tag) => compat::guide::only(&self.next, self.words),
            _ => Vec::new(),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        let m = self.marks;
        match self.at {
            At::Free => {
                let opens = if self.calls { m.tool[0] } else { m.user[0] };
                if token == opens || token == m.end {
                    self.past(token);
                }
            }
            At::Tag if !self.next.contains(&token) => {
                return Err(format!("token {token} is no tag that may come here"));
            }
            At::Tag => self.past(token),
            At::Text => {
                if let Some((matcher, close)) = &self.text {
                    let closes = token == *close;
                    matcher
                        .accept_tokens(&[token])
                        .map_err(|e| format!("token {token} rejected: {e:?}"))?;
                    if closes {
                        self.past(token);
                    }
                }
            }
            At::Ended => {}
        }
        Ok(())
    }

    fn ended(&self) -> bool {
        self.at == At::Ended
    }
}

impl Model {
    fn load(args: &serde_json::Value, _time: u64) -> Result<Self, String> {
        template::check(&inferlet::meta::meta_value()?, args)?;
        let id = |literal: &str| {
            token_id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the INTELLECT driver serves models whose \
                     tokenizer writes turns with it"
                )
            })
        };
        Ok(Self {
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            marks: Marks::find(id)?,
        })
    }

    /// The grammar a request holds the output to, live.
    fn guide(&self, req: &ChatRequest) -> Result<Option<Guide>, String> {
        if let Some(forced) = compat::guide::forced(req)? {
            let names: Vec<String> = forced
                .tools()?
                .iter()
                .filter_map(|tool| {
                    let tool: serde_json::Value = serde_json::from_str(tool).ok()?;
                    let name = tool["function"]["name"].as_str();
                    let name = name.or_else(|| tool["name"].as_str())?;
                    Some(serde_json::Value::from(name).to_string())
                })
                .collect();
            if names.is_empty() {
                return Err("tool_choice forces a call, but no tool in `tools` has a name".into());
            }
            let grammars = [
                format!("root ::= {}", names.join(" | ")),
                "root ::= [A-Za-z0-9_.-]+".to_string(),
                "root ::= ([^<] | \"<\")*".to_string(),
            ]
            .iter()
            .map(|source| compat::guide::calls(source))
            .collect::<Result<_, _>>()?;
            let framed = Framed::new(self.marks, grammars, true, forced.one);
            return Ok(Some(Guide::by(framed)));
        }
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        Ok(match compat::guide::format(req)? {
            Answer::Text => None,
            // A document ends where the element it is said in does, too.
            Answer::Tag(tag) => {
                let ends = [self.stops.as_slice(), &[self.marks.content[1]]].concat();
                Some(compat::guide::tag(tag, ends))
            }
            Answer::Document(grammar) if raw => Some(Guide::whole(&grammar, &self.stops)),
            Answer::Document(grammar) => {
                let framed = Framed::new(self.marks, vec![grammar], false, true);
                Some(Guide::by(framed))
            }
        })
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Demux, Held>>, ApiError> {
        // A grammar that cannot be built and a conversation the format cannot
        // hold are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| protocol.invalid(e);
        let guide = self.guide(req).map_err(invalid)?;
        let prompt = compat::prompt::build(req, compat::prompt::as_is, |_| template::write(req))
            .map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let bytes = |token| inferlet::model::token_bytes(&[token]).concat();
        let tools = req.tools.clone();
        let calls: Held = Box::new(move |name, arguments| {
            compat::tagged::one(template::typed, name, &arguments, &tools)
        });
        Ok(Opened {
            prompt,
            guide,
            read: Named::calls(Demux::new(self.marks, bytes, raw), host, req, calls),
        })
    }
}
