//! The invoke driver: dots3, ERNIE 5.5, GigaChat 4 and MiniCPM5 chat over the
//! OpenAI, Anthropic and Gemini APIs. The releases share how a call is
//! spelled, an element that names the tool around one for each argument
//! ([`calls`]); each writes its prompt its own way, and the deployment's
//! `driver_args` say whose ([`template::Format`]).
//!
//! `main` reads the gateway's envelope into a request ([`inferlet_wire`]),
//! renders its prompt ([`template`], [`prompt`]), and generates each choice
//! in one flat loop over [`inferlet::step`]: fire, take a token, classify it
//! ([`inferlet::demux`]), stop where the turn ends, and send the frames the
//! wire's stream functions answer. Nothing calls back into it.

pub mod calls;
pub mod dots;
pub mod ernie;
pub mod gigachat;
pub mod marked;
pub mod minicpm;
pub mod prompt;
pub mod relay;
pub mod template;
pub mod typescript;

use std::cell::RefCell;

use inferlet::demux::{Demux, Event, Protocol, Text};
use inferlet::eta::Pipeline;
use inferlet::grammar::{Grammar, Matcher};
use inferlet::holdback::HoldBack;
use inferlet::step;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Envelope, Finish, Finished, Frame, Host,
    Logprob, LogprobsMode, ResponseFormat, Token, ToolCall, ToolChoice, call_id, emit_error,
    emit_json, parse_chat, sse_content, sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs,
    sse_prompt_tokens, sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};

use crate::marked::{Marked, Need, Tags};
use crate::relay::Relay;
use crate::template::{Forced, Format};

/// How a fire refused because the host stopped the process reads: this,
/// then the reason. The runtime's `policy::STOPPED`.
const STOPPED: &str = "stopped by policy: ";

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    let envelope = Envelope::parse(&input).map_err(|e| emit_error(ApiError::openai(e, None)))?;
    let (protocol, req) = parse_chat(&envelope).map_err(emit_error)?;
    let short_id = match &envelope.continuation {
        Some(continued) => continued.id.clone(),
        None => inferlet::runtime::instance_id()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(12)
            .collect(),
    };
    let host = Host {
        short_id: short_id.clone(),
        created: envelope.time,
        model: inferlet::model::name(),
        prefix_tokens: 0,
    };
    let n = req.options.n;
    // Several choices generate side by side: their frames go out plain.
    let (continuable, continues) = if n > 1 {
        (false, None)
    } else {
        (envelope.continuable, envelope.continuation.clone())
    };
    let relay = RefCell::new(Relay::new(continuable, continues.as_ref(), short_id));
    // The release's form of the template: its model's fact, never the request's.
    let model =
        Model::load(&envelope.driver_args).map_err(|e| emit_error(ApiError::openai_server(e)))?;
    let continued = continues.map(|c| c.tokens).unwrap_or_default();

    let outcomes = join_all((0..n).map(|index| {
        let choice = req.choice_request(index);
        let (protocol, host, model, relay) = (&protocol, &host, &model, &relay);
        let continued = &continued;
        async move { generate(protocol, choice, host, model, relay, continued).await }
    }))
    .await
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;

    if protocol.streams(&req) {
        relay
            .borrow_mut()
            .send(sse_done(&protocol, &req, &host, &outcomes));
        return Ok(String::new());
    }
    Ok(emit_json(&protocol, &req, &host, &outcomes))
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
    fn load(driver_args: &serde_json::Value) -> Result<Self, String> {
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
                    "this tokenizer has no `{literal}`; the invoke driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        let format = Format::of_args(driver_args)?;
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

/// The model's text for one token, as a logprob names it.
fn token(id: u32) -> Token {
    Token::new(id, inferlet::model::decode(&[id]).unwrap_or_default())
}

fn logprob(lp: step::Logprob) -> Logprob {
    Logprob {
        logprob: lp.logprob,
        top: lp.top.into_iter().map(|(id, p)| (token(id), p)).collect(),
        rank: lp.rank,
    }
}

fn sampling(req: &ChatRequest) -> step::Sampling {
    let s = &req.sampling;
    step::Sampling {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        seed: s.seed.unwrap_or_else(step::fresh_seed),
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
        repetition_penalty: s.repetition_penalty,
        min_p: s.min_p,
        logprobs: s.logprobs,
        logprobs_mode: match s.logprobs_mode {
            LogprobsMode::RawLogprobs => step::LogprobsMode::RawLogprobs,
            LogprobsMode::RawLogits => step::LogprobsMode::RawLogits,
            LogprobsMode::ProcessedLogprobs => step::LogprobsMode::ProcessedLogprobs,
            LogprobsMode::ProcessedLogits => step::LogprobsMode::ProcessedLogits,
        },
        prompt_logprobs: s.prompt_logprobs,
    }
}

/// What holds the output, fire by fire: a grammar's matcher, or a grammar
/// that holds only after a trigger (a structural tag), free stretches and
/// all, so it goes a fire at a time throughout.
enum Guide {
    /// A grammar over the whole answer. It ends at a stop token, which its
    /// mask allows once the grammar could end: a grammar that could end may
    /// also go on (`1`, of an integer, to `12`), and which is the model's
    /// choice.
    Matcher {
        matcher: Matcher,
        stops: Vec<u32>,
        ended: bool,
    },
    Trigger(Trigger),
    /// Calls whose tags are held by id, a grammar between two.
    Marked(Box<MarkedCalls>),
    /// A grammar that holds only once the thinking block the cue opened
    /// closes (on `close`): a forced call is the answer after the
    /// reasoning, not the reasoning itself.
    Held {
        close: u32,
        then: Box<Guide>,
    },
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
            .map(|source| Grammar::from_ebnf(source).map_err(|e| format!("tool grammar: {e:?}")))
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
}

/// A packed bitmask of `words` words that allows `ids` alone.
fn only(ids: &[u32], words: usize) -> Vec<u32> {
    let mut mask = vec![0; words];
    for &id in ids {
        mask[id as usize / 32] |= 1 << (id % 32);
    }
    mask
}

impl Guide {
    fn whole(matcher: Matcher, stops: Vec<u32>) -> Self {
        Self::Matcher {
            matcher,
            stops,
            ended: false,
        }
    }

    /// The tokens allowed next as a packed bitmask, empty for any.
    fn mask(&self) -> Vec<u32> {
        match self {
            Self::Matcher { matcher, .. } => matcher.mask(),
            Self::Trigger(t) => trigger::mask(t),
            Self::Marked(m) => m.mask(),
            Self::Held { .. } => Vec::new(),
        }
    }

    /// The guide after `token`: a held grammar holds from past the token
    /// that closes the block on.
    fn accept(self, token: u32) -> Result<Self, String> {
        match self {
            Self::Held { close, then } => Ok(if token == close {
                *then
            } else {
                Self::Held { close, then }
            }),
            Self::Matcher { matcher, stops, .. } => {
                matcher
                    .accept_tokens(&[token])
                    .map_err(|e| format!("advance grammar: token {token} rejected: {e:?}"))?;
                let ended = stops.contains(&token);
                Ok(Self::Matcher {
                    matcher,
                    stops,
                    ended,
                })
            }
            Self::Trigger(mut t) => {
                trigger::accept(&mut t, token).map_err(|e| format!("advance grammar: {e}"))?;
                Ok(Self::Trigger(t))
            }
            Self::Marked(mut m) => {
                m.accept(token)
                    .map_err(|e| format!("advance grammar: {e}"))?;
                Ok(Self::Marked(m))
            }
        }
    }

    /// The grammar ended the turn, a stop token accepted: nothing may follow
    /// it, whatever the request does with stops (a trigger's never does).
    fn is_terminated(&self) -> bool {
        match self {
            Self::Matcher { ended, .. } => *ended,
            Self::Marked(m) => m.ended,
            Self::Trigger(_) | Self::Held { .. } => false,
        }
    }
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, model: &Model) -> Result<Option<Guide>, String> {
    let stops = model.stops.as_slice();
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
        let forced = model
            .format
            .forced(&callable, one)
            .ok_or("tool_choice forces a call, but no tool in `tools` has a name")?;
        let source = match (forced, model.tags) {
            (Forced::Text(source), _) => source,
            (Forced::Marked(sources), Some(tags)) => {
                let calls = MarkedCalls::new(&sources, tags, stops, one)?;
                return Ok(Some(Guide::Marked(Box::new(calls))));
            }
            (Forced::Marked(_), None) => {
                return Err("this model's calls have no tokens to hold them by".into());
            }
        };
        let grammar = Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}"))?;
        return Ok(Some(Guide::whole(
            Matcher::new(&grammar, stops),
            stops.to_vec(),
        )));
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
            ends.extend(stops);
            let tag = Trigger::new(structures, tag.triggers.clone(), ends);
            return Ok(Some(Guide::Trigger(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    Ok(Some(Guide::whole(
        Matcher::new(&grammar, stops),
        stops.to_vec(),
    )))
}

/// A choice's generation: plain fires, or a block drafter's rounds.
enum Generation {
    Plain(Box<step::Run>),
    Drafted {
        m: Box<step::Dflash>,
        /// The last token: the next round drafts after it.
        anchor: u32,
        /// The prefill's token is not yet handed out.
        first: bool,
    },
}

/// The tokens so far, read: content on its way out passes the stop-sequence
/// filter, and what the filter lets through is the content.
struct Output {
    demux: Demux,
    format: Format,
    /// The response's short id and the request's choice, which name its calls.
    short_id: String,
    choice: u32,
    /// The request's, whose schemas say what a call's values are.
    tools: Vec<String>,
    tool_calls: Vec<ToolCall>,
    stops: HoldBack,
    include_stop: bool,
    content: String,
    finish: Option<Finish>,
    stop_sequence: Option<String>,
    stop_token: Option<u32>,
}

/// Where a choice's events go: its stream's frames, out through the relay.
struct Sink<'a> {
    stream: Option<ChatStream>,
    relay: &'a RefCell<Relay>,
}

impl Sink<'_> {
    fn send(&mut self, frames: Vec<Frame>) {
        if !frames.is_empty() {
            self.relay.borrow_mut().send(frames);
        }
    }

    fn event(&mut self, frames: impl FnOnce(&mut ChatStream) -> Vec<Frame>) {
        if let Some(s) = self.stream.as_mut() {
            let frames = frames(s);
            self.send(frames);
        }
    }
}

impl Output {
    fn new(req: &ChatRequest, demux: Demux, format: Format, short_id: &str) -> Self {
        Self {
            demux,
            format,
            short_id: short_id.into(),
            choice: req.choice,
            tools: req.tools.clone(),
            tool_calls: Vec::new(),
            stops: HoldBack::new(req.stop.clone()),
            include_stop: req.include_stop_str_in_output,
            content: String::new(),
            finish: None,
            stop_sequence: None,
            stop_token: None,
        }
    }

    /// One token classified and out, content through the stop filter:
    /// whether a stop sequence ended the content.
    fn feed(&mut self, token: u32, sink: &mut Sink) -> bool {
        let events = self.demux.feed(token);
        self.deliver(events, sink)
    }

    fn deliver(&mut self, events: Vec<Event>, sink: &mut Sink) -> bool {
        for event in events {
            match event {
                Event::Text(text) => {
                    let released = self.stops.push(&text);
                    self.text(&released.text, sink);
                    if let Some(hit) = released.hit {
                        let marker = self.stops.marker(hit).to_string();
                        if self.include_stop {
                            self.text(&marker, sink);
                        }
                        self.finish = Some(Finish::StopSequence);
                        self.stop_sequence = Some(marker);
                        return true;
                    }
                }
                Event::Reasoning(text) => sink.event(|s| sse_reasoning(s, &text)),
                Event::ReasoningEnd => sink.event(sse_reasoning_end),
                Event::ToolCall { name, arguments } => {
                    let call = ToolCall {
                        id: call_id(&self.short_id, self.choice, self.tool_calls.len()),
                        arguments: self.format.typed(&name, arguments, &self.tools),
                        name,
                    };
                    sink.event(|s| sse_tool_call(s, &call));
                    self.tool_calls.push(call);
                }
            }
        }
        false
    }

    /// The generation ended: what was held goes out, calls among it.
    fn end(&mut self, sink: &mut Sink) {
        if self.stop_sequence.is_some() {
            return;
        }
        let held = self.demux.finish();
        if !self.deliver(held, sink) {
            let rest = self.stops.flush();
            self.text(&rest, sink);
        }
    }

    fn text(&mut self, text: &str, sink: &mut Sink) {
        if !text.is_empty() {
            self.content.push_str(text);
            sink.event(|s| sse_content(s, text));
        }
    }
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

/// One choice, start to finish: its prompt, its generation a token at a
/// time, and the frames it streams on the way.
async fn generate(
    protocol: &ChatProtocol,
    req: ChatRequest,
    host: &Host,
    model: &Model,
    relay: &RefCell<Relay>,
    continued: &[u32],
) -> Result<Finished, String> {
    let streaming = protocol.streams(&req);
    // Ahead of the stream's first frame: a grammar that cannot be built and
    // a conversation the template refuses are the request's mistakes, a
    // 400 in its protocol's shape.
    let invalid = |e: String| emit_error(protocol.invalid(e));
    let mut matcher = guide(&req, model).map_err(invalid)?;
    let mut prompt = prompt::build(&req, model.format).map_err(invalid)?;
    let prompt_len = prompt.tokens.len();
    let mut sink = Sink {
        stream: streaming.then(|| ChatStream::new(protocol, &req, host)),
        relay,
    };
    if let Some(s) = sink.stream.as_mut() {
        let frames = sse_start(s, prompt_len);
        sink.send(frames);
    }
    // A turn continued here goes on after what the client was sent.
    prompt.tokens.extend_from_slice(continued);
    let mut generated = continued.len();
    let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
    let thinking = !raw && model.format.cue_opens(&req);
    // A grammar that holds from the first token (a forced call, a JSON
    // response_format) under a cue that opened a thinking block: the model
    // reasons first, and the answer is held to the grammar once the block
    // closes (as vLLM holds a guided answer past the reasoning). A
    // structural tag waits for its own triggers, and a raw prompt has no
    // cue: its answer is held from the first token.
    let whole = req.forces_tool_call()
        || matches!(
            req.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
        );
    if whole && thinking {
        matcher = matcher.map(|then| Guide::Held {
            close: model.think.1,
            then: Box::new(then),
        });
    }
    let callable = !req.callable_tools().is_empty();
    let mut demux = demux(Text::model, model, thinking, callable);
    if raw {
        demux.verbatim();
    }
    let mut out = Output::new(&req, demux, model.format, &host.short_id);
    let ids = req.return_token_ids;
    let prompt_token_ids = if ids {
        prompt.tokens[..prompt_len].to_vec()
    } else {
        Vec::new()
    };
    if ids && let Some(s) = sink.stream.as_mut() {
        sse_prompt_tokens(s, &prompt_token_ids);
    }
    let mut token_ids: Vec<u32> = Vec::new();
    // What the client was sent passes through the decoders, the stop filter
    // and the stream again, whose frames the client has (the relay drops
    // them), so they all stand where they stood.
    for &token in continued {
        if ids {
            token_ids.push(token);
            if let Some(s) = sink.stream.as_mut() {
                sse_tokens(s, &[token]);
            }
        }
        out.feed(token, &mut sink);
    }

    let mut prompt_logprobs = Vec::new();
    let mut logprobs: Vec<(Token, Logprob)> = Vec::new();
    let budget = req.max_tokens.saturating_sub(continued.len());
    let mut sampled = 0usize;
    let ran: Result<(), String> = async {
        if budget == 0 {
            return Ok(());
        }
        let s = sampling(&req);
        let pipe = Pipeline::new();
        // Drafting where it pays: greedy (or sampled under
        // `speculative_sampled`, by temperature alone), with nothing a
        // draft cannot carry (penalties, a grammar, logprobs).
        let sampled_at = (s.temperature > 0.0).then_some((s.temperature, s.seed));
        let draft = (req.sampling.speculative
            && (sampled_at.is_none() || (req.sampling.speculative_sampled && s.untruncated()))
            && !s.penalized()
            && matcher.is_none()
            && s.logprobs.is_none()
            && s.prompt_logprobs.is_none())
        .then(|| step::drafter(&pipe))
        .flatten();
        let mut generation = match draft {
            Some(draft) => {
                let (m, anchor) =
                    step::dflash_prefill(pipe, &prompt.tokens, &prompt.ends, draft, sampled_at)
                        .await?;
                Generation::Drafted {
                    m: Box::new(m),
                    anchor,
                    first: true,
                }
            }
            None => {
                let mask = matcher.as_ref().map(Guide::mask);
                let run = step::prefill(
                    pipe,
                    step::Prompt {
                        tokens: &prompt.tokens,
                        images: &[],
                        ends: &prompt.ends,
                    },
                    s,
                    budget,
                    mask.as_deref(),
                )
                .await?;
                Generation::Plain(Box::new(run))
            }
        };
        if let Generation::Plain(run) = &mut generation
            && req.sampling.prompt_logprobs.is_some()
        {
            // The first prompt token has no score; each after it the row before its.
            let scored = std::mem::take(&mut run.prompt_logprobs);
            prompt_logprobs = prompt.tokens[..prompt_len]
                .iter()
                .zip(std::iter::once(None).chain(scored.into_iter().map(Some)))
                .map(|(&id, lp)| (token(id), lp.map(logprob)))
                .collect();
            if let Some(s) = sink.stream.as_mut() {
                let frames = sse_prompt_logprobs(s, &prompt_logprobs);
                sink.send(frames);
            }
        }
        'generation: loop {
            // The next tokens: a fire's one, or a drafted round's kept
            // proposals and the target's own.
            let batch: Vec<(u32, Option<step::Logprob>)> = match &mut generation {
                Generation::Plain(run) => {
                    while step::wants_fire(run) {
                        let mask = matcher.as_ref().map(Guide::mask);
                        step::fire(run, mask.as_deref())?;
                    }
                    match step::take(run).await? {
                        Some(next) => vec![next],
                        None => break,
                    }
                }
                Generation::Drafted { m, anchor, first } => {
                    let tokens = if std::mem::take(first) {
                        vec![*anchor]
                    } else {
                        match step::dflash_width(m) {
                            None => vec![step::dflash_plain(m, *anchor).await?],
                            Some(width) => step::step_dflash(m, *anchor, width).await?,
                        }
                    };
                    *anchor = *tokens.last().unwrap_or(anchor);
                    tokens.into_iter().map(|t| (t, None)).collect()
                }
            };
            for (id, lp) in batch {
                sampled += 1;
                if let Some(m) = matcher.take() {
                    matcher = Some(m.accept(id)?);
                }
                // One token's turn: named, counted, ended on a stop, classified.
                relay.borrow_mut().note(id);
                if ids {
                    token_ids.push(id);
                    if let Some(s) = sink.stream.as_mut() {
                        sse_tokens(s, &[id]);
                    }
                }
                if let Some(lp) = lp {
                    let step = (token(id), logprob(lp));
                    if let Some(s) = sink.stream.as_mut() {
                        sse_logprobs(s, std::slice::from_ref(&step));
                    }
                    logprobs.push(step);
                }
                generated += 1;
                let ended = 'token: {
                    if model.stops.contains(&id) {
                        if req.ignore_eos || generated <= req.min_tokens {
                            break 'token false;
                        }
                        out.finish = Some(Finish::Stop);
                        break 'token true;
                    }
                    let stop_token = req.stop_token_ids.contains(&id) && generated > req.min_tokens;
                    if stop_token && !req.include_stop_str_in_output {
                        out.finish = Some(Finish::StopSequence);
                        out.stop_token = Some(id);
                        break 'token true;
                    }
                    let hit = out.feed(id, &mut sink);
                    if stop_token && !hit {
                        out.finish = Some(Finish::StopSequence);
                        out.stop_token = Some(id);
                        break 'token true;
                    }
                    hit
                };
                // A drafted generation keeps its own count of the budget.
                let spent = matches!(generation, Generation::Drafted { .. }) && sampled == budget;
                if ended || spent || matcher.as_ref().is_some_and(Guide::is_terminated) {
                    match &mut generation {
                        Generation::Plain(run) => step::stop(run),
                        Generation::Drafted { m, .. } => step::dflash_stop(m),
                    }
                    break 'generation;
                }
            }
        }
        Ok(())
    }
    .await;
    // Stopped by the host, it ends here with what it sampled.
    let mut stop_reason = None;
    if let Err(e) = ran {
        match e.find(STOPPED) {
            Some(at) => stop_reason = Some(e[at + STOPPED.len()..].to_string()),
            None => return Err(e),
        }
    }
    let cached_tokens = inferlet::session::cached_tokens() as usize;
    out.end(&mut sink);

    let mut finish = match out.finish {
        _ if stop_reason.is_some() => Finish::Abort,
        Some(f) => f,
        None if matcher.as_ref().is_some_and(Guide::is_terminated) => Finish::Stop,
        None => Finish::Length,
    };
    if finish == Finish::Stop && !out.tool_calls.is_empty() {
        finish = Finish::ToolCalls;
    }
    let continued = continued.len();
    let mut outcome = Finished::new(finish, std::mem::take(&mut out.content));
    outcome.stop_sequence = out.stop_sequence.take();
    outcome.stop_token = out.stop_token;
    outcome.stop_reason = stop_reason;
    outcome.prompt_tokens = prompt.tokens.len() - continued;
    outcome.cached_tokens = cached_tokens.min(prompt.tokens.len() - continued);
    outcome.completion_tokens = sampled + continued;
    outcome.reasoning = std::mem::take(&mut out.demux.reasoning_text);
    outcome.tool_calls = std::mem::take(&mut out.tool_calls);
    outcome.logprobs = logprobs;
    outcome.prompt_logprobs = prompt_logprobs;
    outcome.prompt_token_ids = prompt_token_ids;
    outcome.token_ids = token_ids;
    if let Some(s) = sink.stream.as_mut() {
        let frames = sse_finish(s, &outcome);
        sink.send(frames);
    }
    Ok(outcome)
}

/// Runs `futures` side by side to their ends, their outputs in order: the
/// `n` choices of one request, each its own generation, fly together.
async fn join_all<F: std::future::Future>(futures: impl IntoIterator<Item = F>) -> Vec<F::Output> {
    let mut futures: Vec<_> = futures.into_iter().map(|f| Some(Box::pin(f))).collect();
    let mut outputs: Vec<Option<F::Output>> = futures.iter().map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut pending = false;
        for (slot, out) in futures.iter_mut().zip(outputs.iter_mut()) {
            if let Some(future) = slot {
                match future.as_mut().poll(cx) {
                    std::task::Poll::Ready(value) => {
                        *out = Some(value);
                        *slot = None;
                    }
                    std::task::Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            std::task::Poll::Pending
        } else {
            std::task::Poll::Ready(())
        }
    })
    .await;
    outputs.into_iter().flatten().collect()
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
    fn read(format: Format, thinking: bool, answer: &[(u32, &str)]) -> Output {
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![
            json!({"function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}}}}})
            .to_string(),
        ];
        let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
        let demux = demux(text, &model(format), thinking, true);
        let mut out = Output::new(&req, demux, format, "x");
        let relay = RefCell::new(Relay::new(false, None, "x".into()));
        let mut sink = Sink {
            stream: None,
            relay: &relay,
        };
        for &(token, text) in answer {
            if token != 0 {
                out.feed(token, &mut sink);
            }
            for byte in text.bytes() {
                out.feed(256 + u32::from(byte), &mut sink);
            }
        }
        out.end(&mut sink);
        out
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let dots = "\n\nOn it.\n<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\n1\n</parameter>\n</invoke>\n</dots_function_call>\n<dots_function_call>\n<invoke name=\"f\">\n</invoke>\n</dots_function_call>";
        let ernie = "On it.<ernie:tool_call>\n<invoke name=\"f\"><parameter name=\"a\">1</parameter></invoke>\n<invoke name=\"f\"></invoke>\n</ernie:tool_call>";
        let gigachat = "\n\nOn it.\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"f\">\n<｜GCML｜parameter name=\"a\" string=\"true\">1</｜GCML｜parameter>\n</｜GCML｜invoke>\n<｜GCML｜invoke name=\"f\">\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
        let minicpm = "\n\nOn it.\n<function name=\"f\"><param name=\"a\"><![CDATA[1]]></param></function>\n<function name=\"f\"></function>";
        for out in [
            read(Format::Dots, false, &[(1, "\nwhy\n"), (2, dots)]),
            read(Format::Ernie, true, &[(0, "why\n"), (2, ernie)]),
            read(Format::GigaChat, true, &[(0, "why"), (2, gigachat)]),
            read(Format::MiniCpm, true, &[(0, "why\n"), (2, minicpm)]),
        ] {
            assert_eq!(out.demux.reasoning_text, "why");
            assert_eq!(out.content.trim_end(), "On it.", "{:?}", out.format);
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            let want = [("f", r#"{"a":"1"}"#), ("f", "{}")];
            assert_eq!(calls, want, "{:?}", out.format);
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
