//! The Inkling driver: Inkling, Inkling-Small and Inkling 2 chat over the
//! OpenAI, Anthropic and Gemini APIs. Every part of a turn is a message of
//! its own, framed by special tokens ([`template`]); the deployment's
//! `driver_args` say which of two forms the release writes.
//!
//! `main` reads the gateway's envelope into a request ([`inferlet_wire`]),
//! renders its prompt ([`template`], [`prompt`]), and generates each choice
//! in one flat loop over [`inferlet::step`]: fire, take a token, classify it
//! ([`demux`]), stop where the turn ends, and send the frames the wire's
//! stream functions answer. Nothing calls back into it.

pub mod demux;
pub mod frame;
pub mod prompt;
pub mod relay;
pub mod template;

use std::cell::RefCell;

use inferlet::demux::Event;
use inferlet::eta::Pipeline;
use inferlet::grammar::{Grammar, Matcher};
use inferlet::holdback::HoldBack;
use inferlet::step;
use inferlet::tokenizer::token_id;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Envelope, Finish, Finished, Frame, Host,
    Logprob, LogprobsMode, ResponseFormat, Token, ToolCall, ToolChoice, call_id, emit_error,
    emit_json, parse_chat, sse_content, sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs,
    sse_prompt_tokens, sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};

use crate::demux::{Demux, Marks};
use crate::frame::{Framing, Held, Kind, Need};
use crate::relay::Relay;
use crate::template::{Format, STOPS};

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
    /// The tokens its messages are framed with.
    marks: Marks,
}

impl Model {
    fn load(driver_args: &serde_json::Value) -> Result<Self, String> {
        Self::find(driver_args, token_id)
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        driver_args: &serde_json::Value,
        id: impl Fn(&str) -> Option<u32>,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the Inkling driver serves models whose \
                     tokenizer frames messages with it"
                )
            })
        };
        Ok(Self {
            format: Format::of_args(driver_args)?,
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            marks: Marks::find(id)?,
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

/// What holds the output, fire by fire.
enum Guide {
    /// A grammar over a raw prompt's whole answer. It ends at a stop token,
    /// which its mask allows once the grammar could end: a grammar that
    /// could end may also go on (`1`, of an integer, to `12`), and which is
    /// the model's choice.
    Whole {
        matcher: Matcher,
        stops: Vec<u32>,
        ended: bool,
    },
    /// A chat's: the messages around what the grammars hold are held too.
    Framed(Box<Framed>),
    /// A grammar that holds only after a trigger (a structural tag), free
    /// stretches and all.
    Trigger(Trigger),
}

/// A held answer's messages ([`frame`]), with the grammars they need.
struct Framed {
    frame: Framing,
    /// The format's alone, or the tools' names and then each one's call.
    grammars: Vec<Grammar>,
    /// What holds the text now being written, and its tokens so far.
    matcher: Option<Matcher>,
    written: Vec<u32>,
    /// The words of a mask.
    words: usize,
}

impl Framed {
    fn new(frame: Framing, grammars: Vec<Grammar>, stop: u32) -> Result<Self, String> {
        let first = grammars.first().ok_or("an answer is held to no grammar")?;
        let words = Matcher::new(first, &[stop]).mask().len();
        let mut framed = Self {
            frame,
            grammars,
            matcher: None,
            written: Vec::new(),
            words,
        };
        framed.hold();
        Ok(framed)
    }

    /// The matcher of the text that comes next, if one does.
    fn hold(&mut self) {
        self.written.clear();
        self.matcher = match self.frame.need() {
            Need::Text { what, until } => {
                let at = match what {
                    Held::Answer | Held::Name => 0,
                    Held::Call(tool) => 1 + tool,
                };
                Some(Matcher::new(&self.grammars[at], &[until]))
            }
            Need::Tokens(_) | Need::Nothing => None,
        };
    }

    fn mask(&self) -> Vec<u32> {
        match (&self.matcher, self.frame.need()) {
            (Some(matcher), _) => matcher.mask(),
            (None, Need::Tokens(allowed)) => only(&allowed, self.words),
            (None, _) => Vec::new(),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        if let Some(matcher) = &self.matcher {
            matcher
                .accept_tokens(&[token])
                .map_err(|e| format!("token {token} rejected: {e:?}"))?;
            if !matches!(self.frame.need(), Need::Text { until, .. } if until == token) {
                self.written.push(token);
                return Ok(());
            }
        }
        let text = if self.written.is_empty() {
            String::new()
        } else {
            inferlet::model::decode(&self.written).map_err(|e| format!("{e:?}"))?
        };
        self.frame.take(token, &text)?;
        self.hold();
        Ok(())
    }
}

impl Guide {
    /// The tokens allowed next as a packed bitmask, empty for any.
    fn mask(&self) -> Vec<u32> {
        match self {
            Self::Whole { matcher, .. } => matcher.mask(),
            Self::Framed(f) => f.mask(),
            Self::Trigger(t) => trigger::mask(t),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        match self {
            Self::Whole {
                matcher,
                stops,
                ended,
            } => matcher
                .accept_tokens(&[token])
                .map(|()| *ended = stops.contains(&token))
                .map_err(|e| format!("token {token} rejected: {e:?}")),
            Self::Framed(f) => f.accept(token),
            Self::Trigger(t) => trigger::accept(t, token),
        }
        .map_err(|e| format!("advance grammar: {e}"))
    }

    /// The answer is whole: nothing may follow it, whatever the request does
    /// with stops (a trigger's never is).
    fn is_terminated(&self) -> bool {
        match self {
            Self::Whole { ended, .. } => *ended,
            Self::Framed(f) => f.frame.need() == Need::Nothing,
            Self::Trigger(_) => false,
        }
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
    let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
    let framed = |kind, grammars| {
        let frame = Framing::new(model.marks, kind, model.format.cues());
        Framed::new(frame, grammars, model.marks.end)
            .map(|framed| Some(Guide::Framed(Box::new(framed))))
    };
    if req.forces_tool_call() {
        if req.response_format != ResponseFormat::Text {
            return Err(
                "a forced tool call and a response_format cannot both constrain one response"
                    .into(),
            );
        }
        let names: Vec<String> = req
            .callable_tools()
            .iter()
            .filter_map(|tool| {
                let tool: serde_json::Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"].as_str();
                name.or_else(|| tool["name"].as_str()).map(str::to_string)
            })
            .collect();
        if names.is_empty() {
            return Err("tool_choice forces a call to no tool in `tools`".into());
        }
        let grammars = std::iter::once(frame::names_grammar(&names))
            .chain(names.iter().map(|name| frame::call_grammar(name)))
            .map(|source| Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}")))
            .collect::<Result<_, _>>()?;
        // A tool named is called once; `required` may call several times.
        let one = matches!(req.tool_choice, ToolChoice::Named(_));
        return framed(Kind::Calls { names, one }, grammars);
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
            // A grammar could end where a message or the turn could.
            let mut ends = stops.to_vec();
            ends.push(model.marks.end);
            let tag = Trigger::new(structures, tag.triggers.clone(), ends);
            return Ok(Some(Guide::Trigger(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    if !raw {
        return framed(Kind::Answer, vec![grammar]);
    }
    Ok(Some(Guide::Whole {
        matcher: Matcher::new(&grammar, stops),
        stops: stops.to_vec(),
        ended: false,
    }))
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
    /// The response's short id and the request's choice, which name its calls.
    short_id: String,
    choice: u32,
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
    fn new(req: &ChatRequest, demux: Demux, short_id: &str) -> Self {
        Self {
            demux,
            short_id: short_id.into(),
            choice: req.choice,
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
                        name,
                        arguments,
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
    let callable = !req.callable_tools().is_empty();
    let bytes = |token| inferlet::model::token_bytes(&[token]).concat();
    let demux = Demux::new(model.marks, bytes, callable, raw);
    let mut out = Output::new(&req, demux, &host.short_id);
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
                if let Some(m) = matcher.as_mut() {
                    m.accept(id)?;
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
    use crate::demux::tests::{MARKS, bytes, tokens};
    use serde_json::json;

    /// A reply over `answer`: its content, reasoning and calls, streamed as
    /// its frames or whole.
    fn reply(answer: &[u32], streamed: bool) -> (Output, String) {
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![json!({"function": {"name": "f"}}).to_string()];
        req.stream = streamed;
        let host = Host {
            short_id: "x".into(),
            created: 0,
            model: "m".into(),
            prefix_tokens: 0,
        };
        let relay = RefCell::new(Relay::new(false, None, "x".into()));
        let stream = ChatStream::new(&ChatProtocol::OpenAiChat, &req, &host);
        let mut frames = String::new();
        let mut sink = Sink {
            stream: None,
            relay: &relay,
        };
        let mut out = Output::new(&req, Demux::new(MARKS, bytes, true, false), "x");
        if streamed {
            // What the sink would send, kept.
            let mut stream = stream;
            for &token in answer {
                for event in out.demux.feed(token) {
                    frames.push_str(&format!(
                        "{:?}",
                        match event {
                            Event::Text(s) => sse_content(&mut stream, &s),
                            Event::Reasoning(s) => sse_reasoning(&mut stream, &s),
                            _ => Vec::new(),
                        }
                    ));
                }
            }
        } else {
            for &token in answer {
                out.feed(token, &mut sink);
            }
            out.end(&mut sink);
        }
        (out, frames)
    }

    #[test]
    fn the_models_own_opener_is_taken_and_never_shown() {
        let answer = tokens(&[
            (1, ""),
            (3, "why"),
            (5, ""),
            (1, ""),
            (2, "On it."),
            (5, ""),
            (1, "f"),
            (4, r#"{"name":"f","args":{"a":1}}"#),
            (5, ""),
        ]);
        // Inkling's prompt already holds the first token; Inkling 2's does not.
        for answer in [&answer[..], &answer[1..]] {
            let (out, _) = reply(answer, false);
            assert_eq!(out.content, "On it.");
            assert_eq!(out.demux.reasoning_text, "why");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.id.as_str(), c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("call_x_0", "f", r#"{"a":1}"#)]);
            let (_, frames) = reply(answer, true);
            assert!(frames.contains("reasoning") && !frames.contains("mark_"));
        }
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "inkling"});
        for lacks in [STOPS[0], template::MODEL, template::CALL] {
            let Err(refused) = Model::find(&args, |t| (t != lacks).then_some(7)) else {
                panic!("found");
            };
            assert!(refused.contains(lacks), "{refused}");
        }
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }

    #[test]
    fn a_mask_of_tokens_allows_them_alone() {
        assert_eq!(only(&[1, 33, 34], 2), [2, 6]);
    }
}
