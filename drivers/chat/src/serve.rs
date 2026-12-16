//! A text driver's `main` and its generation loop, once: a family says how
//! its model is loaded from the deployment's `driver_args` ([`Family::load`]),
//! what a request's prompt and grammar are and how its answer reads
//! ([`Family::open`]), and the loop does the rest. It reads the gateway's
//! envelope into a request ([`inferlet_wire`]) and generates each choice in
//! one flat loop over [`inferlet::step`]: fire, take a token, read it, stop
//! where the turn ends, and send the frames the wire's stream functions
//! answer.

use std::cell::RefCell;

use inferlet::demux::Demux;
use inferlet::eta::Pipeline;
use inferlet::guide::Guide;
use inferlet::holdback::HoldBack;
use inferlet::step::{self, Generation};
use inferlet_wire::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Envelope, Finish, Finished, Frame, Host,
    Logprob, ResponseFormat, Token, ToolCall, call_id, emit_error, emit_json, parse_chat,
    parse_chat_pictured, sse_content, sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs,
    sse_prompt_tokens, sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};

use crate::prompt::Prompt;
use crate::relay::Relay;
use crate::reply::{logprob, sampling, token};

/// What a family's model is to the loop.
pub trait Family: Sized {
    /// How its answer reads.
    type Read: Read;

    /// The model as the deployment's `driver_args` (and the request's
    /// time) state it: what the host's start check reads too.
    fn load(envelope: &Envelope) -> Result<Self, String>;

    /// Whether its requests' pictures are read ([`parse_chat_pictured`]).
    const PICTURED: bool = false;

    /// A refusal of `req` before anything is generated, in its protocol's
    /// shape ([`emit_error`]).
    fn admit(&self, _protocol: &ChatProtocol, _req: &ChatRequest) -> Result<(), String> {
        Ok(())
    }

    /// How many tokens its prompt puts ahead of a completion's text, which
    /// a completion's echo does not spell.
    fn prefix_tokens(&self, _req: &ChatRequest) -> usize {
        0
    }

    /// The tokens that end its turn.
    fn stops(&self) -> &[u32];

    /// One choice's prompt, the grammar its answer is held to, and how its
    /// answer reads; or its refusal, in its protocol's shape ([`emit_error`]).
    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Self::Read>, String>;
}

/// A choice as its family opens it.
pub struct Opened<R> {
    pub prompt: Prompt,
    pub guide: Option<Guide>,
    pub read: R,
}

/// What an answer's tokens read as.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A chunk of the model's reasoning.
    Reasoning(String),
    /// The reasoning block closed.
    ReasoningEnd,
    /// A chunk of content.
    Text(String),
    /// A complete tool call.
    ToolCall(ToolCall),
}

/// An answer read a token at a time.
pub trait Read {
    /// What `token` makes of the answer.
    fn feed(&mut self, token: u32) -> Vec<Event>;
    /// The answer ended, `cut` short by a stop sequence or not, its turn
    /// ended as `finish` says: what it held, which goes out where it was not
    /// cut.
    fn finish(&mut self, cut: bool, finish: Option<Finish>) -> Vec<Event>;
    /// What it read as reasoning.
    fn reasoning(&mut self) -> String;
    /// The answer's calls, `sent` the ones that went out: those, where a
    /// reader keeps none of its own.
    fn tool_calls(&mut self, sent: Vec<ToolCall>) -> Vec<ToolCall> {
        sent
    }
}

/// `guide` as a choice holds it: a grammar that holds from the first token
/// (a forced call, a JSON `response_format`) under a cue that opened a
/// thinking block, which `close` ends, is held once the block closes, for
/// the model reasons first (as vLLM holds a guided answer past the
/// reasoning). A structural tag waits for its own triggers, and a prompt
/// whose cue opened no block is held from the first token.
pub fn past_thinking(req: &ChatRequest, guide: Option<Guide>, close: Option<u32>) -> Option<Guide> {
    let whole = req.forces_tool_call()
        || matches!(
            req.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
        );
    match close {
        Some(close) if whole => guide.map(|guide| guide.past(close)),
        _ => guide,
    }
}

/// What reads an answer into [`inferlet::demux`]'s events, its calls not
/// yet named.
pub trait Unnamed {
    fn feed(&mut self, token: u32) -> Vec<inferlet::demux::Event>;
    /// The answer ended, the turn with it where `stopped` (a stop token):
    /// what was held.
    fn finish(&mut self, stopped: bool) -> Vec<inferlet::demux::Event>;
    /// What it read as reasoning.
    fn reasoning(&mut self) -> String;
}

impl Unnamed for Demux {
    fn feed(&mut self, token: u32) -> Vec<inferlet::demux::Event> {
        Demux::feed(self, token)
    }

    fn finish(&mut self, _stopped: bool) -> Vec<inferlet::demux::Event> {
        Demux::finish(self)
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning_text)
    }
}

/// The calls a reader's call stands for: its name and arguments as read,
/// unless a family writes them otherwise.
pub type Calls = fn(String, String) -> Vec<(String, String)>;

/// [`Calls`] that hold what they read by (the request's tools).
pub type Held = Box<dyn Fn(String, String) -> Vec<(String, String)>>;

/// An [`Unnamed`] reading, each call named as the response's, the calls it
/// reads as `calls` writes them.
pub struct Named<D = Demux, F = Calls> {
    pub demux: D,
    short_id: String,
    choice: u32,
    named: usize,
    calls: F,
}

impl<D: Unnamed> Named<D> {
    /// `demux`'s calls as read, named for `host`'s response and `req`'s
    /// choice.
    pub fn new(demux: D, host: &Host, req: &ChatRequest) -> Self {
        Named::calls(demux, host, req, |name, arguments| vec![(name, arguments)])
    }
}

impl<D: Unnamed, F: Fn(String, String) -> Vec<(String, String)>> Named<D, F> {
    /// As [`Named::new`], each call read as the calls `calls` writes of its
    /// name and arguments: its arguments typed by the request's schemas, or
    /// several calls a span holds.
    pub fn calls(demux: D, host: &Host, req: &ChatRequest, calls: F) -> Self {
        Self {
            demux,
            short_id: host.short_id.clone(),
            choice: req.choice,
            named: 0,
            calls,
        }
    }

    fn read(&mut self, events: Vec<inferlet::demux::Event>) -> Vec<Event> {
        use inferlet::demux::Event as Read;
        let mut read = Vec::new();
        for event in events {
            match event {
                Read::Text(text) => read.push(Event::Text(text)),
                Read::Reasoning(text) => read.push(Event::Reasoning(text)),
                Read::ReasoningEnd => read.push(Event::ReasoningEnd),
                Read::ToolCall { name, arguments } => {
                    for (name, arguments) in (self.calls)(name, arguments) {
                        let id = call_id(&self.short_id, self.choice, self.named);
                        self.named += 1;
                        read.push(Event::ToolCall(ToolCall {
                            id,
                            name,
                            arguments,
                        }));
                    }
                }
            }
        }
        read
    }
}

impl<D: Unnamed, F: Fn(String, String) -> Vec<(String, String)>> Read for Named<D, F> {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        let events = self.demux.feed(token);
        self.read(events)
    }

    fn finish(&mut self, cut: bool, finish: Option<Finish>) -> Vec<Event> {
        if cut {
            return Vec::new();
        }
        let events = self.demux.finish(finish == Some(Finish::Stop));
        self.read(events)
    }

    fn reasoning(&mut self) -> String {
        self.demux.reasoning()
    }
}

/// A driver's `main`: the envelope read, each choice generated, the reply
/// out in the request's protocol.
pub async fn main<F: Family>(input: String) -> Result<String, String> {
    let envelope = Envelope::parse(&input).map_err(|e| emit_error(ApiError::openai(e, None)))?;
    // The host's start check: the args read as a request reads them.
    if let Some(answer) = envelope.checked(|_| F::load(&envelope).map(drop)) {
        return Ok(answer);
    }
    let parse = if F::PICTURED {
        parse_chat_pictured
    } else {
        parse_chat
    };
    let (protocol, req) = parse(&envelope).map_err(emit_error)?;
    let short_id = match &envelope.continuation {
        Some(continued) => continued.id.clone(),
        None => inferlet::runtime::instance_id()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(12)
            .collect(),
    };
    // The deployment's model: its config, never the request.
    let family = F::load(&envelope).map_err(|e| emit_error(ApiError::openai_server(e)))?;
    // Ahead of the stream's first frame: nothing is sent yet.
    family.admit(&protocol, &req)?;
    let host = Host {
        short_id: short_id.clone(),
        created: envelope.time,
        model: inferlet::model::name(),
        prefix_tokens: family.prefix_tokens(&req),
    };
    let n = req.options.n;
    // Several choices generate side by side: their frames go out plain.
    let (continuable, continues) = if n > 1 {
        (false, None)
    } else {
        (envelope.continuable, envelope.continuation.clone())
    };
    let relay = RefCell::new(Relay::new(continuable, continues.as_ref(), short_id));
    let continued = continues.map(|c| c.tokens).unwrap_or_default();

    let outcomes = crate::join_all((0..n).map(|index| {
        let choice = req.choice_request(index);
        let (protocol, host, family, relay) = (&protocol, &host, &family, &relay);
        let continued = &continued;
        async move { generate(protocol, choice, host, family, relay, continued).await }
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

/// An answer read whole, with no stream: what a choice of `req` sends of
/// `tokens`, read by the reader `read` makes for its response, the
/// generation ended as `finish` says. A family's tests read its answers so.
pub fn answer<R: Read>(
    req: &ChatRequest,
    read: impl FnOnce(&Host) -> R,
    tokens: impl IntoIterator<Item = u32>,
    finish: Option<Finish>,
) -> Answer {
    let host = Host {
        short_id: "x".into(),
        created: 0,
        model: String::new(),
        prefix_tokens: 0,
    };
    let read = read(&host);
    let relay = RefCell::new(Relay::new(false, None, String::new()));
    let mut sink = Sink {
        stream: None,
        relay: &relay,
    };
    let mut out = Output::new(req, read);
    for token in tokens {
        let events = out.read.feed(token);
        out.deliver(events, &mut sink);
    }
    out.finish = finish;
    out.end(&mut sink);
    let tool_calls = std::mem::take(&mut out.tool_calls);
    Answer {
        tool_calls: out.read.tool_calls(tool_calls),
        reasoning: out.read.reasoning(),
        content: out.content,
    }
}

/// What [`answer`] reads.
#[derive(Debug)]
pub struct Answer {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Content on its way out passes the stop-sequence filter; what the filter
/// lets through is the content.
struct Output<R> {
    read: R,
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

    fn event(&mut self, event: &Event) {
        let Some(s) = self.stream.as_mut() else {
            return;
        };
        let frames = match event {
            Event::Text(text) => sse_content(s, text),
            Event::Reasoning(text) => sse_reasoning(s, text),
            Event::ReasoningEnd => sse_reasoning_end(s),
            Event::ToolCall(call) => sse_tool_call(s, call),
        };
        self.send(frames);
    }
}

impl<R: Read> Output<R> {
    fn new(req: &ChatRequest, read: R) -> Self {
        Self {
            read,
            tool_calls: Vec::new(),
            stops: HoldBack::new(req.stop.clone()),
            include_stop: req.include_stop_str_in_output,
            content: String::new(),
            finish: None,
            stop_sequence: None,
            stop_token: None,
        }
    }

    /// The turn's `nth` token, sampled here or continued from where it ran:
    /// whether it ended the turn.
    fn token(
        &mut self,
        id: u32,
        nth: usize,
        req: &ChatRequest,
        stops: &[u32],
        sink: &mut Sink,
    ) -> bool {
        let Some((finish, stop_token)) = req.read_token(stops, id, nth, || {
            let events = self.read.feed(id);
            self.deliver(events, sink)
        }) else {
            return false;
        };
        self.finish = Some(finish);
        self.stop_token = stop_token;
        true
    }

    /// `events` out, content through the stop filter: whether a stop
    /// sequence ended the content.
    fn deliver(&mut self, events: Vec<Event>, sink: &mut Sink) -> bool {
        for event in events {
            match event {
                Event::Text(text) => {
                    let released = self.stops.push(&text);
                    self.text(released.text, sink);
                    if let Some(hit) = released.hit {
                        let marker = self.stops.marker(hit).to_string();
                        if self.include_stop {
                            self.text(marker.clone(), sink);
                        }
                        self.finish = Some(Finish::StopSequence);
                        self.stop_sequence = Some(marker);
                        return true;
                    }
                }
                Event::ToolCall(call) => {
                    sink.event(&Event::ToolCall(call.clone()));
                    self.tool_calls.push(call);
                }
                other => sink.event(&other),
            }
        }
        false
    }

    /// The generation ended: what was held goes out, calls among it.
    fn end(&mut self, sink: &mut Sink) {
        let held = self.read.finish(self.stop_sequence.is_some(), self.finish);
        if self.stop_sequence.is_some() {
            return;
        }
        if !self.deliver(held, sink) {
            let rest = self.stops.flush();
            self.text(rest, sink);
        }
    }

    fn text(&mut self, text: String, sink: &mut Sink) {
        if !text.is_empty() {
            self.content.push_str(&text);
            sink.event(&Event::Text(text));
        }
    }
}

/// One choice, start to finish: its prompt, its generation a token at a
/// time, and the frames it streams on the way.
async fn generate<F: Family>(
    protocol: &ChatProtocol,
    req: ChatRequest,
    host: &Host,
    family: &F,
    relay: &RefCell<Relay>,
    continued: &[u32],
) -> Result<Finished, String> {
    let streaming = protocol.streams(&req);
    // Ahead of the stream's first frame: a grammar that cannot be built and
    // a conversation the template refuses are the request's mistakes.
    let Opened {
        mut prompt,
        guide: mut matcher,
        read,
    } = family.open(protocol, &req, host)?;
    let stops = family.stops();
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
    let mut generated = 0;
    let mut out = Output::new(&req, read);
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
    // The guide stands where the turn stood, or its grammar would begin again
    // in the middle of the answer.
    if let Some(guide) = matcher.as_mut() {
        guide.replay(continued)?;
    }
    // What the client was sent passes through the decoders, the stop filter
    // and the stream again, whose frames the client has (the relay drops
    // them), so they all stand where they stood.
    let mut ended = false;
    for &token in continued {
        if ids {
            token_ids.push(token);
            if let Some(s) = sink.stream.as_mut() {
                sse_tokens(s, &[token]);
            }
        }
        generated += 1;
        ended = out.token(token, generated, &req, stops, &mut sink);
        if ended {
            break;
        }
    }
    ended |= matcher.as_ref().is_some_and(Guide::is_terminated);

    let mut prompt_logprobs = Vec::new();
    let mut logprobs: Vec<(Token, Logprob)> = Vec::new();
    let budget = req.max_tokens.saturating_sub(continued.len());
    let mut sampled = 0usize;
    let ran: Result<(), String> = async {
        // Nothing is left of it: it ends as it would have where it ran.
        if ended || budget == 0 {
            // The client has its prompt's scores, whose frame is one of those
            // the relay drops.
            if !continued.is_empty()
                && req.sampling.prompt_logprobs.is_some()
                && let Some(s) = sink.stream.as_mut()
            {
                let frames = sse_prompt_logprobs(s, &[]);
                sink.send(frames);
            }
            return Ok(());
        }
        let s = sampling(&req.sampling);
        let pipe = Pipeline::new();
        // Drafting where it pays: greedy (or sampled under
        // `speculative_sampled`, by temperature alone), with nothing a
        // draft cannot carry (penalties, a grammar, logprobs, pictures).
        let sampled_at = (s.temperature > 0.0).then_some((s.temperature, s.seed));
        let draft = (req.sampling.speculative
            && (sampled_at.is_none() || (req.sampling.speculative_sampled && s.untruncated()))
            && !s.penalized()
            && matcher.is_none()
            && s.logprobs.is_none()
            && s.prompt_logprobs.is_none()
            && prompt.images.is_empty())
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
                        images: &prompt.images,
                        at: &prompt.at,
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
                // One token's turn: named, counted, ended on a stop, sent.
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
                let ended = out.token(id, generated, &req, stops, &mut sink);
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
        match step::stopped(&e) {
            Some(reason) => stop_reason = Some(reason),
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
    let tool_calls = std::mem::take(&mut out.tool_calls);
    let tool_calls = out.read.tool_calls(tool_calls);
    if finish == Finish::Stop && !tool_calls.is_empty() {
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
    outcome.reasoning = out.read.reasoning();
    outcome.tool_calls = tool_calls;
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
