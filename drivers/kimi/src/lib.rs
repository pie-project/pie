//! The Kimi driver: Kimi K3 and K3.1 chat over the OpenAI, Anthropic and
//! Gemini APIs.
//!
//! `main` reads the gateway's envelope into a request ([`inferlet_wire`]),
//! renders its prompt ([`template`], [`prompt`]), and generates each choice
//! in one flat loop over [`inferlet::step`]: fire, take a token, classify it
//! ([`demux`]), stop where the turn ends, and send the frames the wire's
//! stream functions answer. Nothing calls back into it.

pub mod demux;
pub mod prompt;
pub mod relay;
pub mod segments;
pub mod template;

use std::cell::RefCell;
use std::collections::VecDeque;

use inferlet::eta::Pipeline;
use inferlet::grammar::{Grammar, Matcher};
use inferlet::holdback::HoldBack;
use inferlet::stand_in::StandIns;
use inferlet::step;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Envelope, Finish, Finished, Frame, Host,
    Logprob, LogprobsMode, ResponseFormat, Token, ToolChoice, emit_error, emit_json, parse_chat,
    sse_content, sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs, sse_prompt_tokens,
    sse_reasoning, sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};

use crate::demux::{Controls, Demux, Event};
use crate::relay::Relay;
use crate::segments::Vocabulary;
use crate::template::{CLOSE, OPEN, SEP, STOOD_IN, STOPS};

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
    let model =
        Model::load(&envelope.driver_args).map_err(|e| emit_error(ApiError::openai_server(e)))?;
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
    /// The tokens that end its turn.
    stops: Vec<u32>,
    controls: Controls,
    vocabulary: Vocabulary,
    /// The special tokens of a tag, as a grammar writes them.
    stand_ins: StandIns,
}

impl Model {
    fn load(driver_args: &serde_json::Value) -> Result<Self, String> {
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

/// What holds the output, fire by fire: a grammar, or a grammar that holds
/// only after a trigger (a structural tag), free stretches and all, so it
/// goes a fire at a time throughout.
enum Guide {
    Whole(Whole),
    Trigger(Trigger),
}

/// A grammar over what is asked for: the JSON inside `response`, or the
/// calls inside `tools`.
struct Whole {
    /// The token that closes the reasoning the cue opened, till it comes:
    /// what is asked for is the answer after the reasoning, not the
    /// reasoning itself.
    until: Option<u32>,
    /// The tags between there and what the grammar holds, token by token.
    scaffold: VecDeque<u32>,
    matcher: Matcher,
    /// The special tokens the grammar writes by stand-ins, or may not write.
    stand_ins: StandIns,
    /// What ends the grammar, as the matcher is fed it. Its mask allows one
    /// once the grammar could end: a grammar that could end may also go on
    /// (`1`, of an integer, to `12`), and which is the model's choice.
    stops: Vec<u32>,
    ended: bool,
}

impl Guide {
    /// The tokens allowed next as a packed bitmask, empty for any.
    fn mask(&self) -> Vec<u32> {
        match self {
            Self::Whole(w) if w.until.is_some() => Vec::new(),
            Self::Whole(w) => match w.scaffold.front() {
                Some(&id) => only(id, w.matcher.mask().len()),
                None => w.stand_ins.mask(w.matcher.mask()),
            },
            Self::Trigger(t) => trigger::mask(t),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        match self {
            Self::Whole(w) => w.accept(token),
            Self::Trigger(t) => trigger::accept(t, token),
        }
        .map_err(|e| format!("advance grammar: {e}"))
    }

    /// The grammar ended: nothing may follow it, whatever the request does
    /// with stops (a trigger's never does).
    fn is_terminated(&self) -> bool {
        match self {
            Self::Whole(w) => w.ended,
            Self::Trigger(_) => false,
        }
    }
}

impl Whole {
    fn accept(&mut self, token: u32) -> Result<(), String> {
        if let Some(until) = self.until {
            if token == until {
                self.until = None;
            }
            return Ok(());
        }
        if let Some(id) = self.scaffold.pop_front() {
            return if id == token {
                Ok(())
            } else {
                Err(format!("token {token} where a tag has {id}"))
            };
        }
        let fed = self
            .stand_ins
            .token(token)
            .ok_or_else(|| format!("token {token} only stands in for another"))?;
        self.matcher
            .accept_tokens(&[fed])
            .map_err(|e| format!("token {token} rejected: {e:?}"))?;
        self.ended = self.stops.contains(&fed);
        Ok(())
    }
}

/// A packed bitmask of `words` words that allows `id` alone.
fn only(id: u32, words: usize) -> Vec<u32> {
    let mut mask = vec![0; words];
    mask[id as usize / 32] = 1 << (id % 32);
    mask
}

/// The grammar a request holds the output to, live. `opens` is the element
/// the cue opened, none after a raw prompt: whether it is `think`.
fn guide(req: &ChatRequest, model: &Model, opens: Option<bool>) -> Result<Option<Guide>, String> {
    let calls = req.forces_tool_call();
    let (grammar, stops, stand_ins) = if calls {
        if req.response_format != ResponseFormat::Text {
            return Err(
                "a forced tool call and a response_format cannot both constrain one response"
                    .into(),
            );
        }
        let callable = req.callable_tools();
        if callable.is_empty() {
            return Err("tool_choice names a tool that is not in `tools`".into());
        }
        // A tool named is called once; `required` may call several times.
        let one = matches!(req.tool_choice, ToolChoice::Named(_));
        let source = template::tool_call_grammar(&callable, one)?
            .ok_or("tool_choice forces a call, but no tool has a name")?;
        let grammar = Grammar::from_ebnf(&source).map_err(|e| format!("tool grammar: {e:?}"))?;
        (grammar, model.stops.clone(), model.stand_ins.clone())
    } else {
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
                // A grammar could end where the turn could: at a stop token.
                let tag = Trigger::new(structures, tag.triggers.clone(), model.stops.clone());
                return Ok(Some(Guide::Trigger(tag)));
            }
            ResponseFormat::JsonObject => Grammar::json(),
            ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
                .map_err(|e| format!("response_format schema: {e:?}"))?,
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
    Ok(Some(Guide::Whole(Whole {
        until: (opens == Some(true)).then_some(model.controls.close),
        scaffold: scaffold.into(),
        matcher: Matcher::new(&grammar, &stops),
        stand_ins,
        stops,
        ended: false,
    })))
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

/// Content on its way out passes the stop-sequence filter; what the filter
/// lets through is the content.
struct Output {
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

    fn event(&mut self, event: Event) {
        let Some(s) = self.stream.as_mut() else {
            return;
        };
        let frames = match event {
            Event::Text(text) => sse_content(s, &text),
            Event::Reasoning(text) => sse_reasoning(s, &text),
            Event::ReasoningEnd => sse_reasoning_end(s),
            Event::ToolCall(call) => sse_tool_call(s, &call),
        };
        self.send(frames);
    }
}

impl Output {
    fn new(req: &ChatRequest) -> Self {
        Self {
            stops: HoldBack::new(req.stop.clone()),
            include_stop: req.include_stop_str_in_output,
            content: String::new(),
            finish: None,
            stop_sequence: None,
            stop_token: None,
        }
    }

    /// `events` out, content through the stop filter: a break once a stop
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
                other => sink.event(other),
            }
        }
        false
    }

    fn end(&mut self, held: Vec<Event>, sink: &mut Sink) {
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
            sink.event(Event::Text(text));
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
    // Ahead of the stream's first frame: a grammar that cannot be built, or
    // a conversation the template cannot hold, is the request's mistake, a
    // 400 in its protocol's shape.
    let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
    let mut prompt =
        prompt::build(&req, &model.vocabulary).map_err(|e| emit_error(protocol.invalid(e)))?;
    let mut matcher = guide(&req, model, (!raw).then_some(prompt.thinking))
        .map_err(|e| emit_error(protocol.invalid(e)))?;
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
    let mut demux = Demux::new(
        |token| inferlet::model::token_bytes(&[token]).concat(),
        model.controls,
        prompt.thinking,
        host.short_id.clone(),
        req.choice,
        !req.callable_tools().is_empty(),
    );
    if raw {
        demux.verbatim();
    }
    let mut out = Output::new(&req);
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
        if let Some(m) = matcher.as_mut() {
            m.accept(token)?;
        }
        let events = demux.feed(token);
        out.deliver(events, &mut sink);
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
                    let events = demux.feed(id);
                    let hit = out.deliver(events, &mut sink);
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
    let held = demux.finish();
    out.end(held, &mut sink);

    let mut finish = match out.finish {
        _ if stop_reason.is_some() => Finish::Abort,
        Some(f) => f,
        None if matcher.as_ref().is_some_and(Guide::is_terminated) => Finish::Stop,
        None => Finish::Length,
    };
    if finish == Finish::Stop && !demux.tool_calls.is_empty() {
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
    outcome.reasoning = std::mem::take(&mut demux.reasoning_text);
    outcome.tool_calls = std::mem::take(&mut demux.tool_calls);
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
    use super::only;

    #[test]
    fn a_mask_allows_the_tag_s_token_alone() {
        assert_eq!(only(5, 2), [1 << 5, 0]);
        assert_eq!(only(40, 2), [0, 1 << 8]);
    }
}
