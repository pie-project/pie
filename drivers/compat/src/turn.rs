//! A chat request served, in leaf functions a driver's `serve` calls in
//! turn: [`open`] reads the route's request and the deployment's model, and
//! [`serve`] generates each choice in one flat loop over [`inferlet::step`]
//! (fire, take a token, read it, stop where the turn ends, send the frames
//! the stream functions answer) and sends the reply. What is a family's own
//! comes in as plain values: the model it loads, the tokens that end its
//! turn, and the function that opens a choice ([`Opened`]).

use std::cell::RefCell;

use inferlet::eta::Pipeline;
use inferlet::guide::Guide;
use inferlet::holdback::HoldBack;
use inferlet::serve::SseStream;
use inferlet::step::{self, Generation};
use inferlet::{Request, Response};
use serde_json::Value;
mod join;
pub mod sampling;

pub use crate::demux::{
    Calls, Event, Held, Named, Read, Unnamed, held_whole, past_thinking, reasons_first,
};
use crate::error::{reply, reply_with};
use crate::models;
use crate::prompt::Prompt;
use crate::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Finish, Finished, Host, Incoming, Logprob,
    SseEvent, Token, ToolCall, emit_json, parse_chat, parse_chat_pictured, sse_content, sse_done,
    sse_error, sse_finish, sse_logprobs, sse_prompt_logprobs, sse_prompt_tokens, sse_reasoning,
    sse_reasoning_end, sse_start, sse_tokens, sse_tool_call,
};
use join::join_all;
use sampling::{logprob, sampling, token};

/// A choice as its family opens it.
pub struct Opened<R> {
    pub prompt: Prompt,
    pub guide: Option<Guide>,
    pub read: R,
}

/// A request read, ahead of its generation.
pub struct Call {
    pub incoming: Incoming,
    pub protocol: ChatProtocol,
    pub req: ChatRequest,
    /// The response's id: this instance's.
    pub short_id: String,
    /// The model it is answered under ([`models::serve`]).
    pub model: String,
}

/// The route's request read (its pictures read where `pictured`), and the
/// model `load` makes of the route's `args` (all but the `model` the list
/// names) at the request's arrival time;
/// or the response that already answers it: the model list a
/// `GET /v1/models` asks for, whether the model is served at all, which an
/// `OPTIONS` asks (the server asks it once, as it starts), the request's mistake in its protocol's
/// shape, or `load`'s refusal (the server's setup, which no request
/// changes) as a 501 in that shape, its reason the client's to read
/// ([`ChatProtocol::unservable`]).
pub async fn open<M>(
    req: &Request,
    args: &Value,
    pictured: bool,
    load: impl FnOnce(&Value, u64) -> Result<M, String>,
) -> Result<(Call, M), Response> {
    let incoming = Incoming::of(req).await?;
    let (family, beside) =
        route(args).map_err(|why| Response::from(ApiError::openai_unservable(why)))?;
    if models::asked(&incoming) {
        let id = models::id(args, &inferlet::model::name());
        return Err(reply(
            &models::list(&id, &inferlet::model::adapters(), incoming.time).to_string(),
        ));
    }
    if incoming.asks_options() {
        return Err(load(&family, incoming.time).map_or_else(
            |why| ApiError::openai_unservable(why).into(),
            |_| crate::served(),
        ));
    }
    let parse = if pictured {
        parse_chat_pictured
    } else {
        parse_chat
    };
    let (protocol, mut req) = parse(&incoming)?;
    let served = models::serve(protocol.asked(&incoming), args)
        .map_err(|why| Response::from(protocol.not_found(why)))?;
    inferlet::meta::meta_value()
        .and_then(|meta| req.sampling.or_release(&meta))
        .map_err(|why| Response::from(protocol.server(why)))?;
    req.sampling.speculative_beside = beside;
    let short_id = inferlet::runtime::instance_id()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(12)
        .collect();
    let model =
        load(&family, incoming.time).map_err(|why| Response::from(protocol.unservable(why)))?;
    let call = Call {
        incoming,
        protocol,
        req,
        short_id,
        model: served,
    };
    Ok((call, model))
}

/// The deployment's model: its config, never the request, without what every
/// chat route may state and no family reads: `model`, the id the list gives,
/// and `speculative = "always"`, whether a chat that asks for it drafts by the
/// model's own head beside other requests too.
///
/// # Errors
///
/// `speculative` is something else.
fn route(args: &Value) -> Result<(Value, bool), String> {
    let mut family = args.clone();
    let mut beside = None;
    if let Some(table) = family.as_object_mut() {
        table.remove("model");
        beside = table.remove("speculative");
    }
    match beside {
        None => Ok((family, false)),
        Some(Value::String(when)) if when == "always" => Ok((family, true)),
        Some(other) => Err(format!(
            "a route's `speculative` is \"always\", where a chat that asks to be drafted is \
             beside other requests too, not {other}"
        )),
    }
}

/// `call` served: its pictures and clips given by URL fetched, each choice opened by
/// `open` and generated until a token of `stops` (or the request's own
/// ends), the reply out in the request's protocol, streamed where it asks.
/// A picture that cannot be fetched, a choice `open` refuses, or one the
/// host fails answers the request in its protocol's error shape.
pub async fn serve<R: Read>(
    call: Call,
    stops: &[u32],
    open: impl Fn(&ChatProtocol, &ChatRequest, &Host) -> Result<Opened<R>, ApiError>,
) -> Response {
    let Call {
        incoming,
        protocol,
        mut req,
        short_id,
        model,
    } = call;
    if let Err(why) = crate::fetch::media(&mut req).await {
        return protocol.invalid(why).into();
    }
    // A clip the model's meta gives no words for would go unsaid.
    if req.messages.iter().any(|m| !m.clips.is_empty()) {
        match crate::hear::Ear::of_model() {
            Ok(Some(_)) => {}
            Ok(None) => return protocol.invalid("this model hears no audio").into(),
            Err(why) => return protocol.server(why).into(),
        }
    }
    // Each video is read once, ahead of every choice.
    let mut headers = Vec::new();
    if req.messages.iter().any(|m| !m.videos.is_empty()) {
        let seen = match crate::clips::Eye::of_model() {
            Ok(Ok(eye)) => crate::clips::seen(&mut req.messages, &eye),
            Ok(Err(why)) => Err(why),
            Err(why) => return protocol.server(why).into(),
        };
        match seen {
            Ok(unheard) if unheard => {
                req.options.unheard = true;
                headers.push((crate::clips::SOUND.to_string(), "unheard".to_string()));
            }
            Ok(_) => {}
            Err(why) => return protocol.invalid(why).into(),
        }
    }
    let shared = crate::vision::Vision::of_model().map(|vision| {
        let vision = vision.filter(|vision| vision.budget.is_some());
        vision.map_or(Ok(()), |vision| vision.share(&mut req.messages))
    });
    match shared {
        Ok(Ok(())) => {}
        Ok(Err(why)) => return protocol.invalid(why).into(),
        Err(why) => return protocol.server(why).into(),
    }
    let mut host = Host {
        short_id,
        created: incoming.time,
        model,
        prefix_tokens: 0,
    };
    // Each choice's prompt is the request's: what stands ahead of a
    // completion's text is the same in every one.
    let prefix = std::cell::Cell::new(0);
    let out = RefCell::new(Out {
        headers: headers.clone(),
        ..Out::default()
    });
    let outcomes = join_all((0..req.options.n).map(|index| {
        let choice = req.choice_request(index);
        let (protocol, host, open, out, prefix) = (&protocol, &host, &open, &out, &prefix);
        async move {
            // Ahead of the stream's first frame: a grammar that cannot be
            // built and a conversation the template refuses are the
            // request's mistakes.
            let opened = open(protocol, &choice, host)?;
            prefix.set(opened.prompt.prefix);
            let host = Host {
                prefix_tokens: opened.prompt.prefix,
                ..host.clone()
            };
            generate(protocol, choice, &host, opened, stops, out).await
        }
    }))
    .await
    .into_iter()
    .collect::<Result<Vec<_>, _>>();
    let mut out = out.into_inner();
    host.prefix_tokens = prefix.get();
    match outcomes {
        // A stream begun and failed ends with the error's frame, which its
        // choice sent ([`sse_error`]): its status is out already.
        Err(_) if out.stream.is_some() => out.finish(),
        Err(error) => error.into(),
        Ok(outcomes) if protocol.streams(&req) => {
            out.send(sse_done(&protocol, &req, &host, &outcomes));
            out.finish()
        }
        Ok(outcomes) => reply_with(&emit_json(&protocol, &req, &host, &outcomes), &headers),
    }
}

/// An answer read whole, each choice's `outcomes` finished before any of it
/// goes out (a task's, read at its end), sent as the request asks: its body,
/// or where it streams, the frames [`whole_frames`] says.
pub fn whole(
    protocol: &ChatProtocol,
    req: &ChatRequest,
    host: &Host,
    outcomes: &[Finished],
) -> Response {
    if !protocol.streams(req) {
        return reply(&emit_json(protocol, req, host, outcomes));
    }
    let mut out = Out::default();
    out.send(whole_frames(protocol, req, host, outcomes));
    out.finish()
}

/// The frames of a streamed answer read whole: each choice's start, its
/// content in one delta, its finish, then the reply's end (its usage where
/// asked), as the protocol streams a generation.
#[must_use]
pub fn whole_frames(
    protocol: &ChatProtocol,
    req: &ChatRequest,
    host: &Host,
    outcomes: &[Finished],
) -> Vec<SseEvent> {
    let mut frames = Vec::new();
    for (index, outcome) in (0u32..).zip(outcomes) {
        let choice = req.choice_request(index);
        let mut s = ChatStream::new(protocol, &choice, host);
        frames.extend(sse_start(&mut s, outcome.prompt_tokens));
        if !outcome.content.is_empty() {
            frames.extend(sse_content(&mut s, &outcome.content));
        }
        frames.extend(sse_finish(&mut s, outcome));
    }
    frames.extend(sse_done(protocol, req, host, outcomes));
    frames
}

/// A reply's stream: opened at its first frame.
#[derive(Default)]
struct Out {
    /// Among its headers.
    headers: Vec<(String, String)>,
    stream: Option<SseStream>,
    /// The host refused to open it.
    refused: Option<Response>,
}

impl Out {
    fn send(&mut self, frames: Vec<SseEvent>) {
        if self.refused.is_some() {
            return;
        }
        if self.stream.is_none() {
            match Response::sse_with(&self.headers) {
                Ok(stream) => self.stream = Some(stream),
                Err(refused) => {
                    self.refused = Some(refused);
                    return;
                }
            }
        }
        let Some(stream) = self.stream.as_mut() else {
            return;
        };
        for frame in frames {
            match &frame.data {
                Value::String(raw) => stream.send(frame.event.as_deref(), raw),
                data => stream.send(frame.event.as_deref(), &data.to_string()),
            }
        }
    }

    fn finish(self) -> Response {
        match (self.refused, self.stream) {
            (Some(refused), _) => refused,
            (None, Some(stream)) => stream.finish(),
            (None, None) => Response::empty(200),
        }
    }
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
    let out = RefCell::new(Out::default());
    let mut sink = Sink {
        stream: None,
        out: &out,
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

/// Where a choice's events go: its stream's frames, out.
struct Sink<'a> {
    stream: Option<ChatStream>,
    out: &'a RefCell<Out>,
}

impl Sink<'_> {
    fn send(&mut self, frames: Vec<SseEvent>) {
        if !frames.is_empty() {
            self.out.borrow_mut().send(frames);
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

    /// The turn's `nth` token:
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

/// Refuses what a model that writes a block of tokens at once has no step
/// for: a choice token by token, or a score of one.
fn written_whole(req: &ChatRequest, guided: bool) -> Result<(), String> {
    let s = &req.sampling;
    let asked = [
        ("a response held to a grammar or a forced call", guided),
        ("penalties", sampling(s).penalized()),
        (
            "log probabilities",
            s.logprobs.is_some() || s.prompt_logprobs.is_some(),
        ),
    ];
    match asked.iter().find(|(_, asked)| *asked) {
        Some((what, _)) => Err(format!(
            "this model writes a block of tokens at once, and takes no {what}"
        )),
        None => Ok(()),
    }
}

/// One choice, start to finish: its prompt, its generation a token at a
/// time, and the frames it streams on the way.
async fn generate<R: Read>(
    protocol: &ChatProtocol,
    req: ChatRequest,
    host: &Host,
    opened: Opened<R>,
    stops: &[u32],
    out_: &RefCell<Out>,
) -> Result<Finished, ApiError> {
    let streaming = protocol.streams(&req);
    let Opened {
        prompt,
        guide: mut matcher,
        read,
    } = opened;
    let prompt_len = prompt.tokens.len();
    // Ahead of the stream's first frame, so a prompt past the context is
    // refused by its status; an answer that fills the context ends there.
    let room = step::answer_room(prompt_len).map_err(|why| protocol.server(why))?;
    let canvas = step::Canvas::of_model().map_err(|why| protocol.server(why))?;
    if canvas.is_some() {
        written_whole(&req, matcher.is_some()).map_err(|why| protocol.invalid(why))?;
    }
    let mut sink = Sink {
        stream: streaming.then(|| ChatStream::new(protocol, &req, host)),
        out: out_,
    };
    if let Some(s) = sink.stream.as_mut() {
        let frames = sse_start(s, prompt_len);
        sink.send(frames);
    }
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
    let ended = matcher.as_ref().is_some_and(Guide::is_terminated);

    let mut prompt_logprobs = Vec::new();
    let mut logprobs: Vec<(Token, Logprob)> = Vec::new();
    let budget = req.max_tokens.min(room);
    let mut sampled = 0usize;
    let ran: Result<(), String> = async {
        // Nothing is left to generate.
        if ended || budget == 0 {
            return Ok(());
        }
        let s = sampling(&req.sampling);
        let pipe = Pipeline::new();
        // Drafting where it pays, with nothing a draft cannot carry
        // (penalties, a grammar, logprobs, pictures).
        let carried = canvas.is_none()
            && req.sampling.speculative
            && !s.penalized()
            && matcher.is_none()
            && s.logprobs.is_none()
            && s.prompt_logprobs.is_none()
            && prompt.images.is_empty()
            && prompt.clips.is_empty();
        let draft = carried.then(|| step::drafter(&pipe)).transpose()?.flatten();
        // The model's own head drafts where the request asks for it outright and
        // begins alone, or its route says always: a step holds drafting lanes or
        // plain ones, never both, so beside others each waits for the other's fires.
        let own = draft.is_none() && carried && step::head_depth() > 0;
        let asked = req.sampling.speculative_asked;
        let headed =
            own && asked && (req.sampling.speculative_beside || pipe.speculation_advised());
        if own && !asked {
            eprintln!(
                "the model's own draft head (`mtp.drafts`) is loaded and this answer is written \
                 a token a pass: a chat drafts by it where it says `\"speculative\": true`"
            );
        }
        let mut generation = match (draft, canvas) {
            (None, _) if headed => Generation::Headed(Box::new(step::headed_prefill(
                pipe,
                &prompt.tokens,
                &prompt.ends,
                s,
                budget,
            )?)),
            (Some(draft), _) => {
                let (m, anchor) =
                    step::dflash_prefill(pipe, &prompt.tokens, &prompt.ends, draft, s).await?;
                Generation::Drafted {
                    m: Box::new(m),
                    anchor,
                    first: true,
                }
            }
            (None, Some(canvas)) => Generation::Canvas(Box::new(step::canvas_prefill(
                pipe,
                &prompt.tokens,
                (&prompt.images, &prompt.at),
                &prompt.ends,
                (canvas, req.sampling.temperature),
                s,
                budget,
            )?)),
            (None, None) => {
                // What earlier turns left of the conversation is there: only
                // a clip past it is encoded.
                let hows: Vec<_> = prompt.clips.iter().map(|(_, clip)| clip.how()).collect();
                let mut heard: Vec<step::Heard> = (prompt.clips.iter().zip(&hows))
                    .flat_map(|((at, clip), hows)| {
                        (clip.runs.iter().zip(hows)).map(move |(&(run, rows), how)| step::Heard {
                            at: at + run,
                            rows: rows as u32,
                            clip: &clip.audio,
                            how,
                            values: Vec::new(),
                        })
                    })
                    .collect();
                let mut kept = None;
                if !heard.is_empty() {
                    let holds =
                        step::hold(&pipe, &prompt.tokens, &heard, prompt.at.first().copied())?;
                    let mut runs = heard.iter_mut();
                    for (_, clip) in &prompt.clips {
                        let runs: Vec<_> = runs.by_ref().take(clip.runs.len()).collect();
                        if runs.iter().all(|run| run.at + run.rows <= holds.rows) {
                            continue;
                        }
                        let values = clip.hear(&pipe).await?;
                        let width = values.len() / clip.rows;
                        let mut rest = &values[..];
                        for run in runs {
                            // Its own rows alone: a clip may be hundreds of runs.
                            let (its, after) = rest.split_at(run.rows as usize * width);
                            run.values = its.to_vec();
                            rest = after;
                        }
                    }
                    kept = Some(holds);
                }
                let mask = matcher.as_ref().map(Guide::mask);
                let mut laid = step::Prompt {
                    tokens: &prompt.tokens,
                    images: &prompt.images,
                    at: &prompt.at,
                    ends: &prompt.ends,
                    heard: &heard,
                    kept,
                    inputs: None,
                };
                let ahead = match crate::vision::Vision::of_model()? {
                    Some(vision) if vision.ahead && !laid.images.is_empty() => {
                        Some(step::ahead(&pipe, laid.tokens, laid.images, laid.at).await?)
                    }
                    _ => None,
                };
                if let Some(ahead) = &ahead {
                    laid = step::Prompt {
                        tokens: &ahead.tokens,
                        images: &[],
                        at: &[],
                        ends: &[],
                        heard: &[],
                        kept: Some(ahead.kept.clone()),
                        inputs: Some(ahead.inputs.clone()),
                    };
                }
                let run = step::prefill(pipe, laid, s, budget, mask.as_deref()).await?;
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
                Generation::Headed(m) => match step::headed_take(m).await? {
                    Some(tokens) => tokens.into_iter().map(|t| (t, None)).collect(),
                    None => break,
                },
                Generation::Canvas(m) => match step::canvas_take(m).await? {
                    Some(tokens) => tokens.into_iter().map(|t| (t, None)).collect(),
                    None => break,
                },
            };
            for (id, lp) in batch {
                sampled += 1;
                if let Some(m) = matcher.as_mut() {
                    m.accept(id)?;
                }
                // One token's turn: named, counted, ended on a stop, sent.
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
                let spent = !matches!(generation, Generation::Plain(_)) && sampled == budget;
                if ended || spent || matcher.as_ref().is_some_and(Guide::is_terminated) {
                    match &mut generation {
                        Generation::Plain(run) => step::stop(run),
                        Generation::Drafted { m, .. } => step::dflash_stop(m),
                        Generation::Headed(m) => step::headed_stop(m),
                        Generation::Canvas(m) => step::canvas_stop(m),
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
            None => {
                let error = protocol.server(e);
                if let Some(s) = sink.stream.as_mut() {
                    let frames = sse_error(s, &error);
                    sink.send(frames);
                }
                return Err(error);
            }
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
    let mut outcome = Finished::new(finish, std::mem::take(&mut out.content));
    outcome.stop_sequence = out.stop_sequence.take();
    outcome.stop_token = out.stop_token;
    outcome.stop_reason = stop_reason;
    outcome.prompt_tokens = prompt.tokens.len();
    outcome.cached_tokens = cached_tokens.min(prompt.tokens.len());
    outcome.completion_tokens = sampled;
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::route;

    /// What every chat route may state is read before its family's own, which
    /// would refuse it by name.
    #[test]
    fn a_route_says_whether_its_chats_draft_beside_others() {
        let over = json!({"model": "mine", "stop": "</s>"});
        assert_eq!(route(&over), Ok((json!({"stop": "</s>"}), false)));
        let always = json!({"speculative": "always", "stop": "</s>"});
        assert_eq!(route(&always), Ok((json!({"stop": "</s>"}), true)));
        for other in [json!(true), json!("never")] {
            let why = route(&json!({ "speculative": other })).unwrap_err();
            assert!(why.contains("\"always\""), "{why}");
        }
    }
}
