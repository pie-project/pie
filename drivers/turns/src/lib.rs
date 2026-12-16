//! The turns driver: models whose chat template writes each message by a
//! pattern its role has (phi-4, Falcon-Instruct), stated in the
//! deployment's `driver_args` ([`template::Template`]), and base models,
//! which state no pattern and serve completions. Over the OpenAI, Anthropic
//! and Gemini APIs.
//!
//! `main` reads the gateway's envelope into a request ([`inferlet_wire`]),
//! refuses what the template cannot hold (tools, above all), renders the
//! prompt ([`prompt`]), and generates each choice in one flat loop over
//! [`inferlet::step`]: fire, take a token, stop where the turn ends, and
//! send the frames the wire's stream functions answer. Every token is
//! content. Nothing calls back into it.

pub mod prompt;
pub mod relay;
pub mod template;

use std::cell::RefCell;

use inferlet::eta::Pipeline;
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::holdback::HoldBack;
use inferlet::step;
use inferlet::tokenizer::TextDecoder;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ApiError, ChatProtocol, ChatRequest, ChatStream, Envelope, Finish, Finished, Frame, Host,
    Logprob, LogprobsMode, ResponseFormat, Token, emit_error, emit_json, parse_chat, sse_content,
    sse_done, sse_finish, sse_logprobs, sse_prompt_logprobs, sse_prompt_tokens, sse_start,
    sse_tokens,
};

use crate::relay::Relay;
use crate::template::Template;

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
    // The deployment's template: its config, never the model.
    let template = Template::of_args(&envelope.driver_args)
        .map_err(|e| emit_error(ApiError::openai_server(e)))?;
    // Ahead of the stream's first frame: nothing is sent yet.
    admit(&template, &protocol, &req)?;
    let model = Model {
        stops: template
            .stop_ids(inferlet::tokenizer::token_id)
            .map_err(|e| emit_error(ApiError::openai_server(e)))?,
        template,
        bos: inferlet::model::role("bos"),
    };
    let host = Host {
        short_id: short_id.clone(),
        created: envelope.time,
        model: inferlet::model::name(),
        // A completion's echo does not spell the bos its prompt opens on.
        prefix_tokens: prefix_tokens(&req, &model),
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

/// What the template cannot hold is the request's mistake: a 400 in its
/// protocol's shape, with the reason.
fn admit(template: &Template, protocol: &ChatProtocol, req: &ChatRequest) -> Result<(), String> {
    match template.refuses(req) {
        Some(why) => Err(emit_error(protocol.invalid(why))),
        None => Ok(()),
    }
}

/// What the template says of the loaded model.
struct Model {
    template: Template,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The token its tokenizer opens a text on, if any.
    bos: Option<u32>,
}

/// How many tokens [`prompt::build`] puts ahead of a completion's text.
fn prefix_tokens(req: &ChatRequest, model: &Model) -> usize {
    match (&req.raw_prompt, model.bos) {
        (Some(raw), Some(bos)) => usize::from(inferlet::model::encode(raw).first() != Some(&bos)),
        _ => 0,
    }
}

/// The model's text for one token, as a logprob names it.
fn token(id: u32) -> Token {
    let (text, bytes) = inferlet::tokenizer::token_text(id);
    Token::new(id, text, bytes)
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

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, stops: &[u32]) -> Result<Option<Guide>, String> {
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
            return Ok(Some(Guide::by(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    Ok(Some(Guide::whole(&grammar, stops)))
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
    /// The bytes a token stands for, each kept: a completion's first space
    /// parts it from its prompt, where a tokenizer's decode may drop it.
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
    /// Drop the whitespace a chat's answer opens on: the cue ends where the
    /// model writes it. A completion keeps its own.
    strip_leading: bool,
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

    fn content(&mut self, text: &str) {
        if let Some(s) = self.stream.as_mut() {
            let frames = sse_content(s, text);
            self.send(frames);
        }
    }
}

impl Output {
    fn new(req: &ChatRequest, bytes: fn(u32) -> Vec<u8>) -> Self {
        Self {
            bytes,
            decoder: TextDecoder::new(),
            strip_leading: req.raw_prompt.is_none() && req.prompt_tokens.is_none(),
            stops: HoldBack::new(req.stop.clone()),
            include_stop: req.include_stop_str_in_output,
            content: String::new(),
            finish: None,
            stop_sequence: None,
            stop_token: None,
        }
    }

    /// One token's text out through the stop filter: whether a stop
    /// sequence ended the content.
    fn feed(&mut self, token: u32, sink: &mut Sink) -> bool {
        let text = self.decoder.feed_bytes(&(self.bytes)(token));
        self.deliver(&text, sink)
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
        let Some((finish, stop_token)) = req.read_token(stops, id, nth, || self.feed(id, sink))
        else {
            return false;
        };
        self.finish = Some(finish);
        self.stop_token = stop_token;
        true
    }

    fn deliver(&mut self, text: &str, sink: &mut Sink) -> bool {
        let text = if self.strip_leading {
            text.trim_start()
        } else {
            text
        };
        if text.is_empty() {
            return false;
        }
        self.strip_leading = false;
        let released = self.stops.push(text);
        self.text(&released.text, sink);
        let Some(hit) = released.hit else {
            return false;
        };
        let marker = self.stops.marker(hit).to_string();
        if self.include_stop {
            self.text(&marker, sink);
        }
        self.finish = Some(Finish::StopSequence);
        self.stop_sequence = Some(marker);
        true
    }

    /// The generation ended: what was held goes out.
    fn end(&mut self, sink: &mut Sink) {
        if self.stop_sequence.is_some() {
            return;
        }
        let rest = self.decoder.finish();
        if !self.deliver(&rest, sink) {
            let rest = self.stops.flush();
            self.text(&rest, sink);
        }
    }

    fn text(&mut self, text: &str, sink: &mut Sink) {
        if !text.is_empty() {
            self.content.push_str(text);
            sink.content(text);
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
    // Ahead of the stream's first frame: a grammar that cannot be built is
    // the request's mistake, a 400 in its protocol's shape.
    let mut matcher = guide(&req, &model.stops).map_err(|e| emit_error(protocol.invalid(e)))?;
    // So is a picture that cannot be read.
    let mut prompt = prompt::build(&req, &model.template, model.bos, inferlet::model::encode)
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
    let mut generated = 0;
    let mut out = Output::new(&req, |token| {
        inferlet::model::token_bytes(&[token]).concat()
    });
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
        ended = out.token(token, generated, &req, &model.stops, &mut sink);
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
                        images: &prompt.images,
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
                let ended = out.token(id, generated, &req, &model.stops, &mut sink);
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

    let finish = match out.finish {
        _ if stop_reason.is_some() => Finish::Abort,
        Some(f) => f,
        None if matcher.as_ref().is_some_and(Guide::is_terminated) => Finish::Stop,
        None => Finish::Length,
    };
    let continued = continued.len();
    let mut outcome = Finished::new(finish, std::mem::take(&mut out.content));
    outcome.stop_sequence = out.stop_sequence.take();
    outcome.stop_token = out.stop_token;
    outcome.stop_reason = stop_reason;
    outcome.prompt_tokens = prompt.tokens.len() - continued;
    outcome.cached_tokens = cached_tokens.min(prompt.tokens.len() - continued);
    outcome.completion_tokens = sampled + continued;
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
    use std::sync::LazyLock;

    use super::*;
    use inferlet_wire::{Message, Role};
    use serde_json::{Value, json};
    use tokenizer::{Specials, Tokenizer};

    /// The answer to `body` at `path`, under `driver_args`: the error's
    /// status and message, or none.
    fn answer(driver_args: &Value, path: &str, body: Value) -> Option<(u64, String)> {
        let envelope = Envelope::parse(&json!({"path": path, "body": body}).to_string()).unwrap();
        let (protocol, req) = parse_chat(&envelope).unwrap();
        let template = Template::of_args(driver_args).unwrap();
        let error = admit(&template, &protocol, &req).err()?;
        let error: Value = serde_json::from_str(&error).unwrap();
        let message = error["body"]["error"]["message"].as_str().unwrap();
        Some((error["status"].as_u64().unwrap(), message.into()))
    }

    #[test]
    fn what_the_template_cannot_hold_is_a_400_with_the_reason() {
        let base = json!({"stop": "</s>"});
        let chat = json!({"stop": "</s>", "user": "U {}", "assistant": "A {}", "cue": "A"});
        let say = json!([{"role": "user", "content": "hi"}]);
        for stream in [false, true] {
            for (path, body) in [
                (
                    "/v1/chat/completions",
                    json!({"messages": say, "stream": stream}),
                ),
                (
                    "/v1/messages",
                    json!({"messages": say, "max_tokens": 4, "stream": stream}),
                ),
            ] {
                let (status, why) = answer(&base, path, body.clone()).unwrap();
                assert_eq!(status, 400, "{path}");
                assert!(why.contains("no chat template"), "{path}: {why}");
                assert_eq!(answer(&chat, path, body), None, "{path}");
            }
            let tools = json!([{"type": "function", "function": {"name": "f"}}]);
            let body = json!({"messages": say, "tools": tools, "stream": stream});
            let (status, why) = answer(&chat, "/v1/chat/completions", body).unwrap();
            assert_eq!(status, 400);
            assert!(why.contains("`tools`"), "{why}");
            let body = json!({"prompt": "hi", "stream": stream});
            assert_eq!(answer(&base, "/v1/completions", body), None);
        }
    }

    /// A vocabulary in Llama 2's style, whose decode drops a text's first
    /// space: `<unk>`, the 256 bytes, then these.
    fn llama2() -> Tokenizer {
        let bytes = (0..=255u8).map(|b| format!("<0x{b:02X}>"));
        let pieces = ["\u{2581}Paris", "\u{2581}is", "\u{2581}"].map(String::from);
        let vocab: serde_json::Map<_, _> = (["<unk>".to_string()].into_iter())
            .chain(bytes)
            .chain(pieces)
            .enumerate()
            .map(|(id, piece)| (piece, json!(id)))
            .collect();
        let replace = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
        json!({
            "added_tokens": [{"id": 0, "content": "<unk>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "\u{2581}"}, replace(" ", "\u{2581}")]},
            "pre_tokenizer": null,
            "decoder": {"type": "Sequence", "decoders": [replace("\u{2581}", " "),
                {"type": "ByteFallback"}, {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
            "model": {"type": "BPE", "unk_token": "<unk>", "fuse_unk": true,
                "byte_fallback": true, "vocab": vocab, "merges": []}
        })
        .to_string()
        .parse()
        .unwrap()
    }

    #[test]
    fn a_completion_keeps_its_first_space_and_a_chat_answer_opens_on_its_word() {
        static T: LazyLock<Tokenizer> = LazyLock::new(llama2);
        let content = |req: &ChatRequest, ids: &[u32]| {
            let mut out = Output::new(req, |id| T.id_to_text(id).unwrap().into_owned());
            let relay = RefCell::new(Relay::new(false, None, "id".into()));
            let mut sink = Sink {
                stream: None,
                relay: &relay,
            };
            for &id in ids {
                out.feed(id, &mut sink);
            }
            out.end(&mut sink);
            out.content
        };
        let byte = |b: u8| 1 + u32::from(b);
        let ids = [257, 258, 259, byte(0xC3), byte(0xA9)];
        assert_eq!(T.decode(&ids, Specials::Keep), "Paris is \u{e9}");
        let chat = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        assert_eq!(content(&chat, &ids), "Paris is \u{e9}");
        let mut raw = ChatRequest::new(Vec::new());
        raw.raw_prompt = Some("The capital of France is".into());
        assert_eq!(content(&raw, &ids), " Paris is \u{e9}");
        let mut tokens = ChatRequest::new(Vec::new());
        tokens.prompt_tokens = Some(vec![1, 2]);
        assert_eq!(content(&tokens, &ids), " Paris is \u{e9}");
    }
}
