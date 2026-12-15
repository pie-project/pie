//! One request, start to finish: prompt, constraint, generation, and the
//! classified event stream — with stop tokens, stop sequences and the
//! token budget applied.

use std::cell::{Cell, RefCell};
use std::ops::ControlFlow;
use std::rc::Rc;

use inferlet::chat;
use inferlet::grammar::{Grammar, Matcher};
use inferlet::pie::inferlet::tools;

use crate::demux::{Demux, Event};
use crate::generate::{Guide, Logprob, Whole, generate};
use crate::holdback::HoldBack;
use crate::prompt;
use crate::request::{Request, ResponseFormat, ToolCall, ToolChoice};
use crate::trigger::{self, Triggered};

/// Why generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its turn.
    Stop,
    /// The token budget ran out.
    Length,
    /// The turn ended with tool calls.
    ToolCalls,
    StopSequence,
    /// The host stopped it (a policy's terminate): the tokens so far stand,
    /// and [`Outcome::stop_reason`] says why.
    Abort,
}

/// How a fire refused because the host stopped the process reads: this,
/// then the reason. The runtime's `policy::STOPPED`.
pub const STOPPED: &str = "stopped by policy: ";

#[derive(Clone, Debug)]
pub struct Outcome {
    pub finish: Finish,
    /// The stop sequence that ended generation, when one did.
    pub stop_sequence: Option<String>,
    /// Why the host stopped it, when it did ([`Finish::Abort`]).
    pub stop_reason: Option<String>,
    pub stop_token: Option<u32>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    /// Every sampled token's logprobs, in order (the stop token that ended
    /// the turn among them), where the request asked for them.
    pub logprobs: Vec<(u32, Logprob)>,
    /// Every prompt token with its logprob under the tokens before it
    /// (`None` for the first, which nothing conditions), the model's prefix
    /// among them, where the request asked for them.
    pub prompt_logprobs: Vec<(u32, Option<Logprob>)>,
    pub prompt_token_ids: Vec<u32>,
    pub token_ids: Vec<u32>,
}

/// The prompt's tokens beside their scores: the first has none, each after
/// it the score of the row before it.
fn pair_prompt(tokens: &[u32], scored: &[Logprob]) -> Vec<(u32, Option<Logprob>)> {
    tokens
        .iter()
        .zip(std::iter::once(None).chain(scored.iter().cloned().map(Some)))
        .map(|(&token, lp)| (token, lp))
        .collect()
}

/// A guide that holds only once the thinking block closes: free while the
/// demux reads reasoning (`reasoning`, which it sets as it reads each
/// token), then `then` from the token after the block's close on.
struct Held {
    reasoning: Rc<Cell<bool>>,
    then: Box<dyn Guide>,
}

impl Guide for Held {
    fn mask(&mut self) -> Vec<u32> {
        if self.reasoning.get() {
            Vec::new()
        } else {
            self.then.mask()
        }
    }

    // The guide is advanced ahead of the demux: the token that closes the
    // block is accepted while it still reads as reasoning, and passes.
    fn accept(&mut self, token: u32) -> Result<(), String> {
        if self.reasoning.get() {
            Ok(())
        } else {
            self.then.accept(token)
        }
    }

    fn is_terminated(&self) -> bool {
        !self.reasoning.get() && self.then.is_terminated()
    }
}

/// Take a continued turn past `tokens`, which its client was sent: each
/// through the guide and then `read`, in the order a sampled token goes. The
/// grammar goes on where the turn was cut; begun anew, it would hold the rest
/// to a second answer, or wait for a thinking block to close that had. `Break`
/// where one of them ended the turn: nothing follows it.
fn replay(
    tokens: &[u32],
    mut guide: Option<&mut dyn Guide>,
    mut read: impl FnMut(u32) -> ControlFlow<()>,
) -> Result<ControlFlow<()>, String> {
    for &token in tokens {
        if let Some(guide) = guide.as_deref_mut() {
            guide
                .accept(token)
                .map_err(|e| format!("advance grammar: {e}"))?;
        }
        if read(token).is_break() {
            return Ok(ControlFlow::Break(()));
        }
    }
    Ok(match guide {
        Some(guide) if guide.is_terminated() => ControlFlow::Break(()),
        _ => ControlFlow::Continue(()),
    })
}

/// Whether the turn's `nth` token (from 1) ends it: how, and the stop token
/// the request asked for if that did. `stops` are the model's own; `read`
/// reads the token's text, and breaks where a stop sequence was in it.
fn ends(
    req: &Request,
    stops: &[u32],
    token: u32,
    nth: usize,
    read: impl FnOnce() -> ControlFlow<()>,
) -> Option<(Finish, Option<u32>)> {
    if stops.contains(&token) {
        return (!req.ignore_eos && nth > req.min_tokens).then_some((Finish::Stop, None));
    }
    let asked = req.stop_token_ids.contains(&token) && nth > req.min_tokens;
    if (!asked || req.include_stop_str_in_output) && read().is_break() {
        return Some((Finish::StopSequence, None));
    }
    asked.then_some((Finish::StopSequence, Some(token)))
}

/// The constraint a request puts on the output, as a live guide.
fn constraint(req: &Request) -> Result<Option<Box<dyn Guide>>, String> {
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
        // A model with no tool-call syntax cannot be held to one.
        let grammar = tools::format(&callable)
            .ok_or("tool_choice forces a call, but this model has no tool-call format")?;
        // A tool named is called once, so the answer ends as soon as the
        // grammar could; `required` may call several times, to a stop.
        let stops = match req.tool_choice {
            ToolChoice::Named(_) => Vec::new(),
            _ => chat::stop_tokens(),
        };
        return Ok(Some(Box::new(Whole::new(
            Matcher::new(&grammar, &chat::stop_tokens()),
            stops,
        ))));
    }
    let grammar = match &req.response_format {
        ResponseFormat::Text => return Ok(None),
        ResponseFormat::StructuralTag(tag) => {
            tag.validate()?;
            let triggered = Triggered::new(tag.clone(), trigger::Host::new());
            return Ok(Some(Box::new(triggered)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    Ok(Some(Box::new(Whole::new(
        Matcher::new(&grammar, &chat::stop_tokens()),
        chat::stop_tokens(),
    ))))
}

/// Whether the grammar `req` holds its answer to can be built; else why not,
/// the request's mistake. An adapter asks before its stream's first frame
/// and answers a 400 in its API's shape; [`run`] builds it again.
pub fn check(req: &Request) -> Result<(), String> {
    constraint(req).map(drop)
}

/// Content on its way to the sink passes the stop-sequence filter; what the
/// filter lets through is the content. Every other event goes straight out.
struct Output {
    stops: HoldBack,
    include_stop: bool,
    content: String,
    finish: Option<Finish>,
    stop_sequence: Option<String>,
    stop_token: Option<u32>,
}

impl Output {
    fn new(req: &Request) -> Self {
        Self {
            stops: HoldBack::new(req.stop.clone()),
            include_stop: req.include_stop_str_in_output,
            content: String::new(),
            finish: None,
            stop_sequence: None,
            stop_token: None,
        }
    }

    fn deliver(&mut self, events: Vec<Event>, sink: &mut dyn FnMut(Event)) -> ControlFlow<()> {
        for event in events {
            match event {
                Event::Text(text) => {
                    let released = self.stops.push(&text);
                    self.send(released.text, sink);
                    if let Some(hit) = released.hit {
                        let marker = self.stops.marker(hit).to_string();
                        if self.include_stop {
                            self.send(marker.clone(), sink);
                        }
                        self.finish = Some(Finish::StopSequence);
                        self.stop_sequence = Some(marker);
                        return ControlFlow::Break(());
                    }
                }
                other => sink(other),
            }
        }
        ControlFlow::Continue(())
    }

    fn end(&mut self, held: Vec<Event>, sink: &mut dyn FnMut(Event)) {
        if self.stop_sequence.is_some() {
            return;
        }
        if self.deliver(held, sink).is_continue() {
            let rest = self.stops.flush();
            self.send(rest, sink);
        }
    }

    fn send(&mut self, text: String, sink: &mut dyn FnMut(Event)) {
        if !text.is_empty() {
            self.content.push_str(&text);
            sink(Event::Text(text));
        }
    }
}

/// Whether `req`'s grammar waits for the thinking block its cue opened
/// (`opened`) to close. One that holds from the first token (a forced call,
/// a JSON response_format) does: the model reasons first, and the answer is
/// held to the grammar after (as vLLM holds a guided answer past the
/// reasoning). A structural tag waits for its own triggers, and a raw
/// prompt has no cue, so nothing would ever close its block.
fn past_reasoning(req: &Request, opened: bool) -> bool {
    let whole = req.forces_tool_call()
        || matches!(
            req.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
        );
    let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
    whole && opened && !raw
}

/// Run `req`, handing every event to `sink` as it happens.
pub async fn run(req: &Request, sink: impl FnMut(Event)) -> Result<Outcome, String> {
    // The prompt's logprobs and the tokens' events both go out through it.
    let sink = RefCell::new(sink);
    let mut prompt = prompt::build(req)?;
    let prompt_len = prompt.tokens.len();
    // A turn continued here goes on after what the client was sent.
    let continued = crate::continuation::get()
        .map(|c| c.tokens)
        .unwrap_or_default();
    prompt.tokens.extend_from_slice(&continued);
    let mut generated = 0;
    let mut guide = constraint(req)?;
    let stop_tokens = chat::stop_tokens();
    let callable = !req.callable_tools().is_empty();
    let mut demux = Demux::new(
        &chat::cue_thinking(prompt::thinks(req)),
        req.choice,
        callable,
    );
    if req.raw_prompt.is_some() || req.prompt_tokens.is_some() {
        demux.verbatim();
    }
    let reasoning = Rc::new(Cell::new(demux.in_reasoning()));
    if past_reasoning(req, reasoning.get()) {
        guide = guide.map(|then| {
            Box::new(Held {
                reasoning: reasoning.clone(),
                then,
            }) as Box<dyn Guide>
        });
    }
    let mut out = Output::new(req);
    let mut error: Option<String> = None;
    let ids = req.return_token_ids;
    let prompt_token_ids = if ids {
        prompt.tokens[..prompt_len].to_vec()
    } else {
        Vec::new()
    };
    if ids && req.stream {
        (sink.borrow_mut())(Event::PromptTokens(prompt_token_ids.clone()));
    }
    let mut token_ids: Vec<u32> = Vec::new();
    // What the client was sent already passes through the decoders, the
    // stop hold-back and the adapter's stream, whose frames the client has
    // (`crate::continuation`), so they all stand where they stood.
    let mut take = |token: u32| -> ControlFlow<()> {
        generated += 1;
        let ended = ends(req, &stop_tokens, token, generated, || {
            match demux.feed(token) {
                Ok(events) => {
                    reasoning.set(demux.in_reasoning());
                    out.deliver(events, &mut *sink.borrow_mut())
                }
                Err(e) => {
                    error = Some(e);
                    ControlFlow::Break(())
                }
            }
        });
        let Some((finish, stop_token)) = ended else {
            return ControlFlow::Continue(());
        };
        out.finish = Some(finish);
        out.stop_token = stop_token;
        ControlFlow::Break(())
    };
    let replayed = guide.as_mut().map(|g| g.as_mut() as &mut dyn Guide);
    let ended = replay(&continued, replayed, |token| {
        if ids {
            token_ids.push(token);
            if req.stream {
                (sink.borrow_mut())(Event::Tokens(vec![token]));
            }
        }
        take(token)
    })?;
    let budget = match ended {
        ControlFlow::Break(()) => 0,
        ControlFlow::Continue(()) => req.max_tokens.saturating_sub(continued.len()),
    };
    if budget == 0 && !continued.is_empty() && req.stream && req.sampling.prompt_logprobs.is_some()
    {
        // The client has its prompt's scores, whose frame is one of those
        // dropped.
        (sink.borrow_mut())(Event::PromptLogprobs(Vec::new()));
    }

    // A continued turn's own tokens are no part of the prompt it scores.
    let mut prompt_logprobs = Vec::new();
    let mut on_prompt = |scored: &[Logprob]| {
        prompt_logprobs = pair_prompt(&prompt.tokens[..prompt_len], scored);
        if req.stream {
            (sink.borrow_mut())(Event::PromptLogprobs(prompt_logprobs.clone()));
        }
    };

    let mut logprobs: Vec<(u32, Logprob)> = Vec::new();
    let mut on_token = |token: u32, logprob: Option<Logprob>| -> ControlFlow<()> {
        crate::continuation::note(token);
        if ids {
            token_ids.push(token);
            if req.stream {
                (sink.borrow_mut())(Event::Tokens(vec![token]));
            }
        }
        if let Some(logprob) = logprob {
            if req.stream {
                (sink.borrow_mut())(Event::Logprobs(vec![(token, logprob.clone())]));
            }
            logprobs.push((token, logprob));
        }
        take(token)
    };
    // Its passes state their rows final, stop sequences or
    // none: a stop sequence only cuts the output (`Output::deliver`), the
    // set ends with the request, and nothing is taken back.
    let ran = generate(
        &prompt,
        req.sampling,
        budget,
        guide.as_mut().map(|g| g.as_mut() as &mut dyn Guide),
        &mut on_prompt,
        &mut on_token,
    )
    .await;
    // Stopped by the host, it ends here with what it sampled.
    let mut stop_reason = None;
    let sampled = match ran {
        Ok(done) => done.sampled,
        Err(e) => match e.find(STOPPED) {
            Some(at) => {
                stop_reason = Some(e[at + STOPPED.len()..].to_string());
                generated - continued.len()
            }
            None => return Err(e),
        },
    };
    let cached_tokens = inferlet::session::cached_tokens() as usize;
    let mut sink = sink.into_inner();
    if let Some(e) = error {
        return Err(e);
    }

    out.end(demux.finish(), &mut sink);

    let mut finish = match out.finish {
        _ if stop_reason.is_some() => Finish::Abort,
        Some(f) => f,
        None if guide.as_ref().is_some_and(|g| g.is_terminated()) => Finish::Stop,
        None => Finish::Length,
    };
    if finish == Finish::Stop && !demux.tool_calls.is_empty() {
        finish = Finish::ToolCalls;
    }

    // A continued turn's counts are the turn's, not this launch's: what the
    // client was sent before its worker was lost is completion, not prompt.
    let continued = continued.len();
    Ok(Outcome {
        finish,
        stop_sequence: out.stop_sequence,
        stop_token: out.stop_token,
        stop_reason,
        prompt_tokens: prompt.tokens.len() - continued,
        cached_tokens: cached_tokens.min(prompt.tokens.len() - continued),
        completion_tokens: sampled + continued,
        content: out.content,
        reasoning: demux.reasoning_text,
        tool_calls: demux.tool_calls,
        logprobs,
        prompt_logprobs,
        prompt_token_ids,
        token_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grammar of one answer, its tokens in order, the last a stop.
    struct Spelled(&'static [u32], usize);

    impl Guide for Spelled {
        fn mask(&mut self) -> Vec<u32> {
            self.0.get(self.1).map_or(vec![0], |t| vec![1 << t])
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            if self.0.get(self.1) != Some(&token) {
                return Err(format!("token {token} rejected"));
            }
            self.1 += 1;
            Ok(())
        }

        fn is_terminated(&self) -> bool {
            self.1 == self.0.len()
        }
    }

    const CLOSE: u32 = 9;
    const MARKER: u32 = 8;
    const ANSWER: &[u32] = &[MARKER, 1, 2, 1, 3];

    /// The turn's guide, held past its reasoning where it has any, and
    /// whether its demux reads reasoning.
    fn held(thinks: bool) -> (Box<dyn Guide>, Rc<Cell<bool>>) {
        let reasoning = Rc::new(Cell::new(thinks));
        let then: Box<dyn Guide> = Box::new(Spelled(ANSWER, 0));
        let guide = if thinks {
            Box::new(Held {
                reasoning: reasoning.clone(),
                then,
            })
        } else {
            then
        };
        (guide, reasoning)
    }

    /// `turn` cut after every one of its tokens: from there on, the run that
    /// takes it up allows what the one never cut does, and ends where it does.
    fn cut_anywhere(thinks: bool, turn: &[u32]) {
        for cut in 0..=turn.len() {
            let (mut whole, at_whole) = held(thinks);
            let (mut taken_up, at_taken_up) = held(thinks);
            let step = |guide: &mut Box<dyn Guide>, reasoning: &Cell<bool>, token| {
                guide.accept(token).unwrap();
                reasoning.set(reasoning.get() && token != CLOSE);
            };
            for &token in &turn[..cut] {
                step(&mut whole, &at_whole, token);
            }
            let read = |token| {
                at_taken_up.set(at_taken_up.get() && token != CLOSE);
                ControlFlow::Continue(())
            };
            let ended = replay(&turn[..cut], Some(taken_up.as_mut()), read).unwrap();
            assert_eq!(ended.is_break(), cut == turn.len(), "its stop was sent");
            for at in cut..=turn.len() {
                assert_eq!(
                    (taken_up.mask(), taken_up.is_terminated()),
                    (whole.mask(), whole.is_terminated()),
                    "cut after {cut} of {turn:?}, at {at}"
                );
                if let Some(&token) = turn.get(at) {
                    step(&mut whole, &at_whole, token);
                    step(&mut taken_up, &at_taken_up, token);
                }
            }
            assert!(taken_up.is_terminated());
        }
    }

    #[test]
    fn a_turn_cut_anywhere_goes_on_under_its_grammar_where_it_stood() {
        // The marker a call opens on and its arguments among the cuts.
        cut_anywhere(false, ANSWER);
    }

    #[test]
    fn a_turn_ends_where_its_stop_is_continued_or_sampled() {
        const STOP: u32 = 2;
        const ASKED: u32 = 7;
        let mut req = Request::new(Vec::new());
        req.stop_token_ids = vec![ASKED];
        let ends = |req: &Request, token, nth, hit| {
            let mut read = 0;
            let ended = super::ends(req, &[STOP], token, nth, || {
                read += 1;
                if hit {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            (ended, read)
        };
        let asked = Some((Finish::StopSequence, Some(ASKED)));
        assert_eq!(ends(&req, STOP, 1, false), (Some((Finish::Stop, None)), 0));
        assert_eq!(ends(&req, ASKED, 1, false), (asked, 0));
        assert_eq!(ends(&req, 5, 1, false), (None, 1));
        assert_eq!(
            ends(&req, 5, 1, true),
            (Some((Finish::StopSequence, None)), 1)
        );
        // A stop continued ends the turn before anything after it is read.
        let mut read = Vec::new();
        let ended = replay(&[5, 6, STOP, 5], None, |token| {
            read.push(token);
            match ends(&req, token, read.len(), false).0 {
                Some(_) => ControlFlow::Break(()),
                None => ControlFlow::Continue(()),
            }
        });
        assert_eq!(
            (ended, read),
            (Ok(ControlFlow::Break(())), vec![5, 6, STOP])
        );
        req.include_stop_str_in_output = true;
        assert_eq!(ends(&req, ASKED, 1, false), (asked, 1));
        req.min_tokens = 3;
        assert_eq!(ends(&req, STOP, 3, false), (None, 0));
        assert_eq!(ends(&req, ASKED, 3, false), (None, 1));
        assert_eq!(ends(&req, STOP, 4, false), (Some((Finish::Stop, None)), 0));
    }

    #[test]
    fn a_turn_cut_in_its_reasoning_or_past_it_is_held_past_it_alone() {
        cut_anywhere(true, &[&[5, 1, MARKER, 5, CLOSE][..], ANSWER].concat());
    }

    #[test]
    fn the_first_prompt_token_has_no_score_and_each_after_it_the_row_before_its() {
        let score = |logprob| Logprob {
            logprob,
            top: Vec::new(),
            rank: Some(1),
        };
        let paired = pair_prompt(&[10, 11, 12], &[score(-1.0), score(-2.0)]);
        assert_eq!(
            paired,
            vec![(10, None), (11, Some(score(-1.0))), (12, Some(score(-2.0)))]
        );
    }

    #[test]
    fn a_raw_prompts_grammar_waits_for_no_reasoning() {
        let mut req = Request::new(Vec::new());
        req.response_format = ResponseFormat::JsonObject;
        assert!(past_reasoning(&req, true), "the cue opened a block");
        assert!(!past_reasoning(&req, false), "the cue opened none");
        req.raw_prompt = Some("1 + 1 =".into());
        assert!(!past_reasoning(&req, true), "a raw prompt has no cue");
        req.raw_prompt = None;
        req.prompt_tokens = Some(vec![1, 2]);
        assert!(!past_reasoning(&req, true), "nor has a prompt of tokens");
    }

    fn stream(stop: &str, include: bool, pieces: &[&str]) -> (String, Option<String>) {
        let mut req = Request::new(Vec::new());
        req.stop = vec![stop.to_string()];
        req.include_stop_str_in_output = include;
        let mut out = Output::new(&req);
        let mut sent = String::new();
        let mut sink = |event: Event| {
            if let Event::Text(text) = event {
                sent.push_str(&text);
            }
        };
        for piece in pieces {
            if out
                .deliver(vec![Event::Text(piece.to_string())], &mut sink)
                .is_break()
            {
                break;
            }
        }
        out.end(vec![Event::Text("<after>".into())], &mut sink);
        assert_eq!(sent, out.content, "what streamed is the content");
        (out.content, out.stop_sequence)
    }

    #[test]
    fn a_stop_sequence_ends_the_content_and_is_in_it_only_when_asked() {
        let pieces = ["{\"city\": 1}\n</tool", "_call>\nmore"];
        let stop = Some("</tool_call>".to_string());
        assert_eq!(
            stream("</tool_call>", false, &pieces),
            ("{\"city\": 1}\n".into(), stop.clone())
        );
        assert_eq!(
            stream("</tool_call>", true, &pieces),
            ("{\"city\": 1}\n</tool_call>".into(), stop)
        );
    }

    #[test]
    fn text_held_for_a_stop_sequence_that_never_came_is_content_at_the_end() {
        assert_eq!(
            stream("END", false, &["THE E"]),
            ("THE E<after>".into(), None)
        );
    }
}
