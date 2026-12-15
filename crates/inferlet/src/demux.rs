//! Sampled tokens classified into what a chat API returns: a token inside a
//! thinking block is reasoning, a token inside a tool call is a call, and
//! everything else is content.
//!
//! Three decoders see each token, as the host's did: one for text, one for
//! thinking blocks and one for tool calls. Each answers one event a token,
//! the ones a token made past its first waiting for the next, so a stream
//! reads as it read from the host. The start of a call is caught on the
//! content side, by holding back [`Protocol::hold`] so it never streams out
//! as content.
//!
//! What differs by protocol is data ([`Protocol`]): the tokens that open
//! and close a thinking block, the text that opens and closes a call, and
//! the function that reads a call's name and arguments. Plain state and
//! methods; no traits.

use std::collections::VecDeque;

use crate::holdback::HoldBack;
use crate::tokenizer::TextDecoder;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A chunk of the model's reasoning.
    Reasoning(String),
    /// The reasoning block closed.
    ReasoningEnd,
    /// A chunk of content.
    Text(String),
    /// A complete tool call: its name and its arguments as a JSON document.
    ToolCall { name: String, arguments: String },
}

/// What a protocol's turns look like to the demux.
#[derive(Clone, Debug)]
pub struct Protocol {
    /// The tokens that open a thinking block, in order (`<think>` alone, or
    /// `<think>` and a newline), and the one that closes it. None open a
    /// block for a model with no thinking tokens: every token is content.
    pub think_open: Vec<u32>,
    pub think_close: u32,
    /// The generation starts inside a thinking block: the cue opened one.
    pub starts_inside: bool,
    /// The text that opens and closes one call.
    pub call_open: String,
    pub call_close: String,
    /// A call's body is JSON: its close is the first one outside a JSON
    /// string, so an argument that spells it does not cut the call short
    /// (Hermes calls). An XML call's values are bare text, where a quote
    /// opens no string.
    pub quoted: bool,
    /// A call's name and arguments from the text between its open and close.
    pub parse: fn(&str) -> Option<(String, String)>,
    /// Content held back where tools can be called, so a call's opening
    /// never streams out as content.
    pub hold: Vec<String>,
}

/// Calls read together: each one's name and its arguments as a JSON document.
pub type CallList = Vec<(String, String)>;

/// Calls that run to the end of the turn, where no text closes one: one
/// call or several, read together once the turn ends ([`Demux::turn_calls`]).
#[derive(Clone, Debug)]
pub struct TurnCalls {
    pub opens: Opens,
    /// The calls' names and arguments, from the text after a marker or the
    /// turn's whole text. `None` is no call: the text goes out as content.
    pub parse: fn(&str) -> Option<CallList>,
}

/// Where the calls of a [`TurnCalls`] begin.
#[derive(Clone, Debug)]
pub enum Opens {
    /// After this text, wherever the content holds it.
    Marker(String),
    /// At the first text of the content, or not at all: whether the text so
    /// far (from its first character that is no whitespace) opens a call,
    /// `None` while more of it is needed to tell.
    Start(fn(&str) -> Option<bool>),
}

/// How far a turn is into its calls.
#[derive(Clone, Debug, PartialEq, Eq)]
enum TurnState {
    /// Text held that may yet open a call.
    Held(String),
    /// The calls, as written so far.
    Calls(String),
    /// Content to the end of the turn.
    Content,
}

impl TurnCalls {
    /// `state` after `delta`, and the content it lets out.
    fn feed(&self, state: &mut TurnState, delta: &str) -> String {
        match state {
            TurnState::Content => return delta.to_string(),
            TurnState::Calls(calls) => {
                calls.push_str(delta);
                return String::new();
            }
            TurnState::Held(held) => held.push_str(delta),
        }
        let TurnState::Held(held) = state else {
            return String::new();
        };
        match &self.opens {
            Opens::Marker(marker) => {
                if let Some(at) = held.find(marker.as_str()) {
                    let content = held[..at].to_string();
                    *state = TurnState::Calls(held[at + marker.len()..].to_string());
                    return content;
                }
                let keep = (1..marker.len())
                    .rev()
                    .filter(|&n| marker.is_char_boundary(n))
                    .find(|&n| held.ends_with(&marker[..n]))
                    .unwrap_or(0);
                let tail = held.split_off(held.len() - keep);
                std::mem::replace(held, tail)
            }
            Opens::Start(opens) => match opens(held.trim_start()) {
                None => String::new(),
                Some(true) => {
                    *state = TurnState::Calls(std::mem::take(held));
                    String::new()
                }
                Some(false) => {
                    let content = std::mem::take(held);
                    *state = TurnState::Content;
                    content
                }
            },
        }
    }

    /// The turn ended: its calls, or the content still held.
    fn finish(&self, state: TurnState) -> Result<CallList, String> {
        match state {
            TurnState::Content => Err(String::new()),
            TurnState::Held(held) => Err(held),
            TurnState::Calls(calls) => (self.parse)(&calls).ok_or_else(|| match &self.opens {
                Opens::Marker(marker) => format!("{marker}{calls}"),
                Opens::Start(_) => calls,
            }),
        }
    }
}

/// Tokens to text by the bytes `bytes` says each stands for: the model's
/// ([`Text::model`]), or a table's in a test.
pub struct Text {
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
}

impl Text {
    #[must_use]
    pub fn new(bytes: fn(u32) -> Vec<u8>) -> Self {
        Self {
            bytes,
            decoder: TextDecoder::new(),
        }
    }

    /// Over the model's tokenizer.
    #[must_use]
    pub fn model() -> Self {
        Self::new(|token| crate::model::token_bytes(&[token]).concat())
    }

    fn feed(&mut self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().flat_map(|&t| (self.bytes)(t)).collect();
        if bytes.is_empty() {
            return String::new();
        }
        self.decoder.feed_bytes(&bytes)
    }

    fn finish(&mut self) -> String {
        self.decoder.finish()
    }

    fn reset(&mut self) {
        self.decoder.reset();
    }
}

#[derive(Debug)]
enum Thought {
    Start,
    Delta(String),
    Complete,
}

/// Thinking blocks, as the host's thinking decoder reads them: the open
/// sequence matched token by token (a token off it starts the match over).
struct Thinking {
    decoder: Text,
    open: Vec<u32>,
    close: u32,
    inside: bool,
    matched: usize,
    pending: VecDeque<Thought>,
}

impl Thinking {
    fn feed(&mut self, token: u32) -> Thought {
        let mut events = Vec::new();
        let mut content: Vec<u32> = Vec::new();
        if self.inside {
            if token == self.close {
                self.decoder.finish();
                self.decoder.reset();
                self.inside = false;
                events.push(Thought::Complete);
            } else {
                content.push(token);
            }
        } else if self.open.get(self.matched) == Some(&token) {
            self.matched += 1;
            if self.matched == self.open.len() {
                self.matched = 0;
                self.inside = true;
                self.decoder.reset();
                events.push(Thought::Start);
            }
        } else {
            self.matched = 0;
        }
        let delta = self.decoder.feed(&content);
        if events.is_empty() || !delta.is_empty() {
            events.push(Thought::Delta(delta));
        }
        self.pending.extend(events);
        self.pending
            .pop_front()
            .unwrap_or(Thought::Delta(String::new()))
    }
}

/// Tool calls, reported once complete.
struct Calls {
    decoder: Text,
    open: String,
    close: String,
    quoted: bool,
    parse: fn(&str) -> Option<(String, String)>,
    accumulated: String,
    inside: bool,
    /// Complete calls not yet answered: one goes out a token.
    pending: VecDeque<Option<(String, String)>>,
}

impl Calls {
    fn feed(&mut self, token: u32) -> Option<(String, String)> {
        let text = self.decoder.feed(&[token]);
        self.accumulated.push_str(&text);
        loop {
            if self.inside {
                let close = if self.quoted {
                    outside_string(&self.accumulated, &self.close)
                } else {
                    self.accumulated.find(&self.close)
                };
                let Some(at) = close else {
                    break;
                };
                let call = self.accumulated[..at].to_string();
                self.accumulated = self.accumulated[at + self.close.len()..].to_string();
                self.inside = false;
                if let Some(parsed) = (self.parse)(&call) {
                    self.pending.push_back(Some(parsed));
                }
            } else {
                let Some(at) = self.accumulated.find(&self.open) else {
                    break;
                };
                self.accumulated = self.accumulated[at + self.open.len()..].to_string();
                self.inside = true;
                self.pending.push_back(None);
            }
        }
        self.pending.pop_front().flatten()
    }
}

/// The first `closer` in `text` that is not inside a JSON string.
fn outside_string(text: &str, closer: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let closer = closer.as_bytes();
    let mut at = 0;
    let mut in_string = false;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' if in_string => at += 1,
            b'"' => in_string = !in_string,
            _ if !in_string && bytes[at..].starts_with(closer) => return Some(at),
            _ => {}
        }
        at += 1;
    }
    None
}

pub struct Demux {
    chat: Text,
    thinking: Thinking,
    calls: Calls,
    in_reasoning: bool,
    /// Drop whitespace at the start of a reasoning block: the template opens
    /// it with a newline.
    reasoning_strip_leading: bool,
    /// Whitespace at the end of the reasoning so far, held until more
    /// reasoning follows it.
    reasoning_held: String,
    in_tool_call: bool,
    tools_on: bool,
    verbatim: bool,
    content_filter: HoldBack,
    /// Drop whitespace at the start of the next content: a template puts a
    /// blank line after a thinking block or a tool call.
    strip_leading: bool,
    /// The turn's calls where they run to its end, in place of `calls`.
    turn: Option<(TurnCalls, TurnState)>,
    /// All the reasoning so far.
    pub reasoning_text: String,
}

impl Demux {
    /// `tools` is whether the request's tools can be called; `text` makes
    /// each decoder's text.
    #[must_use]
    pub fn new(text: fn() -> Text, protocol: Protocol, tools: bool) -> Self {
        assert!(
            !protocol.think_open.is_empty() || !protocol.starts_inside,
            "a generation cannot start inside a thinking block nothing opens"
        );
        let hold = if tools { protocol.hold } else { Vec::new() };
        Self {
            chat: text(),
            thinking: Thinking {
                decoder: text(),
                open: protocol.think_open,
                close: protocol.think_close,
                inside: protocol.starts_inside,
                matched: 0,
                pending: VecDeque::new(),
            },
            calls: Calls {
                decoder: text(),
                open: protocol.call_open,
                close: protocol.call_close,
                quoted: protocol.quoted,
                parse: protocol.parse,
                accumulated: String::new(),
                inside: false,
                pending: VecDeque::new(),
            },
            in_reasoning: protocol.starts_inside,
            reasoning_strip_leading: true,
            reasoning_held: String::new(),
            in_tool_call: false,
            tools_on: tools,
            verbatim: false,
            content_filter: HoldBack::new(hold),
            strip_leading: true,
            turn: None,
            reasoning_text: String::new(),
        }
    }

    /// Read calls that run to the end of the turn, rather than the
    /// protocol's, where the request's tools can be called.
    pub fn turn_calls(&mut self, calls: TurnCalls) {
        if self.tools_on {
            self.turn = Some((calls, TurnState::Held(String::new())));
        }
    }

    /// A raw prompt's continuation: every token is text.
    pub fn verbatim(&mut self) {
        self.verbatim = true;
    }

    /// Classify one token. Stop tokens must not be fed: the caller ends the
    /// turn on them and then calls [`Demux::finish`].
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let mut events = Vec::new();
        if self.verbatim {
            let delta = self.chat.feed(&[token]);
            if !delta.is_empty() {
                events.push(Event::Text(delta));
            }
            return events;
        }

        match self.thinking.feed(token) {
            Thought::Start => {
                self.in_reasoning = true;
                self.reasoning_strip_leading = true;
                self.reasoning_held.clear();
                return events;
            }
            Thought::Complete => {
                self.in_reasoning = false;
                self.reasoning_held.clear();
                self.strip_leading = true;
                events.push(Event::ReasoningEnd);
                return events;
            }
            Thought::Delta(delta) if self.in_reasoning => {
                let delta = if self.reasoning_strip_leading {
                    delta.trim_start().to_string()
                } else {
                    delta
                };
                let body = delta.trim_end();
                if body.is_empty() {
                    if !self.reasoning_strip_leading {
                        self.reasoning_held.push_str(&delta);
                    }
                    return events;
                }
                let tail = delta[body.len()..].to_string();
                let text = std::mem::take(&mut self.reasoning_held) + body;
                self.reasoning_held = tail;
                self.reasoning_strip_leading = false;
                self.reasoning_text.push_str(&text);
                events.push(Event::Reasoning(text));
                return events;
            }
            Thought::Delta(_) => {}
        }

        if let Some((calls, state)) = &mut self.turn {
            let delta = self.chat.feed(&[token]);
            let text = calls.feed(state, &delta);
            if !text.is_empty() {
                self.emit_text(&text, &mut events);
            }
            return events;
        }

        if self.tools_on
            && let Some((name, arguments)) = self.calls.feed(token)
        {
            self.in_tool_call = false;
            self.strip_leading = true;
            self.content_filter.flush();
            events.push(Event::ToolCall { name, arguments });
            return events;
        }

        let delta = self.chat.feed(&[token]);
        if self.in_tool_call {
            return events;
        }
        let released = self.content_filter.push(&delta);
        self.emit_text(&released.text, &mut events);
        if released.hit.is_some() {
            self.in_tool_call = true;
        }
        events
    }

    /// The stream ended: release held content, or the calls the turn ended
    /// with.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if let Some((calls, state)) = self.turn.take()
            && !self.verbatim
        {
            match calls.finish(state) {
                Ok(calls) => events.extend(
                    calls
                        .into_iter()
                        .map(|(name, arguments)| Event::ToolCall { name, arguments }),
                ),
                Err(rest) => self.emit_text(&rest, &mut events),
            }
            return events;
        }
        if !self.in_tool_call {
            let rest = self.content_filter.flush();
            self.emit_text(&rest, &mut events);
        }
        events
    }

    fn emit_text(&mut self, text: &str, events: &mut Vec<Event>) {
        let text = if self.strip_leading {
            let trimmed = text.trim_start();
            if trimmed.is_empty() {
                return;
            }
            self.strip_leading = false;
            trimmed
        } else {
            text
        };
        events.push(Event::Text(text.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(token: u32) -> Vec<u8> {
        let text = match token {
            1 => "<think>",
            2 => "</think>",
            3 => "\nhello\n",
            4 => "\n\n world",
            5 => "<call>",
            6 => " f(x) ",
            7 => "</call>",
            8 => " <ca",
            9 => "\n",
            10 => " g(\"a </call> b\") ",
            _ => "",
        };
        text.as_bytes().to_vec()
    }

    fn parse(span: &str) -> Option<(String, String)> {
        let span = span.trim();
        let open = span.find('(')?;
        Some((span[..open].into(), span[open + 1..span.len() - 1].into()))
    }

    fn protocol(open: Vec<u32>, inside: bool) -> Protocol {
        Protocol {
            think_open: open,
            think_close: 2,
            starts_inside: inside,
            call_open: "<call>".into(),
            call_close: "</call>".into(),
            quoted: false,
            parse,
            hold: vec!["<call>".into()],
        }
    }

    /// The events, empty text dropped as an output drops it.
    fn run(d: &mut Demux, tokens: &[u32]) -> Vec<Event> {
        let mut events: Vec<Event> = tokens.iter().flat_map(|&t| d.feed(t)).collect();
        events.extend(d.finish());
        events.retain(|e| *e != Event::Text(String::new()));
        events
    }

    #[test]
    fn with_no_tokens_to_open_a_block_every_token_is_content() {
        // `close` (2) among them: nothing was opened for it to close.
        let mut d = Demux::new(|| Text::new(bytes), protocol(Vec::new(), false), false);
        let events = run(&mut d, &[3, 2, 4]);
        assert!(
            events.iter().all(|e| matches!(e, Event::Text(_))),
            "{events:?}"
        );
        assert!(d.reasoning_text.is_empty());
    }

    #[test]
    fn reasoning_then_content_then_a_call() {
        let mut d = Demux::new(|| Text::new(bytes), protocol(vec![1], true), true);
        let events = run(&mut d, &[3, 2, 4, 5, 6, 7]);
        assert_eq!(
            events,
            vec![
                Event::Reasoning("hello".into()),
                Event::ReasoningEnd,
                Event::Text("world".into()),
                Event::ToolCall {
                    name: "f".into(),
                    arguments: "x".into()
                },
            ]
        );
        assert_eq!(d.reasoning_text, "hello");
    }

    #[test]
    fn a_quoted_call_closes_past_a_closer_inside_its_strings() {
        let call = |quoted| {
            let mut d = Demux::new(
                || Text::new(bytes),
                Protocol {
                    quoted,
                    ..protocol(vec![1], false)
                },
                true,
            );
            run(&mut d, &[5, 10, 7])
                .into_iter()
                .filter(|e| matches!(e, Event::ToolCall { .. }))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            call(true),
            vec![Event::ToolCall {
                name: "g".into(),
                arguments: "\"a </call> b\"".into()
            }]
        );
        // Unquoted, the call ends at the closer its argument spells.
        assert_ne!(call(false), call(true));
    }

    #[test]
    fn markup_is_content_where_no_tool_can_be_called() {
        let mut d = Demux::new(|| Text::new(bytes), protocol(vec![1], true), false);
        let events = run(&mut d, &[2, 8, 4]);
        assert_eq!(
            events,
            vec![
                Event::ReasoningEnd,
                Event::Text("<ca".into()),
                Event::Text("\n\n world".into()),
            ]
        );
    }

    #[test]
    fn a_block_opened_by_two_tokens_starts_on_the_second() {
        // The first open token is content: it is not yet the whole sequence.
        let mut d = Demux::new(|| Text::new(bytes), protocol(vec![1, 9], false), false);
        let events = run(&mut d, &[1, 9, 3, 2, 4]);
        assert_eq!(
            events,
            vec![
                Event::Text("<think>".into()),
                Event::Reasoning("hello".into()),
                Event::ReasoningEnd,
                Event::Text("world".into()),
            ]
        );
    }

    /// `f(x)`s, separated by `;`.
    fn parse_all(span: &str) -> Option<CallList> {
        span.split(';').map(parse).collect()
    }

    fn in_turn(opens: Opens, tools: bool) -> Demux {
        let mut d = Demux::new(
            || {
                Text::new(|token| {
                    let text = match token {
                        11 => "Sure.",
                        12 => " [CA",
                        13 => "LLS] f(x)",
                        14 => ";g(y)",
                        15 => "LM",
                        16 => "\nf",
                        17 => "(x)",
                        18 => "oo",
                        19 => ";oops",
                        _ => "",
                    };
                    text.as_bytes().to_vec()
                })
            },
            protocol(Vec::new(), false),
            tools,
        );
        d.turn_calls(TurnCalls {
            opens,
            parse: parse_all,
        });
        d
    }

    fn call(name: &str, arguments: &str) -> Event {
        Event::ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    #[test]
    fn calls_after_a_marker_run_to_the_end_of_the_turn() {
        let marker = || Opens::Marker("[CALLS]".into());
        assert_eq!(
            run(&mut in_turn(marker(), true), &[11, 12, 13, 14]),
            vec![
                Event::Text("Sure.".into()),
                Event::Text(" ".into()),
                call("f", "x"),
                call("g", "y"),
            ]
        );
        // What only began like the marker is content, as is everything
        // where no tool can be called.
        let text = |tools, tokens: &[u32]| {
            run(&mut in_turn(marker(), tools), tokens)
                .into_iter()
                .map(|e| match e {
                    Event::Text(text) => text,
                    other => panic!("{other:?}"),
                })
                .collect::<String>()
        };
        assert_eq!(text(true, &[11, 12, 15]), "Sure. [CALM");
        assert_eq!(text(true, &[11, 12]), "Sure. [CA");
        assert_eq!(text(false, &[11, 12, 13]), "Sure. [CALLS] f(x)");
        // Calls that do not read are content, marker and all.
        assert_eq!(text(true, &[12, 13, 19]), "[CALLS] f(x);oops");
    }

    #[test]
    fn calls_at_the_start_of_the_turn_run_to_its_end() {
        let opens = || {
            Opens::Start(|text| match text {
                "" | "f" => None,
                _ => Some(text.starts_with("f(")),
            })
        };
        assert_eq!(
            run(&mut in_turn(opens(), true), &[16, 17, 14]),
            vec![call("f", "x"), call("g", "y")]
        );
        assert_eq!(
            run(&mut in_turn(opens(), true), &[16, 18, 17]),
            vec![Event::Text("foo".into()), Event::Text("(x)".into())]
        );
        assert_eq!(
            run(&mut in_turn(opens(), true), &[16]),
            vec![Event::Text("f".into())]
        );
    }
}
