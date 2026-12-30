//! Gemma's chat templates, as its releases' own `chat_template` writes
//! them: turns between `<start_of_turn>` and `<end_of_turn>` (Gemma 2 and
//! 3), or between `<|turn>` and `<turn|>` with a thought channel and tools
//! (Gemma 4). The model's role is `model`.

pub mod demux;

pub mod notation;

use crate::args::Args;
use crate::vision::Vision;
use crate::{ChatRequest, Message, Part, Role, Thinking, ToolChoice};
use inferlet::pieces::{Pieces, Span};
use inferlet::stand_in::{CHARS, literal};
use serde_json::Value;

pub const BOS: &str = "<bos>";
/// Gemma 4's channel of thought, its name on the line the first opens.
pub const CHANNEL_OPEN: &str = "<|channel>";
pub const CHANNEL_CLOSE: &str = "<channel|>";
pub const THOUGHT: &str = "thought";
/// Gemma 4's calls, and the quote of a string inside one.
pub const CALL_OPEN: &str = "<|tool_call>";
pub const CALL_CLOSE: &str = "<tool_call|>";
pub const QUOTE: &str = "<|\"|>";

/// Which release's template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gemma2,
    Gemma3,
    Gemma4,
}

/// The template as `args` state it: `{ format, thought_cue, image_size }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    /// With thinking off the cue ends in a thought channel opened and
    /// closed (Gemma 4's 12B, 26B-A4B and 31B; not its E2B and E4B).
    pub thought_cue: bool,
    /// Bolt writes an assistant's words ahead of its tool calls.
    before_calls: bool,
    /// How the release reads a picture; `None` refuses one (Gemma 2).
    pub vision: Option<Vision>,
}

/// What a model's `format` names.
const FORMATS: &[(&str, Variant)] = &[
    ("gemma2", Variant::of(Format::Gemma2, false, false)),
    ("gemma3", Variant::of(Format::Gemma3, false, false)),
    ("gemma4", Variant::of(Format::Gemma4, true, false)),
    // Gemma 4's E2B and E4B.
    ("gemma4_e", Variant::of(Format::Gemma4, false, false)),
    ("nemotron35_bolt", Variant::of(Format::Gemma4, false, true)),
];

impl Variant {
    const fn of(format: Format, thought_cue: bool, before_calls: bool) -> Self {
        Self {
            format,
            thought_cue,
            before_calls,
            vision: None,
        }
    }

    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Gemma", model, args)?;
        let mut variant = args.format(FORMATS)?;
        args.flag("thought_cue", &mut variant.thought_cue)?;
        // A miniature's square, which its pictures are read at.
        let side = Vision::side(args.take("image_size"))?;
        args.finish()?;
        if variant.thought_cue && variant.format != Format::Gemma4 {
            return Err("`args.thought_cue`: this `format` has no thought channel".into());
        }
        variant.vision = match variant.format {
            Format::Gemma2 => None,
            Format::Gemma3 => Some(Vision::gemma3(side.unwrap_or(896))),
            Format::Gemma4 => Some(Vision::gemma4()),
        };
        if side.is_some() && variant.format != Format::Gemma3 {
            return Err(
                "`args.image_size` is the side of Gemma 3's square: this `format` reads no \
                 fixed one"
                    .into(),
            );
        }
        Ok(variant)
    }

    /// The literals of the tokens that end the model's turn. Gemma 4 waits
    /// for its calls' results on `<|tool_response>`.
    pub fn stops(&self) -> &'static [&'static str] {
        match self.format {
            Format::Gemma2 | Format::Gemma3 => &["<end_of_turn>", "<eos>"],
            Format::Gemma4 => &["<turn|>", "<|tool_response>", "<eos>"],
        }
    }

    /// The model thinks and calls tools, in its template's own tokens.
    pub fn has_channels(&self) -> bool {
        self.format == Format::Gemma4
    }

    /// The conversation and the cue, and whether the cue left a thought
    /// open. `spans` are each message's pictures, as tokens.
    pub fn write(&self, req: &ChatRequest, spans: &[Vec<Span>]) -> Result<(Pieces, bool), String> {
        match self.format {
            Format::Gemma4 => self.gemma4(req, spans),
            _ => Ok((self.turns(req, spans)?, false)),
        }
    }

    /// Gemma 2 and 3: a user's turn, then the model's, and so on.
    fn turns(&self, req: &ChatRequest, spans: &[Vec<Span>]) -> Result<Pieces, String> {
        if !req.tools.is_empty() && req.tool_choice != ToolChoice::None {
            return Err("`tools` are given, but this model's template describes none".into());
        }
        let calls = |m: &Message| m.role == Role::Tool || !m.tool_calls.is_empty();
        if req.messages.iter().any(calls) {
            return Err("this model's template writes no tool calls or results".into());
        }
        if self.format == Format::Gemma2 && req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("this model's template writes no pictures".into());
        }
        let mut messages = req.messages.as_slice();
        let mut system = None;
        if let Some((first, rest)) = messages.split_first()
            && first.role == Role::System
        {
            if self.format == Format::Gemma2 {
                return Err("System role not supported".into());
            }
            system = Some(first.content.as_str());
            messages = rest;
        }
        let skipped = req.messages.len() - messages.len();
        let mut p = Pieces::new();
        p.control(BOS);
        for (at, m) in messages.iter().enumerate() {
            if (m.role == Role::User) != (at % 2 == 0) {
                return Err(
                    "Conversation roles must alternate user/assistant/user/assistant/...".into(),
                );
            }
            p.control("<start_of_turn>").control(role(m)).control("\n");
            if let Some(system) = system.take() {
                p.data(system).control("\n\n");
            }
            if self.format == Format::Gemma2 {
                p.data(m.content.trim());
            } else {
                for part in &m.parts {
                    match part {
                        Part::Text(text) => p.data(text.trim()),
                        // The release's processor sets a picture apart.
                        Part::Image(i) => p
                            .control("\n\n")
                            .span(span(spans, skipped + at, *i))
                            .control("\n\n"),
                        Part::Audio(_) => &mut p,
                    };
                }
            }
            p.control("<end_of_turn>\n").close();
        }
        p.control("<start_of_turn>model\n");
        Ok(p)
    }

    /// Opens a Gemma 4 conversation. Several system text parts use [`Self::write`].
    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
        thinks: bool,
    ) -> Result<(), String> {
        self.opening(p, system.map(str::trim), tools, thinks)
    }

    fn opening(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
        thinks: bool,
    ) -> Result<(), String> {
        p.control(BOS);
        if thinks || system.is_some() || !tools.is_empty() {
            turn_open(p, "system");
            if thinks {
                p.control("<|think|>\n");
            }
            p.data(system.unwrap_or_default());
            for tool in tools {
                p.control("<|tool>");
                notation::declaration(p, tool)?;
                p.control("<tool|>");
            }
            self.close(p);
        }
        Ok(())
    }

    fn gemma4(&self, req: &ChatRequest, spans: &[Vec<Span>]) -> Result<(Pieces, bool), String> {
        let thinks = req.thinking == Thinking::Enabled;
        let mut p = Pieces::new();
        let mut messages = req.messages.as_slice();
        let system = match messages.split_first() {
            Some((first, rest)) if first.role == Role::System => {
                messages = rest;
                Some(system_text(first))
            }
            _ => None,
        };
        self.opening(&mut p, system.as_deref(), &req.tools, thinks)?;

        let skipped = req.messages.len() - messages.len();
        let last_user = messages.iter().rposition(|m| m.role == Role::User);
        // What the turn so far leaves open: the last message's calls, and
        // whether results answered them.
        let (mut called, mut answered) = (false, false);
        let mut previous = None;
        for (at, m) in messages.iter().enumerate() {
            // Results are written with the calls they answer.
            if m.role == Role::Tool {
                continue;
            }
            let model = m.role == Role::Assistant;
            if !(model && previous == Some(Role::Assistant)) {
                turn_open(&mut p, role(m));
            }
            thought(
                &mut p,
                &m.reasoning,
                &m.tool_calls,
                last_user.is_none_or(|user| at > user),
                req.preserve_thinking,
            );
            let before = self.before_calls && model && !m.tool_calls.is_empty();
            if before {
                message_content(&mut p, m, spans, skipped + at);
            }
            write_calls(&mut p, &m.tool_calls)?;
            called = !m.tool_calls.is_empty();
            let results = if called {
                let rest = &messages[at + 1..];
                let run = rest.iter().take_while(|m| m.role == Role::Tool).count();
                &rest[..run]
            } else {
                &[]
            };
            answered = !results.is_empty();
            for result in results {
                p.control(RESPONSE_OPEN);
                let name = m
                    .tool_calls
                    .iter()
                    .rfind(|call| Some(&call.id) == result.tool_call_id.as_ref())
                    .map(|call| call.name.as_str())
                    .or(result.tool_name.as_deref())
                    .unwrap_or("unknown");
                write_result(&mut p, name, &result.content);
            }
            let empty = before || message_content(&mut p, m, spans, skipped + at);

            // The model's turn goes on into its next message, and stays
            // open where the conversation ends on results.
            let next = messages[at + 1..]
                .iter()
                .find(|m| m.role != Role::Tool)
                .map(|m| m.role);
            let goes_on = model && next == Some(Role::Assistant) && (!called || answered);
            self.turn_end(
                &mut p,
                called && !answered,
                goes_on || (answered && empty && next.is_none()),
            );
            previous = Some(m.role);
        }
        if !called || answered {
            self.cue(&mut p, thinks, answered);
        }
        Ok((p, self.cue_opens(thinks, answered)))
    }

    pub fn system(&self, p: &mut Pieces, text: &str) {
        turn_open(p, "system");
        p.data(text.trim());
        self.close(p);
    }

    /// Writes pictures before the text. Pictures between texts use [`Self::write`].
    pub fn user(&self, p: &mut Pieces, text: &str, pictures: &[Span]) {
        turn_open(p, "user");
        for picture in pictures {
            p.span(picture.clone());
        }
        p.data(text.trim());
        self.close(p);
    }

    pub fn words_before_calls(&self) -> bool {
        self.before_calls
    }

    /// A calling reply ends at the first result opener. When results are
    /// known, give Gemma 4's words to [`Self::results`] instead.
    /// Other consecutive replies without results between them use [`Self::write`].
    #[allow(clippy::too_many_arguments)]
    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        reasoning: &str,
        answer: &str,
        calls: &[crate::ToolCall],
        current: bool,
        after_results: bool,
        preserve: Option<bool>,
    ) -> Result<(), String> {
        if !after_results {
            turn_open(p, "model");
        }
        thought(p, reasoning, calls, current, preserve);
        if !self.before_calls {
            write_calls(p, calls)?;
        }
        p.data(answer.trim());
        if self.before_calls {
            write_calls(p, calls)?;
        }
        self.turn_end(p, !calls.is_empty(), false);
        Ok(())
    }

    /// Pass all results of one reply in one call, with its first opener
    /// already written. Gemma 4's deferred words follow; Bolt passes empty words.
    /// Returns true when words were written; then [`Self::close`] before a cue.
    pub fn results(&self, p: &mut Pieces, results: &[(&str, &str)], words: &str) -> bool {
        for (i, &(name, value)) in results.iter().enumerate() {
            if i != 0 {
                p.control(RESPONSE_OPEN);
            }
            write_result(p, name, value);
        }
        let words = if self.before_calls { "" } else { words.trim() };
        p.data(words);
        !words.is_empty()
    }

    /// Closes the model's turn and records its checkpoint.
    /// After results the model's turn is open. Append a reply or cue with
    /// `after_results` true, or close before a user or system turn.
    pub fn close(&self, p: &mut Pieces) {
        p.control("<turn|>\n").close();
    }

    fn turn_end(&self, p: &mut Pieces, waiting: bool, goes_on: bool) {
        if waiting {
            p.control(RESPONSE_OPEN);
        } else if !goes_on {
            self.close(p);
        }
    }

    pub fn cue(&self, p: &mut Pieces, thinking: bool, after_results: bool) {
        if !after_results {
            turn_open(p, "model");
            if !thinking && self.thought_cue {
                p.control(CHANNEL_OPEN)
                    .control("thought\n")
                    .control(CHANNEL_CLOSE);
            }
        } else if self.cue_opens(thinking, after_results) {
            p.control(CHANNEL_OPEN).control("thought\n");
        }
    }

    pub fn cue_opens(&self, thinking: bool, after_results: bool) -> bool {
        thinking && after_results
    }

    /// The grammar a forced call is held to: calls to the tools named, a
    /// stand-in for each special token ([`inferlet::stand_in`], in
    /// [`Variant::stood_in`]'s order).
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Result<Option<String>, String> {
        let names: Vec<String> = tools
            .iter()
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"]
                    .as_str()
                    .or_else(|| tool["name"].as_str())?;
                Some(literal(name))
            })
            .collect::<Result<_, _>>()
            .map_err(|why| format!("a tool's name: {why}"))?;
        if names.is_empty() || !self.has_channels() {
            return Ok(None);
        }
        let [open, close, quote, _] = CHARS.map(|c| format!("\\x{:02x}", c as u32));
        let names = names.join(" | ");
        // Each stand-in is a literal of its own: an escape takes every hex
        // digit behind it, the `ca` of `call` too.
        let more = if one { "" } else { " call*" };
        Ok(Some(format!(
            r#"root ::= call{more}
call ::= "{open}" "call:" tool-name object "{close}"
tool-name ::= {names}
object ::= "{{" (pair ("," pair)*)? "}}"
pair ::= key ":" value
key ::= [^\x00-\x1f:,{{}}\[\]"]+
value ::= string | number | object | array | "true" | "false" | "null"
string ::= "{quote}" char* "{quote}"
char ::= [^{open}-{quote}]
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
array ::= "[" (value ("," value)*)? "]"
"#
        )))
    }

    /// The special tokens the grammar of a call has stand-ins for.
    pub fn stood_in() -> [&'static str; 3] {
        [CALL_OPEN, CALL_CLOSE, QUOTE]
    }
}

fn role(m: &Message) -> &'static str {
    match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "model",
        Role::Tool => "tool",
    }
}

const RESPONSE_OPEN: &str = "<|tool_response>";

fn write_result(p: &mut Pieces, name: &str, value: &str) {
    p.control("response:")
        .data(name)
        .control("{value:")
        .control(QUOTE)
        .data(value)
        .control(QUOTE)
        .control("}<tool_response|>");
}

fn write_calls(p: &mut Pieces, calls: &[crate::ToolCall]) -> Result<(), String> {
    for call in calls {
        p.control(CALL_OPEN);
        notation::call(p, &call.name, &call.arguments)?;
        p.control(CALL_CLOSE);
    }
    Ok(())
}

fn turn_open(p: &mut Pieces, role: &str) {
    p.control("<|turn>").control(role).control("\n");
}

fn thought(
    p: &mut Pieces,
    text: &str,
    calls: &[crate::ToolCall],
    current: bool,
    preserve: Option<bool>,
) {
    if !text.is_empty() && (current || (preserve == Some(true) && !calls.is_empty())) {
        p.control(CHANNEL_OPEN)
            .control("thought\n")
            .data(text)
            .control("\n")
            .control(CHANNEL_CLOSE);
    }
}

/// The tokens of picture `i` of message `at`.
fn span(spans: &[Vec<Span>], at: usize, i: usize) -> Span {
    let span = spans.get(at).and_then(|message| message.get(i));
    span.cloned().unwrap_or_default()
}

/// A message's content in order, and whether it wrote nothing.
fn message_content(p: &mut Pieces, m: &Message, spans: &[Vec<Span>], at: usize) -> bool {
    let mut empty = true;
    for part in &m.parts {
        match part {
            Part::Text(text) => {
                let text = if m.role == Role::Assistant {
                    without_thoughts(text)
                } else {
                    text.clone()
                };
                empty &= text.trim().is_empty();
                p.data(text.trim());
            }
            Part::Image(i) => {
                empty = false;
                p.span(span(spans, at, *i));
            }
            Part::Audio(_) => {}
        }
    }
    empty
}

/// Gemma 4's system text: its one part trimmed, or a space after each of
/// several.
fn system_text(m: &Message) -> String {
    if m.parts.len() < 2 {
        return m.content.trim().to_string();
    }
    let texts = m.parts.iter().filter_map(|part| match part {
        Part::Text(text) => Some(format!("{} ", text.trim())),
        Part::Image(_) | Part::Audio(_) => None,
    });
    texts.collect()
}

/// A past answer without the thought channels its text still spells.
fn without_thoughts(text: &str) -> String {
    text.split(CHANNEL_CLOSE)
        .map(|part| part.split(CHANNEL_OPEN).next().unwrap_or_default())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolCall;
    use serde_json::json;

    fn variant(format: &str) -> Variant {
        Variant::stated(&json!({ "format": format }), &json!({})).unwrap()
    }

    #[test]
    fn pictures_stand_where_they_were_sent() {
        let mut user = Message::text(Role::User, " see ");
        user.push_image(vec![0]);
        user.push_text(" what? ");
        let req = ChatRequest::new(vec![Message::text(Role::System, "s"), user]);
        let spans = [vec![], vec![Span::from(vec![901, 902])]];
        for (format, before, after) in [
            ("gemma3", "user\ns\n\nsee\n\n", "\n\nwhat?<end_of_turn>"),
            ("gemma4", "<|turn>user\nsee", "what?<turn|>"),
        ] {
            let (pieces, _) = variant(format).write(&req, &spans).unwrap();
            let encoded = pieces.encode(|run| {
                run.iter()
                    .flat_map(|(_, text)| text.bytes().map(u32::from))
                    .collect()
            });
            let at = encoded.tokens.iter().position(|&t| t == 901).unwrap();
            let bytes = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
            assert!(encoded.tokens[..at].ends_with(&bytes(before)), "{format}");
            assert!(
                encoded.tokens[at + 2..].starts_with(&bytes(after)),
                "{format}"
            );
        }
    }

    /// Main's `chat-template` Gemma 4 (`Gemma::open`, `cue`,
    /// `assistant_calls`, `answers`) and this driver write the same text for
    /// a thinking request with a system message and a tool, a call and its
    /// result: the system turn opens with `<|think|>`, the tools declared in
    /// it; the cue is the bare model header; the calling turn stops at
    /// `<|tool_response>`, where its results follow in the same turn.
    #[test]
    fn a_thinking_tool_round_is_the_text_the_chat_template_crate_writes() {
        let text = |req: &ChatRequest, v: &str| {
            let variant = Variant::stated(
                &json!({"format": "gemma4"}),
                &json!({"thought_cue": v == "quiet"}),
            );
            let (pieces, inside) = variant.unwrap().write(req, &[]).unwrap();
            (pieces.text(), inside)
        };
        let tool = r#"{"type":"function","function":{"name":"f"}}"#.to_string();
        let mut req = ChatRequest::new(vec![
            Message::text(Role::System, " Be brief. "),
            Message::text(Role::User, "q"),
        ]);
        req.tools = vec![tool];
        req.thinking = Thinking::Enabled;
        let open = "<bos><|turn>system\n<|think|>\nBe brief.\
                    <|tool>declaration:f{description:<|\"|><|\"|>}<tool|><turn|>\n\
                    <|turn>user\nq<turn|>\n";
        assert_eq!(
            text(&req, "quiet"),
            (format!("{open}<|turn>model\n"), false)
        );

        let mut called = Message::new(Role::Assistant);
        called.tool_calls = vec![ToolCall {
            id: "call_0".into(),
            name: "f".into(),
            arguments: r#"{"b":"x","a":1}"#.into(),
        }];
        let mut result = Message::text(Role::Tool, "r");
        result.tool_call_id = Some("call_0".into());
        req.messages.extend([called, result]);
        let (written, inside) = text(&req, "quiet");
        let round = "<|turn>model\n<|tool_call>call:f{a:1,b:<|\"|>x<|\"|>}<tool_call|>\
                     <|tool_response>response:f{value:<|\"|>r<|\"|>}<tool_response|>";
        // Thinking, the model is cued into its thought on the results.
        assert_eq!(written, format!("{open}{round}<|channel>thought\n"));
        assert!(inside);

        // Not thinking: no `<|think|>`, and the quiet cue closes an empty
        // thought channel where the release's does.
        req.thinking = Thinking::Disabled;
        req.messages.truncate(2);
        let quiet = open.replace("<|think|>\n", "");
        assert_eq!(
            text(&req, "quiet").0,
            format!("{quiet}<|turn>model\n<|channel>thought\n<channel|>")
        );
        assert_eq!(text(&req, "").0, format!("{quiet}<|turn>model\n"));
    }

    #[test]
    fn words_stay_on_the_release_s_side_of_the_call() {
        use inferlet::pieces::Mark::Control;
        let body = json!({
            "messages": [
                {"role":"system","content":"  Be concise.  "},
                {"role":"user","content":"Hello, world!"},
                {"role": "assistant", "content": "Found `<|tool_call>` literally.",
                 "reasoning_content": "Check the index.",
                 "tool_calls": [{"id":"a12345678","function":{"name":"lookup","arguments":{"query":"Argument `<|tool_call>`.","count":2,"exact":true,"extra":null}}}]},
                {"role":"tool","content":"Result `<|tool_call>`.","name":"lookup","tool_call_id":"a12345678"},
            ],
            "tools": [{"type":"function","function":{"name":"lookup","description":"Read a value","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}],
        });
        let req = crate::openai::chat::parse(body, crate::chat::Pictures::User).unwrap();
        let bolt = "<bos><|turn>system\nBe concise.<|tool>declaration:lookup{description:<|\"|>Read a value<|\"|>,parameters:{properties:{query:{type:<|\"|>STRING<|\"|>}},type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n<|turn>user\nHello, world!<turn|>\n<|turn>model\n<|channel>thought\nCheck the index.\n<channel|>Found `<|tool_call>` literally.<|tool_call>call:lookup{count:2,exact:true,extra:null,query:<|\"|>Argument `<|tool_call>`.<|\"|>}<tool_call|><|tool_response>response:lookup{value:<|\"|>Result `<|tool_call>`.<|\"|>}<tool_response|>";
        let gemma = "<bos><|turn>system\nBe concise.<|tool>declaration:lookup{description:<|\"|>Read a value<|\"|>,parameters:{properties:{query:{type:<|\"|>STRING<|\"|>}},type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n<|turn>user\nHello, world!<turn|>\n<|turn>model\n<|channel>thought\nCheck the index.\n<channel|><|tool_call>call:lookup{count:2,exact:true,extra:null,query:<|\"|>Argument `<|tool_call>`.<|\"|>}<tool_call|><|tool_response>response:lookup{value:<|\"|>Result `<|tool_call>`.<|\"|>}<tool_response|>Found `<|tool_call>` literally.<turn|>\n";
        for (name, want) in [("nemotron35_bolt", bolt), ("gemma4_e", gemma)] {
            let (pieces, _) = variant(name).write(&req, &[]).unwrap();
            assert_eq!(pieces.text(), want);
            let marks = pieces.encode(|run| {
                let controls = run.iter().filter(|(m, _)| *m == Control);
                vec![1; controls.map(|(_, s)| s.matches(CALL_OPEN).count()).sum()]
            });
            assert_eq!(marks.tokens, [1]);
        }
        let [system, user, reply, result]: &[_; 4] =
            (&req.messages[..]).try_into().unwrap();
        let results = [("lookup", result.content.as_str()); 2];
        let (thought, calls) = (reply.reasoning.as_str(), reply.tool_calls.as_slice());
        let mut history = req.clone();
        let more = [result, reply, result, result, user, reply];
        history.messages.extend(more.into_iter().cloned());
        history.thinking = Thinking::Enabled;
        history.preserve_thinking = Some(true);
        for v in ["gemma4", "gemma4_e", "nemotron35_bolt"].map(variant) {
            let mut p = Pieces::new();
            v.open(&mut p, Some(&system.content), &req.tools, true)
                .unwrap();
            v.user(&mut p, &user.content, &[]);
            let call = |p: &mut Pieces, answer, after_results| {
                v.assistant_parts(p, thought, answer, calls, true, after_results, None)
            };
            let (answer, words) = if v.words_before_calls() {
                (reply.content.as_str(), "")
            } else {
                ("", reply.content.as_str())
            };
            for after_results in [false, true] {
                call(&mut p, answer, after_results).unwrap();
                assert_eq!(v.results(&mut p, &results, words), !words.is_empty());
            }
            v.close(&mut p);
            v.user(&mut p, &user.content, &[]);
            call(&mut p, &reply.content, false).unwrap();
            let (whole, inside) = v.write(&history, &[]).unwrap();
            let encode = |run: &[(inferlet::pieces::Mark, &str)]| {
                run.iter()
                    .flat_map(|&(mark, text)| {
                        text.bytes().map(move |b| u32::from(b) + 256 * mark as u32)
                    })
                    .collect()
            };
            assert_eq!(p.encode(encode), whole.encode(encode), "{v:?}");
            assert!(!inside);
        }
    }

    #[test]
    fn a_tool_s_name_cannot_ask_for_a_marker() {
        for c in CHARS {
            let name = format!("f{c}");
            let tool = json!({"type": "function", "function": {"name": name}}).to_string();
            let why = variant("gemma4")
                .tool_call_grammar(&[tool], true)
                .unwrap_err();
            assert!(why.contains("control character"), "{why}");
        }
    }
}
