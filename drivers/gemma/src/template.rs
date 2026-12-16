//! Gemma's chat templates, as its releases' own `chat_template` writes
//! them: turns between `<start_of_turn>` and `<end_of_turn>` (Gemma 2 and
//! 3), or between `<|turn>` and `<turn|>` with a thought channel and tools
//! (Gemma 4). The model's role is `model`.

use inferlet::pieces::Pieces;
use inferlet::stand_in::{CHARS, literal};
use inferlet_wire::{ChatRequest, Message, Part, Role, Thinking, ToolChoice};
use serde_json::Value;

use crate::notation;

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

/// The template as `driver_args` state it: `{ format, thought_cue }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    /// With thinking off the cue ends in a thought channel opened and
    /// closed (Gemma 4's 12B, 26B-A4B and 31B; not its E2B and E4B).
    pub thought_cue: bool,
}

impl Variant {
    /// `format` must be stated; a key this driver does not read, or a value
    /// it cannot, is refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let Some(args) = args.as_object() else {
            return Err(format!(
                "the Gemma driver's `driver_args` is a table that states `format`, not {args}"
            ));
        };
        let (mut format, mut thought_cue) = (None, false);
        for (key, value) in args {
            match key.as_str() {
                "format" => {
                    format = Some(match value.as_str() {
                        Some("gemma2") => Format::Gemma2,
                        Some("gemma3") => Format::Gemma3,
                        Some("gemma4") => Format::Gemma4,
                        _ => {
                            return Err(format!(
                                "`driver_args.format` is \"gemma2\", \"gemma3\" or \"gemma4\", \
                                 not {value}"
                            ));
                        }
                    });
                }
                "thought_cue" => {
                    thought_cue = value.as_bool().ok_or_else(|| {
                        format!("`driver_args.thought_cue` is a boolean, not {value}")
                    })?;
                }
                other => {
                    return Err(format!(
                        "the Gemma driver reads `format` and `thought_cue` from `driver_args`, \
                         not `{other}`"
                    ));
                }
            }
        }
        let format = format.ok_or("the Gemma driver needs `driver_args.format`")?;
        if thought_cue && format != Format::Gemma4 {
            return Err("`driver_args.thought_cue`: this `format` has no thought channel".into());
        }
        Ok(Self {
            format,
            thought_cue,
        })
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
    pub fn write(
        &self,
        req: &ChatRequest,
        spans: &[Vec<Vec<u32>>],
    ) -> Result<(Pieces, bool), String> {
        match self.format {
            Format::Gemma4 => self.gemma4(req, spans),
            _ => Ok((self.turns(req, spans)?, false)),
        }
    }

    /// Gemma 2 and 3: a user's turn, then the model's, and so on.
    fn turns(&self, req: &ChatRequest, spans: &[Vec<Vec<u32>>]) -> Result<Pieces, String> {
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
                            .tokens(span(spans, skipped + at, *i))
                            .control("\n\n"),
                    };
                }
            }
            p.control("<end_of_turn>\n").close();
        }
        p.control("<start_of_turn>model\n");
        Ok(p)
    }

    fn gemma4(&self, req: &ChatRequest, spans: &[Vec<Vec<u32>>]) -> Result<(Pieces, bool), String> {
        let thinks = req.thinking == Thinking::Enabled;
        let mut p = Pieces::new();
        p.control(BOS);
        let mut messages = req.messages.as_slice();
        let system = match messages.split_first() {
            Some((first, rest)) if first.role == Role::System => {
                messages = rest;
                Some(system_text(first))
            }
            _ => None,
        };
        if thinks || system.is_some() || !req.tools.is_empty() {
            p.control("<|turn>system\n");
            if thinks {
                p.control("<|think|>\n");
            }
            p.data(&system.unwrap_or_default());
            for tool in &req.tools {
                p.control("<|tool>");
                notation::declaration(&mut p, tool)?;
                p.control("<tool|>");
            }
            p.control("<turn|>\n").close();
        }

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
                p.control("<|turn>").control(role(m)).control("\n");
            }
            let preserved = req.preserve_thinking == Some(true) && !m.tool_calls.is_empty();
            if !m.reasoning.is_empty() && (preserved || last_user.is_none_or(|user| at > user)) {
                p.control(CHANNEL_OPEN)
                    .control("thought\n")
                    .data(&m.reasoning)
                    .control("\n")
                    .control(CHANNEL_CLOSE);
            }
            for call in &m.tool_calls {
                p.control(CALL_OPEN);
                notation::call(&mut p, &call.name, &call.arguments)?;
                p.control(CALL_CLOSE);
            }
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
                let name = m
                    .tool_calls
                    .iter()
                    .rfind(|call| Some(&call.id) == result.tool_call_id.as_ref())
                    .map(|call| call.name.as_str())
                    .or(result.tool_name.as_deref())
                    .unwrap_or("unknown");
                p.control("<|tool_response>response:")
                    .data(name)
                    .control("{value:")
                    .control(QUOTE)
                    .data(&result.content)
                    .control(QUOTE)
                    .control("}<tool_response|>");
            }
            let mut empty = true;
            for part in &m.parts {
                match part {
                    Part::Text(text) => {
                        let text = if model {
                            without_thoughts(text)
                        } else {
                            text.clone()
                        };
                        empty &= text.trim().is_empty();
                        p.data(text.trim());
                    }
                    Part::Image(i) => {
                        empty = false;
                        p.tokens(span(spans, skipped + at, *i));
                    }
                }
            }

            // The model's turn goes on into its next message, and stays
            // open where the conversation ends on results.
            let next = messages[at + 1..]
                .iter()
                .find(|m| m.role != Role::Tool)
                .map(|m| m.role);
            let goes_on = model && next == Some(Role::Assistant) && (!called || answered);
            if called && !answered {
                p.control("<|tool_response>");
            } else if !goes_on && !(answered && empty && next.is_none()) {
                p.control("<turn|>\n").close();
            }
            previous = Some(m.role);
        }

        if !called {
            p.control("<|turn>model\n");
            if !thinks && self.thought_cue {
                p.control(CHANNEL_OPEN)
                    .control("thought\n")
                    .control(CHANNEL_CLOSE);
            }
        } else if answered && thinks {
            p.control(CHANNEL_OPEN).control("thought\n");
            return Ok((p, true));
        }
        Ok((p, false))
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

/// The tokens of picture `i` of message `at`.
fn span(spans: &[Vec<Vec<u32>>], at: usize, i: usize) -> Vec<u32> {
    let span = spans.get(at).and_then(|message| message.get(i));
    span.cloned().unwrap_or_default()
}

/// Gemma 4's system text: its one part trimmed, or a space after each of
/// several.
fn system_text(m: &Message) -> String {
    if m.parts.len() < 2 {
        return m.content.trim().to_string();
    }
    let texts = m.parts.iter().filter_map(|part| match part {
        Part::Text(text) => Some(format!("{} ", text.trim())),
        Part::Image(_) => None,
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
    use inferlet_wire::ToolCall;
    use serde_json::json;

    fn variant(format: &str) -> Variant {
        Variant::of_args(&json!({"format": format})).unwrap()
    }

    #[test]
    fn a_variant_is_read_from_driver_args_and_refused_by_name() {
        let v = Variant::of_args(&json!({"format": "gemma4", "thought_cue": true})).unwrap();
        assert!(v.thought_cue);
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        assert!(refused(Value::Null).contains("table"));
        assert!(refused(json!({})).contains("driver_args.format"));
        assert!(refused(json!({"format": "gemma5"})).contains("\"gemma5\""));
        assert!(refused(json!({"format": "gemma4", "thought_cue": 1})).contains("thought_cue"));
        assert!(refused(json!({"format": "gemma3", "thought_cue": true})).contains("thought_cue"));
        assert!(refused(json!({"format": "gemma4", "tools": true})).contains("`tools`"));
    }

    #[test]
    fn what_a_template_cannot_write_is_refused() {
        let user = || Message::text(Role::User, "a");
        let mut tools = ChatRequest::new(vec![user()]);
        tools.tools = vec![r#"{"type":"function","function":{"name":"f"}}"#.into()];
        assert!(variant("gemma3").write(&tools, &[]).is_err());
        assert!(variant("gemma4").write(&tools, &[]).is_ok());
        tools.tool_choice = ToolChoice::None;
        assert!(variant("gemma3").write(&tools, &[]).is_ok());
        let mut picture = user();
        picture.push_image(vec![0]);
        let picture = ChatRequest::new(vec![picture]);
        assert!(variant("gemma2").write(&picture, &[]).is_err());
        let answered = ChatRequest::new(vec![user(), Message::text(Role::Tool, "r")]);
        assert!(variant("gemma3").write(&answered, &[]).is_err());
    }

    #[test]
    fn pictures_stand_where_they_were_sent() {
        let mut user = Message::text(Role::User, " see ");
        user.push_image(vec![0]);
        user.push_text(" what? ");
        let req = ChatRequest::new(vec![Message::text(Role::System, "s"), user]);
        let spans = [vec![], vec![vec![901, 902]]];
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
            let variant =
                Variant::of_args(&json!({"format": "gemma4", "thought_cue": v == "quiet"}));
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
    fn a_tool_named_is_called_once() {
        let tools = [r#"{"type":"function","function":{"name":"f"}}"#.to_string()];
        let root = |one| {
            let grammar = variant("gemma4")
                .tool_call_grammar(&tools, one)
                .unwrap()
                .unwrap();
            grammar.lines().next().unwrap().to_string()
        };
        assert_eq!(root(true), "root ::= call");
        assert_eq!(root(false), "root ::= call call*");
        assert_eq!(variant("gemma4").tool_call_grammar(&[], true), Ok(None));
        assert_eq!(variant("gemma3").tool_call_grammar(&tools, true), Ok(None));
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
