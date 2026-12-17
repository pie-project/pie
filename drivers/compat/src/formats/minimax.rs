//! MiniMax's chat templates as the releases write them: turns
//! `]~b]{role}\n…[e~[\n` after one `]~!b[`, a system turn that tells the
//! model what it is where no message does, calls as `<invoke>` elements in
//! one block, results in one `tool` turn. M3 says it is thinking by a system
//! turn of its own, ahead of the request's, and writes a call's arguments as
//! elements under a marker ([`Format`], a route's `args`).

use crate::args::Args;
use crate::{ChatRequest, Effort, Message, Role, Thinking};
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::Pieces;
use serde_json::{Map, Value};

/// The literals of the tokens that end the model's turn (each release's
/// `generation_config.json`).
pub const STOPS: [&str; 1] = ["[e~["];

const BOD: &str = "]~!b[";
const TURN: &str = "]~b]";
const TURN_END: &str = "[e~[\n";
/// What M3 marks each element of a call with.
const NS: &str = "]<]minimax[>[";

const TOOLS_HEAD: &str = "\n\n# Tools\nYou may call one or more tools to assist with the user query.\nHere are the tools available in JSONSchema format:\n\n<tools>\n";
const M2_TOOLS_TAIL: &str = "</tools>\n\nWhen making tool calls, use XML format to invoke tools and pass parameters:\n\n<minimax:tool_call>\n<invoke name=\"tool-name-1\">\n<parameter name=\"param-key-1\">param-value-1</parameter>\n<parameter name=\"param-key-2\">param-value-2</parameter>\n...\n</invoke>\n</minimax:tool_call>";
const M3_TOOLS_TAIL: &str = "</tools>\n\nTo call tools, wrap all invocations in a single ]<]minimax[>[<tool_call>]<]minimax[>[</tool_call> block. Parameter values containing nested objects or arrays are recursively expanded into XML elements. Example:\n\n]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"tool-name-1\">]<]minimax[>[<param-1>value-1]<]minimax[>[</param-1>]<]minimax[>[<param-2>]<]minimax[>[<item>]<]minimax[>[<key-a>val-a]<]minimax[>[</key-a>]<]minimax[>[<key-b>val-b]<]minimax[>[</key-b>]<]minimax[>[</item>]<]minimax[>[</param-2>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"tool-name-2\">]<]minimax[>[<param-1>value-1]<]minimax[>[</param-1>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";

const THINKING: &str = "\n\n<thinking_instructions>\nYou have a thinking capability that allows you to reason step by step before responding. When thinking is enabled, wrap your reasoning in <mm:think></mm:think> tags before your response. When thinking is disabled, begin your response directly after the </mm:think> prefix. When thinking is adaptive, decide on your own whether to think for the current turn.\n";
const ENABLED: &str = "Current thinking mode: enabled. You MUST think step by step before every response, including after receiving function/tool results.\n";
const DISABLED: &str = "Current thinking mode: disabled. Do not output any thinking process.\n";
const ADAPTIVE: &str = "Current thinking mode: adaptive. You are encouraged to think for complex decision-making, multi-step reasoning, or when analyzing function/tool results.\n";

/// M3's developer turn where no message gives one.
const DEVELOPER: &str = "You are a helpful assistant.";

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// MiniMax-M2, M2.5 and M2.7: a cue that always opens the thinking block.
    M2,
    /// MiniMax-M3: its own system turn, every past turn's reasoning kept, and
    /// a cue by what the request says of thinking.
    M3,
    /// MiniMax-M3.1-Flash: M3's, the effort stated, a system message kept
    /// where it stands, and thinking left to the model whatever is asked.
    M3p1,
}

/// Where the releases differ, as a route's `args` state it:
/// `{ format, identity }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
    /// What the release tells the model it is: M2's where the conversation
    /// has no system message of its own, M3's always.
    pub identity: String,
}

/// A format's name, and what it reads as.
type Named = (&'static str, fn() -> Variant);

/// What `args.format` names.
const FORMATS: &[Named] = &[
    ("m25", || m2("MiniMax-M2.5")),
    ("m27", || m2("MiniMax-M2.7")),
    ("m3", || m3(Format::M3, "MiniMax-M3")),
    ("m3p1", || m3(Format::M3p1, "MiniMax-M3.1")),
];

fn m2(name: &str) -> Variant {
    Variant {
        format: Format::M2,
        identity: format!(
            "You are a helpful assistant. Your name is {name} and is built by MiniMax."
        ),
    }
}

fn m3(format: Format, name: &str) -> Variant {
    Variant {
        format,
        identity: format!(
            "Your model version is {name}, developed by MiniMax. Knowledge cutoff: January 2026. \
             Founded in early 2022, MiniMax is a global AI foundation model company committed to \
             advancing the frontiers of AI towards AGI."
        ),
    }
}

impl Variant {
    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("MiniMax", args)?;
        let mut variant = args.format(FORMATS)?();
        if let Some(identity) = args.text("identity")? {
            variant.identity = identity;
        }
        args.finish()?;
        Ok(variant)
    }

    /// What opens and closes a thinking block.
    pub fn think(&self) -> (&'static str, &'static str) {
        match self.format {
            Format::M2 => ("<think>", "</think>"),
            Format::M3 | Format::M3p1 => ("<mm:think>", "</mm:think>"),
        }
    }

    /// Whether the cue leaves the generation inside a thinking block.
    pub fn cue_opens(&self, req: &ChatRequest) -> bool {
        match self.format {
            Format::M2 => true,
            Format::M3 => req.thinking == Thinking::Enabled,
            Format::M3p1 => false,
        }
    }

    /// The conversation and the cue.
    pub fn write(&self, req: &ChatRequest) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("the MiniMax driver serves language models, which take no pictures".into());
        }
        let mut p = Pieces::new();
        let (system, rest) = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (first.content.as_str(), rest),
            _ => ("", req.messages.as_slice()),
        };
        p.control(BOD);
        if self.format == Format::M2 {
            turn(&mut p, "system");
            if system.is_empty() {
                p.control(&self.identity);
            } else {
                p.data(system);
            }
        } else {
            turn(&mut p, "system");
            self.system(&mut p, req);
            p.control(TURN_END).close();
            turn(&mut p, "developer");
            developer(&mut p, system);
        }
        if !req.tools.is_empty() {
            p.control(TOOLS_HEAD);
            for tool in &req.tools {
                p.control("<tool>")
                    .data(&function(tool))
                    .control("</tool>\n");
            }
            p.control(if self.format == Format::M2 {
                M2_TOOLS_TAIL
            } else {
                M3_TOOLS_TAIL
            });
        }
        p.control(TURN_END).close();

        let last_user = rest.iter().rposition(|m| m.role == Role::User);
        // Whether the assistant turn last written made calls.
        let mut called = false;
        for (at, m) in rest.iter().enumerate() {
            match m.role {
                // M2's and M3's templates write no system message past the
                // first.
                Role::System if self.format != Format::M3p1 => continue,
                Role::System => {
                    turn(&mut p, "developer");
                    developer(&mut p, &m.content);
                }
                Role::User => {
                    turn(&mut p, "user");
                    p.data(&m.content);
                }
                Role::Assistant => {
                    turn(&mut p, "ai");
                    self.assistant(&mut p, m, last_user.is_none_or(|user| at > user))?;
                    called = !m.tool_calls.is_empty();
                }
                Role::Tool => {
                    if !called {
                        return Err(
                            "a tool's result follows no assistant message that calls a tool".into(),
                        );
                    }
                    if at == 0 || rest[at - 1].role != Role::Tool {
                        p.control(TURN).control("tool");
                    }
                    p.control("\n<response>")
                        .data(&m.content)
                        .control("</response>");
                    if rest.get(at + 1).is_some_and(|next| next.role == Role::Tool) {
                        continue;
                    }
                }
            }
            p.control(TURN_END).close();
        }
        turn(&mut p, "ai");
        let (open, close) = self.think();
        match (self.format, req.thinking) {
            (Format::M2, _) => p.control(open).control("\n"),
            (Format::M3, Thinking::Enabled) => p.control(open),
            (Format::M3, Thinking::Disabled) => p.control(close),
            (Format::M3, Thinking::ModelDefault) | (Format::M3p1, _) => &mut p,
        };
        Ok(p)
    }

    /// M3's system turn: what the model is, and how it thinks.
    fn system(&self, p: &mut Pieces, req: &ChatRequest) {
        p.control(&self.identity).control(THINKING);
        p.control(match req.thinking {
            _ if self.format == Format::M3p1 => ADAPTIVE,
            Thinking::Enabled => ENABLED,
            Thinking::Disabled => DISABLED,
            Thinking::ModelDefault => ADAPTIVE,
        });
        p.control("</thinking_instructions>");
        if self.format == Format::M3p1 {
            p.control("\n\n<model_id>8bb8149fe</model_id>");
            if let Some(effort) = req.effort {
                p.control("\n\n<effort>")
                    .control(match effort {
                        Effort::Xhigh => "xhigh",
                        Effort::High => "high",
                        Effort::Medium => "medium",
                        Effort::Low => "low",
                    })
                    .control("</effort>");
            }
        }
    }

    /// An assistant turn; `current` is whether no user turn follows it.
    fn assistant(&self, p: &mut Pieces, m: &Message, current: bool) -> Result<(), String> {
        let (open, close) = self.think();
        let (reasoning, content) = if m.reasoning.is_empty() {
            inline(&m.content, open, close).unwrap_or(("", &m.content))
        } else {
            (m.reasoning.as_str(), m.content.as_str())
        };
        match self.format {
            Format::M2 if current && !reasoning.is_empty() => {
                p.control("<think>\n")
                    .data(reasoning)
                    .control("\n</think>\n\n");
            }
            Format::M2 => {}
            _ if reasoning.is_empty() => {
                p.control(close);
            }
            _ => {
                p.control(open).data(reasoning).control(close);
            }
        }
        // M3's own block is read out above; one spelled as M2's passes through.
        p.answer(content, "<think>", "</think>");
        if m.tool_calls.is_empty() {
            return Ok(());
        }
        let m2 = self.format == Format::M2;
        p.control(if m2 { "\n" } else { "" })
            .control(self.calls_open())
            .control("\n");
        for call in &m.tool_calls {
            let arguments = arguments(&call.name, &call.arguments)?;
            p.control(if m2 { "" } else { NS })
                .control("<invoke name=\"")
                .data(&call.name)
                .control(if m2 { "\">\n" } else { "\">" });
            for (key, value) in &arguments {
                if m2 {
                    p.control("<parameter name=\"")
                        .data(key)
                        .control("\">")
                        .data(&spelled(value))
                        .control("</parameter>\n");
                } else if !value.is_null() {
                    element(p, key, value);
                }
            }
            p.control(if m2 { "" } else { NS }).control("</invoke>\n");
        }
        p.control(self.calls_close());
        Ok(())
    }

    fn calls_open(&self) -> &'static str {
        match self.format {
            Format::M2 => "<minimax:tool_call>",
            Format::M3 | Format::M3p1 => "]<]minimax[>[<tool_call>",
        }
    }

    fn calls_close(&self) -> &'static str {
        match self.format {
            Format::M2 => "</minimax:tool_call>",
            Format::M3 | Format::M3p1 => "]<]minimax[>[</tool_call>",
        }
    }

    /// How an answer's calls are read: one block of them ends the turn.
    pub fn turn_calls(&self) -> TurnCalls {
        TurnCalls {
            opens: Opens::Marker(self.calls_open().into()),
            parse: match self.format {
                Format::M2 => parse_m2,
                Format::M3 | Format::M3p1 => parse_m3,
            },
        }
    }

    /// The grammar a forced call is held to: calls to the tools named.
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        let names: Vec<String> = tools
            .iter()
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"]
                    .as_str()
                    .or_else(|| tool["name"].as_str())?
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"");
                Some(format!("\"{name}\""))
            })
            .collect();
        if names.is_empty() {
            return None;
        }
        let names = names.join(" | ");
        let calls = if one { "call" } else { "call+" };
        let (open, close) = (self.calls_open(), self.calls_close());
        Some(if self.format == Format::M2 {
            // Past its reasoning the release writes up to three newlines.
            format!(
                r#"root ::= "\n"? "\n"? "\n"? "{open}\n" {calls} "{close}"
call ::= "<invoke name=\"" tool-name "\">\n" parameter* "</invoke>\n"
parameter ::= "<parameter name=\"" key "\">" value "</parameter>\n"
key ::= [A-Za-z0-9_.-]+
value ::= ([^<] | "<" [^/])*
tool-name ::= {names}"#
            )
        } else {
            format!(
                r#"root ::= "{open}\n" {calls} "{close}"
call ::= "{NS}<invoke name=\"" tool-name "\">" element* "{NS}</invoke>\n"
element ::= "{NS}<" key ">" (text | element+) "{NS}</" key ">"
key ::= [A-Za-z0-9_.-]+
text ::= ([^\]] | "]"+ [^<\]])* "]"*
tool-name ::= {names}"#
            )
        })
    }
}

fn turn(p: &mut Pieces, role: &str) {
    p.control(TURN).control(role).control("\n");
}

/// M3's turn for a request's system message.
fn developer(p: &mut Pieces, message: &str) {
    if message.is_empty() {
        p.control(DEVELOPER);
    } else {
        p.data(message);
    }
}

/// Reasoning spelled inside the content, and what follows it.
fn inline<'a>(content: &'a str, open: &str, close: &str) -> Option<(&'a str, &'a str)> {
    let (reasoning, _) = content.split_once(close)?;
    let (_, rest) = content.rsplit_once(close)?;
    let reasoning = reasoning.trim_matches('\n');
    let reasoning = reasoning
        .rsplit_once(open)
        .map_or(reasoning, |(_, after)| after);
    Some((reasoning.trim_matches('\n'), rest.trim_matches('\n')))
}

/// A tool's line: its function as JSON.
fn function(tool: &str) -> String {
    serde_json::from_str::<Value>(tool).map_or_else(
        |_| tool.to_string(),
        |tool| tojson(tool.get("function").unwrap_or(&tool)),
    )
}

/// A past call's arguments, in order.
fn arguments(name: &str, arguments: &str) -> Result<Map<String, Value>, String> {
    if arguments.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str(arguments) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        )),
    }
}

/// A value as M2 writes it: a string as it is, else JSON.
fn spelled(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => tojson(other),
    }
}

/// A value as M3 writes it under `key`: an object's fields (less those that
/// are null) and a list's items as elements of their own.
fn element(p: &mut Pieces, key: &str, value: &Value) {
    p.control(NS).control("<").data(key).control(">");
    match value {
        Value::Object(map) => {
            for (key, value) in map.iter().filter(|(_, value)| !value.is_null()) {
                element(p, key, value);
            }
        }
        Value::Array(items) => {
            for item in items {
                element(p, "item", item);
            }
        }
        Value::Null => {}
        scalar => {
            p.data(&spelled(scalar));
        }
    }
    p.control(NS).control("</").data(key).control(">");
}

/// M2's calls, from past the block's opening to the turn's end: each value
/// the text the model wrote ([`typed`] reads it).
fn parse_m2(text: &str) -> Option<CallList> {
    let mut calls = Vec::new();
    let mut rest = text
        .split_once("</minimax:tool_call>")
        .map_or(text, |t| t.0);
    while let Some((_, after)) = rest.split_once("<invoke name=\"") {
        let (name, after) = after.split_once("\">")?;
        let (mut body, after) = after.split_once("</invoke>")?;
        let mut arguments = Map::new();
        while let Some((_, after)) = body.split_once("<parameter name=\"") {
            let (key, after) = after.split_once("\">")?;
            let (value, after) = after.split_once("</parameter>")?;
            arguments.insert(key.to_string(), Value::String(value.to_string()));
            body = after;
        }
        calls.push((name.to_string(), Value::Object(arguments).to_string()));
        rest = after;
    }
    (!calls.is_empty()).then_some(calls)
}

/// M3's calls, from past the block's opening to the turn's end: elements as
/// objects, or lists where each is an `item`; each text as it was written.
fn parse_m3(text: &str) -> Option<CallList> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once(&format!("{NS}<invoke name=\"")) {
        let (name, after) = after.split_once("\">")?;
        let (fields, after) = elements(after)?;
        rest = after.strip_prefix(NS)?.strip_prefix("</invoke>")?;
        let arguments: Map<String, Value> = fields.into_iter().collect();
        calls.push((name.to_string(), Value::Object(arguments).to_string()));
    }
    (!calls.is_empty()).then_some(calls)
}

/// The elements `text` starts with, and what follows them.
fn elements(mut text: &str) -> Option<(Vec<(String, Value)>, &str)> {
    let mut out = Vec::new();
    while let Some(open) = text.strip_prefix(NS).and_then(|t| t.strip_prefix('<')) {
        if open.starts_with('/') {
            break;
        }
        let (key, body) = open.split_once('>')?;
        let (children, after) = elements(body)?;
        let (value, after) = if children.is_empty() {
            let at = body.find(NS)?;
            (Value::String(body[..at].to_string()), &body[at..])
        } else if children.iter().all(|(key, _)| key == "item") {
            let items = children.into_iter().map(|(_, value)| value).collect();
            (Value::Array(items), after)
        } else {
            (Value::Object(children.into_iter().collect()), after)
        };
        text = after
            .strip_prefix(NS)?
            .strip_prefix("</")?
            .strip_prefix(key)?
            .strip_prefix('>')?;
        out.push((key.to_string(), value));
    }
    Some((out, text))
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is: a string where the schema says string, else JSON where
/// it reads as JSON.
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    let Ok(mut arguments) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_string();
    };
    let schema = tools.iter().find_map(|tool| {
        let tool: Value = serde_json::from_str(tool).ok()?;
        let function = tool.get("function").unwrap_or(&tool);
        (function["name"] == name).then(|| function["parameters"].clone())
    });
    read(&mut arguments, &schema.unwrap_or_default());
    arguments.to_string()
}

fn read(value: &mut Value, schema: &Value) {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                read(value, &schema["properties"][key]);
            }
        }
        Value::Array(items) => {
            for item in items {
                read(item, &schema["items"]);
            }
        }
        Value::String(text) if is_string(text, schema) => {}
        // An empty element is how M3 writes one that holds nothing.
        Value::String(text) if text.is_empty() && admits(schema, "object") => {
            *value = Value::Object(Map::new());
        }
        Value::String(text) if text.is_empty() && admits(schema, "array") => {
            *value = Value::Array(Vec::new());
        }
        Value::String(text) => {
            if let Ok(json) = serde_json::from_str(text) {
                *value = json;
            }
        }
        _ => {}
    }
}

/// Whether a schema allows a value of `kind`, by its type, its types, or any
/// of its alternatives.
fn admits(schema: &Value, kind: &str) -> bool {
    match &schema["type"] {
        Value::String(one) => one == kind,
        Value::Array(several) => several.iter().any(|one| one == kind),
        _ => ["anyOf", "oneOf"]
            .iter()
            .filter_map(|of| schema[of].as_array())
            .flatten()
            .any(|one| admits(one, kind)),
    }
}

/// Whether `text` is a string to its schema: one that allows strings, and
/// not the `null` of one that allows that too.
fn is_string(text: &str, schema: &Value) -> bool {
    admits(schema, "string") && !(text == "null" && admits(schema, "null"))
}

/// JSON as Jinja's `tojson` writes it: Python's `json.dumps`, with `", "`
/// and `": "` between items and non-ASCII text as it is.
fn tojson(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(tojson).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), tojson(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

impl crate::tagged::Family for Variant {
    const DRIVER: &'static str = "MiniMax";
    const STOPS: &'static [&'static str] = &STOPS;

    fn of_args(args: &Value) -> Result<Self, String> {
        Variant::of_args(args)
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        Some(Variant::think(self))
    }

    fn cue_opens(&self, req: &ChatRequest) -> bool {
        Variant::cue_opens(self, req)
    }

    fn write(
        &self,
        req: &ChatRequest,
        _images: &mut Vec<inferlet::media::Image>,
    ) -> Result<Pieces, String> {
        Variant::write(self, req)
    }

    fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        Variant::tool_call_grammar(self, tools, one)
    }

    fn calls(&self) -> crate::tagged::CallSyntax {
        crate::tagged::CallSyntax::Turn(self.turn_calls())
    }

    fn held(&self, name: String, arguments: String, tools: &[String]) -> Vec<(String, String)> {
        crate::tagged::one(typed, name, &arguments, tools)
    }

    fn closes_unopened(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn variant(format: &str) -> Variant {
        Variant::of_args(&json!({"format": format, "identity": "You are M."})).unwrap()
    }

    #[test]
    fn a_variant_is_read_from_args_and_refused_by_name() {
        assert_eq!(variant("m3").format, Format::M3);
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        assert!(refused(json!({})).contains("needs `args.format`"));
        assert!(refused(Value::Null).contains("needs `args.format`"));
        assert!(refused(json!({"format": "m4"})).contains("args.format"));
        assert!(refused(json!({"format": "m25", "identity": 1})).contains("args.identity"));
        assert!(refused(json!({"format": "m25", "think": 1})).contains("`think`"));
        assert!(refused(json!([1])).contains("table"));
    }

    fn tools() -> [String; 1] {
        [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {
                "zip": {"type": "string"},
                "n": {"type": "integer"},
                "on": {"type": "array", "items": {"type": "string"}},
                "at": {"type": "object", "properties": {"no": {"type": "string"}}},
            }}}})
            .to_string(),
        ]
    }

    /// What a past turn writes is read back as the calls it was written from.
    #[test]
    fn a_call_reads_back_as_it_was_written() {
        let arguments =
            r#"{"zip":"02139","n":3,"on":["1","b"],"at":{"no":"7","x":true},"x":"a b"}"#;
        for format in ["m25", "m3", "m3p1"] {
            let v = variant(format);
            let mut m = Message::text(Role::Assistant, "Sure.");
            for _ in 0..2 {
                m.tool_calls.push(crate::ToolCall {
                    id: String::new(),
                    name: "f".into(),
                    arguments: arguments.into(),
                });
            }
            let mut p = Pieces::new();
            v.assistant(&mut p, &m, true).unwrap();
            let text = p.text();
            let (_, calls) = text.split_once(v.calls_open()).unwrap();
            let calls = (v.turn_calls().parse)(calls).unwrap();
            assert_eq!(calls.len(), 2, "{format}");
            for (name, read) in calls {
                assert_eq!(name, "f");
                assert_eq!(typed(&name, &read, &tools()), arguments, "{format}");
            }
        }
    }

    #[test]
    fn what_is_no_block_of_calls_is_none() {
        for parse in [parse_m2, parse_m3] {
            for text in [
                "",
                " nothing",
                "\n]<]minimax[>[<invoke name=\"f\">]<]minimax[>[<a>1",
            ] {
                assert_eq!(parse(text), None, "{text}");
            }
        }
        let empty = format!("\n{NS}<invoke name=\"f\">{NS}<on>{NS}</on>{NS}</invoke>\n");
        let (name, read) = parse_m3(&empty).unwrap().remove(0);
        assert_eq!(typed(&name, &read, &tools()), r#"{"on":[]}"#);
    }

    #[test]
    fn a_value_that_may_be_a_string_is_one() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
                "a": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "b": {"type": ["string", "null"]},
                "c": {"type": ["integer", "null"]},
            }}}})
            .to_string(),
        ];
        assert_eq!(
            typed("f", r#"{"a":"02139","b":"null","c":"7"}"#, &tools),
            r#"{"a":"02139","b":null,"c":7}"#
        );
    }

    #[test]
    fn what_the_template_cannot_hold_is_refused() {
        let mut picture = Message::text(Role::User, "what?");
        picture.images = vec![vec![0]];
        let mut listed = Message::text(Role::Assistant, "");
        listed.tool_calls.push(crate::ToolCall {
            id: String::new(),
            name: "f".into(),
            arguments: "[1]".into(),
        });
        for (m, why) in [
            (picture, "pictures"),
            (Message::text(Role::Tool, "x"), "no assistant message"),
            (listed, "`f`"),
        ] {
            let refused = variant("m3").write(&ChatRequest::new(vec![m])).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
    }
}
