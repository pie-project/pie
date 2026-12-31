//! Kimi K3's chat format, XTML, as the releases' own `encoding_k3.py`
//! writes it. Every message is an element, `<|open|>message role="…"<|sep|>`
//! to `<|close|>message<|sep|>`, and then `<|end_of_msg|>`. The model's
//! holds a `think` element (with thinking on), a `response`, and the calls
//! it makes in `tools`. K3 and K3.1 write the same.

pub mod demux;
pub mod segments;

use crate::{ChatRequest, Effort, Message, Part, ResponseFormat, Role, Thinking, ToolChoice};
use inferlet::pieces::Span;
use inferlet::stand_in::{CHARS, literal};
use serde_json::{Map, Value};

use crate::formats::kimi::segments::Segments;

pub const OPEN: &str = "<|open|>";
pub const CLOSE: &str = "<|close|>";
pub const SEP: &str = "<|sep|>";
const END_OF_MSG: &str = "<|end_of_msg|>";

/// The literals of the tokens that end the model's turn.
pub const STOPS: [&str; 3] = [END_OF_MSG, "[EOS]", "[EOT]"];

/// The special tokens a call's grammar has stand-ins for
/// ([`inferlet::stand_in`]).
pub const STOOD_IN: [&str; 3] = [OPEN, CLOSE, SEP];

const EFFORT: &str = "`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.\nNow the system is invoked with `thinking_effort=";
const MUST_CALL: &str =
    "The system is invoked with `tool_choice=required`.\nYou MUST call tools in the next message.";
const MUST_NOT_CALL: &str = "The system is invoked with `tool_choice=none`.\nYou MUST NOT call any tools in the next message.";
const RAW_JSON: &str = "Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.";

/// A JSON value, as a grammar.
pub(crate) const JSON_GRAMMAR: &str = r#"json-object ::= "{" ws (json-members ws)? "}"
json-members ::= json-pair (ws "," ws json-pair)*
json-pair ::= json-string ws ":" ws json-value
json-value ::= json-string | json-number | json-object | json-array | "true" | "false" | "null"
json-string ::= "\"" json-chars "\""
json-chars ::= json-char*
json-char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
json-number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
json-array ::= "[" ws (json-value (ws "," ws json-value)* ws)? "]"
ws ::= [ \t\n\r]{0,20}
"#;

/// The releases do not differ: `args` states nothing, and a key is
/// refused by name.
pub fn check_args(args: &Value) -> Result<(), String> {
    match args {
        Value::Null => Ok(()),
        Value::Object(args) => match args.keys().next() {
            None => Ok(()),
            Some(key) => Err(format!(
                "the Kimi driver reads nothing from `args`, not `{key}`"
            )),
        },
        other => Err(format!("the Kimi driver's `args` is a table, not {other}")),
    }
}

/// Whether the model thinks first: it does unless asked not to.
pub fn thinks(req: &ChatRequest) -> bool {
    req.thinking != Thinking::Disabled
}

/// The conversation and the cue, which opens the model's `think` element,
/// or its `response` with thinking off; `spans` each message's pictures.
pub fn write(req: &ChatRequest, spans: &[Vec<Span>]) -> Result<Segments, String> {
    let thinks = thinks(req);
    let mut s = Segments::default();
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool| serde_json::from_str(tool).map_err(|e| format!("`tools`: {e}")))
            .collect::<Result<_, _>>()?;
        let tools = sorted(Value::Array(tools));
        system(
            &mut s,
            "tool-declare",
            &format!(
                "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n{tools}\n```"
            ),
        );
    }
    if thinks {
        let effort = match req.effort {
            Some(Effort::Low) => "low",
            Some(Effort::High) => "high",
            Some(Effort::Medium) => {
                return Err(
                    "Unsupported thinking_effort='medium'; supported values are ['high', 'low', \
                     'max']."
                        .into(),
                );
            }
            None | Some(Effort::Xhigh) => "max",
        };
        system(&mut s, "thinking-effort", &format!("{EFFORT}{effort}`."));
    }

    let mut calls = [].as_slice();
    // How many results the last assistant message's calls have had.
    let mut answered = 0;
    let mut at = 0;
    while let Some(m) = req.messages.get(at) {
        at += 1;
        match m.role {
            Role::System | Role::User => {
                let role = if m.role == Role::User {
                    "user"
                } else {
                    "system"
                };
                open(&mut s, "message", &[("role", role)]);
                // The texts between two pictures are one.
                let mut said = String::new();
                for part in &m.parts {
                    match part {
                        Part::Text(text) => said.push_str(text),
                        Part::Image(i) => {
                            s.text(&std::mem::take(&mut said));
                            s.span(
                                (spans.get(at - 1))
                                    .and_then(|spans| spans.get(*i).cloned())
                                    .unwrap_or_default(),
                            );
                        }
                        Part::Said(_, text) => said.push_str(text),
                        Part::Audio(_) | Part::Video(_) => {}
                    }
                }
                s.text(&said);
                end_message(&mut s);
            }
            Role::Assistant => {
                calls = &m.tool_calls;
                answered = 0;
                assistant(&mut s, m, thinks);
            }
            Role::Tool => {
                let rest = &req.messages[at - 1..];
                let run = rest.iter().take_while(|m| m.role == Role::Tool).count();
                at += run - 1;
                for (m, name) in in_call_order(&rest[..run], calls) {
                    answered += 1;
                    let name = name
                        .or(m.tool_name.as_deref())
                        .or(calls.get(answered - 1).map(|call| call.name.as_str()))
                        .ok_or("a tool's result names no tool, and follows no call it answers")?;
                    let index = answered.to_string();
                    open(
                        &mut s,
                        "message",
                        &[("role", "tool"), ("tool", name), ("index", &index)],
                    );
                    s.text(&m.content);
                    end_message(&mut s);
                }
            }
        }
    }

    match req.tool_choice {
        ToolChoice::Required => system(&mut s, "tool-choice", MUST_CALL),
        ToolChoice::None => system(&mut s, "tool-choice", MUST_NOT_CALL),
        // The release has no words for a tool named.
        ToolChoice::Auto | ToolChoice::Named(_) => {}
    }
    match &req.response_format {
        ResponseFormat::JsonObject => system(
            &mut s,
            "response-format",
            &format!("The system is invoked with `response_format=json_object`.\n{RAW_JSON}"),
        ),
        ResponseFormat::JsonSchema(schema) => {
            let schema =
                serde_json::from_str(schema).map_err(|e| format!("response_format schema: {e}"))?;
            let schema = sorted(schema);
            system(
                &mut s,
                "response-format",
                &format!(
                    "The system is invoked with `response_format=json_schema`.\n{RAW_JSON}\nThe JSON data must match the following schema:\n```json\n{schema}\n```"
                ),
            );
        }
        ResponseFormat::Text | ResponseFormat::StructuralTag(_) => {}
    }
    open(&mut s, "message", &[("role", "assistant")]);
    open(&mut s, if thinks { "think" } else { "response" }, &[]);
    Ok(s)
}

/// What stands between a cue and a grammar's first token, after the token
/// that closes `think` where the cue opened one: the tags the model would
/// write. A forced call follows an empty response.
pub fn scaffold(thinks: bool, calls: bool) -> Segments {
    let mut s = Segments::default();
    if thinks {
        s.text("think").control(SEP);
        open(&mut s, "response", &[]);
    }
    if calls {
        close(&mut s, "response");
        open(&mut s, "tools", &[]);
    }
    s
}

/// The grammar a forced call is held to: calls to the tools named, then the
/// end of `tools` and of the message. A stand-in is written for each token
/// of [`STOOD_IN`], in its order.
pub fn tool_call_grammar(tools: &[String], one: bool) -> Result<Option<String>, String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let name = tool["function"]["name"]
                .as_str()
                .or_else(|| tool["name"].as_str())?;
            Some(literal(&escaped(name)))
        })
        .collect::<Result<_, _>>()
        .map_err(|why| format!("a tool's name: {why}"))?;
    if names.is_empty() {
        return Ok(None);
    }
    let [o, c, s, _] = CHARS.map(|c| format!("\\x{:02x}", c as u32));
    let names = names.join(" | ");
    // Each stand-in is a literal of its own: an escape takes every hex
    // digit behind it, the `ca` of `call` too.
    let more = if one { "" } else { " call*" };
    Ok(Some(format!(
        r#"root ::= call{more} "{c}" "tools{s}{c}" "message{s}"
call ::= "{o}" "call tool=\"" tool-name "\" index=\"" [1-9] [0-9]* "\"{s}" argument* "{c}" "call{s}"
tool-name ::= {names}
argument ::= "{o}" "argument key=\"" [^"\x00-\x1f]+ "\" type=\"" typed "{c}" "argument{s}"
typed ::= "string\"{s}" [^{o}-{s}]* | "number\"{s}" json-number | "boolean\"{s}" ("true" | "false") | "null\"{s}null" | "object\"{s}" json-object | "array\"{s}" json-array
{JSON_GRAMMAR}"#
    )))
}

fn open(s: &mut Segments, tag: &str, attributes: &[(&str, &str)]) {
    s.control(OPEN).text(tag);
    for (key, value) in attributes {
        s.text(&format!(" {key}"))
            .text("=\"")
            .text(&escaped(value))
            .text("\"");
    }
    s.control(SEP);
}

fn close(s: &mut Segments, tag: &str) {
    s.control(CLOSE).text(tag).control(SEP);
}

fn end_message(s: &mut Segments) {
    close(s, "message");
    s.control(END_OF_MSG).end();
}

fn escaped(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

/// A message the release writes by itself.
fn system(s: &mut Segments, kind: &str, body: &str) {
    open(s, "message", &[("role", "system"), ("type", kind)]);
    s.text(body);
    end_message(s);
}

fn assistant(s: &mut Segments, m: &Message, thinks: bool) {
    open(s, "message", &[("role", "assistant")]);
    if thinks {
        open(s, "think", &[]);
        s.text(&m.reasoning);
        close(s, "think");
    }
    open(s, "response", &[]);
    s.text(&m.content);
    close(s, "response");
    if !m.tool_calls.is_empty() {
        open(s, "tools", &[]);
        for (at, call) in m.tool_calls.iter().enumerate() {
            let index = (at + 1).to_string();
            open(s, "call", &[("tool", &call.name), ("index", &index)]);
            match arguments(&call.arguments) {
                Some(arguments) => {
                    for (key, kind, text) in arguments {
                        open(s, "argument", &[("key", &key), ("type", kind)]);
                        s.text(&text);
                        close(s, "argument");
                    }
                }
                None => {
                    open(s, "json", &[("type", "object")]);
                    s.text(&call.arguments);
                    close(s, "json");
                }
            }
            close(s, "call");
        }
        close(s, "tools");
    }
    end_message(s);
}

/// A run of results in the order of the calls they answer, each with its
/// call's name; as they came where one answers none of `calls`.
fn in_call_order<'a>(
    run: &'a [Message],
    calls: &'a [crate::ToolCall],
) -> Vec<(&'a Message, Option<&'a str>)> {
    let place = |m: &Message| {
        let id = m.tool_call_id.as_ref()?;
        calls.iter().position(|call| &call.id == id)
    };
    let placed: Option<Vec<(usize, &Message)>> = run.iter().map(|m| Some((place(m)?, m))).collect();
    match placed {
        Some(mut placed) => {
            placed.sort_by_key(|&(at, _)| at);
            placed
                .into_iter()
                .map(|(at, m)| (m, Some(calls[at].name.as_str())))
                .collect()
        }
        None => run.iter().map(|m| (m, None)).collect(),
    }
}

/// A call's arguments, each its key, its type and its text: a string's own,
/// and any other value's as it was written. `None` where `text` is no JSON
/// object.
fn arguments(text: &str) -> Option<Vec<(String, &'static str, String)>> {
    const SPACE: [char; 4] = [' ', '\t', '\n', '\r'];
    if text.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    let mut rest = text
        .trim_start_matches(SPACE)
        .strip_prefix('{')?
        .trim_start_matches(SPACE);
    if rest.starts_with('}') {
        return Some(out);
    }
    loop {
        let (key, _, after) = first_value(rest)?;
        let Value::String(key) = key else {
            return None;
        };
        rest = after
            .trim_start_matches(SPACE)
            .strip_prefix(':')?
            .trim_start_matches(SPACE);
        let (value, literal, after) = first_value(rest)?;
        let kind = match &value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        let text = match value {
            Value::String(text) => text,
            _ => literal.to_string(),
        };
        out.push((key, kind, text));
        rest = after.trim_start_matches(SPACE);
        if rest.starts_with('}') {
            return Some(out);
        }
        rest = rest.strip_prefix(',')?.trim_start_matches(SPACE);
    }
}

/// The JSON value `text` starts with, how it is written, and what follows.
fn first_value(text: &str) -> Option<(Value, &str, &str)> {
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = values.next()?.ok()?;
    let (literal, rest) = text.split_at(values.byte_offset());
    Some((value, literal, rest))
}

/// `value` with the keys of every object in order.
fn sorted(value: Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.into_iter().map(sorted).collect()),
        Value::Object(map) => {
            let mut items: Vec<(String, Value)> = map.into_iter().collect();
            items.sort_by(|(a, _), (b, _)| a.cmp(b));
            Value::Object(
                items
                    .into_iter()
                    .map(|(key, v)| (key, sorted(v)))
                    .collect::<Map<_, _>>(),
            )
        }
        scalar => scalar,
    }
}
