//! Hy4's chat template as the release writes it: turns
//! `<｜hy_start…｜>{role}<｜hy_middle…｜>…<｜hy_end…｜>`, a system turn always,
//! which holds the tools and says whether to think, each past assistant turn
//! with a thinking block, a call as its name and then its arguments' keys
//! and values, and a turn's results in one `tool` turn. A model whose meta
//! states `vision` (Hy4.1) takes pictures in a user's message and a tool's
//! result; its route's `args` may turn them off (`vision = false`).

use crate::args::Args;
use crate::vision::Vision;
use crate::{ChatRequest, Message, Part, Role, Thinking, ToolCall};
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::{Pieces, Span};
use serde_json::{Map, Value};

/// The literals of the tokens that end the model's turn (the release's
/// `generation_config.json`).
pub const STOPS: [&str; 1] = [END];

const START: &str = "<｜hy_start:opensource｜>";
const MIDDLE: &str = "<｜hy_middle:opensource｜>";
const END: &str = "<｜hy_end:opensource｜>";
const MODE: &str = "<｜reasoning_mode:opensource｜>";
pub const THINK: &str = "<think:opensource>";
pub const THINK_END: &str = "</think:opensource>";
const CALLS: &str = "<tool_calls:opensource>";
const CALLS_END: &str = "</tool_calls:opensource>";
const CALL: &str = "<tool_call:opensource>";
const CALL_END: &str = "</tool_call:opensource>";
const KEY: &str = "<arg_key:opensource>";
const KEY_END: &str = "</arg_key:opensource>";
const VALUE: &str = "<arg_value:opensource>";
const VALUE_END: &str = "</arg_value:opensource>";

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "\n</tools>\n\nFor function call returns, you should first print <tool_calls:opensource>\nFor each function call, you should return object like:\n<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>\nAt the end of function call returns, you should print </tool_calls:opensource>";

/// Whether the template writes a cue: it writes none past an assistant's
/// message.
fn cues(req: &ChatRequest) -> bool {
    req.messages
        .last()
        .is_none_or(|m| m.role != Role::Assistant)
}

/// Whether the cue leaves the generation inside a thinking block.
pub fn cue_opens(req: &ChatRequest) -> bool {
    req.thinking != Thinking::Disabled && cues(req)
}

/// The tokens a picture's encoded bytes stand as, asked for as it is written.
pub type See<'a> = dyn FnMut(&[u8]) -> Result<Span, String> + 'a;

/// The conversation and the cue, each picture as `see` gives it, asked for
/// in the order they stand in the prompt.
pub fn write(req: &ChatRequest, see: &mut See<'_>) -> Result<Pieces, String> {
    let unseen =
        |m: &Message| !m.images.is_empty() && matches!(m.role, Role::System | Role::Assistant);
    if req.messages.iter().any(unseen) {
        return Err("this model takes pictures in a user's message or a tool's result".into());
    }
    let off = req.thinking == Thinking::Disabled;
    let mut p = Pieces::new();
    let (system, rest) = match req.messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (first.content.as_str(), rest),
        _ => ("", req.messages.as_slice()),
    };
    turn(&mut p, "system");
    if !req.tools.is_empty() {
        tools(&mut p, &req.tools);
        if !system.is_empty() {
            p.control("\n\n");
        }
    }
    p.data(system)
        .control(MODE)
        .control("reasoning_effort:")
        .control(if off { "no_think" } else { "high" })
        .control(END)
        .close();
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    let mut at = 0;
    while let Some(m) = rest.get(at) {
        match m.role {
            Role::System => {
                turn(&mut p, "system");
                p.data(&m.content);
            }
            Role::User => {
                turn(&mut p, "user");
                content(&mut p, m, see)?;
            }
            Role::Assistant => {
                turn(&mut p, "assistant");
                // Earlier turns keep their reasoning where there are tools.
                let kept = !req.tools.is_empty() || last_user.is_none_or(|user| at > user);
                p.control(THINK);
                if kept && !off {
                    p.data(&m.reasoning);
                }
                p.control(THINK_END).data(&m.content);
                calls(&mut p, &m.tool_calls)?;
            }
            Role::Tool => {
                let run = rest[at..].iter().take_while(|m| m.role == Role::Tool);
                let run: Vec<&Message> = run.collect();
                turn(&mut p, "tool");
                let called = match at.checked_sub(1) {
                    Some(before) => rest[before].tool_calls.as_slice(),
                    None => &[],
                };
                for m in in_call_order(&run, called) {
                    p.control("<tool_response:opensource>");
                    content(&mut p, m, see)?;
                    p.control("</tool_response:opensource>");
                }
                at += run.len() - 1;
            }
        }
        p.control(END).close();
        at += 1;
    }
    if cues(req) {
        turn(&mut p, "assistant");
        p.control(THINK);
        if off {
            p.control(THINK_END);
        }
    }
    Ok(p)
}

/// A message's texts and pictures, in the order it holds them.
fn content(p: &mut Pieces, m: &Message, see: &mut See<'_>) -> Result<(), String> {
    if m.images.is_empty() {
        p.data(&m.content);
        return Ok(());
    }
    for part in &m.parts {
        match part {
            Part::Text(text) => p.data(text),
            Part::Image(i) => p.span(see(&m.images[*i])?),
            Part::Audio(_) => p,
        };
    }
    Ok(())
}

fn turn(p: &mut Pieces, role: &str) {
    p.control(START).control(role).control(MIDDLE);
}

/// The tools, each its function a line; one whose loading is deferred is not
/// listed.
fn tools(p: &mut Pieces, tools: &[String]) {
    p.control(TOOLS_HEAD);
    let mut first = true;
    for tool in tools {
        let line = match serde_json::from_str::<Value>(tool) {
            Ok(mut tool) => {
                if let Some(function) = tool.get_mut("function") {
                    tool = function.take();
                }
                if tool["defer_loading"] == true {
                    continue;
                }
                if let Value::Object(map) = &mut tool {
                    map.retain(|key, _| key != "defer_loading" && key != "strict");
                }
                tojson(&tool)
            }
            Err(_) => tool.clone(),
        };
        p.control(if first { "" } else { "\n" }).data(&line);
        first = false;
    }
    p.control(TOOLS_TAIL);
}

fn calls(p: &mut Pieces, calls: &[ToolCall]) -> Result<(), String> {
    if calls.is_empty() {
        return Ok(());
    }
    p.control(CALLS);
    for call in calls {
        p.control(CALL).data(&call.name);
        for (key, value) in &arguments(&call.name, &call.arguments)? {
            p.control(KEY).data(key).control(KEY_END).control(VALUE);
            match value {
                Value::String(text) => p.data(text),
                other => p.data(&tojson(other)),
            };
            p.control(VALUE_END);
        }
        p.control(CALL_END);
    }
    p.control(CALLS_END);
    Ok(())
}

/// Results in the order of the calls of the message ahead of them, where
/// each call has one of its own; else as they stand.
fn in_call_order<'a>(run: &[&'a Message], called: &[ToolCall]) -> Vec<&'a Message> {
    let ordered: Option<Vec<&Message>> = called
        .iter()
        .map(|call| {
            let mut of = run
                .iter()
                .filter(|m| !call.id.is_empty() && m.tool_call_id.as_ref() == Some(&call.id));
            let one = of.next();
            one.filter(|_| of.next().is_none()).copied()
        })
        .collect();
    ordered
        .filter(|ordered| ordered.len() == run.len())
        .unwrap_or_else(|| run.to_vec())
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

/// How an answer's calls are read: one block of them ends the turn.
pub fn turn_calls() -> TurnCalls {
    TurnCalls {
        opens: Opens::Marker(CALLS.into()),
        parse,
    }
}

/// The calls from past the block's opening to the turn's end: each value the
/// text the model wrote ([`typed`] reads it).
fn parse(text: &str) -> Option<CallList> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once(CALL) {
        let name = &after[..after.find('<')?];
        let mut body = &after[name.len()..];
        let mut arguments = Map::new();
        rest = loop {
            body = body.trim_start();
            if let Some(after) = body.strip_prefix(CALL_END) {
                break after;
            }
            let (key, after) = body.strip_prefix(KEY)?.split_once(KEY_END)?;
            let (value, after) = after
                .trim_start()
                .strip_prefix(VALUE)?
                .split_once(VALUE_END)?;
            arguments.insert(key.to_string(), Value::String(value.to_string()));
            body = after;
        };
        calls.push((
            name.trim().to_string(),
            Value::Object(arguments).to_string(),
        ));
    }
    (!calls.is_empty()).then_some(calls)
}

/// The grammar a forced call is held to: calls to the tools named.
pub fn tool_call_grammar(tools: &[String], one: bool) -> Option<String> {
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
    Some(format!(
        r#"root ::= "{CALLS}" {calls} "{CALLS_END}"
call ::= "{CALL}" tool argument* "{CALL_END}"
argument ::= "{KEY}" key "{KEY_END}{VALUE}" value "{VALUE_END}"
key ::= [A-Za-z0-9_.-]+
value ::= ([^<] | "<" [^/])*
tool ::= {names}"#
    ))
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is: a string where the schema says string, else JSON where
/// it reads as JSON.
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    let Ok(Value::Object(mut arguments)) = serde_json::from_str(arguments) else {
        return arguments.to_string();
    };
    let schema = tools
        .iter()
        .find_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let function = tool.get("function").unwrap_or(&tool);
            (function["name"] == name).then(|| function["parameters"].clone())
        })
        .unwrap_or_default();
    for (key, value) in &mut arguments {
        if let Value::String(text) = value
            && !is_string(text, &schema["properties"][key])
            && let Ok(json) = serde_json::from_str(text)
        {
            *value = json;
        }
    }
    Value::Object(arguments).to_string()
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

/// Whether `text` is a string to its schema: one of the strings it lists, or
/// any where it allows strings and `text` is not the `null` of one that
/// allows that too.
fn is_string(text: &str, schema: &Value) -> bool {
    schema["const"] == text
        || schema["enum"]
            .as_array()
            .is_some_and(|of| of.iter().any(|one| one == text))
        || (admits(schema, "string") && !(text == "null" && admits(schema, "null")))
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

/// The release's one template, as a [`crate::tagged`] driver serves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    /// How the model reads a picture, where it takes any.
    pub vision: Option<Vision>,
}

impl crate::tagged::Family for Template {
    const DRIVER: &'static str = "Hunyuan";
    const STOPS: &'static [&'static str] = &STOPS;
    const PICTURED: bool = true;

    fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Hunyuan", model, args)?;
        let sees = args.model_flag("vision")?.unwrap_or(false);
        let mut vision = sees;
        args.flag("vision", &mut vision)?;
        args.finish()?;
        if vision && !sees {
            return Err("`args.vision` may only turn off pictures the model takes, and this model takes none".into());
        }
        Ok(Self {
            vision: vision.then(Vision::hunyuan4),
        })
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        Some((THINK, THINK_END))
    }

    fn cue_opens(&self, req: &ChatRequest) -> bool {
        cue_opens(req)
    }

    fn write(
        &self,
        req: &ChatRequest,
        images: &mut Vec<inferlet::media::Picture>,
    ) -> Result<Pieces, String> {
        let vision = self.vision.as_ref();
        write(req, &mut |bytes| {
            crate::prompt::picture(vision, bytes, images)
        })
    }

    fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        tool_call_grammar(tools, one)
    }

    fn calls(&self) -> crate::tagged::CallSyntax {
        crate::tagged::CallSyntax::Turn(turn_calls())
    }

    fn held(&self, name: String, arguments: String, tools: &[String]) -> Vec<(String, String)> {
        crate::tagged::one(typed, name, &arguments, tools)
    }
}
