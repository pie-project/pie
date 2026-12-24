//! INTELLECT-4's chat format as the release's renderer writes it (it ships
//! no template): environment blocks, which hold the system message, the
//! users' and the tools' results, and the model's turns between them, which
//! nothing opens. Every tag is a token. In the model's turn, text outside
//! the tags is its reasoning, a `<｜user｜>` element what it says to the user,
//! a `<｜tool｜>` element a call, and `<｜return｜>` ends it.

pub mod demux;

use crate::args::Args;
use crate::formats::deepseek::tojson;
use crate::{ChatRequest, Effort, Message, Role};
use inferlet::pieces::Pieces;
use serde_json::{Map, Value, json};

const BOS: &str = "<｜begin▁of▁sentence｜>";
const ENVIRONMENT: [&str; 2] = ["<｜environment｜>", "</｜environment｜>"];
const SYSTEM: [&str; 2] = ["<｜system｜>", "</｜system｜>"];
const METADATA: [&str; 2] = ["<｜metadata｜>", "</｜metadata｜>"];
pub const USER: [&str; 2] = ["<｜user｜>", "</｜user｜>"];
pub const TOOL: [&str; 2] = ["<｜tool｜>", "</｜tool｜>"];
pub const NAME: [&str; 2] = ["<｜name｜>", "</｜name｜>"];
pub const CONTENT: [&str; 2] = ["<｜content｜>", "</｜content｜>"];
pub const ARG: [&str; 2] = ["<｜arg｜>", "</｜arg｜>"];
pub const RETURN: &str = "<｜return｜>";

/// The literals of the tokens that end the model's turn.
pub const STOPS: [&str; 2] = [RETURN, "<｜end▁of▁sentence｜>"];

/// Refuses a model of another format, and what a route states in `args`:
/// the one format has no knobs.
pub fn check(model: &Value, args: &Value) -> Result<(), String> {
    let args = Args::of("INTELLECT", model, args)?;
    args.format(&[("intellect4", ())])?;
    args.finish()
}

/// The conversation. The model's turn has no cue: it follows the last
/// environment.
pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    if req.messages.iter().any(|m| !m.images.is_empty()) {
        return Err("the INTELLECT driver serves language models, which take no pictures".into());
    }
    if req.asks_not_to_think() {
        return Err("this model always thinks: its format has no way to turn it off".into());
    }
    let mut p = Pieces::new();
    p.control(BOS);
    let (system, rest) = match req.messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (Some(first), rest),
        _ => (None, req.messages.as_slice()),
    };
    p.control(ENVIRONMENT[0]);
    head(&mut p, req, system);
    let mut inside = true;
    for (at, m) in rest.iter().enumerate() {
        if m.role == Role::Assistant {
            if inside {
                p.control(ENVIRONMENT[1]).close();
            }
            inside = false;
            turn(&mut p, m)?;
            continue;
        }
        if !inside {
            p.control(ENVIRONMENT[0]);
            inside = true;
        }
        let tag = match m.role {
            Role::System => SYSTEM,
            Role::Tool => TOOL,
            _ => USER,
        };
        p.control(tag[0]);
        if m.role == Role::Tool {
            let name = answered(rest, at).ok_or("a tool's result names no call it answers")?;
            field(&mut p, NAME, name);
        }
        field(&mut p, CONTENT, &m.content);
        p.control(tag[1]);
    }
    if inside {
        p.control(ENVIRONMENT[1]).close();
    }
    Ok(p)
}

fn field(p: &mut Pieces, tag: [&str; 2], text: &str) {
    p.control(tag[0]).data(text).control(tag[1]);
}

/// The first system element: the depth to reason to, the tools, and the
/// system message where there is one.
fn head(p: &mut Pieces, req: &ChatRequest, system: Option<&Message>) {
    // The release names three depths, low, high and max, and reasons to the
    // last where none is asked.
    let depth = match req.effort {
        Some(Effort::Low) => 16,
        Some(Effort::Medium | Effort::High) => 32,
        Some(Effort::Xhigh) | None => 128,
    };
    p.control(SYSTEM[0]);
    field(p, METADATA, &tojson(&json!({ "depth": depth })));
    for tool in &req.tools {
        let mut tool: Value = serde_json::from_str(tool).unwrap_or_default();
        if let Some(function) = tool.get_mut("function") {
            tool = function.take();
        }
        p.control(TOOL[0]);
        field(p, NAME, tool["name"].as_str().unwrap_or_default());
        if let Value::Object(map) = &mut tool {
            map.retain(|key, _| key != "name" && key != "type");
        }
        field(p, CONTENT, &tojson(&tool));
        p.control(TOOL[1]);
    }
    if let Some(m) = system {
        field(p, CONTENT, &m.content);
    }
    p.control(SYSTEM[1]);
}

/// A past turn of the model's, all its reasoning kept.
fn turn(p: &mut Pieces, m: &Message) -> Result<(), String> {
    p.data(&m.reasoning);
    if !m.content.is_empty() {
        p.control(USER[0]);
        field(p, CONTENT, &m.content);
        p.control(USER[1]);
    }
    for call in &m.tool_calls {
        let arguments = match serde_json::from_str(&call.arguments) {
            Ok(Value::Object(map)) => map,
            _ if call.arguments.trim().is_empty() => Map::new(),
            _ => {
                return Err(format!(
                    "the arguments of the call to `{}` are not a JSON object",
                    call.name
                ));
            }
        };
        p.control(TOOL[0]);
        field(p, NAME, &call.name);
        p.control(CONTENT[0]);
        for (key, value) in &arguments {
            p.control(ARG[0]);
            field(p, NAME, key);
            match value {
                Value::String(text) => field(p, CONTENT, text),
                other => field(p, CONTENT, &tojson(other)),
            }
            p.control(ARG[1]);
        }
        p.control(CONTENT[1]).control(TOOL[1]);
    }
    p.control(RETURN).close();
    Ok(())
}

/// The tool the result at `at` is of: the one it names, else the call at its
/// place among the results of the turn before it.
fn answered(messages: &[Message], at: usize) -> Option<&str> {
    if let Some(name) = messages[at].tool_name.as_deref().filter(|n| !n.is_empty()) {
        return Some(name);
    }
    let turn = messages[..at]
        .iter()
        .rposition(|m| m.role == Role::Assistant)?;
    let results = messages[turn..at].iter().filter(|m| m.role == Role::Tool);
    let call = messages[turn].tool_calls.get(results.count())?;
    Some(&call.name)
}

/// The arguments of a call to `name`, each the text the model wrote: a
/// string where its tool's schema allows no other kind or it reads as none
/// the schema allows, else the JSON it spells.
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
        let (Value::String(text), Some(schema)) = (&*value, schema["properties"].get(key)) else {
            continue;
        };
        let Ok(json) = serde_json::from_str::<Value>(text) else {
            continue;
        };
        let read = match kinds(schema) {
            None => true,
            Some(kinds) if !kinds.contains(&"string") => true,
            Some(kinds) => !json.is_string() && kinds.contains(&kind(&json, &kinds)),
        };
        if read {
            *value = json;
        }
    }
    Value::Object(arguments).to_string()
}

/// The kinds of value a schema allows by its type, its types or its
/// alternatives; `None` for any.
fn kinds(schema: &Value) -> Option<Vec<&str>> {
    match &schema["type"] {
        Value::String(one) => Some(vec![one]),
        Value::Array(several) => Some(several.iter().filter_map(Value::as_str).collect()),
        _ => ["anyOf", "oneOf"]
            .iter()
            .filter_map(|of| schema[of].as_array())
            .find(|of| !of.is_empty())?
            .iter()
            .map(kinds)
            .collect::<Option<Vec<_>>>()
            .map(|kinds| kinds.concat()),
    }
}

/// `json`'s kind, a whole number a `number` where `among` has it.
fn kind(json: &Value, among: &[&str]) -> &'static str {
    match json {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_f64() || among.contains(&"number") => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}
