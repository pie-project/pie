//! Hy4's chat template as the release writes it: turns
//! `<｜hy_start…｜>{role}<｜hy_middle…｜>…<｜hy_end…｜>`, a system turn always,
//! which holds the tools and says whether to think, each past assistant turn
//! with a thinking block, a call as its name and then its arguments' keys
//! and values, and a turn's results in one `tool` turn.

use crate::{ChatRequest, Message, Role, Thinking, ToolCall};
use inferlet::demux::{CallList, Opens, TurnCalls};
use inferlet::pieces::Pieces;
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

/// Refuses what a route states in `args`: this driver reads
/// nothing there, its releases all writing one template.
pub fn check_args(args: &Value) -> Result<(), String> {
    match args {
        Value::Null => Ok(()),
        Value::Object(args) => match args.keys().next() {
            None => Ok(()),
            Some(key) => Err(format!(
                "the Hunyuan driver reads nothing from `args`, not `{key}`"
            )),
        },
        other => Err(format!(
            "the Hunyuan driver's `args` is a table, not {other}"
        )),
    }
}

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

/// The conversation and the cue.
pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    if req.messages.iter().any(|m| !m.images.is_empty()) {
        return Err("the Hunyuan driver serves language models, which take no pictures".into());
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
                p.data(&m.content);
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
                    p.control("<tool_response:opensource>")
                        .data(&m.content)
                        .control("</tool_response:opensource>");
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Template;

impl crate::tagged::Family for Template {
    const DRIVER: &'static str = "Hunyuan";
    const STOPS: &'static [&'static str] = &STOPS;

    fn of_args(args: &Value) -> Result<Self, String> {
        check_args(args).map(|()| Self)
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
        _images: &mut Vec<inferlet::media::Image>,
    ) -> Result<Pieces, String> {
        write(req)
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(id: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "f".into(),
            arguments: arguments.into(),
        }
    }

    #[test]
    fn args_are_refused_by_name() {
        assert!(check_args(&Value::Null).is_ok() && check_args(&json!({})).is_ok());
        assert!(
            check_args(&json!({"think": 1}))
                .unwrap_err()
                .contains("`think`")
        );
        assert!(check_args(&json!([1])).unwrap_err().contains("table"));
    }

    /// What a past turn writes is read back as the calls it was written from.
    #[test]
    fn a_call_reads_back_as_it_was_written() {
        let tools = [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}, "n": {"type": "integer"}}}}})
            .to_string(),
        ];
        let arguments = r#"{"a":"02\n<1> </b>","m":[1,{"x":"<b>"}],"n":3,"o":true}"#;
        let mut p = Pieces::new();
        calls(&mut p, &[call("", arguments), call("", "{}")]).unwrap();
        let text = p.text();
        let read: Vec<String> = parse(text.strip_prefix(CALLS).unwrap())
            .unwrap()
            .into_iter()
            .map(|(name, arguments)| typed(&name, &arguments, &tools))
            .collect();
        assert_eq!(read, [arguments, "{}"]);
        for none in [
            "",
            " nothing",
            "<tool_call:opensource>f",
            &text[..text.len() / 2],
        ] {
            assert_eq!(parse(none), None, "{none}");
        }
    }

    #[test]
    fn a_value_is_what_its_schema_says() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
                "a": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "b": {"type": ["string", "null"]},
                "c": {"type": ["integer", "null"]},
                "d": {"enum": ["1", 2]},
            }}}})
            .to_string(),
        ];
        assert_eq!(
            typed("f", r#"{"a":"02139","b":"null","c":"7","d":"1"}"#, &tools),
            r#"{"a":"02139","b":null,"c":7,"d":"1"}"#
        );
    }

    #[test]
    fn what_the_template_cannot_hold_is_refused() {
        let mut picture = Message::text(Role::User, "what?");
        picture.images = vec![vec![0]];
        let mut listed = Message::text(Role::Assistant, "");
        listed.tool_calls.push(call("", "[1]"));
        for (m, why) in [(picture, "pictures"), (listed, "`f`")] {
            let refused = write(&ChatRequest::new(vec![m])).unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
    }
}
