//! Nemotron 3's chat template as the releases write it: ChatML turns behind
//! a system turn that is always there, tools as nested XML, calls as
//! `<function=…>` and `<parameter=…>` lines, results in a user turn, and a
//! `<think>` block ahead of every answer, empty where the reasoning is not
//! kept.

use crate::args::Args;
use crate::{ChatRequest, Effort, Message, Role, Thinking};
use inferlet::pieces::{Mark, Pieces, answer};
use serde_json::{Map, Value};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// The literals of the tokens that end the model's turn.
pub const STOPS: [&str; 2] = ["<|im_end|>", "</s>"];

/// What a turn opens on.
const TURN: &str = "<|im_start|>";
const TURN_END: &str = "<|im_end|>\n";
const NO_THOUGHT: &str = "<think></think>";

const TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The switch a release's template has to ask for less reasoning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffortSwitch {
    /// `low_effort` (Super).
    Low,
    /// `medium_effort` (Ultra).
    Medium,
}

/// Where the releases differ, as a route's `args` state it:
/// `{ tight_reasoning, effort_switch }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    /// A past turn's reasoning closes on its last word and the answer follows
    /// at once (Ultra); else `</think>` has a line of its own (Super, Nano).
    pub tight_reasoning: bool,
    /// `None` for a release with no switch (Nano), which ignores an effort.
    pub effort_switch: Option<EffortSwitch>,
}

/// What `args.format` names.
const FORMATS: &[(&str, Variant)] = &[
    (
        "nano",
        Variant {
            tight_reasoning: false,
            effort_switch: None,
        },
    ),
    (
        "super",
        Variant {
            tight_reasoning: false,
            effort_switch: Some(EffortSwitch::Low),
        },
    ),
    (
        "ultra",
        Variant {
            tight_reasoning: true,
            effort_switch: Some(EffortSwitch::Medium),
        },
    ),
];

impl Variant {
    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Nemotron", args)?;
        let mut variant = args.format(FORMATS)?;
        args.flag("tight_reasoning", &mut variant.tight_reasoning)?;
        if let Some(switch) = args.text("effort_switch")? {
            variant.effort_switch = Some(match switch.as_str() {
                "low" => EffortSwitch::Low,
                "medium" => EffortSwitch::Medium,
                _ => {
                    return Err(format!(
                        "`args.effort_switch` is \"low\" or \"medium\", not {switch:?}"
                    ));
                }
            });
        }
        args.finish()?;
        Ok(variant)
    }

    /// The cue leaves a thinking block open.
    pub fn cue_opens(&self, req: &ChatRequest) -> bool {
        req.thinking != Thinking::Disabled
    }

    /// What the last user's message ends on: the switch, where the effort
    /// asked for is the switch's or below. More, or none, is the default.
    fn effort(&self, req: &ChatRequest) -> &'static str {
        match (self.effort_switch, req.effort) {
            (Some(EffortSwitch::Low), Some(Effort::Low)) => "\n\n{reasoning effort: low}",
            (Some(EffortSwitch::Medium), Some(Effort::Low | Effort::Medium)) => {
                "\n\n{reasoning effort: efficient}"
            }
            _ => "",
        }
    }

    /// The conversation and the cue.
    pub fn write(&self, req: &ChatRequest) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("this model takes no pictures".into());
        }
        let mut p = Pieces::new();
        let (system, turns) = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (first.content.as_str(), rest),
            _ => ("", req.messages.as_slice()),
        };
        p.control(TURN).control("system\n").data(system);
        if !req.tools.is_empty() {
            if !system.is_empty() {
                p.control("\n\n");
            }
            p.control(TOOLS_HEAD);
            for tool in &req.tools {
                let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
                p.control("\n").data(&described(&tool));
            }
            p.control(TOOLS_TAIL);
        }
        p.control(TURN_END).close();

        let last_user = turns.iter().rposition(|m| m.role == Role::User);
        for (at, m) in turns.iter().enumerate() {
            match m.role {
                Role::System | Role::User => {
                    let role = if m.role == Role::User {
                        "user\n"
                    } else {
                        "system\n"
                    };
                    p.control(TURN).control(role);
                    p.data(&m.content);
                    if last_user == Some(at) {
                        p.control(self.effort(req));
                    }
                    p.control(TURN_END).close();
                }
                Role::Tool => {
                    // Results in a row are one user turn.
                    if at == 0 || turns[at - 1].role != Role::Tool {
                        p.control(TURN).control("user\n");
                    }
                    p.control("<tool_response>\n")
                        .data(&m.content)
                        .control("\n</tool_response>\n");
                    if turns.get(at + 1).is_none_or(|m| m.role != Role::Tool) {
                        p.control(TURN_END).close();
                    }
                }
                Role::Assistant => {
                    let past = last_user.is_some_and(|last| at < last);
                    self.assistant(&mut p, m, past)?;
                }
            }
        }
        p.control(TURN).control("assistant\n");
        if self.cue_opens(req) {
            p.control("<think>\n");
        } else {
            p.control(NO_THOUGHT);
        }
        Ok(p)
    }

    /// An assistant's turn; one `past` a later user's has its reasoning cut.
    fn assistant(&self, p: &mut Pieces, m: &Message, past: bool) -> Result<(), String> {
        let parts = if !m.reasoning.trim().is_empty() {
            let close = if self.tight_reasoning {
                "</think>"
            } else {
                "\n</think>\n"
            };
            vec![
                (Mark::Control, "<think>\n"),
                (Mark::Data, &m.reasoning),
                (Mark::Control, close),
                (Mark::Data, &m.content),
            ]
        } else if m.content.contains(THINK_OPEN) || m.content.contains(THINK_CLOSE) {
            answer(&m.content, THINK_OPEN, THINK_CLOSE)
        } else {
            vec![(Mark::Control, NO_THOUGHT), (Mark::Data, &m.content)]
        };
        let said: String = parts.iter().map(|(_, text)| *text).collect();
        p.control(TURN).control("assistant\n");
        if m.tool_calls.is_empty() {
            match said.rsplit_once(THINK_CLOSE) {
                Some((_, answer)) if past && said.contains(THINK_OPEN) => {
                    p.control(NO_THOUGHT).data(answer.trim_end());
                }
                _ => trimmed(p, parts),
            }
            p.control(TURN_END).close();
            return Ok(());
        }
        if past {
            let answer = match (said.rsplit_once(THINK_CLOSE), said.split_once(THINK_OPEN)) {
                (Some((_, answer)), _) => answer,
                (None, Some((ahead, _))) => ahead,
                (None, None) => &said,
            };
            let answer = if self.tight_reasoning {
                answer
            } else {
                answer.trim()
            };
            p.control(NO_THOUGHT).data(answer);
        } else {
            trimmed(p, parts);
        }
        p.control("\n");
        for call in &m.tool_calls {
            p.control("<tool_call>\n<function=").data(&call.name);
            p.control(">\n");
            for (key, value) in arguments(&call.name, &call.arguments)? {
                p.control("<parameter=").data(&key).control(">\n");
                p.data(&written(&value)).control("\n</parameter>\n");
            }
            p.control("</function>\n</tool_call>\n");
        }
        p.control(TURN_END).close();
        Ok(())
    }

    /// The grammar a forced call is held to: calls to the tools named.
    pub fn tool_call_grammar(&self, tools: &[String], one: bool) -> Option<String> {
        let names: Vec<String> = tools
            .iter()
            .filter_map(|tool| {
                let tool: Value = serde_json::from_str(tool).ok()?;
                let name = tool["function"]["name"]
                    .as_str()
                    .or_else(|| tool["name"].as_str())?;
                Some(Value::String(name.into()).to_string())
            })
            .collect();
        if names.is_empty() {
            return None;
        }
        let names = names.join(" | ");
        let more = if one { "" } else { r#" ("\n" call)*"# };
        Some(format!(
            r#"root ::= "\n"? call{more} "\n"?
call ::= "<tool_call>\n<function=" tool-name ">\n" parameter* "</function>\n</tool_call>"
parameter ::= "<parameter=" key ">\n" value "\n</parameter>\n"
key ::= [A-Za-z0-9_.-]+
value ::= ([^<] | "<" [^/])*
tool-name ::= {names}"#
        ))
    }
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

/// A call's name and arguments from between its `<tool_call>` tokens, each
/// value the text the model wrote ([`typed`] reads it); none where it is no
/// call.
pub fn parse_call(span: &str) -> Option<(String, String)> {
    let (_, rest) = span.split_once("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let mut arguments = Map::new();
    while let Some((_, after)) = rest.split_once("<parameter=") {
        let (key, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        arguments.insert(key.trim().to_string(), Value::String(value.to_string()));
        rest = after;
    }
    let name = name.trim();
    (!name.is_empty()).then(|| (name.to_string(), Value::Object(arguments).to_string()))
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is: a string where the schema says string, `True`, `False`
/// and `None` (as the template spells them) where it says boolean or null,
/// else JSON where it reads as JSON.
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    let Ok(Value::Object(mut arguments)) = serde_json::from_str(arguments) else {
        return arguments.to_string();
    };
    let schema = tools.iter().find_map(|tool| {
        let tool: Value = serde_json::from_str(tool).ok()?;
        let function = tool.get("function").unwrap_or(&tool);
        (function["name"] == name).then(|| function["parameters"]["properties"].clone())
    });
    for (key, value) in &mut arguments {
        let schema = schema.as_ref().map_or(&Value::Null, |of| &of[key]);
        if let Some(read) = value.as_str().and_then(|text| read(text, schema)) {
            *value = read;
        }
    }
    Value::Object(arguments).to_string()
}

/// `text` as `schema` has it, where it is no string.
fn read(text: &str, schema: &Value) -> Option<Value> {
    match text {
        "True" | "true" if admits(schema, "boolean") => Some(Value::Bool(true)),
        "False" | "false" if admits(schema, "boolean") => Some(Value::Bool(false)),
        "None" | "null" if admits(schema, "null") => Some(Value::Null),
        _ if admits(schema, "string") => None,
        _ => serde_json::from_str(text).ok(),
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

/// One tool as the template describes it: each parameter's name, type,
/// description and choices, then its other keys and the tool's as they come.
fn described(tool: &Value) -> String {
    let tool = tool.get("function").unwrap_or(tool);
    let mut out = format!("<function>\n<name>{}</name>", string(&tool["name"]));
    describe(&mut out, tool);
    out += "\n<parameters>";
    let parameters = &tool["parameters"];
    for (name, fields) in parameters["properties"].as_object().into_iter().flatten() {
        out += &format!("\n<parameter>\n<name>{name}</name>");
        if let Some(kind) = fields.get("type") {
            out += &format!("\n<type>{}</type>", string(kind));
        }
        describe(&mut out, fields);
        if let Some(choices) = fields.get("enum") {
            out += &format!("\n<enum>{}</enum>", tojson(choices));
        }
        others(&mut out, fields, &["name", "type", "description", "enum"]);
        out += "\n</parameter>";
    }
    others(&mut out, parameters, &["type", "properties", "required"]);
    if let Some(required) = parameters.get("required") {
        out += &format!("\n<required>{}</required>", tojson(required));
    }
    out += "\n</parameters>";
    let named = ["type", "name", "description", "parameters"];
    others(&mut out, tool, &named);
    out + "\n</function>"
}

fn describe(out: &mut String, of: &Value) {
    if let Some(text) = of.get("description") {
        *out += &format!("\n<description>{}</description>", string(text).trim());
    }
}

/// The keys of `of` but those `named`.
fn others(out: &mut String, of: &Value, named: &[&str]) {
    for (key, value) in of.as_object().into_iter().flatten() {
        if !named.contains(&key.as_str()) {
            *out += &format!("\n<{key}>{}</{key}>", written(value));
        }
    }
}

/// A value as the template writes one: a table or a list by `tojson`,
/// anything else by `string`.
fn written(value: &Value) -> String {
    match value {
        Value::Array(_) | Value::Object(_) => tojson(value),
        other => string(other),
    }
}

/// `value` as Jinja's `string` writes it, Python's `str`: `True`, `None`, and
/// a list (a union `type`) as `['string', 'null']`.
fn string(value: &Value) -> String {
    let repr = |value: &Value| match value {
        Value::String(s) if s.contains('\'') && !s.contains('"') => format!("\"{s}\""),
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        other => string(other),
    };
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(fields) => {
            let fields: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{}: {}", repr(&Value::String(k.clone())), repr(v)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
    }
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

/// Writes `parts`, the whitespace around them all left out.
fn trimmed(p: &mut Pieces, mut parts: Vec<(Mark, &str)>) {
    for (_, text) in &mut parts {
        *text = text.trim_start();
        if !text.is_empty() {
            break;
        }
    }
    for (_, text) in parts.iter_mut().rev() {
        *text = text.trim_end();
        if !text.is_empty() {
            break;
        }
    }
    for (mark, text) in parts {
        p.push(mark, text);
    }
}

impl crate::tagged::Family for Variant {
    const DRIVER: &'static str = "Nemotron";
    const STOPS: &'static [&'static str] = &STOPS;

    fn of_args(args: &Value) -> Result<Self, String> {
        Variant::of_args(args)
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        Some((THINK_OPEN, THINK_CLOSE))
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
        crate::tagged::CallSyntax::Tagged {
            open: TOOL_CALL_OPEN,
            close: TOOL_CALL_CLOSE,
            parse: parse_call,
        }
    }

    fn held(&self, name: String, arguments: String, tools: &[String]) -> Vec<(String, String)> {
        crate::tagged::one(typed, name, &arguments, tools)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_variant_is_read_from_args_and_refused_by_name() {
        let of = |format: &str| Variant::of_args(&json!({ "format": format })).unwrap();
        assert_eq!(of("nano").effort_switch, None);
        assert_eq!(of("super").effort_switch, Some(EffortSwitch::Low));
        assert!(of("ultra").tight_reasoning);
        let over = json!({"format": "nano", "tight_reasoning": true, "effort_switch": "medium"});
        assert_eq!(Variant::of_args(&over), Ok(of("ultra")));
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        assert!(refused(Value::Null).contains("needs `args.format`"));
        for (key, value) in [
            ("effort_switch", json!("high")),
            ("tight_reasoning", json!(1)),
            ("tight", json!(true)),
        ] {
            let mut args = json!({"format": "nano"});
            args[key] = value;
            assert!(refused(args).contains(key));
        }
        assert!(refused(json!([1])).contains("table"));
    }

    #[test]
    fn a_call_reads_back_by_its_tools_schema() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
            "zip": {"type": "string"}, "on": {"type": "boolean"},
            "no": {"type": ["string", "null"]}, "n": {"type": "integer"}}}}})
            .to_string(),
        ];
        let span = "\n<function=f>\n<parameter=zip>\n02139\n</parameter>\n<parameter=on>\nTrue\n\
                    </parameter>\n<parameter=no>\nNone\n</parameter>\n<parameter=n>\n3\n\
                    </parameter>\n<parameter=x>\na\n\nb\n</parameter>\n</function>\n";
        let (name, arguments) = parse_call(span).unwrap();
        assert_eq!(
            typed(&name, &arguments, &tools),
            r#"{"zip":"02139","on":true,"no":null,"n":3,"x":"a\n\nb"}"#
        );
        assert_eq!(
            parse_call("<function=g>\n</function>"),
            Some(("g".into(), "{}".into()))
        );
        assert_eq!(parse_call("<function=>"), None);
        assert_eq!(parse_call("<function=f><parameter=a>1"), None);
    }

    #[test]
    fn arguments_that_are_no_object_are_refused_by_the_calls_name() {
        assert!(arguments("f", "[1]").unwrap_err().contains("`f`"));
        assert!(arguments("f", "").unwrap().is_empty());
    }
}
