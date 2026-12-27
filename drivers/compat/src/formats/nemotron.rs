//! Nemotron 3's chat template as the releases write it: ChatML turns behind
//! a system turn that is always there, tools as nested XML, calls as
//! `<function=…>` and `<parameter=…>` lines, results in a user turn, and a
//! `<think>` block ahead of every answer, empty where the reasoning is not
//! kept. Cascade 3 keeps it all, and has the results in a turn of their own.

use crate::args::Args;
use crate::tools::xml::{arguments, tojson};
use crate::{ChatRequest, Effort, Message, Role, Thinking, ToolCall};
use inferlet::pieces::Pieces;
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
/// `{ tight_reasoning, keeps_reasoning, effort_switch }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    /// A past turn's reasoning closes on its last word and the answer follows
    /// at once (Ultra); else `</think>` has a line of its own (Super, Nano).
    pub tight_reasoning: bool,
    /// Every past turn keeps its reasoning, with no line breaks inside the
    /// `<think>` block or after the cue's, and results are a `tool` turn
    /// (Cascade 3).
    pub keeps_reasoning: bool,
    /// `None` for a release with no switch (Nano), which ignores an effort.
    pub effort_switch: Option<EffortSwitch>,
}

/// What a model's `format` names.
const FORMATS: &[(&str, Variant)] = &[
    (
        "nano",
        Variant {
            tight_reasoning: false,
            keeps_reasoning: false,
            effort_switch: None,
        },
    ),
    (
        "super",
        Variant {
            tight_reasoning: false,
            keeps_reasoning: false,
            effort_switch: Some(EffortSwitch::Low),
        },
    ),
    (
        "ultra",
        Variant {
            tight_reasoning: true,
            keeps_reasoning: false,
            effort_switch: Some(EffortSwitch::Medium),
        },
    ),
    (
        "cascade3",
        Variant {
            tight_reasoning: true,
            keeps_reasoning: true,
            effort_switch: None,
        },
    ),
];

impl Variant {
    /// The variant `args` states; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("Nemotron", model, args)?;
        let mut variant = args.format(FORMATS)?;
        args.flag("tight_reasoning", &mut variant.tight_reasoning)?;
        args.flag("keeps_reasoning", &mut variant.keeps_reasoning)?;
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
    pub fn cue_opens(&self, thinking: bool) -> bool {
        thinking
    }

    /// What the last user's message ends on: the switch, where the effort
    /// asked for is the switch's or below. More, or none, is the default.
    fn effort(&self, effort: Option<Effort>) -> &'static str {
        match (self.effort_switch, effort) {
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
            Some((first, rest)) if first.role == Role::System => {
                (Some(first.content.as_str()), rest)
            }
            _ => (None, req.messages.as_slice()),
        };
        self.open(&mut p, system, &req.tools)?;
        let last_user = turns.iter().rposition(|m| m.role == Role::User);
        for (at, m) in turns.iter().enumerate() {
            match m.role {
                Role::System => self.system(&mut p, &m.content),
                Role::User => self.user(
                    &mut p,
                    &m.content,
                    req.effort.filter(|_| last_user == Some(at)),
                ),
                Role::Tool if at == 0 || turns[at - 1].role != Role::Tool => self.results(
                    &mut p,
                    &turns[at..]
                        .iter()
                        .take_while(|m| m.role == Role::Tool)
                        .map(|m| (m.tool_name.as_deref().unwrap_or(""), m.content.as_str()))
                        .collect::<Vec<_>>(),
                ),
                Role::Tool => {}
                Role::Assistant => {
                    self.assistant(&mut p, m, last_user.is_none_or(|last| at > last))?
                }
            }
        }
        self.cue(&mut p, req.thinking != Thinking::Disabled);
        Ok(p)
    }

    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
    ) -> Result<(), String> {
        let system = system.unwrap_or("");
        p.control(TURN).control("system\n").data(system);
        if !tools.is_empty() {
            if !system.is_empty() {
                p.control("\n\n");
            }
            p.control(TOOLS_HEAD);
            for tool in tools {
                let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
                p.control("\n").data(&described(&tool));
            }
            p.control(TOOLS_TAIL);
        }
        p.control(TURN_END).close();
        Ok(())
    }

    pub fn system(&self, p: &mut Pieces, text: &str) {
        p.control(TURN)
            .control("system\n")
            .data(text)
            .control(TURN_END)
            .close();
    }

    /// A user turn. Only the last user has an explicitly requested effort.
    pub fn user(&self, p: &mut Pieces, content: &str, effort: Option<Effort>) {
        p.control(TURN)
            .control("user\n")
            .data(content)
            .control(self.effort(effort))
            .control(TURN_END)
            .close();
    }

    /// A consecutive group of tool results; no turn for an empty group.
    pub fn results(&self, p: &mut Pieces, results: &[(&str, &str)]) {
        if results.is_empty() {
            return;
        }
        p.control(TURN).control(if self.keeps_reasoning {
            "tool\n"
        } else {
            "user\n"
        });
        for (_, value) in results {
            p.control("<tool_response>\n")
                .data(value)
                .control("\n</tool_response>\n");
        }
        p.control(TURN_END).close();
    }

    pub fn cue(&self, p: &mut Pieces, thinking: bool) {
        p.control(TURN).control("assistant\n");
        if self.cue_opens(thinking) {
            p.control(self.think_open());
        } else {
            p.control(NO_THOUGHT);
        }
    }

    fn think_open(&self) -> &'static str {
        if self.keeps_reasoning {
            THINK_OPEN
        } else {
            "<think>\n"
        }
    }

    /// Clients can replay a thinking block inline; retain that wire format.
    fn assistant(&self, p: &mut Pieces, m: &Message, current: bool) -> Result<(), String> {
        let content = m.content.as_str();
        let calls = &m.tool_calls;
        let has_thought = !m.reasoning.trim().is_empty();
        let inline =
            !has_thought && (content.contains(THINK_OPEN) || content.contains(THINK_CLOSE));
        if !current && !self.keeps_reasoning {
            if let Some((_, answer)) = content.rsplit_once(THINK_CLOSE)
                && (has_thought || !calls.is_empty() || content.contains(THINK_OPEN))
            {
                return self.assistant_parts(p, "", answer, calls, current);
            }
            if inline
                && !calls.is_empty()
                && let Some((ahead, _)) = content.split_once(THINK_OPEN)
            {
                return self.assistant_parts(p, "", ahead, calls, current);
            }
        }
        if inline {
            p.control(TURN)
                .control("assistant\n")
                .answer(content.trim(), THINK_OPEN, THINK_CLOSE);
            Self::finish_assistant(p, calls)
        } else {
            self.assistant_parts(p, &m.reasoning, content, calls, current)
        }
    }

    /// An assistant's separate thought and answer; marks in either are data.
    /// A reply before the last user message may have its reasoning cut.
    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        reasoning: &str,
        content: &str,
        calls: &[ToolCall],
        current: bool,
    ) -> Result<(), String> {
        let past = !current && !self.keeps_reasoning;
        let has_thought = !reasoning.trim().is_empty();
        let content = match (past && !calls.is_empty(), self.tight_reasoning) {
            (true, true) => content,
            (true, false) => content.trim(),
            _ if self.keeps_reasoning && has_thought => content.trim(),
            _ => content.trim_end(),
        };
        p.control(TURN).control("assistant\n");
        if past || !has_thought {
            p.control(NO_THOUGHT);
            let gap = past && has_thought && !self.tight_reasoning && calls.is_empty();
            if gap && !content.is_empty() {
                p.control("\n");
            }
        } else {
            let reasoning = if self.keeps_reasoning {
                reasoning.trim()
            } else {
                reasoning
            };
            let close = match (self.tight_reasoning, content.is_empty()) {
                (true, _) => THINK_CLOSE,
                (false, true) => "\n</think>",
                (false, false) => "\n</think>\n",
            };
            p.control(self.think_open()).data(reasoning).control(close);
        }
        p.data(content);
        Self::finish_assistant(p, calls)
    }

    fn finish_assistant(p: &mut Pieces, calls: &[ToolCall]) -> Result<(), String> {
        if !calls.is_empty() {
            p.control("\n");
        }
        for call in calls {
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

impl crate::tagged::Family for Variant {
    const DRIVER: &'static str = "Nemotron";
    const STOPS: &'static [&'static str] = &STOPS;

    fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        Variant::stated(model, args)
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        Some((THINK_OPEN, THINK_CLOSE))
    }

    fn cue_opens(&self, req: &ChatRequest) -> bool {
        Variant::cue_opens(self, req.thinking != Thinking::Disabled)
    }

    fn write(
        &self,
        req: &ChatRequest,
        _images: &mut Vec<inferlet::media::Picture>,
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
    #[test]
    fn separated_turns_match_the_whole_prompt() {
        let nano = Variant::default();
        let mut assistant = Message::text(Role::Assistant, "I will call the tool.");
        assistant.reasoning = "A thought".into();
        assistant.tool_calls.push(ToolCall {
            id: "1".into(),
            name: "ping".into(),
            arguments: "{}".into(),
        });
        let mut req = ChatRequest::new(vec![
            Message::text(Role::User, "Hello"),
            assistant.clone(),
            Message::text(Role::Tool, "one"),
            Message::text(Role::Tool, ""),
            Message::text(Role::System, "Be brief."),
            Message::text(Role::User, "Again"),
        ]);
        req.tools.push(r#"{"name":"ping"}"#.into());
        req.thinking = Thinking::Disabled;
        let mut p = Pieces::new();
        nano.open(&mut p, None, &req.tools).unwrap();
        nano.user(&mut p, "Hello", None);
        nano.assistant_parts(
            &mut p,
            "A thought",
            "I will call the tool.",
            &assistant.tool_calls,
            false,
        )
        .unwrap();
        nano.results(&mut p, &[("ping", "one"), ("ping", "")]);
        nano.results(&mut p, &[]);
        nano.system(&mut p, "Be brief.");
        nano.user(&mut p, "Again", None);
        nano.cue(&mut p, false);
        let encode = |p: &Pieces| p.try_encode(marked::encode).unwrap();
        assert_eq!(encode(&p), encode(&nano.write(&req).unwrap()));
        let mut quote = Pieces::new();
        nano.assistant_parts(&mut quote, "thought", "Quote </think> here.", &[], false)
            .unwrap();
        assert!(marked::shown(&encode(&quote).tokens).contains("Quote </think> here."));
    }
}
