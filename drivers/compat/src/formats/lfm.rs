//! Liquid AI's chat templates as the releases write them: `<|startoftext|>`
//! and ChatML turns, the tools at the end of the system turn, each result a
//! `tool` turn. The releases differ in whole forms that do not vary apart
//! ([`Format`], a route's `args`).

pub use crate::tools::pythonic;

use crate::args::Args;
use crate::{ChatRequest, Message, Role, Thinking};
use inferlet::demux::CallList;
use inferlet::pieces::Pieces;
use serde_json::{Map, Value};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";

/// The literals of the tokens that end the model's turn.
pub const STOPS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

const BOS: &str = "<|startoftext|>";
const TURN: &str = "<|im_start|>";
const TURN_END: &str = "<|im_end|>\n";
const LIST_OPEN: &str = "<|tool_call_start|>";
const LIST_CLOSE: &str = "<|tool_call_end|>";

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// LFM2-8B-A1B: a list of Python calls between two tokens, the tools and
    /// each result between two of their own, no thinking.
    Lfm2,
    /// LFM2.5-24B-A2B: the calls alone between tokens, and a cue that always
    /// opens a thinking block.
    Lfm25,
    /// LFM3-1.7B: tools a line each, calls and results in XML, and a thinking
    /// block ahead of every answer, empty where the reasoning is not kept.
    Lfm3,
}

/// The form as a route's `args` state it: `{ format }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub format: Format,
}

/// What `args.format` names.
const FORMATS: &[(&str, Variant)] = &[
    (
        "lfm2",
        Variant {
            format: Format::Lfm2,
        },
    ),
    (
        "lfm25",
        Variant {
            format: Format::Lfm25,
        },
    ),
    (
        "lfm3",
        Variant {
            format: Format::Lfm3,
        },
    ),
];

impl Variant {
    /// The form `args.format` names; what this driver does not read is
    /// refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let mut args = Args::of("LFM", args)?;
        let variant = args.format(FORMATS)?;
        args.finish()?;
        Ok(variant)
    }

    /// The model reasons between `<think>` and `</think>`.
    pub fn thinks(&self) -> bool {
        self.format != Format::Lfm2
    }

    /// The cue leaves a thinking block open. LFM2.5's always does.
    pub fn cue_opens(&self, req: &ChatRequest) -> bool {
        match self.format {
            Format::Lfm2 => false,
            Format::Lfm25 => true,
            Format::Lfm3 => req.thinking != Thinking::Disabled,
        }
    }

    /// The conversation and the cue.
    pub fn write(&self, req: &ChatRequest) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("this model takes no pictures".into());
        }
        let mut p = Pieces::new();
        p.control(BOS);
        let (system, turns) = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (first.content.as_str(), rest),
            _ => ("", req.messages.as_slice()),
        };
        let tools = self.tools(&req.tools)?;
        if !system.is_empty() || tools.is_some() {
            p.control(TURN).control("system\n").data(system);
            if let Some([open, tools, close]) = &tools {
                if !system.is_empty() {
                    p.control(if self.format == Format::Lfm3 {
                        "\n\n"
                    } else {
                        "\n"
                    });
                }
                p.control(open).data(tools).control(close);
            }
            p.control(TURN_END).close();
        }
        let last_user = turns.iter().rposition(|m| m.role == Role::User);
        for (at, m) in turns.iter().enumerate() {
            let role = match m.role {
                Role::System => "system\n",
                Role::User => "user\n",
                Role::Assistant => "assistant\n",
                Role::Tool => "tool\n",
            };
            p.control(TURN).control(role);
            match (m.role, self.format) {
                (Role::Assistant, _) => {
                    let kept = req.preserve_thinking == Some(true)
                        || last_user.is_none_or(|last| at > last);
                    self.assistant(&mut p, m, kept)?;
                }
                (Role::Tool, Format::Lfm2) => {
                    p.control("<|tool_response_start|>")
                        .data(&m.content)
                        .control("<|tool_response_end|>");
                }
                (Role::Tool, Format::Lfm3) if !m.content.contains("<tool_response>") => {
                    p.control("<tool_response>\n")
                        .data(&m.content)
                        .control("\n</tool_response>");
                }
                _ => {
                    p.data(&m.content);
                }
            }
            p.control(TURN_END).close();
        }
        p.control(TURN).control("assistant\n");
        if self.cue_opens(req) {
            p.control(THINK_OPEN);
        } else if self.format == Format::Lfm3 {
            p.control("<think></think>");
        }
        Ok(p)
    }

    /// The tools between what opens and what closes them, if any is told.
    fn tools(&self, tools: &[String]) -> Result<Option<[String; 3]>, String> {
        let mut told = Vec::new();
        for tool in tools {
            let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
            if self.format != Format::Lfm3 {
                told.push(tojson(&tool));
                continue;
            }
            let function = tool.get("function").unwrap_or(&tool);
            // One whose loading is deferred is not told up front.
            let deferred = |of: &Value| of["defer_loading"] == true;
            if deferred(function) || deferred(&tool) {
                continue;
            }
            let mut function = function.clone();
            if let Some(function) = function.as_object_mut() {
                function.shift_remove("defer_loading");
            }
            told.push(tojson(&function));
        }
        if told.is_empty() {
            return Ok(None);
        }
        let (open, between, close) = match self.format {
            Format::Lfm2 => (
                "List of tools: <|tool_list_start|>[",
                ", ",
                "]<|tool_list_end|>",
            ),
            Format::Lfm25 => ("List of tools: [", ", ", "]"),
            Format::Lfm3 => ("<tools>\n", "\n", "\n</tools>"),
        };
        Ok(Some([open.into(), told.join(between), close.into()]))
    }

    /// An assistant's turn, its reasoning `kept` past the last user's, or
    /// wherever the request preserves thinking.
    fn assistant(&self, p: &mut Pieces, m: &Message, kept: bool) -> Result<(), String> {
        let after = |content: &str| match content.rsplit_once(THINK_CLOSE) {
            Some((_, answer)) => answer.trim().to_string(),
            None => content.to_string(),
        };
        match self.format {
            Format::Lfm2 => {
                p.data(&m.content);
            }
            Format::Lfm25 | Format::Lfm3 if kept => {
                let empty = self.format == Format::Lfm3 && !m.content.contains(THINK_CLOSE);
                if !m.reasoning.is_empty() || empty {
                    p.control(THINK_OPEN)
                        .data(&m.reasoning)
                        .control(THINK_CLOSE);
                }
                p.answer(&m.content, THINK_OPEN, THINK_CLOSE);
            }
            Format::Lfm25 => {
                p.data(&after(&m.content));
            }
            Format::Lfm3 => {
                p.control("<think></think>").data(&after(&m.content));
            }
        }
        if m.tool_calls.is_empty() {
            return Ok(());
        }
        let xml = self.format == Format::Lfm3;
        if !xml {
            p.control(LIST_OPEN).control("[");
        }
        for (at, call) in m.tool_calls.iter().enumerate() {
            let arguments = arguments(&call.name, &call.arguments)?;
            if xml {
                p.control(if at > 0 { "\n\n" } else { "" });
                p.control("<tool_call>\n<function=").data(&call.name);
                p.control(">\n");
                for (key, value) in arguments {
                    let value = match value {
                        Value::String(text) => text,
                        other => tojson(&other),
                    };
                    p.control("<parameter=").data(&key).control(">\n");
                    p.data(&value).control("\n</parameter>\n");
                }
                p.control("</function>\n</tool_call>");
            } else {
                p.control(if at > 0 { ", " } else { "" });
                let arguments: Vec<String> = arguments
                    .iter()
                    .map(|(key, value)| format!("{key}={}", literal(value)))
                    .collect();
                p.data(&format!("{}({})", call.name, arguments.join(", ")));
            }
        }
        if !xml {
            p.control("]").control(LIST_CLOSE);
        }
        Ok(())
    }

    /// What opens and closes the text its calls are read from: one call's, or
    /// a list's.
    pub fn call_marks(&self) -> (&'static str, &'static str) {
        if self.format == Format::Lfm3 {
            ("<tool_call>", "</tool_call>")
        } else {
            (LIST_OPEN, LIST_CLOSE)
        }
    }

    /// The calls between those marks, each value read by its tool's schema;
    /// none where the text is no call.
    pub fn calls(&self, span: &str, tools: &[String]) -> CallList {
        if self.format != Format::Lfm3 {
            return pythonic::parse(span).unwrap_or_default();
        }
        let call = parse_call(span);
        call.map(|(name, arguments)| {
            let arguments = typed(&name, &arguments, tools);
            (name, arguments)
        })
        .into_iter()
        .collect()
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
        let more = |between: &str| {
            if one {
                String::new()
            } else {
                format!(" ({between:?} call)*")
            }
        };
        if self.format == Format::Lfm3 {
            let more = more("\n\n");
            return Some(format!(
                r#"root ::= call{more}
call ::= "<tool_call>\n<function=" tool-name ">\n" parameter* "</function>\n</tool_call>"
parameter ::= "<parameter=" key ">\n" value "\n</parameter>\n"
key ::= [A-Za-z0-9_.-]+
value ::= ([^<] | "<" [^/])*
tool-name ::= {names}"#
            ));
        }
        let more = more(", ");
        Some(format!(
            r#"root ::= "{LIST_OPEN}[" call{more} "]{LIST_CLOSE}"
call ::= tool-name "(" (argument (", " argument)*)? ")"
argument ::= [A-Za-z_] [A-Za-z0-9_]* "=" value
tool-name ::= {names}
{PYTHON_GRAMMAR}"#
        ))
    }
}

/// A value of a Python call, as a grammar: a string in either quotes, and
/// within a list or a table JSON's, which is how the template writes them.
const PYTHON_GRAMMAR: &str = r#"value ::= single | json-string | number | list | table | "True" | "False" | "None"
single ::= "'" ([^'\\\x00-\x1f] | "\\" ['"\\nrt])* "'"
json-string ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\/nrt])* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
list ::= "[" (item (", " item)*)? "]"
table ::= "{" (json-string ": " item (", " json-string ": " item)*)? "}"
item ::= json-string | number | list | table | "true" | "false" | "null"
"#;

/// A value as the template writes it in a Python call: a string in single
/// quotes, a table or a list as JSON, anything else as Python's `str`.
fn literal(value: &Value) -> String {
    match value {
        Value::String(text) => {
            let text = text.replace('\\', "\\\\").replace('\'', "\\'");
            format!("'{}'", text.replace('\n', "\\n").replace('\r', "\\r"))
        }
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => tojson(other),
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
/// schema says it is: a string where the schema says string, else JSON where
/// it reads as JSON.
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
        if let Some(text) = value.as_str()
            && !is_string(text, schema)
            && let Ok(read) = serde_json::from_str(text)
        {
            *value = read;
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
    const DRIVER: &'static str = "LFM";
    const STOPS: &'static [&'static str] = &STOPS;
    const OPENS_ON_BOS: bool = true;

    fn of_args(args: &Value) -> Result<Self, String> {
        Variant::of_args(args)
    }

    fn think(&self) -> Option<(&'static str, &'static str)> {
        self.thinks().then_some((THINK_OPEN, THINK_CLOSE))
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
        let (open, close) = self.call_marks();
        // Several calls may stand between the marks: [`Variant::calls`]
        // reads them.
        crate::tagged::CallSyntax::Tagged {
            open,
            close,
            parse: |span| Some((String::new(), span.to_string())),
        }
    }

    fn held(&self, name: String, arguments: String, tools: &[String]) -> Vec<(String, String)> {
        let _ = name;
        Variant::calls(self, &arguments, tools)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn variant(format: &str) -> Variant {
        Variant::of_args(&json!({ "format": format })).unwrap()
    }

    #[test]
    fn a_variant_is_read_from_args_and_refused_by_name() {
        assert_eq!(variant("lfm25").format, Format::Lfm25);
        assert!(!variant("lfm2").thinks() && variant("lfm3").thinks());
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        for none in [json!({}), Value::Null] {
            assert!(refused(none).contains("needs `args.format`"));
        }
        assert!(refused(json!({"format": "lfm4"})).contains("args.format"));
        assert!(refused(json!({"format": "lfm3", "think": 1})).contains("`think`"));
        assert!(refused(json!([1])).contains("table"));
    }

    #[test]
    fn python_calls_read_back_as_the_template_writes_them() {
        let args = json!({"s": "it's\n\\ é", "on": true, "no": null, "n": 1.5,
                          "l": ["a", false, {"k": null}]});
        let written: Vec<String> = args
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| format!("{k}={}", literal(v)))
            .collect();
        assert_eq!(
            written.join(", "),
            r#"s='it\'s\n\\ é', on=True, no=None, n=1.5, l=["a", false, {"k": null}]"#
        );
        let calls = variant("lfm2").calls(&format!("[f({}), g()]", written.join(", ")), &[]);
        assert_eq!(calls.len(), 2);
        assert_eq!(serde_json::from_str::<Value>(&calls[0].1).unwrap(), args);
        assert_eq!(calls[1], ("g".to_string(), "{}".to_string()));
        assert!(variant("lfm2").calls("[f(1)]", &[]).is_empty());
    }

    #[test]
    fn an_xml_call_reads_back_by_its_tools_schema() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
            "zip": {"type": "string"}, "n": {"type": "integer"}}}}})
            .to_string(),
        ];
        let span = "\n<function=f>\n<parameter=zip>\n02139\n</parameter>\n<parameter=n>\n3\n\
                    </parameter>\n</function>\n";
        assert_eq!(
            variant("lfm3").calls(span, &tools),
            [("f".to_string(), r#"{"zip":"02139","n":3}"#.to_string())]
        );
        assert!(variant("lfm3").calls("f", &tools).is_empty());
    }
}
