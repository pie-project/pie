//! MiMo-V2.6's chat template as the release writes it: ChatML turns with
//! nothing between them, the tools in a system turn of their own ahead of the
//! conversation's, a `<think>` block ahead of every past answer, calls on one
//! line, each result a `tool` turn.

use crate::{ChatRequest, Role, Thinking};
use inferlet::pieces::Pieces;
use serde_json::{Map, Value};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// The literals of the tokens that end the model's turn (the release's
/// `generation_config.json`).
pub const STOPS: [&str; 3] = ["<|im_end|>", "<|endoftext|>", "<|mimo_audio_eod|>"];

const TURN: &str = "<|im_start|>";
const TURN_END: &str = "<|im_end|>";

/// The releases share one form: `args` are none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant;

impl Variant {
    pub fn of_args(args: &Value) -> Result<Self, String> {
        match args {
            Value::Null => Ok(Self),
            Value::Object(args) => match args.keys().next() {
                None => Ok(Self),
                Some(key) => Err(format!("the MiMo driver reads no `args.{key}`")),
            },
            other => Err(format!("the MiMo driver's `args` is a table, not {other}")),
        }
    }

    /// The cue leaves no thinking block open: the model opens its own.
    pub fn cue_opens(&self, _: &ChatRequest) -> bool {
        false
    }

    /// The conversation and the cue.
    pub fn write(&self, req: &ChatRequest) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err("pictures are not served for this model".into());
        }
        let mut p = Pieces::new();
        if !req.tools.is_empty() {
            p.control(TURN)
                .control("system\nYou are provided with the following tools:\n\n<tools>");
            for tool in &req.tools {
                let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
                p.control("\n").data(&tojson(&tool));
            }
            p.control("\n</tools>").control(TURN_END).close();
        }
        for m in &req.messages {
            let role = match m.role {
                Role::System => "system\n",
                Role::User => "user\n",
                Role::Assistant => "assistant\n",
                Role::Tool => "tool\n",
            };
            p.control(TURN).control(role);
            if m.role == Role::Assistant {
                p.control(THINK_OPEN)
                    .data(&m.reasoning)
                    .control(THINK_CLOSE);
                p.answer(&m.content, THINK_OPEN, THINK_CLOSE);
            } else {
                p.data(&m.content);
            }
            for call in &m.tool_calls {
                p.control("<tool_call><function=").data(&call.name);
                p.control(">");
                for (key, value) in arguments(&call.name, &call.arguments)? {
                    let value = match value {
                        Value::String(text) => text,
                        other => tojson(&other),
                    };
                    p.control("<parameter=").data(&key).control(">");
                    p.data(&value).control("</parameter>");
                }
                p.control("</function></tool_call>");
            }
            p.control(TURN_END).close();
        }
        p.control(TURN).control("assistant\n");
        if req.thinking == Thinking::Disabled {
            p.control("<think></think>");
        }
        Ok(p)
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
        let more = if one { "" } else { " call*" };
        Some(format!(
            r#"root ::= call{more}
call ::= "<tool_call><function=" tool-name ">" parameter* "</function></tool_call>"
parameter ::= "<parameter=" key ">" value "</parameter>"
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
    const DRIVER: &'static str = "MiMo";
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
    fn args_are_none_and_refused_by_name() {
        assert!(Variant::of_args(&Value::Null).is_ok());
        assert!(Variant::of_args(&json!({})).is_ok());
        let refused = |args: Value| Variant::of_args(&args).unwrap_err();
        assert!(refused(json!({"think": 1})).contains("think"));
        assert!(refused(json!([1])).contains("table"));
    }

    #[test]
    fn a_call_reads_back_by_its_tools_schema() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
            "zip": {"type": "string"}, "n": {"type": "integer"}}}}})
            .to_string(),
        ];
        let span = "<function=f><parameter=zip>02139</parameter><parameter=n>3</parameter>\
                    <parameter=x>a\n</parameter></function>";
        let (name, arguments) = parse_call(span).unwrap();
        assert_eq!(
            typed(&name, &arguments, &tools),
            r#"{"zip":"02139","n":3,"x":"a\n"}"#
        );
        assert_eq!(
            parse_call("<function=g></function>"),
            Some(("g".into(), "{}".into()))
        );
        assert_eq!(parse_call("<function=f><parameter=a>1"), None);
    }
}
