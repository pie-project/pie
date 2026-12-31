//! MiMo's chat templates as the releases write them: ChatML turns with
//! nothing between them, a `<think>` block ahead of every past answer. V2.6
//! puts the tools in a system turn of their own ahead of the conversation's,
//! its calls on one line and each result in a `tool` turn; V2-Flash describes
//! them in the conversation's system turn as Qwen3-Coder does, its calls over
//! lines and results one after another in one turn.

use crate::args::Args;
use crate::formats::chatml::{coder_tool, coder_value};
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

/// What V2-Flash is told where a conversation opens on no system turn.
const V2_SYSTEM: &str = "You are MiMo, a helpful AI assistant engineered by Xiaomi.";
const V2_TOOLS_HEAD: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou have access to the following functions:\n\n<tools>";
const V2_TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, output the function name and arguments in the following format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>value_1</parameter>\n<parameter=example_parameter_2>This is the value for the second parameter\nthat can span\nmultiple lines</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- DO NOT use function calls inside <think></think> tags.\n- The value enclosed between parameter tags is preserved exactly as-is, including newlines and spaces.\n</IMPORTANT>";

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// MiMo-V2.6's, whose models state no `format`.
    V26,
    /// MiMo-V2-Flash's.
    V2,
}

impl Variant {
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let args = Args::of("MiMo", model, args)?;
        let format = args.stated_format(&[("mimo_v2", Self::V2)])?;
        args.finish()?;
        Ok(format.unwrap_or(Self::V26))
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
        if *self == Self::V2 {
            return self.write_v2(req);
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

    /// [`Variant::write`] of V2-Flash's template. It thinks only where asked.
    fn write_v2(&self, req: &ChatRequest) -> Result<Pieces, String> {
        let mut p = Pieces::new();
        let (system, turns) = match req.messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (Some(first), rest),
            _ => (None, req.messages.as_slice()),
        };
        p.control(TURN).control("system\n");
        match system {
            Some(system) => p.data(&system.content),
            None => p.control(V2_SYSTEM),
        };
        if !req.tools.is_empty() {
            p.control(V2_TOOLS_HEAD);
            for tool in &req.tools {
                let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
                p.control("\n").data(&coder_tool(&tool, coder_value));
            }
            p.control(V2_TOOLS_TAIL);
        }
        p.control(TURN_END).close();
        // The reasoning kept is that of the answer under way.
        let asked = turns.iter().rposition(|m| m.role == Role::User);
        for (at, m) in turns.iter().enumerate() {
            let result = |at: usize| turns.get(at).is_some_and(|m| m.role == Role::Tool);
            if m.role == Role::Tool {
                if at == 0 || !result(at - 1) {
                    p.control(TURN).control("tool\n");
                }
                p.control("<tool_response>\n").data(&m.content);
                p.control("\n</tool_response>\n");
                if !result(at + 1) {
                    p.control(TURN_END).close();
                }
                continue;
            }
            p.control(TURN).control(match m.role {
                Role::System => "system\n",
                Role::User => "user\n",
                Role::Assistant | Role::Tool => "assistant\n",
            });
            if m.role == Role::Assistant {
                p.control(THINK_OPEN);
                if asked.is_none_or(|asked| at > asked) {
                    p.data(&m.reasoning);
                }
                p.control(THINK_CLOSE);
                p.answer(&m.content, THINK_OPEN, THINK_CLOSE);
            } else {
                p.data(&m.content);
            }
            for call in &m.tool_calls {
                p.control("<tool_call>\n<function=").data(&call.name);
                p.control(">\n");
                for (key, value) in arguments(&call.name, &call.arguments)? {
                    let value = match value {
                        Value::String(text) => text,
                        other => coder_value(&other),
                    };
                    p.control("<parameter=").data(&key).control(">");
                    p.data(&value).control("</parameter>\n");
                }
                p.control("</function>\n</tool_call>");
            }
            p.control(TURN_END).close();
        }
        p.control(TURN).control("assistant\n");
        if req.thinking != Thinking::Enabled {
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
        // V2-Flash writes a call over lines.
        let line = if *self == Self::V2 { "\\n" } else { "" };
        Some(format!(
            r#"root ::= call{more}
call ::= "<tool_call>{line}<function=" tool-name ">{line}" parameter* "</function>{line}</tool_call>"
parameter ::= "<parameter=" key ">" value "</parameter>{line}"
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

    fn stops(&self) -> &'static [&'static str] {
        match self {
            Self::V26 => &STOPS,
            // V2-Flash's vocabulary holds no audio marker.
            Self::V2 => &STOPS[..2],
        }
    }

    fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        Variant::stated(model, args)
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
    use crate::{Message, ToolCall};

    /// What V2-Flash's own template renders of a conversation under way: two
    /// calls and their results, an earlier answer's reasoning left out.
    #[test]
    fn v2_flash_writes_what_its_template_renders() {
        let tool = r#"{"type":"function","function":{"name":"look","description":" Looks. ","parameters":{"type":"object","properties":{"at":{"type":"string","description":"Where"},"n":{"type":["integer","null"],"enum":[1,2]}},"required":["at"]}}}"#;
        let turn = |role, content: &str, reasoning: &str, calls: &[&str]| {
            let calls = calls.iter().map(|arguments| ToolCall {
                id: "c".into(),
                name: "look".into(),
                arguments: (*arguments).into(),
            });
            Message {
                reasoning: reasoning.into(),
                tool_calls: calls.collect(),
                ..Message::text(role, content)
            }
        };
        let mut req = ChatRequest::new(vec![
            turn(Role::User, "one", "", &[]),
            turn(Role::Assistant, "A", "old", &[]),
            turn(Role::User, "two", "", &[]),
            turn(
                Role::Assistant,
                "",
                "why",
                &[r#"{"at":"x","n":3}"#, r#"{"at":"y"}"#],
            ),
            turn(Role::Tool, "t1", "", &[]),
            turn(Role::Tool, "t2", "", &[]),
        ]);
        req.tools = vec![tool.into()];
        let model = serde_json::json!({"format": "mimo_v2"});
        let v2 = Variant::stated(&model, &Value::Null).unwrap();
        let wrote = |req: &ChatRequest| v2.write(req).unwrap().text();
        let described = "<function>\n<name>look</name>\n<description>Looks.</description>\n<parameters>\n<parameter>\n<name>at</name>\n<type>string</type>\n<description>Where</description>\n</parameter>\n<parameter>\n<name>n</name>\n<type>['integer', 'null']</type>\n<enum>[1, 2]</enum>\n</parameter>\n<required>[\"at\"]</required>\n</parameters>\n</function>";
        let turns = "<|im_end|><|im_start|>user\none<|im_end|><|im_start|>assistant\n<think></think>A<|im_end|><|im_start|>user\ntwo<|im_end|><|im_start|>assistant\n<think>why</think><tool_call>\n<function=look>\n<parameter=at>x</parameter>\n<parameter=n>3</parameter>\n</function>\n</tool_call><tool_call>\n<function=look>\n<parameter=at>y</parameter>\n</function>\n</tool_call><|im_end|><|im_start|>tool\n<tool_response>\nt1\n</tool_response>\n<tool_response>\nt2\n</tool_response>\n<|im_end|><|im_start|>assistant\n<think></think>";
        assert_eq!(
            wrote(&req),
            format!(
                "<|im_start|>system\n{V2_SYSTEM}{V2_TOOLS_HEAD}\n{described}{V2_TOOLS_TAIL}{turns}"
            )
        );
        req.tools.clear();
        req.messages.truncate(1);
        req.messages.insert(0, turn(Role::System, "S", "", &[]));
        req.thinking = Thinking::Enabled;
        assert_eq!(
            wrote(&req),
            "<|im_start|>system\nS<|im_end|><|im_start|>user\none<|im_end|><|im_start|>assistant\n"
        );
    }
}
