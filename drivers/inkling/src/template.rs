//! Inkling's chat templates as the releases write them: every part of a turn
//! is a message of its own, `<|message_{role}|>{name}<|content_{kind}|>` and
//! its body up to `<|end_message|>`. The tools are one system message, the
//! thinking effort, a number, is another ahead of the first message that is
//! no system message, and the model's turn ends on
//! `<|content_model_end_sampling|>`. The releases are two forms
//! ([`Format`], a model's `driver_args`).

use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Effort, Message, Role, Thinking};
use serde_json::{Map, Value, json};

pub const MODEL: &str = "<|message_model|>";
const USER: &str = "<|message_user|>";
const SYSTEM: &str = "<|message_system|>";
const TOOL: &str = "<|message_tool|>";
pub const TEXT: &str = "<|content_text|>";
pub const THINKING: &str = "<|content_thinking|>";
pub const CALL: &str = "<|content_invoke_tool_json|>";
pub const END: &str = "<|end_message|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// The literals of the tokens that end the model's turn.
pub const STOPS: [&str; 2] = [END_SAMPLING, "<|endoftext|>"];

/// A release's form of the template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Inkling and Inkling-Small: the prompt ends on the model's
    /// `<|message_model|>`, and a past call's arguments are sorted by key
    /// throughout.
    Inkling,
    /// Inkling 2: the prompt ends with the last message, the model opening
    /// its own, and a past call's arguments are sorted at the top alone.
    Inkling2,
}

impl Format {
    /// The form `driver_args.format` states. It has no default: one
    /// release's template is wrong for another's model. A key this driver
    /// does not read, or a value it cannot, is refused by name.
    pub fn of_args(args: &Value) -> Result<Self, String> {
        let empty = Map::new();
        let args = match args {
            Value::Null => &empty,
            Value::Object(args) => args,
            other => {
                return Err(format!(
                    "the Inkling driver's `driver_args` is a table, not {other}"
                ));
            }
        };
        if let Some(other) = args.keys().find(|key| *key != "format") {
            return Err(format!(
                "the Inkling driver reads `format` from `driver_args`, not `{other}`"
            ));
        }
        match args.get("format") {
            Some(Value::String(s)) if s == "inkling" => Ok(Self::Inkling),
            Some(Value::String(s)) if s == "inkling2" => Ok(Self::Inkling2),
            Some(other) => Err(format!(
                "`driver_args.format` is \"inkling\" or \"inkling2\", not {other}"
            )),
            None => Err(
                "the Inkling driver needs `driver_args.format`: \"inkling\" or \"inkling2\"".into(),
            ),
        }
    }

    /// Whether the prompt ends on the model's `<|message_model|>`.
    pub fn cues(self) -> bool {
        self == Self::Inkling
    }

    /// The conversation and the cue.
    pub fn write(self, req: &ChatRequest) -> Result<Pieces, String> {
        if req.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(
                "the Inkling driver serves the language model, which takes no pictures".into(),
            );
        }
        let mut p = Pieces::new();
        if !req.tools.is_empty() {
            p.control(SYSTEM)
                .control("tool_declare<|content_xml|>")
                .data(&declared(&req.tools))
                .control(END)
                .close();
        }
        let mut stated = false;
        for m in &req.messages {
            if !stated && m.role != Role::System {
                effort(&mut p, req);
                stated = true;
            }
            match m.role {
                Role::System => message(&mut p, SYSTEM, "", TEXT, &m.content),
                Role::User => message(&mut p, USER, "", TEXT, &m.content),
                Role::Tool => {
                    let name = m.tool_name.as_deref().unwrap_or_default();
                    message(&mut p, TOOL, name, TEXT, &m.content);
                }
                Role::Assistant => self.assistant(&mut p, m)?,
            }
        }
        if !stated {
            effort(&mut p, req);
        }
        if self.cues() {
            p.control(MODEL);
        }
        Ok(p)
    }

    /// An assistant turn: its reasoning, text and calls, each a message. A
    /// turn of reasoning or calls alone has no text message (the request
    /// does not tell a null text from an empty one).
    fn assistant(self, p: &mut Pieces, m: &Message) -> Result<(), String> {
        if !m.reasoning.is_empty() {
            message(p, MODEL, "", THINKING, &m.reasoning);
        }
        if !m.content.is_empty() || (m.reasoning.is_empty() && m.tool_calls.is_empty()) {
            message(p, MODEL, "", TEXT, &m.content);
        }
        for call in &m.tool_calls {
            let mut arguments = arguments(&call.name, &call.arguments)?;
            match self {
                Self::Inkling => arguments = sorted(arguments),
                Self::Inkling2 => {
                    if let Value::Object(map) = &mut arguments {
                        map.sort_keys();
                    }
                }
            }
            let name = Value::String(call.name.clone());
            let body = format!("{{\"name\":{name},\"args\":{arguments}}}");
            message(p, MODEL, &call.name, CALL, &body);
        }
        p.control(END_SAMPLING).close();
        Ok(())
    }
}

fn message(p: &mut Pieces, role: &str, name: &str, kind: &str, body: &str) {
    p.control(role)
        .data(name)
        .control(kind)
        .data(body)
        .control(END)
        .close();
}

/// The effort as the number the release's name for it stands for: 0.9 where
/// the request states none.
fn effort(p: &mut Pieces, req: &ChatRequest) {
    let level = match (req.thinking, req.effort) {
        (Thinking::Disabled, _) => "0",
        (_, Some(Effort::Low)) => "0.2",
        (_, Some(Effort::Medium)) => "0.7",
        (_, Some(Effort::High) | None) => "0.9",
        (_, Some(Effort::Xhigh)) => "0.99",
    };
    p.control(SYSTEM)
        .control(TEXT)
        .control("Thinking effort level: ")
        .control(level)
        .control(END)
        .close();
}

/// The tools as the template declares them: each one's description, name and
/// parameters, all keys sorted.
fn declared(tools: &[String]) -> String {
    let specs = tools
        .iter()
        .map(|tool| {
            let Ok(tool) = serde_json::from_str::<Value>(tool) else {
                return Value::String(tool.clone());
            };
            let function = tool.get("function").unwrap_or(&tool);
            let or = |value: &Value, default: Value| {
                let empty = match value {
                    Value::Null => true,
                    Value::String(s) => s.is_empty(),
                    Value::Object(map) => map.is_empty(),
                    _ => false,
                };
                if empty { default } else { value.clone() }
            };
            sorted(json!({
                "description": or(&function["description"], json!("")),
                "name": function["name"],
                "parameters": or(&function["parameters"], json!({})),
                "type": or(&tool["type"], json!("function")),
            }))
        })
        .collect();
    Value::Array(specs).to_string()
}

/// `value` with every object's keys in order.
fn sorted(mut value: Value) -> Value {
    value.sort_all_objects();
    value
}

/// A past call's arguments.
fn arguments(name: &str, arguments: &str) -> Result<Value, String> {
    if arguments.trim().is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_str(arguments) {
        Ok(Value::Object(map)) => Ok(Value::Object(map)),
        _ => Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        )),
    }
}

/// A call's name and arguments from the body of its message: `args` as the
/// template writes them, or `arguments` where the model names them so; a
/// call that gives neither takes none.
pub fn parse_call(body: &str) -> Option<(String, String)> {
    let call: Value = serde_json::from_str(body).ok()?;
    let name = call["name"].as_str()?.to_string();
    let arguments = match call.get("args").or_else(|| call.get("arguments")) {
        Some(arguments) => arguments.as_object().cloned()?,
        None => Map::new(),
    };
    Some((name, Value::Object(arguments).to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_format_is_read_from_driver_args_and_refused_by_name() {
        let of = |args: Value| Format::of_args(&args);
        assert_eq!(of(json!({"format": "inkling2"})), Ok(Format::Inkling2));
        for none in [json!({}), Value::Null] {
            assert!(of(none).unwrap_err().contains("needs `driver_args.format`"));
        }
        assert!(
            of(json!({"format": "ink"}))
                .unwrap_err()
                .contains("\"ink\"")
        );
        assert!(of(json!({"format": 2})).unwrap_err().contains("not 2"));
        assert!(
            of(json!({"format": "inkling", "think": 1}))
                .unwrap_err()
                .contains("`think`")
        );
        assert!(of(json!([1])).unwrap_err().contains("table"));
    }

    #[test]
    fn what_the_model_takes_no_part_of_is_refused() {
        let mut m = Message::text(Role::User, "what?");
        m.images = vec![vec![0]];
        let refused = Format::Inkling.write(&ChatRequest::new(vec![m]));
        assert!(refused.unwrap_err().contains("pictures"));
        assert!(arguments("f", "[1]").unwrap_err().contains("`f`"));
        assert!(arguments("f", "{oops").is_err());
        assert_eq!(arguments("f", "").unwrap(), json!({}));
    }

    #[test]
    fn a_call_reads_back_as_it_was_written() {
        assert_eq!(
            parse_call(r#"{"name":"f","args":{"b":"</x>","a":[1]}}"#),
            Some(("f".into(), r#"{"b":"</x>","a":[1]}"#.into()))
        );
        // As main's `chat-template` Inkling decoder reads one too.
        assert_eq!(
            parse_call(r#"{"name":"f","arguments":{"a":1}}"#),
            Some(("f".into(), r#"{"a":1}"#.into()))
        );
        assert_eq!(
            parse_call(r#"{"name":"f"}"#),
            Some(("f".into(), "{}".into()))
        );
        for none in [
            "",
            "{}",
            r#"{"name":"f","args":[]}"#,
            r#"{"name":"f","arguments":"{}"}"#,
            r#"{"name":"f","args":{"#,
        ] {
            assert_eq!(parse_call(none), None, "{none}");
        }
    }

    /// Main's `chat-template` Inkling 2 (`inkling::tests`, `Inkling::open`
    /// and `assistant_calls`) and this driver write the same text: the tools
    /// declared ahead of everything, their specs one JSON list with its keys
    /// sorted, and a call as a model message of its own, named, then the
    /// end of sampling.
    #[test]
    fn tools_and_a_call_are_the_text_the_chat_template_crate_writes() {
        let tool = r#"{"type":"function","function":{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}"#;
        assert_eq!(
            declared(&[tool.to_string()]),
            r#"[{"description":"Read a file.","name":"read","parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}]"#
        );

        let mut called = Message::new(Role::Assistant);
        called.content = "On it.".into();
        called.tool_calls = vec![inferlet_wire::ToolCall {
            id: "call_0".into(),
            name: "read".into(),
            arguments: r#"{"path":"a.rs","all":true}"#.into(),
        }];
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "q"), called]);
        req.tools = vec![tool.to_string()];
        let text = Format::Inkling2.write(&req).unwrap().text();
        let declare = format!(
            "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
            declared(&req.tools)
        );
        assert!(text.starts_with(&declare), "{text}");
        assert!(
            text.ends_with(
                "<|message_model|><|content_text|>On it.<|end_message|>\
                 <|message_model|>read<|content_invoke_tool_json|>\
                 {\"name\":\"read\",\"args\":{\"all\":true,\"path\":\"a.rs\"}}<|end_message|>\
                 <|content_model_end_sampling|>"
            ),
            "{text}"
        );
        // The call written reads back as it was made.
        let body = r#"{"name":"read","args":{"all":true,"path":"a.rs"}}"#;
        assert_eq!(
            parse_call(body),
            Some(("read".into(), r#"{"all":true,"path":"a.rs"}"#.into()))
        );
    }
}
