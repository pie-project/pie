//! Inkling's chat templates as the releases write them: every part of a turn
//! is a message of its own, `<|message_{role}|>{name}<|content_{kind}|>` and
//! its body up to `<|end_message|>`. The tools are one system message, the
//! thinking effort, a number, is another ahead of the first message that is
//! no system message, and the model's turn ends on
//! `<|content_model_end_sampling|>`. The releases are two forms
//! ([`Format`], a route's `args`).

pub mod demux;
pub mod frame;

use crate::args::Args;
use crate::{ChatRequest, Effort, Message, Role, Thinking};
use inferlet::pieces::Pieces;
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

/// What a model's `format` names.
const FORMATS: &[(&str, Format)] = &[("inkling", Format::Inkling), ("inkling2", Format::Inkling2)];

impl Format {
    /// The form the model's `format` names; what this driver does not read is
    /// refused by name.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let args = Args::of("Inkling", model, args)?;
        let format = args.format(FORMATS)?;
        args.finish()?;
        Ok(format)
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
