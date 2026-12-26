//! Muse Glimmer's chat templates: a system message that states the
//! model, the day, the request's instructions, its tools, the reasoning
//! strength and the recipients a message may go to; then the turns, each
//! `<|start|>` who `<|message|>` text and `<|eot|>`, or `<|eom|>` where the
//! same speaker goes on. An assistant's message names its recipient
//! (`to=self` its reasoning, `to=user` its answer, `to=` a tool its call).
//! The 1.5 template escapes request text; the 30B template writes it as-is.
//! In both, the request's text is data, so it spells no special token.

pub mod demux;

use crate::tools::xml::{Shape, tojson};
use crate::vision::{Frame, Vision};
use crate::{ChatRequest, Effort, Message, Part, ResponseFormat, Role};
use inferlet::date::ymd;
use inferlet::media::Filter;
use inferlet::pieces::{Pieces, Span};
use serde_json::{Map, Value};
use std::borrow::Cow;

/// The tokens that end a turn (the release's `generation_config.json`):
/// `<|eom|>` ends a message and the turn goes on.
pub const STOPS: [&str; 2] = ["<|eot|>", "<|end_of_text|>"];

pub const BOS: &str = "<|begin_of_text|>";

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOT: &str = "<|eot|>";
const EOM: &str = "<|eom|>";

/// How a call is spelled in a message to its tool.
pub const SHAPE: Shape = Shape {
    call: "<atem:invoke name=\"",
    call_end: "</atem:invoke>",
    argument: "<atem:parameter name=\"",
    argument_end: "</atem:parameter>",
    lines: false,
};

const MODEL: &str =
    "You are an open source large language model trained by Meta Superintelligence Labs";
const CUTOFF: &str = "2026-02-28";

const TOOLS_HEAD: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n";

const TOOLS_TAIL: &str = "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>\n\n\
to=example_tool_name_2.example_function_name_2\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>\n\n\
Tool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

const TOOLS_TAIL_30B: &str = "\n\nHere's an example of how to call a function in the tool set:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n\
to=example_tool_name.example_function_name\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>";

const DEFERRED_FUNCTION: &str = "[deferred: use tool_search to load full schema]";
const DEFERRED_NAMESPACE: &str = "[deferred: use tool_search to discover functions]";
const EMPTY_PARAMETERS: &str =
    r#"{"type": "object", "properties": {}, "additionalProperties": false}"#;

/// The release, as the model's meta names its prompt format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Variant {
    #[default]
    Glimmer15,
    Glimmer30b,
}

impl Variant {
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        read_args(args)?;
        let args = crate::args::Args::of("muse", model, args)?;
        Ok(args
            .stated_format(&[("muse", Self::Glimmer15), ("glimmer30b", Self::Glimmer30b)])?
            .unwrap_or_default())
    }

    pub fn write(
        self,
        req: &ChatRequest,
        time: u64,
        spans: &[Vec<Span>],
    ) -> Result<Pieces, String> {
        let strength = strength(req)?;
        let mut p = Pieces::new();
        p.control(BOS);
        let tools_30b = (self == Self::Glimmer30b)
            .then(|| flat_tools(&req.tools))
            .transpose()?;
        let first = if let Some(tools) = &tools_30b {
            if !req.messages.iter().any(|m| m.role == Role::System) {
                system_30b(&mut p, req, time, tools, None)?;
                p.close();
            }
            0
        } else {
            system_15(&mut p, req, time, strength)?
        };
        turns(&mut p, req, time, spans, first, tools_30b.as_ref(), self)?;
        Ok(p)
    }

    fn escaped<'a>(self, text: &'a str, escape: fn(&str) -> String) -> Cow<'a, str> {
        match self {
            Self::Glimmer15 => Cow::Owned(escape(text)),
            Self::Glimmer30b => Cow::Borrowed(text),
        }
    }
}

/// Muse's driver reads no route arguments.
pub fn read_args(args: &Value) -> Result<(), String> {
    match args {
        Value::Null => Ok(()),
        Value::Object(args) => match args.keys().next() {
            None => Ok(()),
            Some(key) => Err(format!("the muse driver reads no `args.{key}`")),
        },
        other => Err(format!("the muse driver's `args` is a table, not {other}")),
    }
}

/// How the release reads a still: 14-pixel patches in 2 x 2 blocks, the
/// grid of blocks nearest its aspect within 4096 of them, resampled by
/// Lanczos.
#[must_use]
pub fn vision() -> Vision {
    Vision {
        frame: Frame::Nearest {
            factor: 28,
            max_blocks: 4096,
        },
        filter: Filter::Lanczos,
        prefix: "<|image_start|>",
        pad: "<|patch|>",
        suffix: "<|image_end|>",
        tiles: None,
        crops: None,
    }
}

/// The reasoning strength the 1.5 template states for the request's effort,
/// `xhigh`'s where it states none.
fn strength(req: &ChatRequest) -> Result<u32, String> {
    if req.effort_none {
        return Err("this model reasons at a `low`, `medium`, `high` or `xhigh` effort".into());
    }
    Ok(match req.effort {
        Some(Effort::Low) => 8,
        Some(Effort::Medium) => 32,
        Some(Effort::High) => 256,
        None | Some(Effort::Xhigh) => 512,
    })
}

/// Request text as the template writes it: `<|` and the bare media
/// placeholders broken, so that it spells no token of the template's.
fn esc(text: &str) -> String {
    text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// [`esc`], on one line.
fn esc_header(text: &str) -> String {
    esc(text).replace(['\r', '\n'], " ")
}

/// [`esc_header`], as an attribute's value.
fn esc_attr(text: &str) -> String {
    esc_header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The conversation and the cue, dated by `time` (Unix seconds), each
/// message's pictures the spans `spans` holds for it.
pub fn write(req: &ChatRequest, time: u64, spans: &[Vec<Span>]) -> Result<Pieces, String> {
    Variant::default().write(req, time, spans)
}

fn system_15(p: &mut Pieces, req: &ChatRequest, time: u64, strength: u32) -> Result<usize, String> {
    let (instructions, first) = match req.messages.first() {
        Some(m) if m.role == Role::System => (instructions(&esc(&m.content)), 1),
        _ => (String::new(), 0),
    };
    let (year, month, day) = ymd(time);
    p.control(START).control("system").control(MESSAGE);
    p.control(&format!(
        "{MODEL}\n\nKnowledge cutoff: {CUTOFF}.\n\nCurrent date: {year:04}-{month:02}-{day:02}."
    ));
    if !instructions.is_empty() {
        p.control("\n\n").data(&instructions);
    }
    let tools = tools(&req.tools)?;
    if !tools.is_empty() {
        p.control("\n\n").control(TOOLS_HEAD);
        p.data(&tools.definitions).control(TOOLS_TAIL);
    }
    if let ResponseFormat::JsonSchema(schema) = &req.response_format
        && let Ok(schema @ Value::Object(_)) = serde_json::from_str::<Value>(schema)
    {
        p.control("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
        p.data(&esc(&tojson(&schema)));
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        p.control(&format!("\n\nReasoning strength: {strength}."));
    }
    p.control("\n\n").control(&recipients(&tools.recipients));
    p.control(EOT).close();
    Ok(first)
}

fn system_30b(
    p: &mut Pieces,
    req: &ChatRequest,
    time: u64,
    tools: &Tools,
    message: Option<&Message>,
) -> Result<(), String> {
    p.control(START).control("system").control(MESSAGE);
    let has_strength = if let Some(m) = message {
        let text = instructions(&m.content);
        p.data(&text);
        text.to_lowercase().contains("reasoning strength")
    } else {
        let (year, month, day) = ymd(time);
        p.control(&format!("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: {year:04}-{month:02}-{day:02}."));
        false
    };
    if !has_strength {
        let strength = match req.effort {
            Some(Effort::Low) => "low",
            Some(Effort::Medium) => "medium",
            None | Some(Effort::High) => "high",
            Some(Effort::Xhigh) => "xhigh",
        };
        p.control(&format!("\n\nReasoning strength: {strength}."));
    }
    if let ResponseFormat::JsonSchema(schema) = &req.response_format {
        let schema: Value =
            serde_json::from_str(schema).map_err(|why| format!("a response schema: {why}"))?;
        p.control("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
        p.data(&tojson(&schema));
    }
    if !tools.is_empty() {
        p.control("\n\n").control(TOOLS_HEAD);
        p.data(&tools.definitions).control(TOOLS_TAIL_30B);
    }
    p.control("\n\n# Valid recipients: \"self\"");
    for name in &tools.recipients {
        p.control(", \"").data(name).control("\"");
    }
    p.control(", \"user\".").control(EOT);
    Ok(())
}

fn turns(
    p: &mut Pieces,
    req: &ChatRequest,
    time: u64,
    spans: &[Vec<Span>],
    first: usize,
    tools_30b: Option<&Tools>,
    variant: Variant,
) -> Result<(), String> {
    let turns = &req.messages[first..];
    for (at, m) in turns.iter().enumerate() {
        let index = first + at;
        let continues = turns.get(at + 1).is_some_and(|next| next.role == m.role);
        match m.role {
            Role::System => {
                if let Some(tools) = tools_30b {
                    system_30b(p, req, time, tools, Some(m))?;
                } else {
                    p.control(START).control("system").control(MESSAGE);
                    content(p, m, spans.get(index), variant);
                    p.control(EOT);
                }
            }
            Role::User => {
                p.control(START).control("user").control(MESSAGE);
                content(p, m, spans.get(index), variant);
                p.control(EOT);
            }
            Role::Tool => {
                let name = tool_name(&req.messages, m)?;
                p.control(START)
                    .control("tool ")
                    .data(&variant.escaped(&name, esc_header));
                p.control(MESSAGE).control("<tool_output name=\"");
                p.data(&variant.escaped(&name, esc_attr)).control("\">\n");
                content(p, m, spans.get(index), variant);
                p.control("\n</tool_output>").control(EOT);
            }
            Role::Assistant => assistant(p, m, continues, variant)?,
        }
        p.close();
    }
    p.control(START).control("assistant");
    Ok(())
}

/// A system message's reasoning effort spelled as the strength the model knows.
fn instructions(text: &str) -> String {
    text.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

/// A message's parts in order, its text escaped and each picture its span.
fn content(p: &mut Pieces, m: &Message, spans: Option<&Vec<Span>>, variant: Variant) {
    for part in &m.parts {
        match part {
            Part::Text(text) => {
                p.data(&variant.escaped(text, esc));
            }
            Part::Image(i) => {
                let span = spans.and_then(|s| s.get(*i)).cloned().unwrap_or_default();
                p.span(span);
            }
            Part::Audio(_) => {}
        }
    }
}

/// An assistant's turn: its reasoning to itself, then its calls (any text
/// ahead of them as commentary) or its answer to the user.
fn assistant(p: &mut Pieces, m: &Message, continues: bool, variant: Variant) -> Result<(), String> {
    let header = |p: &mut Pieces, to: &str| {
        p.control(START)
            .control("assistant to=")
            .control(to)
            .control(MESSAGE);
    };
    if !m.reasoning.is_empty() {
        header(p, "self");
        p.data(&variant.escaped(&m.reasoning, esc)).control(EOM);
    }
    let body = variant.escaped(&m.content, esc);
    if !m.tool_calls.is_empty() {
        if variant == Variant::Glimmer15 && !body.is_empty() {
            header(p, "commentary");
            p.data(&body).control(EOM);
        }
        let last = m.tool_calls.len() - 1;
        for (at, call) in m.tool_calls.iter().enumerate() {
            p.control(START)
                .control("assistant to=")
                .data(&variant.escaped(&call.name, esc_header));
            p.control(MESSAGE);
            atem(p, &call.name, &call.arguments, variant)?;
            p.control(if at == last && !continues { EOT } else { EOM });
        }
    } else if variant == Variant::Glimmer30b || !body.is_empty() || m.reasoning.is_empty() {
        header(p, "user");
        p.data(&body).control(EOT);
    }
    Ok(())
}

/// A past call as the model writes one.
fn atem(p: &mut Pieces, name: &str, arguments: &str, variant: Variant) -> Result<(), String> {
    let arguments = crate::tools::xml::arguments(name, arguments)?;
    p.control("<atem:function_calls>\n<atem:invoke name=\"");
    p.data(&variant.escaped(name, esc_attr)).control("\">\n");
    for (key, value) in &arguments {
        p.control("<atem:parameter name=\"")
            .data(&variant.escaped(key, esc_attr))
            .control("\">");
        match value {
            Value::Bool(true) => p.control("true"),
            Value::Bool(false) => p.control("false"),
            Value::Null => p.control("null"),
            Value::String(text) => p.data(&variant.escaped(text, esc)),
            Value::Number(n) => p.data(&n.to_string()),
            other => p.data(&variant.escaped(&tojson(other), esc)),
        };
        p.control("</atem:parameter>\n");
    }
    p.control("</atem:invoke>\n</atem:function_calls>");
    Ok(())
}

/// The name a tool's result is written under: its own, else that of the
/// call its id answers, else the id itself.
fn tool_name(messages: &[Message], result: &Message) -> Result<String, String> {
    if let Some(name) = result.tool_name.as_ref().filter(|n| !n.is_empty()) {
        return Ok(name.clone());
    }
    let id = result.tool_call_id.clone().unwrap_or_default();
    let called = messages
        .iter()
        .rev()
        .flat_map(|m| m.tool_calls.iter().rev())
        .find(|call| !id.is_empty() && call.id == id)
        .map(|call| call.name.clone());
    match called.unwrap_or(id) {
        name if name.is_empty() => Err("a tool's result has no name and answers no call".into()),
        name => Ok(name),
    }
}

/// The tools as the system message lists them.
#[derive(Default)]
struct Tools {
    /// Each one's JSON line, after the metadata of its namespace.
    definitions: String,
    /// The recipients they add: each namespace's, and the first plain
    /// function as the example of one.
    recipients: Vec<String>,
}

impl Tools {
    fn is_empty(&self) -> bool {
        self.definitions.is_empty()
    }
}

/// The 30B release groups flat functions by the first segment of their names.
fn flat_tools(tools: &[String]) -> Result<Tools, String> {
    if tools.is_empty() {
        return Ok(Tools::default());
    }
    let mut meta = String::new();
    let mut functions = String::new();
    let mut recipients = Vec::new();
    for tool in tools {
        let tool: Value = serde_json::from_str(tool).map_err(|why| format!("a tool: {why}"))?;
        if tool["type"] == "namespace" {
            return Err("this model's template reads flat functions, not namespace tools".into());
        }
        let function = tool.get("function").unwrap_or(&tool);
        let name = function["name"].as_str().ok_or("a tool needs a name")?;
        let description = function.get("description").map(tojson);
        let parameters = function.get("parameters").map(tojson);
        let namespace = name.split('.').next().unwrap_or(name);
        let recipient = format!("{namespace}.*");
        if !recipients.contains(&recipient) {
            meta += &format!(
                "\n{{\"name\": {}, \"description\": \"\"}}",
                tojson(&Value::String(namespace.into()))
            );
            recipients.push(recipient);
        }
        functions += &format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            tojson(&function["name"]),
            description.as_deref().unwrap_or("\"\""),
            parameters.as_deref().unwrap_or(EMPTY_PARAMETERS)
        );
    }
    Ok(Tools {
        definitions: format!("// Tool metadata{meta}\n// Function schemas{functions}"),
        recipients,
    })
}

/// What Jinja takes for true.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The text of `value` where it is true, else none.
fn text_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        v if truthy(v) => tojson(v),
        _ => String::new(),
    }
}

/// One function's line: whole, or where it is deferred its name and what
/// says so.
fn function_line(name: &str, function: &Value, deferred: bool) -> String {
    let description = text_of(&function["description"]);
    let name = esc(&tojson(&Value::String(name.into())));
    if deferred {
        let description = format!("{description} {DEFERRED_FUNCTION}");
        let description = esc(&tojson(&Value::String(description)));
        return format!(
            "\n{{\"name\": {name}, \"description\": {description}, \"defer_loading\": true}}"
        );
    }
    let description = esc(&tojson(&Value::String(description)));
    let parameters = match &function["parameters"] {
        p if !truthy(p) => EMPTY_PARAMETERS.to_string(),
        p @ Value::Object(of) if !of.contains_key("additionalProperties") => {
            let written = tojson(p);
            format!(
                "{}, \"additionalProperties\": false}}",
                &written[..written.len() - 1]
            )
        }
        p => tojson(p),
    };
    format!(
        "\n{{\"name\": {name}, \"description\": {description}, \"parameters\": {}}}",
        esc(&parameters)
    )
}

fn deferred(function: &Value) -> bool {
    truthy(&function["defer_loading"])
}

/// The request's tools, plain functions and namespaces of them, as the
/// template lists them.
fn tools(tools: &[String]) -> Result<Tools, String> {
    let mut meta = String::new();
    let mut functions = String::new();
    let mut recipients = Vec::new();
    let mut loose = false;
    for tool in tools {
        let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
        if tool["type"] == "namespace" {
            let name = tool["name"].as_str().unwrap_or_default();
            let hidden = deferred(&tool);
            let members: &[Value] = tool["tools"].as_array().map_or(&[], Vec::as_slice);
            let of = |m: &Value| m.get("function").unwrap_or(m).clone();
            let any_unset = members
                .iter()
                .any(|m| of(m)["defer_loading"] != Value::Bool(false));
            let any_eager = members
                .iter()
                .any(|m| of(m)["defer_loading"] == Value::Bool(false));
            let mut description = text_of(&tool["description"]);
            if hidden {
                description = if description.is_empty() {
                    DEFERRED_NAMESPACE.to_string()
                } else {
                    format!("{description} {DEFERRED_NAMESPACE}")
                };
            }
            meta += &format!(
                "\n{{\"name\": {}, \"description\": {}{}",
                esc(&tojson(&Value::String(name.into()))),
                esc(&tojson(&Value::String(description))),
                if hidden {
                    ", \"has_deferred_functions\": true}"
                } else {
                    "}"
                }
            );
            for member in members {
                let function = of(member);
                let eager =
                    any_unset && any_eager && function["defer_loading"] == Value::Bool(false);
                if !hidden || eager {
                    let full = format!("{name}.{}", function["name"].as_str().unwrap_or_default());
                    let held = if hidden { !eager } else { deferred(&function) };
                    functions += &function_line(&full, &function, held);
                }
            }
            recipients.push(format!("{name}.*"));
        } else {
            let function = tool.get("function").unwrap_or(&tool);
            let name = function["name"].as_str().unwrap_or_default();
            if !loose {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                recipients.push(format!("[func_name] (e.g., {name})"));
                loose = true;
            }
            functions += &function_line(name, function, deferred(function));
        }
    }
    if tools.is_empty() {
        return Ok(Tools::default());
    }
    Ok(Tools {
        definitions: format!("// Tool metadata{meta}\n// Function schemas{functions}"),
        recipients,
    })
}

/// Whom a message may go to.
fn recipients(tools: &[String]) -> String {
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue \
         working, including messages sent to the user before or between tool calls.\n",
    );
    let mut all = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if !tools.is_empty() {
        let mut names: Vec<&String> = tools.iter().collect();
        names.sort();
        names.dedup();
        all.extend(names.iter().map(|name| format!("\"{}\"", esc_header(name))));
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    all.push("\"user\"".into());
    out += "- \"user\": messages that end the assistant turn, such as a completed response or \
            clarification question that waits for the user's reply; do not use for pre-tool \
            updates or partial responses.\n";
    out += &format!("\n# Valid recipients: {}.", all.join(", "));
    out
}

/// The calls a message to a tool makes, each argument JSON where it reads
/// as JSON, else its text.
pub fn calls(text: &str) -> Option<Vec<(String, String)>> {
    let calls = crate::tools::xml::read(text, &SHAPE)?;
    Some(
        calls
            .into_iter()
            .map(|(name, arguments)| {
                let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(&arguments) else {
                    return (name, arguments);
                };
                let arguments: Map<String, Value> = arguments
                    .into_iter()
                    .map(|(key, value)| match value {
                        Value::String(text) => (
                            key,
                            serde_json::from_str(&text).unwrap_or(Value::String(text)),
                        ),
                        other => (key, other),
                    })
                    .collect();
                (name, Value::Object(arguments).to_string())
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests;
