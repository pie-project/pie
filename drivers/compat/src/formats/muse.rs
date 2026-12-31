//! Muse's chat templates: Glimmer's first release's ([`first`]), and Glimmer
//! 1.5's and Spark Open's ([`Release`]): one system message that states the model, the day, the request's instructions, its tools, the reasoning
//! strength and the recipients a message may go to; then the turns, each
//! `<|start|>` who `<|message|>` text and `<|eot|>`, or `<|eom|>` where the
//! same speaker goes on. An assistant's message names its recipient
//! (`to=self` its reasoning, `to=user` its answer, `to=` a tool its call).
//! Text the request gives is escaped as the template escapes it, so it spells
//! no special token.

pub mod demux;
pub mod first;

use crate::args::Args;
use crate::tools::xml::{Shape, tojson};
use crate::{ChatRequest, Effort, Message, Part, ResponseFormat, Role};
use inferlet::date::ymd;
use inferlet::pieces::{Pieces, Span};
use serde_json::{Map, Value};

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

/// What the template of a release writes its own way.
struct Release {
    model: &'static str,
    cutoff: &'static str,
    /// It bids a call "as part of your reply to the user", states no
    /// constraints on calls after their examples, names the recipients in the
    /// tools' order, breaks `<audio>` in a request's text, and states a
    /// schema as it came.
    spark: bool,
}

const GLIMMER15: Release = Release {
    model: "You are an open source large language model trained by Meta Superintelligence Labs",
    cutoff: "2026-02-28",
    spark: false,
};

/// Spark Open's, as Meta's prompting guide and the release's model page have it.
const SPARK: Release = Release {
    model: "You are a helpful AI assistant.",
    cutoff: "2026-01-04",
    spark: true,
};

const TOOLS_HEAD: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following";

const TOOLS_FORM: &str = ":\n\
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
</atem:invoke>\n</atem:function_calls>";

const CONSTRAINTS: &str = "\n\nTool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

const DEFERRED_FUNCTION: &str = "[deferred: use tool_search to load full schema]";
const DEFERRED_NAMESPACE: &str = "[deferred: use tool_search to discover functions]";

/// The spans of what a conversation's messages carry beside their text: each
/// message's pictures, and its clips.
#[derive(Clone, Debug, Default)]
pub struct Media {
    pub pictures: Vec<Vec<Span>>,
    pub clips: Vec<Vec<Span>>,
}

impl Media {
    /// The span of the message `at`'s `part`; none of a text.
    fn span(&self, at: usize, part: &Part) -> Option<Span> {
        let (spans, i) = match part {
            Part::Text(_) => return None,
            Part::Image(i) => (&self.pictures, i),
            Part::Audio(i) => (&self.clips, i),
            Part::Video(_) | Part::Said(..) => return None,
        };
        spans.get(at)?.get(*i).cloned()
    }
}

/// Writes a conversation as a release's template does.
pub type Write = fn(&ChatRequest, u64, &Media) -> Result<Pieces, String>;

/// What a model's `format` names.
#[derive(Clone, Copy)]
pub struct Format {
    pub write: Write,
    /// Spark's: its messages are routed as [`demux::Demux::spark`] says.
    pub spark: bool,
}

const FORMATS: &[(&str, Format)] = &[
    (
        "glimmer",
        Format {
            write: first::write,
            spark: false,
        },
    ),
    (
        "glimmer15",
        Format {
            write,
            spark: false,
        },
    ),
    (
        "spark",
        Format {
            write: write_spark,
            spark: true,
        },
    ),
];

/// The template the model's meta states; `args` states nothing over it.
pub fn stated(model: &Value, args: &Value) -> Result<Format, String> {
    let args = Args::of("muse", model, args)?;
    let format = args.format(FORMATS)?;
    args.finish()?;
    Ok(format)
}

/// The reasoning strength the template states for the request's effort,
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

impl Release {
    /// Request text as the template writes it: `<|` and the bare media
    /// placeholders broken, so that it spells no token of the template's.
    fn esc(&self, text: &str) -> String {
        let text = (text.replace("<|", "< |"))
            .replace("<image>", "< image>")
            .replace("<video>", "< video>");
        if self.spark {
            return text.replace("<audio>", "< audio>");
        }
        text
    }

    /// [`Self::esc`], on one line.
    fn esc_header(&self, text: &str) -> String {
        self.esc(text).replace(['\r', '\n'], " ")
    }

    /// [`Self::esc_header`], as an attribute's value.
    fn esc_attr(&self, text: &str) -> String {
        self.esc_header(text)
            .replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('\'', "&#39;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }
}

/// The conversation and the cue, dated by `time` (Unix seconds), each
/// message's pictures and clips the spans `media` holds for it.
pub fn write(req: &ChatRequest, time: u64, media: &Media) -> Result<Pieces, String> {
    write_as(&GLIMMER15, req, time, media)
}

/// [`write`], as Spark Open's template has it.
pub fn write_spark(req: &ChatRequest, time: u64, media: &Media) -> Result<Pieces, String> {
    write_as(&SPARK, req, time, media)
}

fn write_as(r: &Release, req: &ChatRequest, time: u64, media: &Media) -> Result<Pieces, String> {
    let strength = strength(req)?;
    let mut p = Pieces::new();
    p.control(BOS);

    let (instructions, first) = match req.messages.first() {
        Some(m) if m.role == Role::System => (instructions(r.esc(&m.content)), 1),
        _ => (String::new(), 0),
    };
    let (year, month, day) = ymd(time);
    p.control(START).control("system").control(MESSAGE);
    p.control(&format!(
        "{}\n\nKnowledge cutoff: {}.\n\nCurrent date: {year:04}-{month:02}-{day:02}.",
        r.model, r.cutoff
    ));
    if !instructions.is_empty() {
        p.control("\n\n").data(&instructions);
    }
    let tools = tools(r, &req.tools)?;
    if !tools.is_empty() {
        p.control("\n\n").control(TOOLS_HEAD);
        if r.spark {
            p.control(" as part of your reply to the user");
        }
        p.control(TOOLS_FORM);
        p.data(&tools.definitions).control(TOOLS_TAIL);
        if !r.spark {
            p.control(CONSTRAINTS);
        }
    }
    if let ResponseFormat::JsonSchema(schema) = &req.response_format
        && let Ok(schema @ Value::Object(_)) = serde_json::from_str::<Value>(schema)
    {
        p.control("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
        let schema = tojson(&schema);
        p.data(&if r.spark { schema } else { r.esc(&schema) });
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        p.control(&format!("\n\nReasoning strength: {strength}."));
    }
    p.control("\n\n").control(&recipients(r, &tools.recipients));
    p.control(EOT).close();

    let turns = &req.messages[first..];
    for (at, m) in turns.iter().enumerate() {
        let index = first + at;
        let continues = turns.get(at + 1).is_some_and(|next| next.role == m.role);
        match m.role {
            Role::System => {
                p.control(START).control("system").control(MESSAGE);
                content(r, &mut p, m, media, index);
                p.control(EOT);
            }
            Role::User => {
                p.control(START).control("user").control(MESSAGE);
                content(r, &mut p, m, media, index);
                p.control(EOT);
            }
            Role::Tool => {
                let name = tool_name(&req.messages, m)?;
                p.control(START).control("tool ").data(&r.esc_header(&name));
                p.control(MESSAGE).control("<tool_output name=\"");
                p.data(&r.esc_attr(&name)).control("\">\n");
                content(r, &mut p, m, media, index);
                p.control("\n</tool_output>").control(EOT);
            }
            Role::Assistant => assistant(r, &mut p, m, continues)?,
        }
        p.close();
    }
    p.control(START).control("assistant");
    Ok(p)
}

/// A leading system message's text as the template states it, `escaped`: its
/// reasoning effort spelled as the strength the model knows.
fn instructions(escaped: String) -> String {
    escaped
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

/// The parts of the message `at` in order, its text escaped and each picture
/// and clip its span.
fn content(r: &Release, p: &mut Pieces, m: &Message, media: &Media, at: usize) {
    for part in &m.parts {
        match part {
            Part::Text(text) => {
                p.data(&r.esc(text));
            }
            Part::Said(mark, text) => {
                p.push(*mark, text);
            }
            part => {
                p.span(media.span(at, part).unwrap_or_default());
            }
        }
    }
}

/// An assistant's turn: its reasoning to itself, then its calls (any text
/// ahead of them as commentary) or its answer to the user.
fn assistant(r: &Release, p: &mut Pieces, m: &Message, continues: bool) -> Result<(), String> {
    let header = |p: &mut Pieces, to: &str| {
        p.control(START)
            .control("assistant to=")
            .control(to)
            .control(MESSAGE);
    };
    if !m.reasoning.is_empty() {
        header(p, "self");
        p.data(&r.esc(&m.reasoning)).control(EOM);
    }
    let body = r.esc(&m.content);
    if !m.tool_calls.is_empty() {
        if !body.is_empty() {
            header(p, "commentary");
            p.data(&body).control(EOM);
        }
        let last = m.tool_calls.len() - 1;
        for (at, call) in m.tool_calls.iter().enumerate() {
            p.control(START)
                .control("assistant to=")
                .data(&r.esc_header(&call.name));
            p.control(MESSAGE);
            atem(r, p, &call.name, &call.arguments)?;
            p.control(if at == last && !continues { EOT } else { EOM });
        }
    } else if !body.is_empty() || m.reasoning.is_empty() {
        header(p, "user");
        p.data(&body).control(EOT);
    }
    Ok(())
}

/// A past call as the model writes one.
fn atem(r: &Release, p: &mut Pieces, name: &str, arguments: &str) -> Result<(), String> {
    let arguments = crate::tools::xml::arguments(name, arguments)?;
    p.control("<atem:function_calls>\n<atem:invoke name=\"");
    p.data(&r.esc_attr(name)).control("\">\n");
    for (key, value) in &arguments {
        p.control("<atem:parameter name=\"")
            .data(&r.esc_attr(key))
            .control("\">");
        match value {
            Value::Bool(true) => p.control("true"),
            Value::Bool(false) => p.control("false"),
            Value::Null => p.control("null"),
            Value::String(text) => p.data(&r.esc(text)),
            Value::Number(n) => p.data(&n.to_string()),
            other => p.data(&r.esc(&tojson(other))),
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
fn function_line(r: &Release, name: &str, function: &Value, deferred: bool) -> String {
    let description = text_of(&function["description"]);
    let name = r.esc(&tojson(&Value::String(name.into())));
    if deferred {
        let description = format!("{description} {DEFERRED_FUNCTION}");
        let description = r.esc(&tojson(&Value::String(description)));
        return format!(
            "\n{{\"name\": {name}, \"description\": {description}, \"defer_loading\": true}}"
        );
    }
    let description = r.esc(&tojson(&Value::String(description)));
    let parameters = match &function["parameters"] {
        p if !truthy(p) => {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
        }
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
        r.esc(&parameters)
    )
}

fn deferred(function: &Value) -> bool {
    truthy(&function["defer_loading"])
}

/// The request's tools, plain functions and namespaces of them, as the
/// template lists them.
fn tools(r: &Release, tools: &[String]) -> Result<Tools, String> {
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
                r.esc(&tojson(&Value::String(name.into()))),
                r.esc(&tojson(&Value::String(description))),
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
                    functions += &function_line(r, &full, &function, held);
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
            functions += &function_line(r, name, function, deferred(function));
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
fn recipients(r: &Release, tools: &[String]) -> String {
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue \
         working, including messages sent to the user before or between tool calls.\n",
    );
    let mut all = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if !tools.is_empty() {
        let mut names: Vec<&String> = tools.iter().collect();
        if r.spark {
            // (the plain functions' ahead of the namespaces')
            names.sort_by_key(|name| !name.starts_with("[func_name]"));
        } else {
            names.sort();
            names.dedup();
        }
        all.extend(
            names
                .iter()
                .map(|name| format!("\"{}\"", r.esc_header(name))),
        );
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
