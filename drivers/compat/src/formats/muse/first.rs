//! The chat template of Muse Glimmer's first release: a system message that
//! ends on the reasoning strength, the tools and the recipients a message may
//! go to, the release's own where the request brings none; then the turns, as
//! 1.5's are framed.

use super::{BOS, EOM, EOT, MESSAGE, START, instructions, tool_name};
use crate::tools::xml::{arguments, tojson};
use crate::{ChatRequest, Effort, Message, Part, ResponseFormat, Role, ToolCall};
use inferlet::date::ymd;
use inferlet::pieces::{Pieces, Span};
use serde_json::Value;

const SYSTEM: &str = "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.";

const TOOLS_HEAD: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n";

const TOOLS_TAIL: &str = "\n\nHere's an example of how to call a function in the tool set:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n\
to=example_tool_name.example_function_name\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>";

/// The conversation and the cue, as [`super::write`] writes 1.5's.
pub fn write(req: &ChatRequest, time: u64, spans: &[Vec<Span>]) -> Result<Pieces, String> {
    if req.effort_none {
        return Err("this model reasons at a `low`, `medium`, `high` or `xhigh` effort".into());
    }
    let system = System::of(&req.tools, req.effort, &req.response_format)?;
    let mut p = Pieces::new();
    p.control(BOS);
    if req.messages.iter().all(|m| m.role != Role::System) {
        system.message(&mut p, None, time);
    }
    for (at, m) in req.messages.iter().enumerate() {
        let spans = spans.get(at);
        let next = req.messages.get(at + 1);
        match m.role {
            Role::System => system.message(&mut p, Some(&m.content), time),
            Role::User => user_message(&mut p, |p| content(p, m, spans)),
            Role::Tool => {
                let name = tool_name(&req.messages, m)?;
                result_message(&mut p, &name, |p| content(p, m, spans));
            }
            Role::Assistant => assistant_parts(
                &mut p,
                &m.reasoning,
                &m.content,
                &m.tool_calls,
                false,
                next.is_some_and(|next| next.role == m.role),
            )?,
        }
    }
    cue(&mut p, true);
    Ok(p)
}

/// The opening system turn, with the release's default dated by Unix seconds.
pub fn open(
    p: &mut Pieces,
    system: Option<&str>,
    tools: &[String],
    time: u64,
    effort: Option<Effort>,
) -> Result<(), String> {
    let meta = System::of(tools, effort, &ResponseFormat::Text)?;
    meta.message(p.control(BOS), system, time);
    Ok(())
}

pub fn user(p: &mut Pieces, text: &str, spans: &[Span]) {
    user_message(p, |p| {
        p.data(text);
        for span in spans {
            p.span(span.clone());
        }
    });
}

fn user_message(p: &mut Pieces, body: impl FnOnce(&mut Pieces)) {
    p.control(START).control("user").control(MESSAGE);
    body(p);
    p.control(EOT).close();
}

pub fn results(p: &mut Pieces, results: &[(&str, &str)]) {
    for (name, text) in results {
        result_message(p, name, |p| {
            p.data(text);
        });
    }
}

fn result_message(p: &mut Pieces, name: &str, body: impl FnOnce(&mut Pieces)) {
    p.control(START).control("tool ").data(name);
    p.control(MESSAGE).control("<tool_output name=\"");
    p.data(name).control("\">\n");
    body(p);
    p.control("\n</tool_output>").control(EOT).close();
}

pub fn cue(p: &mut Pieces, _thinking: bool) {
    p.control(START).control("assistant");
}

pub fn cue_opens(_thinking: bool) -> bool {
    false
}

/// What closes a system message.
struct System {
    strength: &'static str,
    schema: Option<String>,
    /// The tools as listed, where there are any.
    tools: Option<String>,
    recipients: String,
}

impl System {
    fn of(tools: &[String], effort: Option<Effort>, fmt: &ResponseFormat) -> Result<Self, String> {
        let strength = match effort {
            Some(Effort::Low) => "low",
            Some(Effort::Medium) => "medium",
            None | Some(Effort::High) => "high",
            Some(Effort::Xhigh) => "xhigh",
        };
        let schema = match fmt {
            ResponseFormat::JsonSchema(schema) => serde_json::from_str::<Value>(schema)
                .ok()
                .map(|schema| tojson(&schema)),
            _ => None,
        };
        let mut spaces: Vec<String> = Vec::new();
        let mut functions = String::new();
        for tool in tools {
            let tool: Value = serde_json::from_str(tool).map_err(|e| format!("a tool: {e}"))?;
            if tool["type"] == "namespace" {
                return Err("this model lists functions, no namespaces of them".into());
            }
            let function = tool.get("function").unwrap_or(&tool);
            let name = function["name"].as_str().unwrap_or_default();
            let space = name.split('.').next().unwrap_or_default();
            if spaces.iter().all(|seen| seen != space) {
                spaces.push(space.into());
            }
            let of = |key: &str, none: Value| tojson(function.get(key).unwrap_or(&none));
            functions += &format!(
                "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                of("name", "".into()),
                of("description", "".into()),
                of("parameters", Value::Object(serde_json::Map::new()))
            );
        }
        let meta: String = (spaces.iter())
            .map(|space| {
                let name = tojson(&Value::String(space.clone()));
                format!("{{\"name\": {name}, \"description\": \"\"}}\n")
            })
            .collect();
        let listed = format!("// Tool metadata\n{meta}// Function schemas{functions}");
        let recipients: String = (spaces.iter())
            .map(|space| format!("\"{space}.*\", "))
            .collect();
        Ok(Self {
            strength,
            schema,
            tools: (!tools.is_empty()).then_some(listed),
            recipients,
        })
    }

    fn message(&self, p: &mut Pieces, system: Option<&str>, time: u64) {
        p.control(START).control("system").control(MESSAGE);
        let text = instructions(system.unwrap_or_default());
        if system.is_some() {
            p.data(&text);
        } else {
            let (year, month, day) = ymd(time);
            p.control(&format!(
                "{SYSTEM}\nCurrent date: {year:04}-{month:02}-{day:02}."
            ));
        }
        if !text.to_lowercase().contains("reasoning strength") {
            p.control(&format!("\n\nReasoning strength: {}.", self.strength));
        }
        if let Some(schema) = &self.schema {
            p.control("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
            p.data(schema);
        }
        if let Some(tools) = &self.tools {
            p.control("\n\n").control(TOOLS_HEAD);
            p.data(tools).control(TOOLS_TAIL);
        }
        p.control("\n\n# Valid recipients: \"self\", ");
        p.data(&self.recipients).control("\"user\".");
        p.control(EOT).close();
    }
}

fn content(p: &mut Pieces, m: &Message, spans: Option<&Vec<Span>>) {
    for part in &m.parts {
        match part {
            Part::Text(text) => {
                p.data(text);
            }
            Part::Image(i) => {
                p.span(spans.and_then(|s| s.get(*i)).cloned().unwrap_or_default());
            }
            Part::Audio(_) => {}
        }
    }
}

/// An assistant's turn: its reasoning to itself, then its calls, its text
/// left out beside them, or its answer to the user.
pub fn assistant_parts(
    p: &mut Pieces,
    thought: &str,
    answer: &str,
    calls: &[ToolCall],
    _current: bool,
    continues: bool,
) -> Result<(), String> {
    if !thought.is_empty() {
        p.control(START)
            .control("assistant to=self")
            .control(MESSAGE);
        p.data(thought).control(EOM);
    }
    if calls.is_empty() {
        p.control(START)
            .control("assistant to=user")
            .control(MESSAGE);
        p.data(answer).control(EOT).close();
        return Ok(());
    }
    let last = calls.len() - 1;
    for (at, call) in calls.iter().enumerate() {
        p.control(START)
            .control("assistant to=")
            .data(&call.name)
            .control(MESSAGE);
        p.control("<atem:function_calls>\n<atem:invoke name=\"");
        p.data(&call.name).control("\">\n");
        for (key, value) in &arguments(&call.name, &call.arguments)? {
            p.control("<atem:parameter name=\"").data(key);
            p.control("\">").data(&match value {
                Value::String(text) => text.clone(),
                other => tojson(other),
            });
            p.control("</atem:parameter>\n");
        }
        p.control("</atem:invoke>\n</atem:function_calls>");
        p.control(if at == last && !continues { EOT } else { EOM });
    }
    p.close();
    Ok(())
}

#[cfg(test)]
mod tests;
