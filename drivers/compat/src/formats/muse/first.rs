//! The chat template of Muse Glimmer's first release: a system message that
//! ends on the reasoning strength, the tools and the recipients a message may
//! go to, the release's own where the request brings none; then the turns, as
//! 1.5's are framed.

use super::{BOS, EOM, EOT, GLIMMER15, MESSAGE, Media, START, instructions, tool_name};
use crate::tools::schema::{arguments, tojson};
use crate::{ChatRequest, Effort, Message, Part, ResponseFormat, Role};
use inferlet::date::ymd;
use inferlet::pieces::Pieces;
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
pub fn write(req: &ChatRequest, time: u64, media: &Media) -> Result<Pieces, String> {
    let system = System::of(req)?;
    let mut p = Pieces::new();
    p.control(BOS);
    if req.messages.iter().all(|m| m.role != Role::System) {
        let (year, month, day) = ymd(time);
        p.control(START).control("system").control(MESSAGE);
        p.control(&format!(
            "{SYSTEM}\nCurrent date: {year:04}-{month:02}-{day:02}."
        ));
        system.close(&mut p, "");
    }
    for (at, m) in req.messages.iter().enumerate() {
        match m.role {
            Role::System => {
                let text = instructions(GLIMMER15.esc(&m.content));
                p.control(START).control("system").control(MESSAGE);
                p.data(&text);
                system.close(&mut p, &text);
            }
            Role::User => {
                p.control(START).control("user").control(MESSAGE);
                content(&mut p, m, media, at);
                p.control(EOT);
            }
            Role::Tool => {
                let name = tool_name(&req.messages, m)?;
                p.control(START).control("tool ").data(&name);
                p.control(MESSAGE).control("<tool_output name=\"");
                p.data(&name).control("\">\n");
                content(&mut p, m, media, at);
                p.control("\n</tool_output>").control(EOT);
            }
            Role::Assistant => {
                let next = req.messages.get(at + 1);
                assistant(&mut p, m, next.is_some_and(|next| next.role == m.role))?;
            }
        }
        p.close();
    }
    p.control(START).control("assistant");
    Ok(p)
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
    fn of(req: &ChatRequest) -> Result<Self, String> {
        if req.effort_none {
            return Err("this model reasons at a `low`, `medium`, `high` or `xhigh` effort".into());
        }
        let strength = match req.effort {
            Some(Effort::Low) => "low",
            Some(Effort::Medium) => "medium",
            None | Some(Effort::High) => "high",
            Some(Effort::Xhigh) => "xhigh",
        };
        let schema = match &req.response_format {
            ResponseFormat::JsonSchema(schema) => serde_json::from_str::<Value>(schema)
                .ok()
                .filter(Value::is_object)
                .map(|schema| tojson(&schema)),
            _ => None,
        };
        let mut spaces: Vec<String> = Vec::new();
        let mut functions = String::new();
        for tool in &req.tools {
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
            tools: (!req.tools.is_empty()).then_some(listed),
            recipients,
        })
    }

    /// After a system message's `text`: the strength where it states none,
    /// the schema of the answer, the tools and the recipients.
    fn close(&self, p: &mut Pieces, text: &str) {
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

fn content(p: &mut Pieces, m: &Message, media: &Media, at: usize) {
    for part in &m.parts {
        match part {
            Part::Text(text) => {
                p.data(text);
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

/// An assistant's turn: its reasoning to itself, then its calls, its text
/// left out beside them, or its answer to the user.
fn assistant(p: &mut Pieces, m: &Message, continues: bool) -> Result<(), String> {
    if !m.reasoning.is_empty() {
        p.control(START)
            .control("assistant to=self")
            .control(MESSAGE);
        p.data(&m.reasoning).control(EOM);
    }
    if m.tool_calls.is_empty() {
        p.control(START)
            .control("assistant to=user")
            .control(MESSAGE);
        p.data(&m.content).control(EOT);
        return Ok(());
    }
    let last = m.tool_calls.len() - 1;
    for (at, call) in m.tool_calls.iter().enumerate() {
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
    Ok(())
}

#[cfg(test)]
mod tests;
