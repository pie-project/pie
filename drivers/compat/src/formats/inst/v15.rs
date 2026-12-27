use super::{
    ARGS, CHARS, END_THINK, EOS, JSON_GRAMMAR, THINK, TOOL_CALLS, Turn, function, tojson, v7_tool,
};
use crate::{ChatRequest, Effort, ResponseFormat, Role};
use inferlet::demux::CallList;
use inferlet::pieces::Pieces;
use inferlet::stand_in::literal;
use serde_json::{Value, json};

/// The reasoning effort the V15 releases take where a request states none.
const V15_EFFORT: &str = "high";

/// V15's turns: V7's, with the tools and the `settings` ahead of the first
/// user turn, reasoning replayed, calls without ids and each run of results
/// in the order of the calls they answer.
pub(super) fn v15(p: &mut Pieces, turns: &[Turn], tools: &[String], settings: &str) {
    let first_user = turns.iter().position(|t| t.role == Role::User);
    let mut called: Vec<&str> = Vec::new();
    let mut at = 0;
    while at < turns.len() {
        let turn = &turns[at];
        match turn.role {
            Role::System => {
                p.control("[SYSTEM_PROMPT]")
                    .data(&turn.text())
                    .control("[/SYSTEM_PROMPT]")
                    .close();
            }
            Role::User => {
                if first_user == Some(at) {
                    if !tools.is_empty() {
                        let tools = tools.iter().map(|tool| v7_tool(tool)).collect();
                        p.control("[AVAILABLE_TOOLS]")
                            .data(&tojson(&Value::Array(tools)))
                            .control("[/AVAILABLE_TOOLS]");
                    }
                    p.control("[MODEL_SETTINGS]")
                        .data(settings)
                        .control("[/MODEL_SETTINGS]");
                }
                p.control("[INST]");
                for (pictures, text) in &turn.parts {
                    for span in *pictures {
                        p.span(span.clone());
                    }
                    p.data(text);
                }
                p.control("[/INST]");
            }
            Role::Assistant => {
                let reasoning = &turn.message.reasoning;
                let text = turn.text();
                if reasoning.is_empty() {
                    // Text alone loses its trailing spaces.
                    p.data(text.trim_end_matches(' '));
                } else {
                    p.control(THINK)
                        .data(reasoning)
                        .control(END_THINK)
                        .data(&text);
                }
                for call in &turn.calls {
                    p.control(TOOL_CALLS)
                        .data(&call.name)
                        .control(ARGS)
                        .data(&v15_arguments(&call.arguments));
                }
                p.control(EOS).close();
                called = turn.calls.iter().map(|c| c.id.as_str()).collect();
            }
            Role::Tool => {
                let run = turns[at..].iter().take_while(|t| t.role == Role::Tool);
                let mut results: Vec<&Turn> = run.collect();
                let place = |t: &&Turn| {
                    let id = t.message.tool_call_id.as_deref();
                    id.and_then(|id| called.iter().position(|c| *c == id))
                        .unwrap_or(usize::MAX)
                };
                results.sort_by_key(place);
                at += results.len();
                for result in results {
                    p.control("[TOOL_RESULTS]")
                        .data(&result.text())
                        .control("[/TOOL_RESULTS]");
                }
                continue;
            }
        }
        at += 1;
    }
}

/// The model settings V15 writes of `req`, top-level keys sorted: a JSON
/// `response_format`'s schema, and the reasoning effort, `low`, `high` (where
/// the request states none) or `max`; the release takes no other.
pub(super) fn v15_settings(req: &ChatRequest) -> Result<String, String> {
    let effort = match req.effort {
        _ if req.effort_none => None,
        None | Some(Effort::High) => Some(V15_EFFORT),
        Some(Effort::Low) => Some("low"),
        Some(Effort::Xhigh) => Some("max"),
        Some(Effort::Medium) => None,
    };
    let effort = effort
        .ok_or("`reasoning_effort`: this model takes `low`, `high` or `max`, and no other")?;
    let mut settings = serde_json::Map::new();
    match &req.response_format {
        ResponseFormat::JsonObject => {
            let any = json!({"anyOf": [{"type": "object"}, {"type": "array"}]});
            settings.insert("json_schema".into(), any);
        }
        ResponseFormat::JsonSchema(schema) => {
            let schema =
                serde_json::from_str(schema).map_err(|e| format!("response_format schema: {e}"))?;
            settings.insert("json_schema".into(), schema);
        }
        _ => {}
    }
    settings.insert("reasoning_effort".into(), json!(effort));
    Ok(tojson(&Value::Object(settings)))
}

/// A call's arguments as V15 writes them: their JSON as `tojson` writes
/// it, `{}` for none, and text that is not JSON as a JSON string.
fn v15_arguments(text: &str) -> String {
    if text.is_empty() {
        return "{}".into();
    }
    let value = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()));
    tojson(&value)
}

/// The whole answer of a forced V15 call: a reasoning block if the model
/// opens one, then the calls to the tools named, each marker by its
/// stand-in.
pub(super) fn v15_grammar(tools: &[String], one: bool) -> Option<String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            literal(function(&tool)["name"].as_str()?).ok()
        })
        .collect();
    if names.is_empty() {
        return None;
    }
    let names = names.join(" | ");
    // Each stand-in is a literal of its own: an escape takes every hex
    // digit behind it.
    let [think, end_think, calls, args] = CHARS.map(|c| format!("\\x{:02x}", c as u32));
    let more = if one { "" } else { " call*" };
    Some(format!(
        r#"root ::= think? call{more}
think ::= "{think}" [^{think}-{args}]* "{end_think}"
call ::= "{calls}" tool-name "{args}" json-object
tool-name ::= {names}
{JSON_GRAMMAR}"#
    ))
}

/// V15's `name[ARGS]{…}` calls, each after its own `[TOOL_CALLS]`, and
/// nothing else.
pub(super) fn parse_v15_calls(text: &str) -> Option<CallList> {
    text.split(TOOL_CALLS)
        .map(|call| {
            let (name, arguments) = call.split_once(ARGS)?;
            let name = name.trim();
            let arguments: Value = serde_json::from_str(arguments.trim()).ok()?;
            if name.is_empty() || !arguments.is_object() {
                return None;
            }
            Some((name.to_string(), arguments.to_string()))
        })
        .collect()
}
