//! GigaChat 4's template: turns `{role}<|role_sep|>\n…<|message_sep|>\n\n`
//! after a `<s>`, separators the release's tokenizer spells as text; a
//! system text of the release's own where a request has none; the tools as
//! TypeScript in a turn of their own; each past assistant turn with a
//! thinking block; and a turn's results in the order of its calls.

use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Message, Role, Thinking};
use serde_json::Value;

use crate::calls::{Shape, arguments, tojson};
use crate::typescript;

pub const CALLS: &str = "<｜GCML｜tool_calls>";
pub const SHAPE: Shape = Shape {
    call: "<｜GCML｜invoke name=\"",
    call_end: "</｜GCML｜invoke>",
    argument: "<｜GCML｜parameter name=\"",
    argument_end: "</｜GCML｜parameter>",
    lines: false,
};

pub const BOS: &str = "<s>";
const ROLE_END: &str = "<|role_sep|>\n";
const END: &str = "<|message_sep|>\n\n";
const DEFAULT_SYSTEM: &str = "Ты — GigaChat 4. Соответствуешь законодательству Российской Федерации. Ограничение знаний: ноябрь, 2026 год.";

/// Whether the template writes a cue: it writes none past an assistant's
/// message, nor where a system message is all there is.
pub fn cues(req: &ChatRequest) -> bool {
    let (_, rest) = super::template::split_system(req);
    rest.last().is_some_and(|m| m.role != Role::Assistant)
}

pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    let off = req.thinking == Thinking::Disabled;
    let mut p = Pieces::new();
    let (system, rest) = super::template::split_system(req);
    p.control(BOS).control("system").control(ROLE_END);
    match system {
        Some(system) => p.data(system),
        None => p.control(DEFAULT_SYSTEM),
    };
    p.control(END);
    if !req.tools.is_empty() {
        p.control("function descriptions")
            .control(ROLE_END)
            .data(&declared(&req.tools)?)
            .control("\n\n")
            .control(END);
    }
    // The calls of the assistant turn last written with any.
    let mut called: &[inferlet_wire::ToolCall] = &[];
    let mut at = 0;
    while let Some(m) = rest.get(at) {
        match m.role {
            Role::System | Role::User => {
                p.control(if m.role == Role::User {
                    "user"
                } else {
                    "system"
                })
                .control(ROLE_END)
                .data(&m.content);
            }
            Role::Assistant => {
                if !m.tool_calls.is_empty() {
                    ids(&m.tool_calls, rest.get(at + 1))?;
                    called = &m.tool_calls;
                }
                assistant(&mut p, m, off)?;
            }
            Role::Tool => {
                let run = rest[at..].iter().take_while(|m| m.role == Role::Tool);
                let run: Vec<&Message> = run.collect();
                let follows = at > 0 && !rest[at - 1].tool_calls.is_empty();
                p.control("function result").control(ROLE_END);
                for (nth, (call, m)) in results(called, &run, follows)?.into_iter().enumerate() {
                    p.control(if nth > 0 { "\n" } else { "" })
                        .control("<function_response name=\"")
                        .data(call)
                        .control("\">")
                        .data(&m.content)
                        .control("</function_response>");
                }
                at += run.len() - 1;
            }
        }
        p.control(END);
        at += 1;
    }
    if cues(req) {
        speak(&mut p);
        if off {
            p.control("</think>\n\n");
        }
    } else {
        p.close();
    }
    Ok(p)
}

/// Opens an assistant turn's thinking block. That is the one special token a
/// turn has, so what stands ahead of it encodes apart from what follows.
fn speak(p: &mut Pieces) {
    p.control("assistant").control(ROLE_END).close();
    p.control("<think>");
}

/// The tools as the release declares them, each name once (its last).
fn declared(tools: &[String]) -> Result<String, String> {
    let tools: Vec<Value> = tools
        .iter()
        .map(|tool| serde_json::from_str(tool).map_err(|e| format!("a tool is no JSON: {e}")))
        .collect::<Result<_, _>>()?;
    let mut once: Vec<&Value> = Vec::new();
    for tool in &tools {
        let function = tool.get("function").unwrap_or(tool);
        if function
            .get("few_shot_examples")
            .is_some_and(|of| !of.is_null())
        {
            return Err("the invoke driver writes no tool's `few_shot_examples`".into());
        }
        match once.iter_mut().find(|f| f["name"] == function["name"]) {
            Some(slot) => *slot = function,
            None => once.push(function),
        }
    }
    Ok(typescript::namespace(&once))
}

fn id(id: Option<&str>) -> Option<&str> {
    id.filter(|id| !id.is_empty())
}

/// A turn's calls each have an id of their own, and results after them, or
/// none has one.
fn ids(calls: &[inferlet_wire::ToolCall], next: Option<&Message>) -> Result<(), String> {
    let some = calls.iter().filter(|call| !call.id.is_empty()).count();
    if some == 0 {
        return Ok(());
    }
    if next.is_some_and(|next| next.role != Role::Tool) {
        return Err("an assistant message's tool calls have no results after them".into());
    }
    let twice = (1..calls.len()).any(|n| calls[..n].iter().any(|call| call.id == calls[n].id));
    if twice || some != calls.len() {
        return Err("an assistant message's tool calls have missing or repeated ids".into());
    }
    Ok(())
}

/// The results of `run` with the names of the calls they answer, in the
/// calls' order: by id where the results have ids, and else as they stand (a
/// call the client gave no id has one the request made up).
/// `follows` is whether the message ahead of them made the calls.
fn results<'a>(
    called: &'a [inferlet_wire::ToolCall],
    run: &[&'a Message],
    follows: bool,
) -> Result<Vec<(&'a str, &'a Message)>, String> {
    if called.is_empty() {
        return Err("a tool's result follows no assistant message that calls a tool".into());
    }
    let has_id = |m: &&Message| id(m.tool_call_id.as_deref()).is_some();
    if !follows && has_id(&run[0]) {
        return Err("a tool's result with an id does not follow the message that calls it".into());
    }
    if run.len() != called.len() {
        return Err(format!(
            "{} tool results answer {} calls",
            run.len(),
            called.len()
        ));
    }
    let by_id = follows && run.iter().any(has_id);
    called
        .iter()
        .zip(run)
        .map(|(call, at)| {
            let result = if by_id {
                run.iter()
                    .find(|m| id(m.tool_call_id.as_deref()) == Some(&call.id))
                    .ok_or_else(|| format!("no tool result answers the call `{}`", call.id))?
            } else {
                at
            };
            Ok((call.name.as_str(), *result))
        })
        .collect()
}

/// An assistant turn up to its separator: its thinking, text and calls, a
/// blank line between.
fn assistant(p: &mut Pieces, m: &Message, off: bool) -> Result<(), String> {
    speak(p);
    if !off {
        p.data(&m.reasoning);
    }
    p.control("</think>");
    if !m.content.is_empty() {
        p.control("\n\n").answer(&m.content, "<think>", "</think>");
    }
    if m.tool_calls.is_empty() {
        return Ok(());
    }
    p.control("\n\n").control(CALLS).control("\n");
    for call in &m.tool_calls {
        p.control(SHAPE.call).data(&call.name).control("\">\n");
        for (key, value) in &arguments(&call.name, &call.arguments)? {
            p.control(SHAPE.argument).data(key);
            match value {
                Value::String(text) => p.control("\" string=\"true\">").data(text),
                other => p.control("\" string=\"false\">").data(&tojson(other)),
            };
            p.control(SHAPE.argument_end).control("\n");
        }
        p.control(SHAPE.call_end).control("\n");
    }
    p.control("</｜GCML｜tool_calls>");
    Ok(())
}

/// The grammar of forced calls to the tools of `names`.
pub fn grammar(names: &str, one: bool) -> String {
    let calls = if one { "call" } else { "call+" };
    format!(
        r#"root ::= "\n"? "\n"? "<｜GCML｜tool_calls>\n" {calls} "</｜GCML｜tool_calls>"
call ::= "<｜GCML｜invoke name=\"" tool "\">\n" argument* "</｜GCML｜invoke>\n"
argument ::= "<｜GCML｜parameter name=\"" key "\" string=\"" ("true\">" text | "false\">" json) "</｜GCML｜parameter>\n"
tool ::= {names}"#
    )
}
