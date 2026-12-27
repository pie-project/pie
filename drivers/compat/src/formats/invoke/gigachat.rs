//! GigaChat 4's template: turns `{role}<|role_sep|>\n…<|message_sep|>\n\n`
//! after a `<s>`; a system text of the release's own where a request has
//! none; the tools as TypeScript in a turn of their own; each past assistant
//! turn with a thinking block; and a turn's results in the order of its calls.

use crate::{ChatRequest, Message, Role, Thinking};
use inferlet::pieces::Pieces;
use serde_json::Value;

use super::calls::{Shape, arguments, tojson};
use super::typescript;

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
/// The separator after a generated turn, in place of the stop token.
pub const END: &str = "<|message_sep|>\n\n";
const DEFAULT_SYSTEM: &str = "Ты — GigaChat 4. Соответствуешь законодательству Российской Федерации. Ограничение знаний: ноябрь, 2026 год.";

/// Whether the template writes a cue: it writes none past an assistant's
/// message, nor where a system message is all there is.
pub fn cues(req: &ChatRequest) -> bool {
    let (_, rest) = super::split_system(req);
    rest.last().is_some_and(|m| m.role != Role::Assistant)
}

pub fn open(p: &mut Pieces, system: Option<&str>, tools: &[String]) -> Result<(), String> {
    p.control(BOS).control("system").control(ROLE_END);
    match system {
        Some(system) => p.data(system),
        None => p.control(DEFAULT_SYSTEM),
    };
    p.control(END);
    if !tools.is_empty() {
        p.control("function descriptions")
            .control(ROLE_END)
            .data(&declared(tools)?)
            .control("\n\n")
            .control(END);
    }
    Ok(())
}

pub fn system(p: &mut Pieces, text: &str) {
    p.control("system")
        .control(ROLE_END)
        .data(text)
        .control(END);
}

pub fn user(p: &mut Pieces, text: &str) {
    p.control("user").control(ROLE_END).data(text).control(END);
}

pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    let thinking = req.thinking != Thinking::Disabled;
    let mut p = Pieces::new();
    let (leading, rest) = super::split_system(req);
    open(&mut p, leading, &req.tools)?;
    // The calls of the assistant turn last written with any.
    let mut called: &[crate::ToolCall] = &[];
    let mut at = 0;
    while let Some(m) = rest.get(at) {
        match m.role {
            Role::System => system(&mut p, &m.content),
            Role::User => user(&mut p, &m.content),
            Role::Assistant => {
                if !m.tool_calls.is_empty() {
                    ids(&m.tool_calls, rest.get(at + 1))?;
                    called = &m.tool_calls;
                }
                assistant(
                    &mut p,
                    &m.reasoning,
                    &m.content,
                    &m.tool_calls,
                    thinking,
                    true,
                )?;
            }
            Role::Tool => {
                let run = rest[at..].iter().take_while(|m| m.role == Role::Tool);
                let run: Vec<&Message> = run.collect();
                let follows = at > 0 && !rest[at - 1].tool_calls.is_empty();
                results(&mut p, &named_results(called, &run, follows)?);
                at += run.len() - 1;
            }
        }
        at += 1;
    }
    if cues(req) {
        cue(&mut p, thinking);
    } else {
        p.close();
    }
    Ok(p)
}

pub fn cue_opens(thinking: bool) -> bool {
    thinking
}

pub fn cue(p: &mut Pieces, thinking: bool) {
    speak(p);
    if !cue_opens(thinking) {
        p.control("</think>\n\n");
    }
}

pub fn results(p: &mut Pieces, results: &[(&str, &str)]) {
    if results.is_empty() {
        return;
    }
    p.control("function result").control(ROLE_END);
    for (nth, (call, text)) in results.iter().enumerate() {
        p.control(if nth > 0 { "\n" } else { "" })
            .control("<function_response name=\"")
            .data(call)
            .control("\">")
            .data(text)
            .control("</function_response>");
    }
    p.control(END);
}

/// Opens an assistant turn's thinking block after the role separator,
/// where the prompt can have a checkpoint.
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
fn ids(calls: &[crate::ToolCall], next: Option<&Message>) -> Result<(), String> {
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
fn named_results<'a>(
    called: &'a [crate::ToolCall],
    run: &[&'a Message],
    follows: bool,
) -> Result<Vec<(&'a str, &'a str)>, String> {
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
            Ok((call.name.as_str(), result.content.as_str()))
        })
        .collect()
}

/// The release keeps past thoughts, so `current` has no effect.
pub fn assistant_parts(
    p: &mut Pieces,
    thought: &str,
    answer: &str,
    calls: &[crate::ToolCall],
    _current: bool,
    thinking: bool,
) -> Result<(), String> {
    assistant(p, thought, answer, calls, thinking, false)
}

fn assistant(
    p: &mut Pieces,
    thought: &str,
    answer: &str,
    calls: &[crate::ToolCall],
    thinking: bool,
    inline: bool,
) -> Result<(), String> {
    speak(p);
    if thinking {
        p.data(thought);
    }
    p.control("</think>");
    if !answer.is_empty() {
        p.control("\n\n");
        if inline {
            p.answer(answer, "<think>", "</think>");
        } else {
            p.data(answer);
        }
    }
    if calls.is_empty() {
        p.control(END);
        return Ok(());
    }
    p.control("\n\n").control(CALLS).control("\n");
    for call in calls {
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
    p.control("</｜GCML｜tool_calls>").control(END);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolCall;

    #[test]
    fn turns_match_a_request() {
        let call = ToolCall {
            id: String::new(),
            name: "one".into(),
            arguments: "{}".into(),
        };
        for (thinking, with_tools) in [(true, false), (true, true), (false, true)] {
            let mut a = Message::text(Role::Assistant, "A reply.");
            a.reasoning = "Think first.".into();
            let mut req = ChatRequest::new(vec![Message::text(Role::User, "Hello, world!")]);
            if with_tools {
                req.tools.push(r#"{"name":"one"}"#.into());
                a.tool_calls = vec![call.clone(), call.clone()];
            }
            if !thinking {
                req.thinking = Thinking::Disabled;
            }
            let mut p = Pieces::new();
            open(&mut p, None, &req.tools).unwrap();
            user(&mut p, "Hello, world!");
            let calls = &a.tool_calls;
            assistant_parts(&mut p, "Think first.", "A reply.", calls, false, thinking).unwrap();
            req.messages.push(a);
            if with_tools {
                results(&mut p, &[("one", "first"), ("one", "second")]);
                req.messages.extend([
                    Message::text(Role::Tool, "first"),
                    Message::text(Role::Tool, "second"),
                ]);
            }
            results(&mut p, &[]);
            user(&mut p, "Again?");
            req.messages.push(Message::text(Role::User, "Again?"));
            cue(&mut p, thinking);
            let whole = write(&req).unwrap();
            let encode = |p: &Pieces| p.encode(|r| r.iter().map(|(_, t)| t.len() as u32).collect());
            assert_eq!(p.text(), whole.text());
            assert_eq!(encode(&p), encode(&whole));
        }
    }
}
