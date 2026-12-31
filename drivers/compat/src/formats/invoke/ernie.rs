//! ERNIE 5.5's chat format, which the release writes in Python
//! (`encoding_ernie.py`): turns `<|ernie:im_start|>{role}\n…<|ernie:im_end|>`
//! after a system turn of settings, tools and arguments sorted by key, each
//! past assistant turn with a thinking block, and a turn's calls in one
//! block.

use crate::{ChatRequest, Effort, Message, Role, Thinking};
use inferlet::pieces::Pieces;
use serde_json::Value;

use super::calls::{Shape, spelled};
use crate::tools::schema::{arguments, tojson};

pub const CALLS: &str = "<ernie:tool_call>";
pub const SHAPE: Shape = Shape {
    call: "<invoke name=\"",
    call_end: "</invoke>",
    argument: "<parameter name=\"",
    argument_end: "</parameter>",
    lines: false,
};

pub const BOS: &str = "<|ERNIE_MASK|>";
const START: &str = "<|ernie:im_start|>";
const END: &str = "<|ernie:im_end|>";
const THINK: &str = "<ernie:think>";
const THINK_END: &str = "</ernie:think>";

pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    let off = req.thinking == Thinking::Disabled;
    let mut p = Pieces::new();
    let (system, rest) = super::split_system(req);
    p.control(BOS).control(START).control("system\n");
    if let Some(system) = system {
        p.control("<ernie:system_setting>\n")
            .data(system)
            .control("\n</ernie:system_setting>\n");
    }
    p.control("<ernie:global_setting>");
    if !off {
        p.control("\nreasoning_effort=").control(match req.effort {
            Some(Effort::Low) => "low",
            Some(Effort::Medium) => "medium",
            // The release knows no more.
            Some(Effort::High | Effort::Xhigh) | None => "high",
        });
    }
    if !req.tools.is_empty() {
        p.control("\nparallel_tool_calls=True");
    }
    p.control("\n</ernie:global_setting>");
    if !req.tools.is_empty() {
        p.control("\n<ernie:tool_list>\n[");
        for (at, tool) in req.tools.iter().enumerate() {
            let sorted = serde_json::from_str::<Value>(tool).map(|mut tool| {
                tool.sort_all_objects();
                tojson(&tool)
            });
            p.control(if at > 0 { ", " } else { "" })
                .data(&sorted.unwrap_or_else(|_| tool.clone()));
        }
        p.control("]\n</ernie:tool_list>");
    }
    p.control(END).control("\n");
    if rest.is_empty() {
        // The line the release ends its messages on, were there any.
        p.control("\n");
    }
    p.close();
    for (at, m) in rest.iter().enumerate() {
        match m.role {
            Role::System | Role::User => {
                p.control(START)
                    .control(if m.role == Role::User {
                        "user\n"
                    } else {
                        "system\n"
                    })
                    .data(&m.content);
            }
            Role::Assistant => assistant(&mut p, m, off)?,
            Role::Tool => {
                if at == 0 || rest[at - 1].role != Role::Tool {
                    p.control(START).control("tool");
                }
                p.control("\n<ernie:tool_output>")
                    .data(&m.content)
                    .control("</ernie:tool_output>");
                if rest.get(at + 1).is_some_and(|next| next.role == Role::Tool) {
                    continue;
                }
            }
        }
        p.control(END).control("\n").close();
    }
    p.control(START).control("assistant\n").control(THINK);
    if off {
        p.control(THINK_END);
    }
    Ok(p)
}

/// An assistant turn up to its end marker.
fn assistant(p: &mut Pieces, m: &Message, off: bool) -> Result<(), String> {
    let (reasoning, content) = if m.reasoning.is_empty() {
        inline(&m.content)
    } else {
        (m.reasoning.as_str(), m.content.as_str())
    };
    p.control(START).control("assistant\n").control(THINK);
    if !off && !reasoning.trim().is_empty() {
        p.data(reasoning);
    }
    p.control(THINK_END).data(content);
    if m.tool_calls.is_empty() {
        return Ok(());
    }
    p.control(CALLS).control("\n");
    for call in &m.tool_calls {
        let mut arguments = Value::Object(arguments(&call.name, &call.arguments)?);
        arguments.sort_all_objects();
        p.control("<invoke name=\"").data(&call.name).control("\">");
        for (key, value) in arguments.as_object().into_iter().flatten() {
            p.control("<parameter name=\"")
                .data(key)
                .control("\">")
                .data(&spelled(value))
                .control("</parameter>");
        }
        p.control("</invoke>\n");
    }
    p.control("</ernie:tool_call>");
    Ok(())
}

/// Reasoning spelled inside the content, and what follows its last close.
fn inline(content: &str) -> (&str, &str) {
    let (Some((before, _)), Some((_, rest))) = (
        content.split_once(THINK_END),
        content.rsplit_once(THINK_END),
    ) else {
        return ("", content);
    };
    let reasoning = before.rsplit_once(THINK).map_or(before, |(_, after)| after);
    (reasoning, rest)
}

/// The grammar of forced calls to the tools of `names`.
pub fn grammar(names: &str, one: bool) -> String {
    let calls = if one { "call" } else { "call+" };
    format!(
        r#"root ::= "<ernie:tool_call>\n" {calls} "</ernie:tool_call>"
call ::= "<invoke name=\"" tool "\">" argument* "</invoke>\n"
argument ::= "<parameter name=\"" key "\">" text "</parameter>"
tool ::= {names}"#
    )
}
