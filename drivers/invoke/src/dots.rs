//! dots3's template: turns `<|{role}|>…<|endof{role}|>`, a system turn
//! always, each call in a block of its own.

use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Message, Role, Thinking};

use crate::calls::{Shape, arguments, definition, spelled};

pub const CALLS: &str = "<dots_function_call>";
pub const SHAPE: Shape = Shape {
    call: "<invoke name=\"",
    call_end: "</invoke>",
    argument: "<parameter name=\"",
    argument_end: "</parameter>",
    lines: true,
};

const DEFAULT_SYSTEM: &str = "You are a helpful assistant.";
const TOOLS_HEAD: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nWhen making tool calls, use XML format to invoke tools and pass parameters:\n\n<dots_function_call>\n<invoke name=\"tool-name-1\">\n<parameter name=\"param-key-1\">\nparam-value-1\n</parameter>\n<parameter name=\"param-key-2\">\nparam-value-2\n</parameter>\n...\n</invoke>\n</dots_function_call>";
const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";
/// What ends a user's turn the model is not to think about.
const NO_THINK: &str = "<no_think>";

pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    let off = req.thinking == Thinking::Disabled;
    let mut p = Pieces::new();
    let (system, rest) = super::template::split_system(req);
    p.control("<|system|>");
    match system {
        Some(system) => p.data(system),
        None => p.control(DEFAULT_SYSTEM),
    };
    if !req.tools.is_empty() {
        p.control(TOOLS_HEAD);
        for tool in &req.tools {
            p.control("\n").data(&definition(tool));
        }
        p.control(TOOLS_TAIL);
    }
    p.control("<|endofsystem|>").close();
    for (at, m) in rest.iter().enumerate() {
        match m.role {
            Role::User | Role::System => {
                p.control("<|user|>");
                if m.role == Role::User {
                    p.user(&m.content, &[NO_THINK]);
                } else {
                    p.data(&m.content);
                }
                if m.role == Role::User && off && !m.content.ends_with(NO_THINK) {
                    p.control(NO_THINK);
                }
                p.control("<|endofuser|>").close();
            }
            Role::Assistant => assistant(&mut p, m, off)?,
            Role::Tool => {
                if at == 0 || rest[at - 1].role != Role::Tool {
                    p.control("<|user|>");
                }
                p.control("\n<dots_function_response>\n")
                    .data(&m.content)
                    .control("\n</dots_function_response>");
                if rest.get(at + 1).is_none_or(|next| next.role != Role::Tool) {
                    p.control("<|endofuser|>").close();
                }
            }
        }
    }
    p.control("<|assistant|>");
    if off {
        p.control(EMPTY_THINK);
    }
    Ok(p)
}

fn assistant(p: &mut Pieces, m: &Message, off: bool) -> Result<(), String> {
    let (reasoning, content) = super::template::reasoned(m);
    let reasoning = reasoning.trim();
    p.control("<|assistant|>");
    if off {
        p.control(EMPTY_THINK);
    } else if !reasoning.is_empty() {
        p.control("<think>\n")
            .data(reasoning)
            .control("\n</think>\n\n");
    }
    p.data(content);
    for call in &m.tool_calls {
        p.control("\n<dots_function_call>\n<invoke name=\"")
            .data(&call.name)
            .control("\">");
        for (key, value) in &arguments(&call.name, &call.arguments)? {
            p.control("\n<parameter name=\"")
                .data(key)
                .control("\">\n")
                .data(&spelled(value))
                .control("\n</parameter>");
        }
        p.control("\n</invoke>\n</dots_function_call>");
    }
    p.control("<|endofassistant|>").close();
    Ok(())
}

/// The grammar of forced calls to the tools of `names`.
pub fn grammar(names: &str, one: bool) -> String {
    let more = if one { "" } else { r#" ("\n" call)*"# };
    format!(
        r#"root ::= "\n"? call{more}
call ::= "<dots_function_call>\n<invoke name=\"" tool "\">" argument* "\n</invoke>\n</dots_function_call>"
argument ::= "\n<parameter name=\"" key "\">\n" text "\n</parameter>"
tool ::= {names}"#
    )
}
