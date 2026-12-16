//! MiniCPM5's template: ChatML turns after a `<s>`, each past assistant turn
//! with a thinking block, and calls as `<function>` elements whose tags are
//! special tokens.

use inferlet::pieces::Pieces;
use inferlet_wire::{ChatRequest, Message, Role, Thinking};

use crate::calls::{CDATA, CDATA_END, Shape, arguments, definition, spelled};

/// What a user writes to turn thinking on or off, tokens of their own.
const SWITCHES: [&str; 2] = ["/think", "/no_think"];
pub const CALLS: &str = FUNCTION;
pub const SHAPE: Shape = Shape {
    call: "<function name=\"",
    call_end: FUNCTION_END,
    argument: "<param name=\"",
    argument_end: PARAM_END,
    lines: false,
};

/// The tags' tokens.
pub const FUNCTION: &str = "<function";
pub const FUNCTION_END: &str = "</function>";
pub const PARAM: &str = "<param";
pub const PARAM_END: &str = "</param>";

pub const BOS: &str = "<s>";
const END: &str = "<|im_end|>\n";
/// Where a system message says its tools go.
const TOOLS_HERE: &str = "<tool_def_sep>";
const TOOLS_HEAD: &str = "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    let mut p = Pieces::new();
    let (system, rest) = super::template::split_system(req);
    p.control(BOS);
    if system.is_some() || !req.tools.is_empty() {
        p.control("<|im_start|>system\n");
        let tools = |p: &mut Pieces| {
            p.control(TOOLS_HEAD);
            for tool in &req.tools {
                p.control("\n").data(&definition(tool));
            }
            p.control(TOOLS_TAIL);
        };
        match system {
            Some(system) if req.tools.is_empty() => {
                p.data(system);
            }
            Some(system) if system.contains(TOOLS_HERE) => {
                for (at, part) in system.split(TOOLS_HERE).enumerate() {
                    if at > 0 {
                        tools(&mut p);
                    }
                    p.data(part);
                }
            }
            Some(system) => {
                p.data(system).control("\n\n");
                tools(&mut p);
            }
            None => tools(&mut p),
        }
        p.control(END).close();
    }
    for (at, m) in rest.iter().enumerate() {
        match m.role {
            Role::System | Role::User => {
                if m.role == Role::User {
                    p.control("<|im_start|>user\n").user(&m.content, &SWITCHES);
                } else {
                    p.control("<|im_start|>system\n").data(&m.content);
                }
            }
            Role::Assistant => assistant(&mut p, m)?,
            Role::Tool => {
                if at == 0 || rest[at - 1].role != Role::Tool {
                    p.control("<|im_start|>user");
                }
                p.control("\n<tool_response>\n")
                    .data(&m.content)
                    .control("\n</tool_response>");
                if rest.get(at + 1).is_some_and(|next| next.role == Role::Tool) {
                    continue;
                }
            }
        }
        p.control(END).close();
    }
    p.control("<|im_start|>assistant\n<think>\n");
    if req.thinking == Thinking::Disabled {
        p.control("\n</think>\n\n");
    }
    Ok(p)
}

/// An assistant turn up to its end marker.
fn assistant(p: &mut Pieces, m: &Message) -> Result<(), String> {
    let (reasoning, content) = super::template::reasoned(m);
    p.control("<|im_start|>assistant\n");
    if reasoning.is_empty() && (content.contains("<think>") || content.contains("</think>")) {
        p.data(content);
    } else {
        p.control("<think>\n")
            .data(reasoning.trim_matches('\n'))
            .control("\n</think>\n\n")
            .data(content.trim_start_matches('\n'));
    }
    for (at, call) in m.tool_calls.iter().enumerate() {
        if at > 0 || !content.is_empty() {
            p.control("\n");
        }
        p.control("<function name=\"")
            .data(&call.name)
            .control("\">");
        for (key, value) in &arguments(&call.name, &call.arguments)? {
            p.control("<param name=\"").data(key).control("\">");
            let value = spelled(value);
            if value.contains(['<', '&', '\n']) {
                p.control(CDATA).data(&value).control(CDATA_END);
            } else {
                p.data(&value);
            }
            p.control(PARAM_END);
        }
        p.control(FUNCTION_END);
    }
    Ok(())
}
