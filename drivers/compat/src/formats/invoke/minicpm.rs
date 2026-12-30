//! MiniCPM5's template: ChatML turns after a `<s>`, each past assistant turn
//! with a thinking block, and calls as `<function>` elements whose tags are
//! special tokens.

use crate::{ChatRequest, Role, Thinking, ToolCall};
use inferlet::pieces::Pieces;

use super::calls::{CDATA, CDATA_END, Shape, arguments, definition, spelled};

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
    let (initial, rest) = super::split_system(req);
    open(&mut p, initial, &req.tools)?;
    for group in rest.chunk_by(|a, b| a.role == Role::Tool && b.role == Role::Tool) {
        let m = &group[0];
        match m.role {
            Role::System => system(&mut p, &m.content),
            Role::User => user(&mut p, &m.content),
            Role::Assistant => {
                let (thought, answer) = super::reasoned(m);
                if thought.is_empty() && (answer.contains("<think>") || answer.contains("</think>"))
                {
                    assistant(&mut p, None, answer, &m.tool_calls)?;
                } else {
                    assistant_parts(&mut p, thought, answer, &m.tool_calls, true)?;
                }
            }
            Role::Tool => {
                let group: Vec<_> = group
                    .iter()
                    .map(|m| (m.tool_name.as_deref().unwrap_or(""), m.content.as_str()))
                    .collect();
                results(&mut p, &group);
            }
        }
    }
    cue(&mut p, req.thinking != Thinking::Disabled);
    Ok(p)
}

/// The conversation's beginning, with its optional system text and tools.
pub fn open(p: &mut Pieces, system: Option<&str>, tools: &[String]) -> Result<(), String> {
    p.control(BOS);
    if system.is_some() || !tools.is_empty() {
        p.control("<|im_start|>system\n");
        let definitions = |p: &mut Pieces| {
            p.control(TOOLS_HEAD);
            for tool in tools {
                p.control("\n").data(&definition(tool));
            }
            p.control(TOOLS_TAIL);
        };
        match system {
            Some(system) if tools.is_empty() => {
                p.data(system);
            }
            Some(system) if system.contains(TOOLS_HERE) => {
                for (at, part) in system.split(TOOLS_HERE).enumerate() {
                    if at > 0 {
                        definitions(p);
                    }
                    p.data(part);
                }
            }
            Some(system) => {
                p.data(system).control("\n\n");
                definitions(p);
            }
            None => definitions(p),
        }
        p.control(END).close();
    }
    Ok(())
}

/// A later system turn.
pub fn system(p: &mut Pieces, text: &str) {
    p.control("<|im_start|>system\n").data(text);
    p.control(END).close();
}

/// A user turn, including the user's thinking switches.
pub fn user(p: &mut Pieces, text: &str) {
    p.control("<|im_start|>user\n").user(text, &SWITCHES);
    p.control(END).close();
}

/// Consecutive results form one user turn.
pub fn results(p: &mut Pieces, results: &[(&str, &str)]) {
    if results.is_empty() {
        return;
    }
    p.control("<|im_start|>user");
    for (_, text) in results {
        p.control("\n<tool_response>\n").data(text);
        p.control("\n</tool_response>");
    }
    p.control(END).close();
}

/// The cue opens a thinking block when thinking is enabled.
pub fn cue(p: &mut Pieces, thinking: bool) {
    p.control("<|im_start|>assistant\n<think>\n");
    if !cue_opens(thinking) {
        p.control("\n</think>\n\n");
    }
}

pub fn cue_opens(thinking: bool) -> bool {
    thinking
}

/// A finished assistant turn, with its reasoning and answer given apart.
/// The template keeps past reasoning as well as the current turn's.
pub fn assistant_parts(
    p: &mut Pieces,
    thought: &str,
    answer: &str,
    calls: &[ToolCall],
    _current: bool,
) -> Result<(), String> {
    assistant(p, Some(thought), answer, calls)
}

fn assistant(
    p: &mut Pieces,
    thought: Option<&str>,
    answer: &str,
    calls: &[ToolCall],
) -> Result<(), String> {
    p.control("<|im_start|>assistant\n");
    if let Some(thought) = thought {
        p.control("<think>\n")
            .data(thought.trim_matches('\n'))
            .control("\n</think>\n\n")
            .data(answer.trim_start_matches('\n'));
    } else {
        p.data(answer);
    }
    for (at, call) in calls.iter().enumerate() {
        if at > 0 || !answer.is_empty() {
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
    p.control(END).close();
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn turns_match_the_whole_prompt() {
        let req = super::super::gigachat::tests::conversation();
        let a = &req.messages[0];
        let mut p = super::Pieces::new();
        super::open(&mut p, None, &req.tools).unwrap();
        super::assistant_parts(&mut p, &a.reasoning, &a.content, &a.tool_calls, true).unwrap();
        super::results(&mut p, &[("f", "two"), ("f", "one")]);
        super::user(&mut p, "Again?");
        super::cue(&mut p, true);
        let encode = |p: &super::Pieces| p.try_encode(marked::encode).unwrap();
        assert_eq!(encode(&p), encode(&super::write(&req).unwrap()));
    }
}
