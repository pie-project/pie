//! The ChatML template as Qwen 3.5 and 3.6 write it, token for token: turns
//! `<|im_start|>{role}\n{body}<|im_end|>\n`, a thinking request's cue ending
//! inside an open `<think>\n`, the tools described in the system turn as
//! the reference template's XML, calls written as `<tool_call><function=…>
//! <parameter=…>`, and results as `<tool_response>`s in a user turn.
//!
//! Its text goes through the model's own `encode`, as the host's template
//! did, so a prompt is the same tokens it was.

use serde_json::Value;

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// Qwen 3.5–3.8's `chat_template.jinja`, word for word.
const XML_TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const XML_TOOLS_TAIL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The special tokens the template marks turns and blocks with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Specials {
    pub im_start: u32,
    pub im_end: u32,
    pub endoftext: u32,
    pub think_open: u32,
    pub think_close: u32,
}

impl Specials {
    /// The model's, found by their literals.
    pub fn of_model() -> Result<Self, String> {
        let id = |literal: &str| {
            inferlet::tokenizer::token_id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the ChatML driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        Ok(Self {
            im_start: id("<|im_start|>")?,
            im_end: id("<|im_end|>")?,
            endoftext: id("<|endoftext|>")?,
            think_open: id(THINK_OPEN)?,
            think_close: id(THINK_CLOSE)?,
        })
    }

    /// The tokens that end the model's turn.
    pub fn stops(&self) -> [u32; 2] {
        [self.im_end, self.endoftext]
    }
}

/// The template over a tokenizer's `encode`.
pub struct Template {
    encode: fn(&str) -> Vec<u32>,
    pub specials: Specials,
    system_prefix: Vec<u32>,
    user_prefix: Vec<u32>,
    assistant_prefix: Vec<u32>,
    turn_suffix: Vec<u32>,
    generation_header: Vec<u32>,
    quiet_header: Vec<u32>,
    tool_response_prefix: Vec<u32>,
    tool_response_suffix: Vec<u32>,
}

impl Template {
    pub fn new(encode: fn(&str) -> Vec<u32>, specials: Specials) -> Self {
        let newline = encode("\n");
        let header = |role: &str| -> Vec<u32> {
            let mut tokens = vec![specials.im_start];
            tokens.extend(encode(role));
            tokens.extend(&newline);
            tokens
        };
        let mut turn_suffix = vec![specials.im_end];
        turn_suffix.extend(&newline);
        let mut tool_response_prefix = encode("<tool_response>");
        tool_response_prefix.extend(&newline);
        let mut tool_response_suffix = newline.clone();
        tool_response_suffix.extend(encode("</tool_response>"));
        let mut generation_header = header("assistant");
        generation_header.extend(encode("<think>\n"));
        // An empty thinking block, as the reference template writes for
        // `enable_thinking: false`.
        let gap = encode("\n\n");
        let mut quiet_header = header("assistant");
        quiet_header.push(specials.think_open);
        quiet_header.extend(&gap);
        quiet_header.push(specials.think_close);
        quiet_header.extend(&gap);
        Self {
            encode,
            specials,
            system_prefix: header("system"),
            user_prefix: header("user"),
            assistant_prefix: header("assistant"),
            turn_suffix,
            generation_header,
            quiet_header,
            tool_response_prefix,
            tool_response_suffix,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        (self.encode)(text)
    }

    fn turn(&self, prefix: &[u32], msg: &str) -> Vec<u32> {
        self.verbatim(prefix, msg.trim())
    }

    fn verbatim(&self, prefix: &[u32], msg: &str) -> Vec<u32> {
        let mut tokens = prefix.to_vec();
        tokens.extend(self.encode(msg));
        tokens.extend(&self.turn_suffix);
        tokens
    }

    pub fn system(&self, msg: &str) -> Vec<u32> {
        self.turn(&self.system_prefix, msg)
    }

    pub fn user(&self, msg: &str) -> Vec<u32> {
        self.turn(&self.user_prefix, msg)
    }

    /// The generation cue: inside an open thinking block, or past an empty
    /// one for a request that asks for no thinking.
    pub fn cue(&self, thinking: bool) -> &[u32] {
        if thinking {
            &self.generation_header
        } else {
            &self.quiet_header
        }
    }

    /// The opening system turn: the tools ahead of the system message, or
    /// the system message alone (an empty one is still a turn).
    pub fn open(&self, system: Option<&str>, tools: &[String]) -> Vec<u32> {
        if tools.is_empty() {
            return match system.map(str::trim) {
                Some(content) => self.system(content),
                None => Vec::new(),
            };
        }
        let mut text = tools_block(tools);
        if let Some(content) = system.map(str::trim).filter(|c| !c.is_empty()) {
            text.push_str("\n\n");
            text.push_str(content);
        }
        self.verbatim(&self.system_prefix, &text)
    }

    /// Consecutive tool results, in one user turn.
    pub fn answers(&self, results: &[String]) -> Vec<u32> {
        if results.is_empty() {
            return Vec::new();
        }
        let mut tokens = self.user_prefix.clone();
        for (i, value) in results.iter().enumerate() {
            if i > 0 {
                tokens.extend(self.encode("\n"));
            }
            tokens.extend(&self.tool_response_prefix);
            tokens.extend(self.encode(value.trim()));
            tokens.extend(&self.tool_response_suffix);
        }
        tokens.extend(&self.turn_suffix);
        tokens
    }

    /// An assistant turn and its calls. Its reasoning is replayed only for
    /// a turn after the last user query (`current`), the current tool loop.
    pub fn assistant_calls(
        &self,
        msg: &str,
        calls: &[(String, String)],
        current: bool,
    ) -> Vec<u32> {
        let (reasoning, answer) = split_reasoning(msg);
        let mut body = if current {
            format!("{THINK_OPEN}\n{reasoning}\n{THINK_CLOSE}\n\n{answer}")
        } else {
            answer.to_string()
        };
        for (i, (name, arguments)) in calls.iter().enumerate() {
            let gap = match (i, answer.is_empty()) {
                (0, false) => "\n\n",
                (0, true) => "",
                _ => "\n",
            };
            body.push_str(gap);
            body.push_str(&call_text(name, arguments));
        }
        self.verbatim(&self.assistant_prefix, &body)
    }
}

/// An assistant turn's reasoning and answer, split where its thinking block
/// closes.
fn split_reasoning(msg: &str) -> (&str, &str) {
    match msg.rfind(THINK_CLOSE) {
        Some(at) => {
            let head = &msg[..at];
            let reasoning = head
                .rfind(THINK_OPEN)
                .map_or(head, |open| &head[open + THINK_OPEN.len()..]);
            (reasoning.trim(), msg[at + THINK_CLOSE.len()..].trim())
        }
        None => ("", msg.trim()),
    }
}

/// The template's tool description, each tool written as `tojson` writes it.
fn tools_block(tools: &[String]) -> String {
    let mut block = String::from(XML_TOOLS_HEAD);
    for tool in tools {
        block.push('\n');
        block.push_str(&retojson(tool));
    }
    block.push_str(XML_TOOLS_TAIL);
    block
}

/// One call in the template's syntax.
fn call_text(name: &str, arguments: &str) -> String {
    let mut text = format!("<tool_call>\n<function={name}>\n");
    if let Ok(Value::Object(arguments)) = serde_json::from_str(arguments) {
        for (key, value) in arguments {
            let value = match value {
                Value::String(s) => s,
                other => tojson(&other),
            };
            text.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
    }
    text.push_str("</function>\n</tool_call>");
    text
}

/// The grammar a forced call is held to: calls in the template's syntax to
/// the tools named.
pub fn tool_call_grammar(tools: &[String]) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    for tool in tools {
        if let Ok(parsed) = serde_json::from_str::<Value>(tool) {
            let name = parsed
                .get("function")
                .and_then(|function| function.get("name"))
                .or_else(|| parsed.get("name"))
                .and_then(Value::as_str);
            if let Some(name) = name {
                names.push(format!("\"{name}\""));
            }
        }
    }
    if names.is_empty() {
        return None;
    }
    let alternatives = names.join(" | ");
    Some(format!(
        r#"root ::= tool-call ("\n" tool-call)*
tool-call ::= "<tool_call>\n<function=" tool-name ">\n" parameter* "</function>\n</tool_call>"
parameter ::= "<parameter=" parameter-name ">\n" parameter-value "\n</parameter>\n"
parameter-name ::= [A-Za-z0-9_.-]+
parameter-value ::= ([^<] | "<" [^/])*
tool-name ::= {alternatives}"#
    ))
}

/// A `<function=NAME><parameter=K>V</parameter>…</function>` span as the
/// name and its arguments' JSON object; each value JSON where it reads as
/// JSON, and a string where it does not.
pub fn parse_call(span: &str) -> Option<(String, String)> {
    const FUNCTION_OPEN: &str = "<function=";
    const FUNCTION_CLOSE: &str = "</function>";
    const PARAMETER_OPEN: &str = "<parameter=";
    const PARAMETER_CLOSE: &str = "</parameter>";
    let rest = &span[span.find(FUNCTION_OPEN)? + FUNCTION_OPEN.len()..];
    let close = rest.find('>')?;
    let name = rest[..close].trim().to_string();
    let mut body = &rest[close + 1..];
    if let Some(end) = body.rfind(FUNCTION_CLOSE) {
        body = &body[..end];
    }
    let mut arguments = serde_json::Map::new();
    while let Some(at) = body.find(PARAMETER_OPEN) {
        let rest = &body[at + PARAMETER_OPEN.len()..];
        let close = rest.find('>')?;
        let key = rest[..close].trim().to_string();
        let value = &rest[close + 1..];
        let end = value.find(PARAMETER_CLOSE)?;
        let text = value[..end].strip_prefix('\n').unwrap_or(&value[..end]);
        let text = text.strip_suffix('\n').unwrap_or(text);
        let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
        arguments.insert(key, parsed);
        body = &value[end + PARAMETER_CLOSE.len()..];
    }
    Some((name, Value::Object(arguments).to_string()))
}

/// JSON as the reference template writes it: Jinja's `tojson`, which is
/// Python's `json.dumps` with `", "` and `": "` between items, keys in the
/// order they came, and non-ASCII text as it is.
pub fn tojson(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// A JSON document re-written as `tojson` writes it; text that is not JSON
/// stays as it is.
pub fn retojson(text: &str) -> String {
    serde_json::from_str::<Value>(text).map_or_else(|_| text.to_string(), |v| tojson(&v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_is_written_as_tojson_writes_it() {
        assert_eq!(
            retojson(
                r#"{"type":"function","function":{"name":"f","required":["a","b"],"x":1.5,"é":"ü"}}"#
            ),
            r#"{"type": "function", "function": {"name": "f", "required": ["a", "b"], "x": 1.5, "é": "ü"}}"#
        );
        assert_eq!(retojson("not json"), "not json");
        assert_eq!(retojson("{}"), "{}");
        assert_eq!(retojson("[]"), "[]");
    }

    #[test]
    fn a_call_reads_back_with_json_values_where_they_read() {
        let call = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                    <parameter=days>\n3\n</parameter>\n</function>";
        assert_eq!(
            parse_call(call),
            Some(("get_weather".into(), r#"{"city":"Paris","days":3}"#.into()))
        );
    }

    #[test]
    fn a_call_is_written_in_the_templates_syntax() {
        assert_eq!(
            call_text("f", r#"{"a":"x","b":[1,2]}"#),
            "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=b>\n[1, 2]\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn reasoning_splits_where_the_block_closes() {
        assert_eq!(
            split_reasoning("<think>\nhm\n</think>\n\nfour"),
            ("hm", "four")
        );
        assert_eq!(split_reasoning(" four "), ("", "four"));
    }
}
