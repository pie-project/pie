//! Qwen 4's chat protocol as the release's own encoder writes it
//! (`encoding_qwen4.py` of `Qwen/Qwen4-35B-A3B`), piece for piece: every
//! conversation opens on a system turn that states the reasoning effort and
//! describes the tools; the request's own system messages, the turns and
//! each tool result follow as turns of their own; an assistant turn is one
//! tight `<think>…</think>` block, its answer and its calls, nothing between
//! them.
//!
//! A prompt is a list of [`Piece`]s, each the protocol's own text or a
//! message's, cut where the encoder cuts it, so a piece's tokens are the
//! encoder's.

pub mod demux;
pub mod forced;
pub mod prompt;

use inferlet::pieces::Mark;
use serde_json::Value;

/// Encodes a run of text, its marks kept ([`inferlet::pieces::encode_marked`]).
pub type Encode = fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>;

pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
const TURN_END: &str = "<|im_end|>\n";

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const CALL_FORMAT: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

/// One run of a prompt's text, encoded on its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    /// The protocol's own: the control tokens it spells are meant.
    Control(String),
    /// A message's, a tool's or a call's: a control token it spells is
    /// text.
    Data(String),
}

impl Piece {
    pub fn text(&self) -> &str {
        match self {
            Self::Control(text) | Self::Data(text) => text,
        }
    }

    /// The piece's tokens, by the model's `encode`.
    ///
    /// # Errors
    ///
    /// What `encode` refuses.
    pub fn encode(&self, encode: Encode) -> Result<Vec<u32>, String> {
        match self {
            Self::Control(text) | Self::Data(text) if text.is_empty() => Ok(Vec::new()),
            Self::Control(text) => encode(&[(Mark::Control, text)]),
            Self::Data(text) => encode(&[(Mark::Data, text)]),
        }
    }
}

fn control(text: impl Into<String>) -> Piece {
    Piece::Control(text.into())
}

fn data(text: impl Into<String>) -> Piece {
    Piece::Data(text.into())
}

/// The opening turn: the reasoning effort, then the tools.
pub fn open(effort: &str, tools: &[String]) -> Vec<Piece> {
    let mut out = vec![
        control("<|im_start|>system\n"),
        data(format!("Reasoning effort is set to {effort}.")),
    ];
    if !tools.is_empty() {
        out.extend([control("\n\n"), control(TOOLS_HEAD)]);
        for tool in tools {
            out.extend([data(tool_schema(tool)), control("\n")]);
        }
        out.extend([
            control(TOOLS_TAIL),
            control(format!("{TOOL_CALL_OPEN}\n")),
            data(CALL_FORMAT),
            control(TOOL_CALL_CLOSE),
        ]);
    }
    out.push(control(TURN_END));
    out
}

/// A system message: each of its texts is a piece of its own, as in every
/// turn.
pub fn system<'a>(texts: impl Iterator<Item = &'a str>) -> Vec<Piece> {
    let mut out = vec![control("<|im_start|>system\n")];
    out.extend(texts.map(data));
    out.push(control(TURN_END));
    out
}

/// A user turn's head and end; its texts ([`text`]) and pictures go between
/// them in the order sent.
pub fn user() -> [Piece; 2] {
    [control("<|im_start|>user\n"), control(TURN_END)]
}

pub fn text(text: &str) -> Piece {
    data(text)
}

/// One tool result.
pub fn result<'a>(texts: impl Iterator<Item = &'a str>) -> Vec<Piece> {
    let mut out = vec![control("<|im_start|>tool\n")];
    out.extend(texts.map(data));
    out.push(control(format!("\n{TURN_END}")));
    out
}

/// An answer's texts without the spaces around the whole: a text of spaces
/// alone at either end is emptied, and the next one trimmed.
fn trimmed<'a>(texts: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut texts: Vec<&str> = texts.collect();
    for text in texts.iter_mut() {
        *text = text.trim_start();
        if !text.is_empty() {
            break;
        }
    }
    for text in texts.iter_mut().rev() {
        *text = text.trim_end();
        if !text.is_empty() {
            break;
        }
    }
    texts
}

/// An assistant turn: its reasoning (an empty block where it had none), its
/// answer and its calls, each a name and its arguments' JSON; an error names
/// a call whose arguments are not a JSON object.
pub fn assistant<'a>(
    reasoning: &str,
    answer: impl Iterator<Item = &'a str>,
    calls: &[(&str, &str)],
) -> Result<Vec<Piece>, String> {
    let mut out = vec![
        control("<|im_start|>assistant\n"),
        control("<think>"),
        data(reasoning.trim()),
        control("</think>"),
    ];
    out.extend(trimmed(answer).into_iter().map(data));
    for (name, arguments) in calls {
        out.extend([
            control(format!("{TOOL_CALL_OPEN}\n")),
            data(call_body(name, arguments)?),
            control(TOOL_CALL_CLOSE),
        ]);
    }
    out.extend([control("<|im_end|>"), control("\n")]);
    Ok(out)
}

/// The generation cue: inside an open thinking block, or past an empty one
/// with thinking off.
pub fn cue(thinking: bool) -> Vec<Piece> {
    let mut out = vec![control("<|im_start|>assistant\n"), control("<think>")];
    if !thinking {
        out.push(control("</think>"));
    }
    out
}

/// A tool as the encoder describes it: a function schema given bare is
/// wrapped as one.
fn tool_schema(tool: &str) -> String {
    let Ok(tool) = serde_json::from_str::<Value>(tool) else {
        return tool.to_string();
    };
    let wrap = |function: &Value| serde_json::json!({"type": "function", "function": function});
    match tool.get("function") {
        Some(_) if tool["type"] == "function" => tojson(&tool),
        Some(function) => tojson(&wrap(function)),
        None => tojson(&wrap(&tool)),
    }
}

/// What a call holds between its `<tool_call>` tokens, past the newline.
fn call_body(name: &str, arguments: &str) -> Result<String, String> {
    let mut text = format!("<function={name}>\n");
    for (key, value) in pairs(name, arguments)? {
        let value = match value {
            Value::String(s) => s,
            other => tojson(&other),
        };
        text.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    text.push_str("</function>\n");
    Ok(text)
}

/// A call's arguments in order: an object's, or a list of objects' one
/// after the other.
fn pairs(name: &str, arguments: &str) -> Result<Vec<(String, Value)>, String> {
    if arguments.trim().is_empty() {
        return Ok(Vec::new());
    }
    let not = |what: String| format!("the arguments of the call to `{name}` are {what}");
    match serde_json::from_str(arguments) {
        Err(e) => Err(not(format!("not JSON: {e}"))),
        Ok(Value::Null) => Ok(Vec::new()),
        Ok(Value::Object(map)) => Ok(map.into_iter().collect()),
        Ok(Value::Array(items)) => {
            let mut out = Vec::new();
            for item in items {
                match item {
                    Value::Object(map) => out.extend(map),
                    other => return Err(not(format!("a list holding {other}, not an object"))),
                }
            }
            Ok(out)
        }
        Ok(other) => Err(not(format!("{other}, not an object"))),
    }
}

/// The grammar of a call to one of `tools` between its `<tool_call>` tokens;
/// none where no tool has a name.
pub fn call_grammar(tools: &[String]) -> Option<String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let name = tool
                .get("function")
                .and_then(|function| function.get("name"))
                .or_else(|| tool.get("name"))?
                .as_str()?;
            let name = name.replace('\\', "\\\\").replace('"', "\\\"");
            Some(format!("\"{name}\""))
        })
        .collect();
    if names.is_empty() {
        return None;
    }
    let names = names.join(" | ");
    Some(format!(
        r#"root ::= "\n<function=" tool-name ">\n" parameter* "</function>\n"
parameter ::= "<parameter=" parameter-name ">\n" parameter-value "\n</parameter>\n"
parameter-name ::= [A-Za-z0-9_.-]+
parameter-value ::= ([^<] | "<" [^/])*
tool-name ::= {names}"#
    ))
}

/// A call between its `<tool_call>` tokens as its name and its arguments'
/// JSON object, read as the encoder's `parse_assistant_response_ids` reads
/// it: each value JSON where it reads as JSON, and a string where it does
/// not. A value runs to the first `</parameter>` on a line of its own, so
/// one that spells it mid-line is whole.
pub fn parse_call(span: &str) -> Option<(String, String)> {
    let span = after_newline(span)?.strip_prefix("<function=")?;
    let (name, body) = split_line(span)?;
    let mut body = before_newline(body)?.strip_suffix("</function>")?;
    let mut arguments = serde_json::Map::new();
    let mut opened = true; // at the body's start, a line's start
    while let Some(at) = body.find("<parameter=") {
        let starts_line = (at == 0 && opened) || body[..at].ends_with('\n');
        let rest = &body[at + "<parameter=".len()..];
        if !starts_line {
            body = rest;
            opened = false;
            continue;
        }
        let Some((key, value)) = split_line(rest) else {
            break;
        };
        let Some(end) = value.find("\n</parameter>") else {
            break;
        };
        let text = value[..end].strip_suffix('\r').unwrap_or(&value[..end]);
        let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()));
        arguments.insert(key.to_string(), parsed);
        body = &value[end + "\n</parameter>".len()..];
        opened = false;
    }
    Some((name.to_string(), Value::Object(arguments).to_string()))
}

fn after_newline(text: &str) -> Option<&str> {
    text.strip_prefix("\r\n")
        .or_else(|| text.strip_prefix('\n'))
}

fn before_newline(text: &str) -> Option<&str> {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
}

/// A tag's text up to the `>` that ends its line, and what follows the line.
fn split_line(text: &str) -> Option<(&str, &str)> {
    text.match_indices('>')
        .find_map(|(at, _)| Some((&text[..at], after_newline(&text[at + 1..])?)))
}

/// JSON as Python's `json.dumps(ensure_ascii=False)` writes it: `", "` and
/// `": "` between items, keys in the order they came.
fn tojson(value: &Value) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_reads_back_as_the_encoder_reads_it() {
        let read = |span: &str| parse_call(span).map(|(n, a)| format!("{n} {a}"));
        let call = |body: &str| format!("\n<function=f>\n{body}</function>\n");
        for (body, want) in [
            ("", "f {}"),
            (
                "<parameter=a>\nx\n</parameter>\n<parameter=b>\n3\n</parameter>\n",
                r#"f {"a":"x","b":3}"#,
            ),
            ("<parameter=a>\n\n</parameter>\n", r#"f {"a":""}"#),
            (
                "<parameter=a>\nsay </parameter> or <parameter=b>\n</parameter>\n",
                r#"f {"a":"say </parameter> or <parameter=b>"}"#,
            ),
            (
                "<parameter=a>\r\n{\"k\": [1]}\r\n</parameter>\r\n",
                r#"f {"a":{"k":[1]}}"#,
            ),
            ("<parameter=a>\nnever closed\n", "f {}"),
        ] {
            assert_eq!(read(&call(body)).as_deref(), Some(want), "{body:?}");
        }
        assert_eq!(read("<function=f>\n</function>\n"), None);
        assert_eq!(read("\n<function=f>\n"), None);
    }

    #[test]
    fn arguments_that_are_no_object_are_refused_by_the_calls_name() {
        assert!(pairs("f", "{oops").unwrap_err().contains("`f`"));
        assert!(pairs("f", "3").is_err());
        assert!(pairs("f", "[1]").is_err());
        assert_eq!(pairs("f", " ").unwrap(), []);
        let listed = pairs("f", r#"[{"a":1},{"a":2}]"#).unwrap();
        assert_eq!(listed.len(), 2);
    }
}
