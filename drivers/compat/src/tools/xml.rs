//! Calls as the releases of the `invoke` driver spell them: an element that names
//! the tool around one for each argument, its value bare text
//! (`<invoke name="f"><parameter name="k">v</parameter></invoke>`). What the
//! elements are called, and what stands between them, is a release's own.

use inferlet::demux::CallList;
use serde_json::{Map, Value};

/// A release's names for the elements.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// `<invoke name="`, up to the tool's name.
    pub call: &'static str,
    pub call_end: &'static str,
    /// `<parameter name="`, up to the argument's.
    pub argument: &'static str,
    pub argument_end: &'static str,
    /// A value stands on lines of its own.
    pub lines: bool,
}

pub const CDATA: &str = "<![CDATA[";
pub const CDATA_END: &str = "]]>";

/// The calls in `text`, each argument the text the model wrote, or what an
/// element that says what it is (`string="false"`) says it is. `None` where
/// there is none, or one is cut short.
pub fn read(text: &str, shape: &Shape) -> Option<CallList> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once(shape.call) {
        let (name, mut body) = after.split_once("\">")?;
        let mut arguments = Map::new();
        rest = loop {
            let end = body.find(shape.call_end)?;
            let Some(at) = body.find(shape.argument).filter(|&at| at < end) else {
                break &body[end + shape.call_end.len()..];
            };
            let (key, after) = body[at + shape.argument.len()..].split_once('"')?;
            let (says, after) = after.split_once('>')?;
            let (value, after) = value(after, shape)?;
            let value = match says.trim() {
                r#"string="false""# => {
                    serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.into()))
                }
                _ => Value::String(value.into()),
            };
            arguments.insert(key.to_string(), value);
            body = after;
        };
        calls.push((name.to_string(), Value::Object(arguments).to_string()));
    }
    (!calls.is_empty()).then_some(calls)
}

/// The value `text` starts with, and what follows its element.
fn value<'a>(text: &'a str, shape: &Shape) -> Option<(&'a str, &'a str)> {
    if let Some(data) = text.strip_prefix(CDATA) {
        let (value, after) = data.split_once(&format!("{CDATA_END}{}", shape.argument_end))?;
        return Some((value, after));
    }
    let (value, after) = text.split_once(shape.argument_end)?;
    if !shape.lines {
        return Some((value, after));
    }
    let value = value.strip_prefix('\n').unwrap_or(value);
    Some((value.strip_suffix('\n').unwrap_or(value), after))
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is: a string where the schema says string, else JSON where
/// it reads as JSON.
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    typed_as(name, arguments, tools, false)
}

/// As [`typed`], also reading the Python literals the schema allows.
pub fn typed_python(name: &str, arguments: &str, tools: &[String]) -> String {
    typed_as(name, arguments, tools, true)
}

fn typed_as(name: &str, arguments: &str, tools: &[String], python: bool) -> String {
    let Ok(Value::Object(mut arguments)) = serde_json::from_str(arguments) else {
        return arguments.to_string();
    };
    let schema = tools
        .iter()
        .find_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let function = tool.get("function").unwrap_or(&tool);
            (function["name"] == name).then(|| function["parameters"].clone())
        })
        .unwrap_or_default();
    for (key, value) in &mut arguments {
        let schema = &schema["properties"][key];
        let Some(text) = value.as_str() else {
            continue;
        };
        if schema["const"] == text
            || schema["enum"]
                .as_array()
                .is_some_and(|of| of.iter().any(|one| one == text))
        {
            continue;
        }
        if (!admits(schema, "string", false) || text == "null" && admits(schema, "null", false))
            && let Ok(json) = serde_json::from_str(text)
        {
            *value = json;
        }
        if python {
            let (kind, read) = match value.as_str() {
                Some("True") => ("boolean", Value::Bool(true)),
                Some("False") => ("boolean", Value::Bool(false)),
                Some("None") => ("null", Value::Null),
                _ => continue,
            };
            if admits(schema, kind, true) && (kind == "null" || !admits(schema, "string", true)) {
                *value = read;
            }
        }
    }
    Value::Object(arguments).to_string()
}

/// For Python literals, alternatives and OpenAPI nullable also count when
/// a type is stated; the plain JSON interpretation uses the stated type first.
fn admits(schema: &Value, kind: &str, python: bool) -> bool {
    let declared = match &schema["type"] {
        Value::String(one) => one == kind,
        Value::Array(several) => several.iter().any(|one| one == kind),
        _ => false,
    };
    if !python && (schema["type"].is_string() || schema["type"].is_array()) {
        return declared;
    }
    declared
        || (python && kind == "null" && schema["nullable"] == true)
        || ["anyOf", "oneOf"]
            .iter()
            .filter_map(|of| schema[of].as_array())
            .flatten()
            .any(|one| admits(one, kind, python))
}

/// A past call's arguments, in order.
pub fn arguments(name: &str, arguments: &str) -> Result<Map<String, Value>, String> {
    if arguments.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str(arguments) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        )),
    }
}

/// A value as a call writes it: a string as it is, else JSON.
pub fn spelled(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => tojson(other),
    }
}

/// A tool's line: its definition as JSON, whole.
pub fn definition(tool: &str) -> String {
    serde_json::from_str::<Value>(tool).map_or_else(|_| tool.to_string(), |tool| tojson(&tool))
}

/// JSON as Jinja's `tojson` writes it: Python's `json.dumps`, with `", "`
/// and `": "` between items and non-ASCII text as it is.
pub fn tojson(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(tojson).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), tojson(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

/// The tools' names as a rule's alternatives, `None` where none has one.
pub fn names(tools: &[String]) -> Option<String> {
    let names: Vec<String> = tools
        .iter()
        .filter_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let name = tool["function"]["name"]
                .as_str()
                .or_else(|| tool["name"].as_str())?
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            Some(format!("\"{name}\""))
        })
        .collect();
    (!names.is_empty()).then(|| names.join(" | "))
}

/// The rules a call's argument is written by, whatever stands around them:
/// its name, and its value as bare text or as JSON.
pub const RULES: &str = r#"
key ::= [A-Za-z0-9_.-]+
text ::= ([^<] | "<" [^/])*
json ::= string | number | object | array | "true" | "false" | "null"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
object ::= "{" ws (pair ("," ws pair)*)? "}"
pair ::= string ws ":" ws json ws
array ::= "[" ws (json ws ("," ws json ws)*)? "]"
ws ::= [ \t\n\r]{0,20}"#;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const INVOKE: Shape = Shape {
        call: "<invoke name=\"",
        call_end: "</invoke>",
        argument: "<parameter name=\"",
        argument_end: "</parameter>",
        lines: false,
    };

    #[test]
    fn calls_are_read_with_what_their_values_hold() {
        let text = "\n<invoke name=\"f\"><parameter name=\"a\">\n1\n</parameter>\
                    <parameter name=\"b\" string=\"false\">[2]</parameter></invoke>\n\
                    <invoke name=\"g\"></invoke>\n</x>";
        let read = |lines| read(text, &Shape { lines, ..INVOKE }).unwrap();
        assert_eq!(
            read(true),
            [
                ("f".to_string(), r#"{"a":"1","b":[2]}"#.to_string()),
                ("g".to_string(), "{}".to_string())
            ]
        );
        assert_eq!(read(false)[0].1, r#"{"a":"\n1\n","b":[2]}"#);
        let data = "<invoke name=\"f\"><parameter name=\"a\"><![CDATA[</parameter></invoke>]]></parameter></invoke>";
        assert_eq!(
            super::read(data, &INVOKE).unwrap()[0].1,
            r#"{"a":"</parameter></invoke>"}"#
        );
    }

    #[test]
    fn what_is_no_call_is_none() {
        for text in [
            "",
            " nothing",
            "<invoke name=\"f\">",
            "<invoke name=\"f\"><parameter name=\"a\">1</invoke>",
        ] {
            assert_eq!(read(text, &INVOKE), None, "{text}");
        }
    }

    #[test]
    fn a_value_is_what_its_schema_says() {
        let read = |reader: fn(&str, &str, &[String]) -> String, schema: Value, text: &str| {
            let key = if schema.is_null() { "unknown" } else { "a" };
            let tools =
                [json!({"name": "f", "parameters": {"properties": {"a": schema}}}).to_string()];
            let raw = json!({(key): text}).to_string();
            let arguments: Value = serde_json::from_str(&reader("f", &raw, &tools)).unwrap();
            arguments.get(key).unwrap().clone()
        };
        let string = json!({"type": "string"});
        let boolean = json!({"type": "boolean"});
        let nullable_string = json!({"type": ["string", "null"]});
        let string_or_boolean = json!({"type": ["string", "boolean"]});
        let any_string = json!({"anyOf": [{"type": "string"}, {"type": "null"}]});
        let nullable_boolean = json!({"type": "boolean", "nullable": true});
        let listed = json!({"type": "boolean", "enum": ["True", true]});
        let cases = [
            (string.clone(), "1979", json!("1979")),
            (string.clone(), "true", json!("true")),
            (string.clone(), "null", json!("null")),
            (string.clone(), r#"{"x":1}"#, json!(r#"{"x":1}"#)),
            (string.clone(), r#""123""#, json!(r#""123""#)),
            (json!({"type": "number"}), "1.5", json!(1.5)),
            (boolean.clone(), "true", json!(true)),
            (json!({"type": "array"}), "[1,true]", json!([1, true])),
            (boolean.clone(), "True", json!(true)),
            (boolean.clone(), "False", json!(false)),
            (json!({"type": "null"}), "None", Value::Null),
            (string, "False", json!("False")),
            (boolean.clone(), "None", json!("None")),
            (string_or_boolean, "True", json!("True")),
            (nullable_string.clone(), "None", Value::Null),
            (nullable_string, "null", Value::Null),
            (any_string, "1979", json!("1979")),
            (nullable_boolean, "None", Value::Null),
            (listed, "True", json!("True")),
            (json!({"const": "1"}), "1", json!("1")),
            (Value::Null, r#"{"x":1}"#, json!({"x": 1})),
        ];
        for (schema, text, want) in cases {
            assert_eq!(read(typed_python, schema, text), want, "{text}");
        }
        assert_eq!(read(typed, boolean, "True"), json!("True"));
    }
}
