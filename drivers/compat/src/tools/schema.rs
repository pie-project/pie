//! What the chat formats share of a tool's JSON: written as their templates
//! write it, a past call's arguments, and what a schema says of a value.

use serde_json::{Map, Value};

/// JSON as Jinja's `tojson` writes it: Python's `json.dumps`, with `", "`
/// and `": "` between items, keys in the order they came and non-ASCII text
/// as it is.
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

/// A JSON document re-written as [`tojson`] writes it; text that is not JSON
/// stays as it is.
pub fn retojson(text: &str) -> String {
    serde_json::from_str(text).map_or_else(|_| text.to_string(), |v| tojson(&v))
}

/// What Jinja takes for true, as Python does.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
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

/// Whether a schema allows a value of `kind`, by its type, its types, or any
/// of its alternatives.
pub fn admits(schema: &Value, kind: &str) -> bool {
    match &schema["type"] {
        Value::String(one) => one == kind,
        Value::Array(several) => several.iter().any(|one| one == kind),
        _ => ["anyOf", "oneOf"]
            .iter()
            .filter_map(|of| schema[of].as_array())
            .flatten()
            .any(|one| admits(one, kind)),
    }
}

/// Whether `text` is a string to its schema: one of the strings it lists, or
/// any where it allows strings and `text` is not the `null` of one that
/// allows that too.
pub fn is_string(text: &str, schema: &Value) -> bool {
    lists(text, schema) || (admits(schema, "string") && !(text == "null" && admits(schema, "null")))
}

/// Whether a schema lists the string `text` among the values it allows.
pub fn lists(text: &str, schema: &Value) -> bool {
    schema["const"] == text
        || schema["enum"]
            .as_array()
            .is_some_and(|of| of.iter().any(|one| one == text))
}

/// The schema of the arguments of `name`, as `tools` declare it.
pub fn parameters(name: &str, tools: &[String]) -> Value {
    tools
        .iter()
        .find_map(|tool| {
            let tool: Value = serde_json::from_str(tool).ok()?;
            let function = tool.get("function").unwrap_or(&tool);
            (function["name"] == name).then(|| function["parameters"].clone())
        })
        .unwrap_or_default()
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is: a string where the schema says string, else JSON where
/// it reads as JSON.
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    typed_by(name, arguments, tools, |text, schema| {
        (!is_string(text, schema))
            .then(|| serde_json::from_str(text).ok())
            .flatten()
    })
}

/// [`typed`], a text as `read` has it under its schema (null where the tool
/// declares none), and a string where it has nothing.
pub fn typed_by(
    name: &str,
    arguments: &str,
    tools: &[String],
    read: impl Fn(&str, &Value) -> Option<Value>,
) -> String {
    let Ok(Value::Object(mut arguments)) = serde_json::from_str(arguments) else {
        return arguments.to_string();
    };
    let schema = parameters(name, tools);
    for (key, value) in &mut arguments {
        if let Some(read) = value
            .as_str()
            .and_then(|text| read(text, &schema["properties"][key]))
        {
            *value = read;
        }
    }
    Value::Object(arguments).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_value_is_what_its_schema_says() {
        let tools = [
            json!({"function": {"name": "f", "parameters": {"properties": {
                "a": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "b": {"type": ["string", "null"]},
                "c": {"type": ["integer", "null"]},
                "d": {"enum": ["1", 2]},
            }}}})
            .to_string(),
        ];
        assert_eq!(
            typed(
                "f",
                r#"{"a":"02139","b":"null","c":"7","d":"1","e":"{\"x\":1}","g":"a b"}"#,
                &tools
            ),
            r#"{"a":"02139","b":null,"c":7,"d":"1","e":{"x":1},"g":"a b"}"#
        );
    }
}
