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

/// Where a schema holds those a value may be of; `allOf` is how some writers
/// wrap a lone reference.
const ALTERNATIVES: [&str; 3] = ["anyOf", "oneOf", "allOf"];

/// `schema`, its own and its alternatives' `$ref`s replaced by what they name
/// in `root`.
pub fn followed(schema: &Value, root: &Value) -> Value {
    follow(schema, root, &mut Vec::new()).unwrap_or_default()
}

/// [`followed`], each reference followed once, so a ring of them ends.
fn follow<'a>(schema: &'a Value, root: &'a Value, seen: &mut Vec<&'a str>) -> Option<Value> {
    if let Some(name) = schema["$ref"].as_str() {
        if seen.len() == 64 || seen.contains(&name) {
            return None;
        }
        seen.push(name);
        return follow(root.pointer(name.strip_prefix('#')?)?, root, seen);
    }
    let mut out = schema.clone();
    for of in ALTERNATIVES {
        if let Some(several) = schema[of].as_array() {
            out[of] = (several.iter().filter_map(|one| follow(one, root, seen))).collect();
        }
    }
    Some(out)
}

/// Whether a schema allows a value of `kind`, by its type, its types, or any
/// of its alternatives; OpenAPI's `nullable` allows null.
pub fn admits(schema: &Value, kind: &str) -> bool {
    match &schema["type"] {
        _ if kind == "null" && schema["nullable"] == true => true,
        Value::String(one) => one == kind,
        Value::Array(several) => several.iter().any(|one| one == kind),
        _ => ALTERNATIVES
            .iter()
            .filter_map(|of| schema[of].as_array())
            .flatten()
            .any(|one| admits(one, kind)),
    }
}

/// What `text` is to its schema, `None` where a string: one the schema lists,
/// or any where it allows strings. A boolean or a null it allows is read ahead
/// of those, in JSON's spelling or in Python's, as some templates write them.
pub fn read(text: &str, schema: &Value) -> Option<Value> {
    match text {
        _ if lists(text, schema) => None,
        "True" | "true" if admits(schema, "boolean") => Some(Value::Bool(true)),
        "False" | "false" if admits(schema, "boolean") => Some(Value::Bool(false)),
        "None" | "null" if admits(schema, "null") => Some(Value::Null),
        _ if admits(schema, "string") => None,
        _ => serde_json::from_str(text).ok(),
    }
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
            declared(name, &tool).cloned()
        })
        .unwrap_or_default()
}

/// The schema `tool` declares for `name`: its own, or a namespace's member's,
/// called `namespace.member`.
fn declared<'a>(name: &str, tool: &'a Value) -> Option<&'a Value> {
    if let Some(members) = tool["tools"].as_array() {
        let member = name.strip_prefix(tool["name"].as_str()?)?;
        let member = member.strip_prefix('.')?;
        return members.iter().find_map(|tool| declared(member, tool));
    }
    let function = tool.get("function").unwrap_or(tool);
    (function["name"] == name).then(|| &function["parameters"])
}

/// The arguments of a call to `name`, each text read as what its tool's
/// schema says it is ([`read`]).
pub fn typed(name: &str, arguments: &str, tools: &[String]) -> String {
    typed_by(name, arguments, tools, read)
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
            .and_then(|text| read(text, &followed(&schema["properties"][key], &schema)))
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
                "h": {"type": "boolean"},
                "i": {"type": "integer", "nullable": true},
                "j": {"type": "string"},
            }}}})
            .to_string(),
        ];
        assert_eq!(
            typed(
                "f",
                r#"{"a":"02139","b":"null","c":"7","d":"1","e":"{\"x\":1}","g":"a b","h":"True","i":"None","j":"True"}"#,
                &tools
            ),
            r#"{"a":"02139","b":null,"c":7,"d":"1","e":{"x":1},"g":"a b","h":true,"i":null,"j":"True"}"#
        );
        let space =
            [json!({"type": "namespace", "name": "n", "tools": [serde_json::from_str::<Value>(&tools[0]).unwrap()]}).to_string()];
        assert_eq!(typed("n.f", r#"{"j":"1"}"#, &space), r#"{"j":"1"}"#);
    }
}
