//! A tool's JSON schema as the TypeScript type GigaChat's template writes it
//! (`json_schema_to_typescript`): its properties a line each, with what
//! TypeScript cannot say in comments above.

use serde_json::{Map, Value, json};

/// The keywords written as comments.
const NOTED: [&str; 14] = [
    "format",
    "maxItems",
    "maximum",
    "minItems",
    "minimum",
    "pattern",
    "minLength",
    "maxLength",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "minProperties",
    "maxProperties",
];

/// `tools`, each a function, as the declarations of one namespace.
pub fn namespace(tools: &[&Value]) -> String {
    let mut out = String::from("namespace functions {\n");
    for tool in tools {
        if let Some(description) = tool["description"].as_str() {
            comment(&mut out, "", description);
        }
        let typed = |of: &str| {
            let schema = &tool[of];
            let has = schema["properties"]
                .as_object()
                .is_some_and(|p| !p.is_empty());
            has.then(|| ts(schema, "  ", schema, &[]))
        };
        out.push_str(&format!(
            "type {} = ({}) => {};\n\n",
            text(&tool["name"]),
            typed("parameters").map_or_else(String::new, |t| format!("_: {t}")),
            typed("return_parameters").unwrap_or_else(|| "any".into()),
        ));
    }
    out.push_str("} // namespace functions");
    out
}

/// Each line of `text` that is not blank, commented.
fn comment(out: &mut String, indent: &str, text: &str) {
    for line in text.split('\n').filter(|line| !line.trim().is_empty()) {
        out.push_str(&format!("{indent}// {line}\n"));
    }
}

/// `schema` as a type. `chain` is the references it was reached through: one
/// that comes round again is `any`.
fn ts(schema: &Value, indent: &str, root: &Value, chain: &[&str]) -> String {
    let Some(map) = schema.as_object() else {
        return "any".into();
    };
    let each = |of: &Value| -> Vec<String> {
        let list = of.as_array().into_iter().flatten();
        list.map(|one| ts(one, indent, root, chain)).collect()
    };
    if let Some(reference) = schema["$ref"].as_str() {
        let at = reference.strip_prefix('#').filter(|at| at.starts_with('/'));
        let to = at.and_then(|at| root.pointer(at));
        return match to {
            Some(to) if to.is_object() && !chain.contains(&reference) => {
                let mut chain = chain.to_vec();
                chain.push(reference);
                ts(to, indent, root, &chain)
            }
            _ => "any".into(),
        };
    }
    for (of, sign) in [("anyOf", " | "), ("oneOf", " | "), ("allOf", " & ")] {
        if schema[of].is_array() {
            let parts = each(&schema[of]);
            let parts: Vec<String> = parts.iter().map(|part| format!("({part})")).collect();
            return parts.join(sign);
        }
    }
    if let Some(types) = schema["type"].as_array() {
        let parts: Vec<String> = types
            .iter()
            .map(|one| format!("({})", ts(&member(map, one), indent, root, chain)))
            .collect();
        return parts.join(" | ");
    }
    let has_properties = schema["properties"].is_object();
    let literals = |of: &Value| -> Vec<String> {
        let list = of.as_array().into_iter().flatten();
        list.map(literal).collect()
    };
    match schema["type"].as_str() {
        None if map.contains_key("const") && !has_properties => constant(&schema["const"]),
        None if full(&schema["enum"]) && !has_properties => literals(&schema["enum"]).join(" | "),
        Some("object" | "dict") => object(schema, indent, root, chain),
        None if has_properties => object(schema, indent, root, chain),
        Some("string" | "number" | "integer" | "int" | "float") if map.contains_key("const") => {
            constant(&schema["const"])
        }
        Some("string") if full(&schema["enum"]) => {
            let strings = schema["enum"].as_array().into_iter().flatten();
            let strings = strings.filter(|one| one.is_string()).map(literal);
            strings.collect::<Vec<_>>().join(" | ")
        }
        Some("string") => match schema["format"].as_str() {
            Some("date-time" | "date") => "Date".into(),
            _ => "string".into(),
        },
        Some("number" | "integer" | "int" | "float") if full(&schema["enum"]) => {
            let numbers = schema["enum"].as_array().into_iter().flatten();
            numbers.map(text).collect::<Vec<_>>().join(" | ")
        }
        Some("integer" | "int") => "integer".into(),
        Some("number" | "float") => "number".into(),
        Some("boolean") => match schema["const"].as_bool() {
            Some(value) => value.to_string(),
            None => "boolean".into(),
        },
        Some("null") => "null".into(),
        Some("array") => {
            let items = &schema["items"];
            if schema["prefixItems"].is_array() {
                format!("[{}]", each(&schema["prefixItems"]).join(", "))
            } else if items.is_array() {
                format!("[{}]", each(items).join(", "))
            } else if items.is_object() {
                format!("({})[]", ts(items, indent, root, chain))
            } else {
                "Array<any>".into()
            }
        }
        _ if schema["not"].is_object() => "unknown".into(),
        _ => "any".into(),
    }
}

/// The schema of one of a schema's several types: what of it that type reads.
fn member(schema: &Map<String, Value>, one: &Value) -> Value {
    let keys: &[&str] = match one.as_str() {
        Some("string") => &["const", "enum", "format"],
        Some("number" | "integer" | "int" | "float") => &["const", "enum"],
        Some("boolean") => &["const"],
        Some("object" | "dict") => &["properties", "required", "additionalProperties"],
        Some("array") => &["prefixItems", "items"],
        Some("null") => &[],
        _ => return json!({}),
    };
    let mut of = Map::new();
    of.insert("type".into(), one.clone());
    for key in keys {
        if let Some(value) = schema.get(*key) {
            of.insert((*key).into(), value.clone());
        }
    }
    Value::Object(of)
}

fn object(schema: &Value, indent: &str, root: &Value, chain: &[&str]) -> String {
    const REST: &str = "[key: string]";
    let any = json!({"type": "any"});
    let mut properties: Vec<(&str, &Value)> = schema["properties"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    match &schema["additionalProperties"] {
        Value::Bool(true) => properties.push((REST, &any)),
        more if more.is_object() => properties.push((REST, more)),
        _ => {}
    }
    let required = |key: &str| {
        let list = schema["required"].as_array().into_iter().flatten();
        key == REST || list.into_iter().any(|one| one == key)
    };
    let mut out = String::from("{\n");
    for (key, value) in properties {
        if let Some(description) = value["description"].as_str() {
            comment(&mut out, indent, description);
        }
        for (noted, what) in value.as_object().into_iter().flatten() {
            if NOTED.contains(&noted.as_str()) && !what.is_null() {
                out.push_str(&format!("{indent}// {noted}: {}\n", literal(what)));
            }
        }
        let of = ts(value, &format!("{indent}  "), root, chain);
        let optional = if required(key) { "" } else { "?" };
        out.push_str(&format!("{indent}{key}{optional}: {of},"));
        // The template reads the key under this spelling too.
        if let Some(default) = value.get("default").or_else(|| value.get("defalut_value")) {
            out.push_str(&format!(" // default: {}", literal(default)));
        }
        out.push('\n');
    }
    out.push_str(&indent[..indent.len().saturating_sub(2)]);
    out.push('}');
    out
}

/// Whether a list holds anything.
fn full(list: &Value) -> bool {
    list.as_array().is_some_and(|list| !list.is_empty())
}

fn constant(value: &Value) -> String {
    match value {
        Value::Bool(value) => value.to_string(),
        Value::Null => "null".into(),
        Value::Array(_) | Value::Object(_) => "any".into(),
        scalar => literal(scalar),
    }
}

/// A string in quotes, anything else as Python prints it.
fn literal(value: &Value) -> String {
    match value {
        Value::String(text) => format!("\"{text}\""),
        other => text(other),
    }
}

/// A value as Python's `str` writes it.
fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr(other),
    }
}

fn repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(text) => {
            let quote = if text.contains('\'') && !text.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::from(quote);
            for c in text.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(key, value)| {
                    format!("{}: {}", repr(&Value::String(key.clone())), repr(value))
                })
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}
