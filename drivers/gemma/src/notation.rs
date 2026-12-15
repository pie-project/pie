//! Gemma 4's notation for tools: what its template declares one as, and
//! the calls it writes and reads. Keys are bare and in order, strings stand
//! between `<|"|>`, and the rest is as JSON has it.

use serde_json::{Map, Value};

use crate::template::QUOTE;

/// `tool` (an OpenAI function, as JSON) as the system turn declares it.
pub fn declaration(tool: &str) -> Result<String, String> {
    let tool: Value = serde_json::from_str(tool).map_err(|e| format!("`tools`: {e}"))?;
    let function = tool["function"]
        .as_object()
        .ok_or("`tools`: a tool gives no `function`")?;
    let text = |key| function.get(key).map(printed).unwrap_or_default();
    let mut out = format!(
        "declaration:{}{{description:{}",
        text("name"),
        quoted(&text("description"))
    );
    if let Some(params) = function.get("parameters").filter(|p| truthy(p)) {
        out.push_str(",parameters:{");
        if let Some(properties) = params["properties"].as_object().filter(|p| !p.is_empty()) {
            out.push_str(&format!(
                "properties:{{{}}},",
                parameters(properties, false)
            ));
        }
        if truthy(&params["required"]) {
            out.push_str(&format!("required:[{}],", names(&params["required"])));
        }
        // The template closes `parameters` with its type.
        if truthy(&params["type"]) {
            out.push_str(&format!("type:{}}}", quoted(&upper(params.get("type")))));
        }
    }
    if let Some(response) = function.get("response") {
        out.push_str(",response:{");
        if truthy(&response["description"]) {
            out.push_str(&format!(
                "description:{},",
                quoted(&printed(&response["description"]))
            ));
        }
        if upper(response.get("type")) == "OBJECT" {
            out.push_str(&format!("type:{}}}", quoted("OBJECT")));
        }
    }
    out.push('}');
    Ok(out.trim().to_string())
}

/// Each property's schema. `bare` is an object's schema with no
/// `properties`, whose other keys the template takes for them.
fn parameters(properties: &Map<String, Value>, bare: bool) -> String {
    const KEYWORDS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let described = sorted(properties)
        .into_iter()
        .filter(|(key, _)| !bare || !KEYWORDS.contains(&key.as_str()))
        .map(|(key, schema)| format!("{key}:{{{}}}", property(schema)));
    described.collect::<Vec<_>>().join(",")
}

fn property(schema: &Value) -> String {
    let mut fields = Vec::new();
    if truthy(&schema["description"]) {
        fields.push(format!(
            "description:{}",
            quoted(&printed(&schema["description"]))
        ));
    }
    let kind = upper(schema.get("type"));
    match kind.as_str() {
        "STRING" if truthy(&schema["enum"]) => {
            fields.push(format!("enum:{}", value(&schema["enum"], true)));
        }
        "ARRAY" => {
            if let Some(items) = schema["items"].as_object().filter(|i| !i.is_empty()) {
                fields.push(format!("items:{{{}}}", array_items(items)));
            }
        }
        _ => {}
    }
    if truthy(&schema["nullable"]) {
        fields.push("nullable:true".into());
    }
    if kind == "OBJECT" {
        if let Some(properties) = schema["properties"].as_object() {
            fields.push(format!("properties:{{{}}}", parameters(properties, false)));
        } else if let Some(schema) = schema.as_object() {
            fields.push(format!("properties:{{{}}}", parameters(schema, true)));
        }
        if truthy(&schema["required"]) {
            fields.push(format!("required:[{}]", names(&schema["required"])));
        }
    }
    fields.push(format!("type:{}", quoted(&kind)));
    fields.join(",")
}

fn array_items(items: &Map<String, Value>) -> String {
    let fields = sorted(items)
        .into_iter()
        .filter(|(_, item)| !item.is_null())
        .map(|(key, item)| match (key.as_str(), item) {
            ("properties", item) => {
                let inner = item.as_object().map(|p| parameters(p, false));
                format!("properties:{{{}}}", inner.unwrap_or_default())
            }
            ("required", item) => format!("required:[{}]", names(item)),
            ("type", Value::Array(kinds)) => {
                let kinds = kinds.iter().map(|k| Value::String(upper(Some(k))));
                format!("type:{}", value(&Value::Array(kinds.collect()), true))
            }
            ("type", item) => format!("type:{}", quoted(&upper(Some(item)))),
            (key, item) => format!("{key}:{}", value(item, true)),
        });
    fields.collect::<Vec<_>>().join(",")
}

/// A past call, between its markers. `arguments` is a JSON object.
pub fn call(name: &str, arguments: &str) -> Result<String, String> {
    let Ok(Value::Object(arguments)) = serde_json::from_str(arguments) else {
        return Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        ));
    };
    Ok(format!(
        "call:{name}{}",
        value(&Value::Object(arguments), false)
    ))
}

/// A value as the template's `format_argument` writes it; `quotes_keys` is
/// its `escape_keys`.
fn value(v: &Value, quotes_keys: bool) -> String {
    match v {
        Value::String(s) => quoted(s),
        Value::Object(map) => {
            let items = sorted(map).into_iter().map(|(key, v)| {
                let key = if quotes_keys {
                    quoted(key)
                } else {
                    key.clone()
                };
                format!("{key}:{}", value(v, quotes_keys))
            });
            format!("{{{}}}", items.collect::<Vec<_>>().join(","))
        }
        Value::Array(items) => {
            let items = items.iter().map(|v| value(v, quotes_keys));
            format!("[{}]", items.collect::<Vec<_>>().join(","))
        }
        Value::Number(n) => number(n),
        Value::Null | Value::Bool(_) => v.to_string(),
    }
}

/// The call a model wrote between its markers: its name, and its arguments
/// as a JSON document. `None` where it is no call.
pub fn parse_call(text: &str) -> Option<(String, String)> {
    let text = text.trim().strip_prefix("call:")?;
    let at = text.find('{')?;
    let mut reader = Reader { rest: &text[at..] };
    let arguments = reader.value()?;
    (reader.rest.trim().is_empty() && !text[..at].trim().is_empty())
        .then(|| (text[..at].trim().to_string(), arguments.to_string()))
}

struct Reader<'a> {
    rest: &'a str,
}

impl Reader<'_> {
    /// Whether `token` comes next, past whitespace; taken if it does.
    fn take(&mut self, token: &str) -> bool {
        self.rest = self.rest.trim_start();
        match self.rest.strip_prefix(token) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    /// The text up to `end`, taken with it.
    fn until(&mut self, end: &str) -> Option<String> {
        let (text, rest) = self.rest.split_once(end)?;
        self.rest = rest;
        Some(text.to_string())
    }

    fn value(&mut self) -> Option<Value> {
        if self.take(QUOTE) {
            return self.until(QUOTE).map(Value::String);
        }
        if self.take("{") {
            let mut map = Map::new();
            while !self.take("}") {
                if !map.is_empty() && !self.take(",") {
                    return None;
                }
                let key = if self.take(QUOTE) {
                    let key = self.until(QUOTE)?;
                    self.take(":").then_some(key)?
                } else {
                    self.until(":")?.trim().to_string()
                };
                map.insert(key, self.value()?);
            }
            return Some(Value::Object(map));
        }
        if self.take("[") {
            let mut items = Vec::new();
            while !self.take("]") {
                if !items.is_empty() && !self.take(",") {
                    return None;
                }
                items.push(self.value()?);
            }
            return Some(Value::Array(items));
        }
        // A number, `true`, `false`, `null`, or a string left unquoted.
        let end = self.rest.find([',', '}', ']'])?;
        let word = self.rest[..end].trim();
        if word.is_empty() {
            return None;
        }
        let read = serde_json::from_str(word).unwrap_or_else(|_| Value::String(word.into()));
        self.rest = &self.rest[end..];
        Some(read)
    }
}

fn quoted(text: &str) -> String {
    format!("{QUOTE}{text}{QUOTE}")
}

fn names(list: &Value) -> String {
    let names = list.as_array().into_iter().flatten();
    names
        .map(|name| quoted(&printed(name)))
        .collect::<Vec<_>>()
        .join(",")
}

/// Jinja's `dictsort`: by key, case aside.
fn sorted(map: &Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut items: Vec<_> = map.iter().collect();
    items.sort_by_key(|(key, _)| key.to_lowercase());
    items
}

/// Whether Python takes it for true.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// `v` printed in capitals, nothing where there is none.
fn upper(v: Option<&Value>) -> String {
    v.map(printed).unwrap_or_default().to_uppercase()
}

/// `v` as Jinja prints it: Python's `str`.
fn printed(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => repr(other),
    }
}

fn repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => number(n),
        Value::String(s) => {
            let quote = if s.contains('\'') && !s.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::from(quote);
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => out.extend(['\\', c]),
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
                .map(|(k, v)| format!("{}: {}", repr(&Value::String(k.clone())), repr(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// A number as Python prints it: an exponent has its sign and two digits.
fn number(n: &serde_json::Number) -> String {
    let text = n.to_string();
    let Some((digits, exponent)) = text.split_once('e') else {
        return text;
    };
    let (sign, exponent) = match exponent.strip_prefix('-') {
        Some(exponent) => ('-', exponent),
        None => ('+', exponent.trim_start_matches('+')),
    };
    format!("{digits}e{sign}{exponent:0>2}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_is_read_back_as_it_is_written() {
        let arguments =
            r#"{"a":"x, }\" é","b":[1,-2.5,"y"],"c":{"d":null,"e":false},"f":[],"g":{}}"#;
        let written = call("f", arguments).unwrap();
        assert_eq!(parse_call(&written), Some(("f".into(), arguments.into())));
        assert_eq!(parse_call("call:f{}"), Some(("f".into(), "{}".into())));
        // A string the model left unquoted, and a key it quoted.
        assert_eq!(
            parse_call("call:f{city: Paris, <|\"|>n<|\"|>:1}"),
            Some(("f".into(), r#"{"city":"Paris","n":1}"#.into()))
        );
    }

    #[test]
    fn what_is_no_call_is_not_read() {
        for text in [
            "",
            "f{}",
            "call:{}",
            "call:f",
            "call:f{a:1",
            "call:f{a:}",
            "call:f{} x",
        ] {
            assert_eq!(parse_call(text), None, "{text}");
        }
        assert!(call("f", "[1]").is_err());
    }
}
