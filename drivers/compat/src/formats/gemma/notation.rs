//! Gemma 4's notation for tools: what its template declares one as, and
//! the calls it writes and reads. Keys are bare and in order, strings stand
//! between `<|"|>`, and the rest is as JSON has it.

use inferlet::pieces::Pieces;
use serde_json::{Map, Value};

use super::QUOTE;

/// `tool` (an OpenAI function, as JSON) as the system turn declares it.
pub fn declaration(p: &mut Pieces, tool: &str) -> Result<(), String> {
    let tool: Value = serde_json::from_str(tool).map_err(|e| format!("`tools`: {e}"))?;
    let function = tool["function"]
        .as_object()
        .ok_or("`tools`: a tool gives no `function`")?;
    let text = |key| function.get(key).map(printed).unwrap_or_default();
    p.control("declaration:").data(&text("name"));
    p.control("{description:");
    quoted(p, &text("description"));
    if let Some(params) = function.get("parameters").filter(|v| truthy(v)) {
        p.control(",parameters:{");
        if let Some(properties) = params["properties"].as_object().filter(|v| !v.is_empty()) {
            p.control("properties:{");
            parameters(p, properties, false);
            p.control("},");
        }
        if truthy(&params["required"]) {
            p.control("required:[");
            names(p, &params["required"]);
            p.control("],");
        }
        // The template closes `parameters` with its type.
        if truthy(&params["type"]) {
            p.control("type:");
            quoted(p, &upper(params.get("type")));
            p.control("}");
        }
    }
    if let Some(response) = function.get("response") {
        p.control(",response:{");
        if truthy(&response["description"]) {
            p.control("description:");
            quoted(p, &printed(&response["description"]));
            p.control(",");
        }
        if upper(response.get("type")) == "OBJECT" {
            p.control("type:");
            quoted(p, "OBJECT");
            p.control("}");
        }
    }
    p.control("}");
    Ok(())
}

/// Each of `items` by `write`, a comma between.
fn listed<T>(
    p: &mut Pieces,
    items: impl IntoIterator<Item = T>,
    mut write: impl FnMut(&mut Pieces, T),
) {
    for (at, item) in items.into_iter().enumerate() {
        p.control(if at > 0 { "," } else { "" });
        write(p, item);
    }
}

/// Each property's schema. `bare` is an object's schema with no
/// `properties`, whose other keys the template takes for them.
fn parameters(p: &mut Pieces, properties: &Map<String, Value>, bare: bool) {
    const KEYWORDS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let described = sorted(properties)
        .into_iter()
        .filter(|(key, _)| !bare || !KEYWORDS.contains(&key.as_str()));
    listed(p, described, |p, (key, schema)| {
        p.data(key).control(":{");
        property(p, schema);
        p.control("}");
    });
}

/// A property's fields, its type the last.
fn property(p: &mut Pieces, schema: &Value) {
    if truthy(&schema["description"]) {
        p.control("description:");
        quoted(p, &printed(&schema["description"]));
        p.control(",");
    }
    let kind = upper(schema.get("type"));
    match kind.as_str() {
        "STRING" if truthy(&schema["enum"]) => {
            p.control("enum:");
            value(p, &schema["enum"], true);
            p.control(",");
        }
        "ARRAY" => {
            if let Some(items) = schema["items"].as_object().filter(|i| !i.is_empty()) {
                p.control("items:{");
                array_items(p, items);
                p.control("},");
            }
        }
        _ => {}
    }
    if truthy(&schema["nullable"]) {
        p.control("nullable:true,");
    }
    if kind == "OBJECT" {
        let given = schema["properties"].as_object();
        if let Some(properties) = given.or(schema.as_object()) {
            p.control("properties:{");
            parameters(p, properties, given.is_none());
            p.control("},");
        }
        if truthy(&schema["required"]) {
            p.control("required:[");
            names(p, &schema["required"]);
            p.control("],");
        }
    }
    p.control("type:");
    quoted(p, &kind);
}

fn array_items(p: &mut Pieces, items: &Map<String, Value>) {
    let given = sorted(items)
        .into_iter()
        .filter(|(_, item)| !item.is_null());
    listed(p, given, |p, (key, item)| {
        p.data(key).control(":");
        match (key.as_str(), item) {
            ("properties", item) => {
                p.control("{");
                if let Some(properties) = item.as_object() {
                    parameters(p, properties, false);
                }
                p.control("}");
            }
            ("required", item) => {
                p.control("[");
                names(p, item);
                p.control("]");
            }
            ("type", Value::Array(kinds)) => {
                let kinds = kinds.iter().map(|k| Value::String(upper(Some(k))));
                value(p, &Value::Array(kinds.collect()), true);
            }
            ("type", item) => quoted(p, &upper(Some(item))),
            (_, item) => value(p, item, true),
        }
    });
}

/// A past call, between its markers. `arguments` is a JSON object.
pub fn call(p: &mut Pieces, name: &str, arguments: &str) -> Result<(), String> {
    let Ok(Value::Object(arguments)) = serde_json::from_str(arguments) else {
        return Err(format!(
            "the arguments of the call to `{name}` are not a JSON object"
        ));
    };
    p.control("call:").data(name);
    value(p, &Value::Object(arguments), false);
    Ok(())
}

/// A value as the template's `format_argument` writes it; `quotes_keys` is
/// its `escape_keys`.
fn value(p: &mut Pieces, v: &Value, quotes_keys: bool) {
    match v {
        Value::String(s) => quoted(p, s),
        Value::Object(map) => {
            p.control("{");
            listed(p, sorted(map), |p, (key, v)| {
                if quotes_keys {
                    quoted(p, key);
                } else {
                    p.data(key);
                }
                p.control(":");
                value(p, v, quotes_keys);
            });
            p.control("}");
        }
        Value::Array(items) => {
            p.control("[");
            listed(p, items, |p, v| value(p, v, quotes_keys));
            p.control("]");
        }
        Value::Number(n) => _ = p.data(&number(n)),
        Value::Null | Value::Bool(_) => _ = p.data(&v.to_string()),
    }
}

/// The call a model wrote between its markers: its name, and its arguments
/// as a JSON document. `None` where it is no call. A model may leave out
/// the `call:`, the braces (`call:f:a:1`) or the arguments (`call:f`), as
/// main's `chat-template` Gemma decoder reads too.
pub fn parse_call(text: &str) -> Option<(String, String)> {
    let text = text.trim();
    let text = text.strip_prefix("call:").unwrap_or(text);
    let (name, body) = match text.find(['{', ':']) {
        Some(at) if text[at..].starts_with('{') => (&text[..at], text[at..].to_string()),
        Some(at) => (&text[..at], format!("{{{}}}", &text[at + 1..])),
        None => (text, "{}".to_string()),
    };
    let mut reader = Reader { rest: &body };
    let arguments = reader.value()?;
    let name = name.trim();
    (reader.rest.trim().is_empty() && !name.is_empty() && arguments.is_object())
        .then(|| (name.to_string(), arguments.to_string()))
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
        // A number, `true`, `false`, `null` (or Python's `None`, which a
        // model may write for it), or a string left unquoted.
        let end = self.rest.find([',', '}', ']'])?;
        let word = self.rest[..end].trim();
        if word.is_empty() {
            return None;
        }
        let read = match word {
            "None" => Value::Null,
            _ => serde_json::from_str(word).unwrap_or_else(|_| Value::String(word.into())),
        };
        self.rest = &self.rest[end..];
        Some(read)
    }
}

/// `text` between the template's quotes, which are tokens: one in `text` is
/// not.
fn quoted(p: &mut Pieces, text: &str) {
    p.control(QUOTE).data(text).control(QUOTE);
}

fn names(p: &mut Pieces, list: &Value) {
    let names = list.as_array().into_iter().flatten();
    listed(p, names, |p, name| quoted(p, &printed(name)));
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
    use crate::formats::gemma::{CALL_CLOSE, CALL_OPEN};

    #[test]
    fn a_call_is_read_back_as_it_is_written() {
        let arguments =
            r#"{"a":"x, }\" é","b":[1,-2.5,"y"],"c":{"d":null,"e":false},"f":[],"g":{}}"#;
        let mut written = Pieces::new();
        call(&mut written, "f", arguments).unwrap();
        assert_eq!(
            parse_call(&written.text()),
            Some(("f".into(), arguments.into()))
        );
        assert_eq!(parse_call("call:f{}"), Some(("f".into(), "{}".into())));
        // No braces, no arguments, or no `call:`.
        assert_eq!(parse_call("call:now"), Some(("now".into(), "{}".into())));
        assert_eq!(
            parse_call("call:f:a:1,b:<|\"|>x<|\"|>"),
            Some(("f".into(), r#"{"a":1,"b":"x"}"#.into()))
        );
        assert_eq!(
            parse_call("f{a:1}"),
            Some(("f".into(), r#"{"a":1}"#.into()))
        );
        // A string the model left unquoted, and a key it quoted.
        assert_eq!(
            parse_call("call:f{city: Paris, <|\"|>n<|\"|>:1}"),
            Some(("f".into(), r#"{"city":"Paris","n":1}"#.into()))
        );
    }

    /// Main's `chat-template` Gemma 4 cases (`gemma::tests`), held here:
    /// the same call reads back to the same name and arguments, and the
    /// same call and tool are written as the same text.
    #[test]
    fn a_call_reads_and_writes_as_the_chat_template_crate_does() {
        let span = "call:read{path:<|\"|>src/a, b.rs<|\"|>,start:10,all:true,\
                    tags:[<|\"|>x<|\"|>,2],opt:{k:<|\"|>v}<|\"|>}}";
        assert_eq!(
            parse_call(span),
            Some((
                "read".to_string(),
                r#"{"path":"src/a, b.rs","start":10,"all":true,"tags":["x",2],"opt":{"k":"v}"}}"#
                    .to_string()
            ))
        );
        assert_eq!(parse_call("call:now{}"), Some(("now".into(), "{}".into())));
        assert_eq!(
            parse_call("call:f{a:None,b:null}"),
            Some(("f".into(), r#"{"a":null,"b":null}"#.into()))
        );

        let mut written = Pieces::new();
        written.control(CALL_OPEN);
        call(&mut written, "read", r#"{"start":1,"path":"a.rs"}"#).unwrap();
        written.control(CALL_CLOSE);
        assert_eq!(
            written.text(),
            "<|tool_call>call:read{path:<|\"|>a.rs<|\"|>,start:1}<tool_call|>"
        );

        let tool = r#"{"type":"function","function":{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"The file."},"lines":{"type":"array","items":{"type":"integer"}}},"required":["path"]}}}"#;
        let mut declared = Pieces::new();
        declared.control("<|tool>");
        declaration(&mut declared, tool).unwrap();
        declared.control("<tool|>");
        assert_eq!(
            declared.text(),
            "<|tool>declaration:read{description:<|\"|>Read a file.<|\"|>,parameters:{properties:{lines:{items:{type:<|\"|>INTEGER<|\"|>},type:<|\"|>ARRAY<|\"|>},path:{description:<|\"|>The file.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
        );
    }

    #[test]
    fn what_is_no_call_is_not_read() {
        for text in ["", "call:{}", "call:f{a:1", "call:f{a:}", "call:f{} x"] {
            assert_eq!(parse_call(text), None, "{text}");
        }
        assert!(call(&mut Pieces::new(), "f", "[1]").is_err());
    }
}
