//! Calls as Python writes them, `[f(a='x'), g()]`: how LFM2 calls tools.

use inferlet::demux::CallList;
use serde_json::{Map, Number, Value};

/// A list of calls and nothing else, each argument by its name.
pub fn parse(text: &str) -> Option<CallList> {
    let mut p = Parser { rest: text.trim() };
    p.eat('[')?;
    let mut calls = Vec::new();
    while p.eat(']').is_none() {
        if !calls.is_empty() {
            p.eat(',')?;
        }
        let name = p.name()?;
        p.eat('(')?;
        let mut arguments = Map::new();
        while p.eat(')').is_none() {
            if !arguments.is_empty() {
                p.eat(',')?;
            }
            let key = p.name()?;
            p.eat('=')?;
            arguments.insert(key, p.value()?);
        }
        calls.push((name, Value::Object(arguments).to_string()));
    }
    (p.rest.is_empty() && !calls.is_empty()).then_some(calls)
}

struct Parser<'a> {
    rest: &'a str,
}

impl Parser<'_> {
    /// Past `c` and the space around it, if it is next.
    fn eat(&mut self, c: char) -> Option<()> {
        self.rest = self.rest.trim_start().strip_prefix(c)?.trim_start();
        Some(())
    }

    fn name(&mut self) -> Option<String> {
        let end = self
            .rest
            .find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.')))
            .unwrap_or(self.rest.len());
        let (name, rest) = self.rest.split_at(end);
        self.rest = rest;
        (!name.is_empty()).then(|| name.to_string())
    }

    fn value(&mut self) -> Option<Value> {
        match self.rest.chars().next()? {
            quote @ ('"' | '\'') => self.string(quote).map(Value::String),
            '[' => {
                self.eat('[')?;
                let mut items = Vec::new();
                while self.eat(']').is_none() {
                    if !items.is_empty() {
                        self.eat(',')?;
                    }
                    items.push(self.value()?);
                }
                Some(Value::Array(items))
            }
            '{' => {
                self.eat('{')?;
                let mut map = Map::new();
                while self.eat('}').is_none() {
                    if !map.is_empty() {
                        self.eat(',')?;
                    }
                    let Value::String(key) = self.value()? else {
                        return None;
                    };
                    self.eat(':')?;
                    map.insert(key, self.value()?);
                }
                Some(Value::Object(map))
            }
            _ => {
                let end = self
                    .rest
                    .find(|c: char| !(c.is_alphanumeric() || matches!(c, '+' | '-' | '.')))
                    .unwrap_or(self.rest.len());
                let (word, rest) = self.rest.split_at(end);
                self.rest = rest;
                match word {
                    "True" | "true" => Some(Value::Bool(true)),
                    "False" | "false" => Some(Value::Bool(false)),
                    "None" | "null" => Some(Value::Null),
                    number => number.parse::<Number>().ok().map(Value::Number),
                }
            }
        }
    }

    fn string(&mut self, quote: char) -> Option<String> {
        let mut chars = self.rest[1..].char_indices();
        let mut out = String::new();
        while let Some((at, c)) = chars.next() {
            match c {
                c if c == quote => {
                    self.rest = &self.rest[1 + at + c.len_utf8()..];
                    return Some(out);
                }
                '\\' => match chars.next()?.1 {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).map(|(_, c)| c).collect();
                        out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                    }
                    c @ ('\\' | '\'' | '"' | '/') => out.push(c),
                    // Python keeps the backslash of an escape it does not know.
                    c => out.extend(['\\', c]),
                },
                c => out.push(c),
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn calls(text: &str) -> Option<Vec<(String, Value)>> {
        Some(
            parse(text)?
                .into_iter()
                .map(|(name, arguments)| (name, serde_json::from_str(&arguments).unwrap()))
                .collect(),
        )
    }

    #[test]
    fn a_list_of_calls_reads_with_its_arguments() {
        assert_eq!(
            calls(
                r#"[get_weather(city="Paris, \"FR\"", days=3), f(), g(a=['x', 1.5, None], b={'k': True})]"#
            ),
            Some(vec![
                (
                    "get_weather".into(),
                    json!({"city": "Paris, \"FR\"", "days": 3})
                ),
                ("f".into(), json!({})),
                ("g".into(), json!({"a": ["x", 1.5, null], "b": {"k": true}})),
            ])
        );
        assert_eq!(
            calls("[f(s='é\\u00e9\\n\\d')]"),
            Some(vec![("f".into(), json!({"s": "éé\n\\d"}))])
        );
    }

    #[test]
    fn a_list_that_holds_no_call_is_none() {
        for text in [
            "[]",
            "[1, 2]",
            "[f(1)]",
            "[f(a=1)",
            "[f(a=1)] done",
            "f(a=1)",
            "[f(a=b)]",
        ] {
            assert_eq!(calls(text), None, "{text}");
        }
    }
}
