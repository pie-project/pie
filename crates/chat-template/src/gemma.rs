use std::sync::Arc;

use serde_json::Value;
use tokenizer::{Specials, Tokenizer, TokenizerDecoder};

use crate::decode::{GenericChatDecoder, ThinkingDecoder};
use crate::{
    ChatDecoder, Effort, Instruct, ReasoningDecoder, ReasoningEvent, ToolDecoder, ToolEvent,
    special, specials,
};

/// A turn ends at `<turn|>`; a reply that calls tools ends at
/// `<|tool_response>`, where the results go (the reference generation
/// config stops at all three).
pub const STOP_TOKENS: &[&str] = &["<turn|>", "<eos>", "<|tool_response>"];

/// Gemma 4's string delimiter in tool declarations, calls and results.
const QUOTE: &str = "<|\"|>";
const CALL_OPEN: &str = "<|tool_call>";
const CALL_CLOSE: &str = "<tool_call|>";
const RESPONSE_OPEN: &str = "<|tool_response>";
const RESPONSE_CLOSE: &str = "<tool_response|>";

pub struct Gemma {
    tokenizer: Arc<Tokenizer>,
    system_prefix: Vec<u32>,
    user_prefix: Vec<u32>,
    model_prefix: Vec<u32>,
    quiet_cue: Vec<u32>,
    turn_suffix: Vec<u32>,
    bos: u32,
    think: u32,
    channel_open: u32,
    channel_close: u32,
    response_open: u32,
    stop_ids: Vec<u32>,
}

impl Gemma {
    /// `thinking`: the reference template's cue closes an empty thought
    /// channel when the turn does not think (26B-A4B and 31B; E4B's does not).
    /// A turn that thinks is cued with the bare model header, its system
    /// turn opening with `<|think|>`.
    pub fn try_new(tokenizer: Arc<Tokenizer>, thinking: bool) -> Result<Self, String> {
        let stop_ids = specials(&tokenizer, STOP_TOKENS)?;

        let open_turn = special(&tokenizer, "<|turn>")?;
        let close_turn = special(&tokenizer, "<turn|>")?;
        let channel_open = special(&tokenizer, "<|channel>")?;
        let channel_close = special(&tokenizer, "<channel|>")?;
        let newline = tokenizer.encode("\n");

        let header = |role: &str| -> Vec<u32> {
            let mut tokens = vec![open_turn];
            tokens.extend(tokenizer.encode(role));
            tokens.extend(&newline);
            tokens
        };

        let mut turn_suffix = vec![close_turn];
        turn_suffix.extend(&newline);

        let model_prefix = header("model");
        let mut quiet_cue = model_prefix.clone();
        if thinking {
            quiet_cue.push(channel_open);
            quiet_cue.extend(tokenizer.encode("thought"));
            quiet_cue.extend(&newline);
            quiet_cue.push(channel_close);
        }

        // Every marker the tool syntax writes is one token of this vocabulary.
        specials(
            &tokenizer,
            &[
                "<|tool>",
                "<tool|>",
                CALL_OPEN,
                CALL_CLOSE,
                RESPONSE_CLOSE,
                QUOTE,
            ],
        )?;

        Ok(Self {
            system_prefix: header("system"),
            user_prefix: header("user"),
            model_prefix,
            quiet_cue,
            turn_suffix,
            bos: special(&tokenizer, "<bos>")?,
            think: special(&tokenizer, "<|think|>")?,
            channel_open,
            channel_close,
            response_open: special(&tokenizer, RESPONSE_OPEN)?,
            stop_ids,
            tokenizer,
        })
    }

    fn turn(&self, prefix: &[u32], msg: &str) -> Vec<u32> {
        let mut tokens = prefix.to_vec();
        tokens.extend(self.tokenizer.encode(msg.trim()));
        tokens.extend(&self.turn_suffix);
        tokens
    }

    fn opening(&self, prefix: &[u32], msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.bos];
        tokens.extend(self.turn(prefix, msg));
        tokens
    }
}

impl Instruct for Gemma {
    fn prefix(&self) -> Vec<u32> {
        vec![self.bos]
    }

    fn system(&self, msg: &str) -> Vec<u32> {
        self.opening(&self.system_prefix, msg)
    }

    fn first_user(&self, msg: &str) -> Vec<u32> {
        self.opening(&self.user_prefix, msg)
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.turn(&self.user_prefix, msg)
    }

    fn system_user(&self, system: &str, user: &str) -> Vec<u32> {
        let mut tokens = self.opening(&self.system_prefix, system);
        tokens.extend(self.user(user));
        tokens
    }

    fn system_thinking(&self, msg: Option<&str>, effort: Effort) -> Vec<u32> {
        self.open(msg, &[], Some(effort))
    }

    /// The system turn: `<|think|>` first for a request the model answers
    /// with thinking, the system message, then each tool's declaration.
    fn open(&self, system: Option<&str>, tools: &[String], effort: Option<Effort>) -> Vec<u32> {
        if system.is_none() && tools.is_empty() && effort.is_none() {
            return Vec::new();
        }
        let mut tokens = vec![self.bos];
        tokens.extend(&self.system_prefix);
        if effort.is_some() {
            tokens.push(self.think);
            tokens.extend(self.tokenizer.encode("\n"));
        }
        if let Some(system) = system {
            tokens.extend(self.tokenizer.encode(system.trim()));
        }
        let declared: String = tools.iter().filter_map(|tool| declaration(tool)).collect();
        tokens.extend(self.tokenizer.encode(&declared));
        tokens.extend(&self.turn_suffix);
        tokens
    }

    fn equip(&self, tools: &[String]) -> Vec<u32> {
        if tools.is_empty() {
            return Vec::new();
        }
        self.open(None, tools, None)
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        self.turn(&self.model_prefix, msg)
    }

    /// The bare model header: the model opens its thought channel itself
    /// when the system turn asked it to think.
    fn cue(&self) -> Vec<u32> {
        self.model_prefix.clone()
    }

    fn cue_without_thinking(&self) -> Vec<u32> {
        self.quiet_cue.clone()
    }

    fn seal(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn answer(&self, name: &str, value: &str) -> Vec<u32> {
        self.answers(&[(name.to_string(), value.to_string())])
    }

    /// Each result as `<|tool_response>response:NAME{value:…}<tool_response|>`,
    /// the first without its `<|tool_response>`: the turn that called ends
    /// with it ([`Instruct::assistant_calls`]), as the model writes it, a stop
    /// token. The model turn goes on after them: no turn closes between a
    /// call and its results, and no header follows them.
    fn answers(&self, results: &[(String, String)]) -> Vec<u32> {
        let text: String = results
            .iter()
            .enumerate()
            .map(|(i, (name, value))| {
                format!(
                    "{}response:{name}{{value:{}}}{RESPONSE_CLOSE}",
                    if i == 0 { "" } else { RESPONSE_OPEN },
                    argument(&Value::String(value.clone()), false)
                )
            })
            .collect();
        self.tokenizer.encode(&text)
    }

    /// The model header, the text, then each call as
    /// `<|tool_call>call:NAME{key:value,…}<tool_call|>`; a turn that called
    /// tools ends where its results begin, at `<|tool_response>`.
    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        if calls.is_empty() {
            return self.assistant(msg);
        }
        let mut tokens = self.model_prefix.clone();
        tokens.extend(self.tokenizer.encode(msg.trim()));
        let written: String = calls
            .iter()
            .map(|(name, args)| call_text(name, args))
            .collect();
        tokens.extend(self.tokenizer.encode(&written));
        tokens.push(self.response_open);
        tokens
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(GenericChatDecoder::new(
            self.tokenizer.clone(),
            self.stop_ids.clone(),
        ))
    }

    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder> {
        Box::new(Thought {
            inner: ThinkingDecoder::new(
                self.tokenizer.clone(),
                vec![self.channel_open],
                self.channel_close,
            ),
            held: None,
        })
    }

    fn tool_decoder(&self) -> Box<dyn ToolDecoder> {
        Box::new(GemmaToolDecoder {
            decoder: self.tokenizer.decoder(Specials::Keep),
            accumulated: String::new(),
        })
    }
}

const THOUGHT: &str = "thought\n";

struct Thought {
    inner: ThinkingDecoder,
    held: Option<String>,
}

impl ReasoningDecoder for Thought {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ReasoningEvent> {
        let mut events = Vec::new();
        for event in self.inner.feed(tokens) {
            events.push(match event {
                ReasoningEvent::Start => {
                    self.held = Some(String::new());
                    ReasoningEvent::Start
                }
                ReasoningEvent::Delta(delta) => match self.held.as_mut() {
                    None => ReasoningEvent::Delta(delta),
                    Some(held) => {
                        held.push_str(&delta);
                        if THOUGHT.starts_with(held.as_str()) {
                            ReasoningEvent::Delta(String::new())
                        } else {
                            let held = self.held.take().unwrap_or_default();
                            let text = held.strip_prefix(THOUGHT).unwrap_or(&held);
                            ReasoningEvent::Delta(text.to_string())
                        }
                    }
                },
                ReasoningEvent::Complete(text) => {
                    self.held = None;
                    let text = text
                        .strip_prefix(THOUGHT)
                        .map_or(text.clone(), str::to_string);
                    ReasoningEvent::Complete(text)
                }
            });
        }
        events
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.held = None;
    }

    fn starts_inside(&self) -> bool {
        self.inner.starts_inside()
    }
}

/// A call as the template writes it, from its arguments' JSON.
fn call_text(name: &str, arguments: &str) -> String {
    let args = serde_json::from_str::<Value>(arguments).unwrap_or(Value::Null);
    let body = match &args {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            keys.iter()
                .map(|k| format!("{k}:{}", argument(&map[*k], false)))
                .collect::<Vec<_>>()
                .join(",")
        }
        _ => String::new(),
    };
    format!("{CALL_OPEN}call:{name}{{{body}}}{CALL_CLOSE}")
}

/// `format_argument`: strings between `<|"|>`, keys sorted (quoted where
/// `escape_keys`), lists and objects without spaces.
fn argument(value: &Value, escape_keys: bool) -> String {
    match value {
        Value::String(s) => format!("{QUOTE}{s}{QUOTE}"),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        Value::Number(n) => n.to_string(),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(|v| argument(v, escape_keys))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let items: Vec<String> = keys
                .iter()
                .map(|k| {
                    let key = if escape_keys {
                        format!("{QUOTE}{k}{QUOTE}")
                    } else {
                        (*k).clone()
                    };
                    format!("{key}:{}", argument(&map[*k], escape_keys))
                })
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

fn upper_type(value: &Value) -> String {
    match value.get("type") {
        Some(Value::String(t)) => t.to_uppercase(),
        Some(other) => other.to_string().to_uppercase(),
        None => String::new(),
    }
}

fn required_list(required: Option<&Value>) -> Option<String> {
    let items = required?.as_array()?;
    if items.is_empty() {
        return None;
    }
    Some(format!(
        "required:[{}]",
        items
            .iter()
            .filter_map(Value::as_str)
            .map(|r| format!("{QUOTE}{r}{QUOTE}"))
            .collect::<Vec<_>>()
            .join(",")
    ))
}

/// `format_parameters`: each property, its keys sorted.
fn parameters(properties: &serde_json::Map<String, Value>, filter_keys: bool) -> String {
    const STANDARD: &[&str] = &["description", "type", "properties", "required", "nullable"];
    let mut keys: Vec<&String> = properties.keys().collect();
    keys.sort();
    let mut out = Vec::new();
    for key in keys {
        if filter_keys && STANDARD.contains(&key.as_str()) {
            continue;
        }
        let value = &properties[key];
        let kind = upper_type(value);
        let mut fields = Vec::new();
        if let Some(description) = value
            .get("description")
            .and_then(Value::as_str)
            .filter(|d| !d.is_empty())
        {
            fields.push(format!("description:{QUOTE}{description}{QUOTE}"));
        }
        if kind == "STRING" {
            if let Some(choices) = value.get("enum").filter(|e| !e.is_null()) {
                fields.push(format!("enum:{}", argument(choices, true)));
            }
        } else if kind == "ARRAY"
            && let Some(items) = value.get("items").and_then(Value::as_object)
            && !items.is_empty()
        {
            let mut item_keys: Vec<&String> = items.keys().collect();
            item_keys.sort();
            let mut parts = Vec::new();
            for item_key in item_keys {
                let item = &items[item_key];
                if item.is_null() {
                    continue;
                }
                parts.push(match item_key.as_str() {
                    "properties" => format!(
                        "properties:{{{}}}",
                        item.as_object()
                            .map(|p| parameters(p, false))
                            .unwrap_or_default()
                    ),
                    "required" => required_list(Some(item)).unwrap_or_else(|| "required:[]".into()),
                    "type" => match item {
                        Value::String(t) => {
                            format!("type:{}", argument(&Value::String(t.to_uppercase()), true))
                        }
                        other => format!(
                            "type:{}",
                            argument(
                                &Value::Array(
                                    other
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .map(|t| Value::String(
                                            t.as_str().unwrap_or_default().to_uppercase()
                                        ))
                                        .collect()
                                ),
                                true
                            )
                        ),
                    },
                    _ => format!("{item_key}:{}", argument(item, true)),
                });
            }
            fields.push(format!("items:{{{}}}", parts.join(",")));
        }
        if value.get("nullable").and_then(Value::as_bool) == Some(true) {
            fields.push("nullable:true".to_string());
        }
        if kind == "OBJECT" {
            match value.get("properties").and_then(Value::as_object) {
                Some(props) => fields.push(format!("properties:{{{}}}", parameters(props, false))),
                None => {
                    if let Some(map) = value.as_object() {
                        fields.push(format!("properties:{{{}}}", parameters(map, true)));
                    }
                }
            }
            if let Some(required) = required_list(value.get("required")) {
                fields.push(required);
            }
        }
        fields.push(format!("type:{QUOTE}{kind}{QUOTE}"));
        out.push(format!("{key}:{{{}}}", fields.join(",")));
    }
    out.join(",")
}

/// A tool (an OpenAI-style function, or the function itself) as
/// `<|tool>declaration:NAME{description:…,parameters:{…}}<tool|>`.
fn declaration(tool: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(tool).ok()?;
    let function = parsed.get("function").unwrap_or(&parsed);
    let name = function.get("name")?.as_str()?;
    let description = function
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut text = format!("declaration:{name}{{description:{QUOTE}{description}{QUOTE}");
    if let Some(params) = function
        .get("parameters")
        .filter(|p| p.as_object().is_some_and(|o| !o.is_empty()))
    {
        text.push_str(",parameters:{");
        if let Some(props) = params
            .get("properties")
            .and_then(Value::as_object)
            .filter(|p| !p.is_empty())
        {
            text.push_str(&format!("properties:{{{}}},", parameters(props, false)));
        }
        if let Some(required) = required_list(params.get("required")) {
            text.push_str(&required);
            text.push(',');
        }
        if params.get("type").is_some() {
            text.push_str(&format!("type:{QUOTE}{}{QUOTE}}}", upper_type(params)));
        }
    }
    text.push('}');
    Some(format!("<|tool>{}<tool|>", text.trim()))
}

/// Reads the value Gemma writes in a call: `<|"|>`-quoted strings, bare
/// keys, numbers, booleans, lists and objects.
struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn rest(&self) -> &str {
        &self.text[self.at..]
    }

    fn skip_space(&mut self) {
        let trimmed = self.rest().trim_start();
        self.at = self.text.len() - trimmed.len();
    }

    fn eat(&mut self, s: &str) -> bool {
        self.skip_space();
        if self.rest().starts_with(s) {
            self.at += s.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Option<Value> {
        self.skip_space();
        if self.eat(QUOTE) {
            let end = self.rest().find(QUOTE)?;
            let s = self.rest()[..end].to_string();
            self.at += end + QUOTE.len();
            return Some(Value::String(s));
        }
        if self.eat("{") {
            return self.object().map(Value::Object);
        }
        if self.eat("[") {
            let mut items = Vec::new();
            if self.eat("]") {
                return Some(Value::Array(items));
            }
            loop {
                items.push(self.value()?);
                if self.eat("]") {
                    return Some(Value::Array(items));
                }
                if !self.eat(",") {
                    return None;
                }
            }
        }
        let end = self
            .rest()
            .find([',', '}', ']'])
            .unwrap_or(self.rest().len());
        let word = self.rest()[..end].trim().to_string();
        self.at += end;
        Some(match word.as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" | "None" => Value::Null,
            _ => serde_json::from_str::<Value>(&word)
                .ok()
                .filter(Value::is_number)
                .unwrap_or(Value::String(word)),
        })
    }

    /// The members of an object whose `{` is read, through its `}`.
    fn object(&mut self) -> Option<serde_json::Map<String, Value>> {
        let mut map = serde_json::Map::new();
        if self.eat("}") {
            return Some(map);
        }
        loop {
            self.skip_space();
            let key = if self.eat(QUOTE) {
                let end = self.rest().find(QUOTE)?;
                let key = self.rest()[..end].to_string();
                self.at += end + QUOTE.len();
                key
            } else {
                let end = self.rest().find(':')?;
                let key = self.rest()[..end].trim().to_string();
                self.at += end;
                key
            };
            if !self.eat(":") {
                return None;
            }
            map.insert(key, self.value()?);
            if self.eat("}") {
                return Some(map);
            }
            if !self.eat(",") {
                return None;
            }
        }
    }
}

/// A call's span, `call:NAME{…}`, as its name and its arguments' JSON.
fn parse_call(span: &str) -> Option<(String, String)> {
    let span = span.trim();
    let span = span.strip_prefix("call:").unwrap_or(span);
    let (name, body) = match span.find(['{', ':']) {
        Some(at) if span[at..].starts_with('{') => (&span[..at], span[at + 1..].to_string()),
        Some(at) => (&span[..at], format!("{}}}", &span[at + 1..])),
        None => (span, "}".to_string()),
    };
    let mut reader = Reader { text: &body, at: 0 };
    let args = reader.object()?;
    Some((name.trim().to_string(), Value::Object(args).to_string()))
}

struct GemmaToolDecoder {
    decoder: TokenizerDecoder,
    accumulated: String,
}

impl ToolDecoder for GemmaToolDecoder {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ToolEvent> {
        let text = self.decoder.feed(tokens);
        self.accumulated.push_str(&text);
        let mut events = Vec::new();
        loop {
            let Some(open) = self.accumulated.find(CALL_OPEN) else {
                // Keep what may be the start of a marker split over feeds.
                let keep = self
                    .accumulated
                    .rfind('<')
                    .unwrap_or(self.accumulated.len());
                self.accumulated.drain(..keep);
                return events;
            };
            let body = open + CALL_OPEN.len();
            let Some(close) = self.accumulated[body..].find(CALL_CLOSE) else {
                if !events.iter().any(|e| matches!(e, ToolEvent::Start)) {
                    events.push(ToolEvent::Start);
                }
                self.accumulated.drain(..open);
                return events;
            };
            let span = self.accumulated[body..body + close].to_string();
            self.accumulated.drain(..body + close + CALL_CLOSE.len());
            if let Some((name, args)) = parse_call(&span) {
                events.push(ToolEvent::Call(name, args));
            }
        }
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.accumulated.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_every_case() {
        a_call_reads_back_its_arguments();
        a_call_is_written_as_the_template_writes_it();
        a_tool_is_declared_as_the_template_declares_it();
    }

    fn a_call_reads_back_its_arguments() {
        let span = "call:read{path:<|\"|>src/a, b.rs<|\"|>,start:10,all:true,tags:[<|\"|>x<|\"|>,2],opt:{k:<|\"|>v}<|\"|>}}";
        assert_eq!(
            parse_call(span),
            Some((
                "read".to_string(),
                r#"{"path":"src/a, b.rs","start":10,"all":true,"tags":["x",2],"opt":{"k":"v}"}}"#
                    .to_string()
            ))
        );
        assert_eq!(parse_call("call:now{}"), Some(("now".into(), "{}".into())));
    }

    fn a_call_is_written_as_the_template_writes_it() {
        assert_eq!(
            call_text("read", r#"{"start":1,"path":"a.rs"}"#),
            "<|tool_call>call:read{path:<|\"|>a.rs<|\"|>,start:1}<tool_call|>"
        );
    }

    fn a_tool_is_declared_as_the_template_declares_it() {
        let tool = r#"{"type":"function","function":{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"The file."},"lines":{"type":"array","items":{"type":"integer"}}},"required":["path"]}}}"#;
        assert_eq!(
            declaration(tool).as_deref(),
            Some(
                "<|tool>declaration:read{description:<|\"|>Read a file.<|\"|>,parameters:{properties:{lines:{items:{type:<|\"|>INTEGER<|\"|>},type:<|\"|>ARRAY<|\"|>},path:{description:<|\"|>The file.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
            )
        );
    }
}
