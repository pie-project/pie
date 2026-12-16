use std::sync::Arc;

use tokenizer::Tokenizer;

use serde_json::Value;
use tokenizer::{Specials, TokenizerDecoder};

use crate::decode::{GenericChatDecoder, ThinkingDecoder};
use crate::{
    ChatDecoder, ChatEvent, Effort, Instruct, ReasoningDecoder, ToolDecoder, ToolEvent, special,
    specials,
};

const INVOKE: &str = "<|content_invoke_tool_json|>";
const END_MESSAGE: &str = "<|end_message|>";

pub const STOP_TOKENS: &[&str] = &["<|content_model_end_sampling|>", "<|endoftext|>"];

const THINKING_EFFORT: &str = "0.9";

pub struct Inkling {
    tokenizer: Arc<Tokenizer>,
    system_prefix: Vec<u32>,
    user_prefix: Vec<u32>,
    model_prefix: Vec<u32>,
    tool_header: u32,
    invoke: u32,
    declare: Vec<u32>,
    content_text: u32,
    content_thinking: u32,
    end_message: u32,
    end_sampling: u32,
    stop_ids: Vec<u32>,
    effort: Vec<u32>,
}

impl Inkling {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        let stop_ids = specials(&tokenizer, STOP_TOKENS)?;
        let content_text = special(&tokenizer, "<|content_text|>")?;
        let end_message = special(&tokenizer, "<|end_message|>")?;
        let header = |role: &str| -> Result<Vec<u32>, String> {
            Ok(vec![special(&tokenizer, role)?, content_text])
        };
        let system_prefix = header("<|message_system|>")?;
        let mut effort = system_prefix.clone();
        effort.extend(tokenizer.encode(&format!("Thinking effort level: {THINKING_EFFORT}")));
        effort.push(end_message);
        Ok(Self {
            user_prefix: header("<|message_user|>")?,
            model_prefix: header("<|message_model|>")?,
            tool_header: special(&tokenizer, "<|message_tool|>")?,
            invoke: special(&tokenizer, INVOKE)?,
            declare: {
                let mut declare = vec![special(&tokenizer, "<|message_system|>")?];
                declare.extend(tokenizer.encode("tool_declare"));
                declare.push(special(&tokenizer, "<|content_xml|>")?);
                declare
            },
            content_thinking: special(&tokenizer, "<|content_thinking|>")?,
            end_sampling: special(&tokenizer, "<|content_model_end_sampling|>")?,
            system_prefix,
            content_text,
            end_message,
            stop_ids,
            effort,
            tokenizer,
        })
    }

    fn message(&self, prefix: &[u32], msg: &str) -> Vec<u32> {
        let mut tokens = prefix.to_vec();
        tokens.extend(self.tokenizer.encode(msg));
        tokens.push(self.end_message);
        tokens
    }
}

impl Instruct for Inkling {
    fn system(&self, msg: &str) -> Vec<u32> {
        self.message(&self.system_prefix, msg)
    }

    /// The effort line goes ahead of the conversation's first message that
    /// is not a system message: after an opening system turn, which opens
    /// the conversation in its place ([`Instruct::open`]), or ahead of the
    /// first user turn.
    fn first_user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.effort.clone();
        tokens.extend(self.user(msg));
        tokens
    }

    /// The system turn, then the effort line ([`Instruct::first_user`]).
    /// A further leading system message follows the effort line here, where
    /// the template writes it ahead.
    ///
    /// Tools are declared ahead of everything, in a system message of their
    /// own: their specs as one JSON list, keys sorted.
    fn open(&self, system: Option<&str>, tools: &[String], _effort: Option<Effort>) -> Vec<u32> {
        let mut tokens = self.equip(tools);
        let Some(msg) = system else {
            return tokens;
        };
        tokens.extend(self.system(msg));
        tokens.extend(&self.effort);
        tokens
    }

    fn equip(&self, tools: &[String]) -> Vec<u32> {
        let specs: Vec<Value> = tools.iter().filter_map(|tool| tool_spec(tool)).collect();
        if specs.is_empty() {
            return Vec::new();
        }
        let mut tokens = self.declare.clone();
        tokens.extend(self.tokenizer.encode(&compact(&Value::Array(specs), true)));
        tokens.push(self.end_message);
        tokens
    }

    /// The text, a message of its own, then each call as a model message
    /// `NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}`, then the end
    /// of sampling.
    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        if calls.is_empty() {
            return self.assistant(msg);
        }
        let mut tokens = Vec::new();
        if !msg.is_empty() {
            tokens.extend(self.message(&self.model_prefix, msg));
        }
        for (name, arguments) in calls {
            let args = serde_json::from_str::<Value>(arguments)
                .ok()
                .filter(Value::is_object)
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            let body = format!(
                "{{\"name\":{},\"args\":{}}}",
                Value::String(name.clone()),
                compact(&args, true)
            );
            tokens.push(self.model_prefix[0]);
            tokens.extend(self.tokenizer.encode(name));
            tokens.push(self.invoke);
            tokens.extend(self.tokenizer.encode(&body));
            tokens.push(self.end_message);
        }
        tokens.push(self.end_sampling);
        tokens
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.message(&self.user_prefix, msg)
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.message(&self.model_prefix, msg);
        tokens.push(self.end_sampling);
        tokens
    }

    fn cue(&self) -> Vec<u32> {
        vec![self.model_prefix[0]]
    }

    fn seal(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn answer(&self, name: &str, value: &str) -> Vec<u32> {
        let mut tokens = vec![self.tool_header];
        tokens.extend(self.tokenizer.encode(name));
        tokens.push(self.content_text);
        tokens.extend(self.tokenizer.encode(value));
        tokens.push(self.end_message);
        tokens
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(Unframed {
            inner: GenericChatDecoder::new(self.tokenizer.clone(), self.stop_ids.clone()),
            framing: vec![self.model_prefix[0], self.content_text, self.end_message],
        })
    }

    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder> {
        Box::new(ThinkingDecoder::new(
            self.tokenizer.clone(),
            vec![self.content_thinking],
            self.end_message,
        ))
    }

    fn tool_decoder(&self) -> Box<dyn ToolDecoder> {
        Box::new(InklingToolDecoder {
            decoder: self.tokenizer.decoder(Specials::Keep),
            accumulated: String::new(),
        })
    }
}

/// The model's reply is framed as a message of its own
/// (`<|message_model|><|content_text|>…<|end_message|>`) after its thinking:
/// the frame is the template's, not the reply's text.
struct Unframed {
    inner: GenericChatDecoder,
    framing: Vec<u32>,
}

impl ChatDecoder for Unframed {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ChatEvent> {
        let kept: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|token| !self.framing.contains(token))
            .collect();
        self.inner.feed(&kept)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// A tool as the template declares it: description, name, parameters and
/// type, from an OpenAI-style function or the function itself.
fn tool_spec(tool: &str) -> Option<Value> {
    let parsed: Value = serde_json::from_str(tool).ok()?;
    let function = parsed.get("function").unwrap_or(&parsed);
    let name = function.get("name")?.as_str()?;
    let mut spec = serde_json::Map::new();
    spec.insert(
        "description".into(),
        function
            .get("description")
            .filter(|d| d.as_str().is_some_and(|d| !d.is_empty()))
            .cloned()
            .unwrap_or_else(|| Value::String(String::new())),
    );
    spec.insert("name".into(), Value::String(name.to_string()));
    spec.insert(
        "parameters".into(),
        function
            .get("parameters")
            .filter(|p| p.as_object().is_some_and(|p| !p.is_empty()))
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new())),
    );
    spec.insert(
        "type".into(),
        parsed
            .get("type")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .map_or_else(
                || Value::String("function".into()),
                |t| Value::String(t.into()),
            ),
    );
    Some(Value::Object(spec))
}

/// `value` as `tojson(separators=(",", ":"))` writes it, its keys sorted
/// where `sorted` (`sort_keys=true`).
fn compact(value: &Value, sorted: bool) -> String {
    fn sort(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                Value::Object(
                    keys.into_iter()
                        .map(|k| (k.clone(), sort(&map[k])))
                        .collect(),
                )
            }
            Value::Array(items) => Value::Array(items.iter().map(sort).collect()),
            other => other.clone(),
        }
    }
    if sorted {
        sort(value).to_string()
    } else {
        value.to_string()
    }
}

/// Calls written as `NAME<|content_invoke_tool_json|>{"name":…,"args":…}<|end_message|>`.
struct InklingToolDecoder {
    decoder: TokenizerDecoder,
    accumulated: String,
}

impl ToolDecoder for InklingToolDecoder {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ToolEvent> {
        let text = self.decoder.feed(tokens);
        self.accumulated.push_str(&text);
        let mut events = Vec::new();
        loop {
            let Some(open) = self.accumulated.find(INVOKE) else {
                let keep = self
                    .accumulated
                    .rfind('<')
                    .unwrap_or(self.accumulated.len());
                self.accumulated.drain(..keep);
                return events;
            };
            let body = open + INVOKE.len();
            let Some(close) =
                crate::chatml::closer_outside_string(&self.accumulated[body..], END_MESSAGE)
            else {
                if !events.iter().any(|e| matches!(e, ToolEvent::Start)) {
                    events.push(ToolEvent::Start);
                }
                self.accumulated.drain(..open);
                return events;
            };
            let json = self.accumulated[body..body + close].trim().to_string();
            self.accumulated.drain(..body + close + END_MESSAGE.len());
            if let Ok(parsed) = serde_json::from_str::<Value>(&json)
                && let Some(name) = parsed["name"].as_str()
            {
                let args = parsed
                    .get("args")
                    .or_else(|| parsed.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                events.push(ToolEvent::Call(name.to_string(), args.to_string()));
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
    fn inkling_every_case() {
        let tool = r#"{"type":"function","function":{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}"#;
        assert_eq!(
            compact(&Value::Array(vec![tool_spec(tool).unwrap()]), true),
            r#"[{"description":"Read a file.","name":"read","parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}]"#
        );
    }
}
