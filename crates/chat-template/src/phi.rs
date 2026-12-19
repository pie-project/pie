use std::sync::Arc;

use tokenizer::{Specials, Tokenizer, TokenizerDecoder};

use crate::json::tojson;
use crate::{
    ChatDecoder, Effort, GenericChatDecoder, Instruct, NoopReasoningDecoder, ReasoningDecoder,
    ToolDecoder, ToolEvent, special, specials,
};

pub const STOP_TOKENS: &[&str] = &["<|end|>", "<|endoftext|>"];

const TOOLS_OPEN: &str = "<|tool|>";
const TOOLS_CLOSE: &str = "<|/tool|>";
const CALL_OPEN: &str = "<|tool_call|>";
const CALL_CLOSE: &str = "<|/tool_call|>";
const CALLING: &str = "To call functions, reply with <|tool_call|>[{\"name\": function name, \"arguments\": {argument name: value}}]<|/tool_call|>.";

pub struct Phi {
    tokenizer: Arc<Tokenizer>,
    system: u32,
    user: u32,
    assistant: u32,
    end: u32,
    stop_ids: Vec<u32>,
}

impl Phi {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        Ok(Self {
            system: special(&tokenizer, "<|system|>")?,
            user: special(&tokenizer, "<|user|>")?,
            assistant: special(&tokenizer, "<|assistant|>")?,
            end: special(&tokenizer, "<|end|>")?,
            stop_ids: specials(&tokenizer, STOP_TOKENS)?,
            tokenizer,
        })
    }

    fn turn(&self, role: u32, msg: &str) -> Vec<u32> {
        let mut tokens = vec![role];
        tokens.extend(self.tokenizer.encode(msg.trim()));
        tokens.push(self.end);
        tokens
    }
}

impl Instruct for Phi {
    fn system(&self, msg: &str) -> Vec<u32> {
        self.turn(self.system, msg)
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.turn(self.user, msg)
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        self.turn(self.assistant, msg)
    }

    fn cue(&self) -> Vec<u32> {
        vec![self.assistant]
    }

    fn seal(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn open(&self, system: Option<&str>, tools: &[String], _effort: Option<Effort>) -> Vec<u32> {
        if tools.is_empty() {
            return system.map(|msg| self.system(msg)).unwrap_or_default();
        }
        let functions = tools.iter().filter_map(|tool| {
            let tool: serde_json::Value = serde_json::from_str(tool).ok()?;
            Some(tool.get("function").cloned().unwrap_or(tool))
        });
        let body = format!(
            "{}\n\n{CALLING}{TOOLS_OPEN}{}{TOOLS_CLOSE}",
            system.map(str::trim).unwrap_or_default(),
            tojson(&serde_json::Value::Array(functions.collect()))
        );
        let mut tokens = vec![self.system];
        tokens.extend(self.tokenizer.encode(&body));
        tokens.push(self.end);
        tokens
    }

    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        if calls.is_empty() {
            return self.assistant(msg);
        }
        let calls = calls.iter().map(|(name, arguments)| {
            serde_json::json!({
                "name": name,
                "arguments": serde_json::from_str::<serde_json::Value>(arguments)
                    .unwrap_or_else(|_| serde_json::Value::String(arguments.clone())),
            })
        });
        self.assistant(&format!(
            "{}{CALL_OPEN}{}{CALL_CLOSE}",
            msg.trim(),
            tojson(&serde_json::Value::Array(calls.collect()))
        ))
    }

    fn answer(&self, _name: &str, value: &str) -> Vec<u32> {
        let mut tokens = self.tokenizer.encode(TOOLS_OPEN);
        tokens.extend(self.tokenizer.encode(value.trim()));
        tokens.push(self.end);
        tokens
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(GenericChatDecoder::new(
            self.tokenizer.clone(),
            self.stop_ids.clone(),
        ))
    }

    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder> {
        Box::new(NoopReasoningDecoder)
    }

    fn tool_decoder(&self) -> Box<dyn ToolDecoder> {
        Box::new(PhiToolDecoder {
            decoder: self.tokenizer.decoder(Specials::Keep),
            text: String::new(),
            started: false,
        })
    }
}

struct PhiToolDecoder {
    decoder: TokenizerDecoder,
    text: String,
    started: bool,
}

fn first_value(text: &str) -> Option<(String, usize)> {
    let mut out = String::new();
    let mut open = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for (at, c) in text.char_indices() {
        out.push(c);
        if in_string {
            in_string = escaped || c != '"';
            escaped = !escaped && c == '\\';
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' => {
                out.pop();
                if !open.contains(&c) {
                    continue;
                }
                while let Some(close) = open.pop() {
                    out.push(close);
                    if close == c {
                        break;
                    }
                }
                if open.is_empty() {
                    return Some((out, at + 1));
                }
            }
            _ => {}
        }
    }
    None
}

impl ToolDecoder for PhiToolDecoder {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ToolEvent> {
        self.text.push_str(&self.decoder.feed(tokens));
        let mut events = Vec::new();
        while let Some(open) = self.text.find(CALL_OPEN) {
            if !self.started {
                self.started = true;
                events.push(ToolEvent::Start);
            }
            let body = self.text[open + CALL_OPEN.len()..].trim_start();
            let Some((value, end)) = first_value(body) else {
                return events;
            };
            let calls = match serde_json::from_str(&value).unwrap_or_default() {
                serde_json::Value::Array(calls) => calls,
                call => vec![call],
            };
            for call in calls {
                if let Some(name) = call["name"].as_str() {
                    let arguments = call.get("arguments").cloned().unwrap_or_default();
                    events.push(ToolEvent::Call(name.to_string(), arguments.to_string()));
                }
            }
            self.started = false;
            self.text = body[end..].to_string();
        }
        events
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.text.clear();
        self.started = false;
    }
}
