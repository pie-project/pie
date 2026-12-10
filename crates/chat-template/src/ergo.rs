use std::sync::Arc;

use tokenizer::Tokenizer;

use crate::decode::{GenericChatDecoder, NoopToolDecoder, ThinkingDecoder};
use crate::{ChatDecoder, Effort, Instruct, ReasoningDecoder, ToolDecoder, special, specials};

/// Amazon Ergo's format (`chat_template.jinja` beside the checkpoint): each
/// turn is `Label<ctrl0>…<ctrl100>`, turns joined by a newline, and every
/// assistant turn opens a reasoning block `<ctrl1>…<ctrl2>` (empty when it
/// has none). A conversation with no system message opens on the
/// template's own.
pub const STOP_TOKENS: &[&str] = &["<ctrl100>", "<eos>"];

const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

pub struct Ergo {
    tokenizer: Arc<Tokenizer>,
    open_turn: u32,
    end_turn: u32,
    think_open: u32,
    think_close: u32,
    call_open: u32,
    call_close: u32,
    stop_ids: Vec<u32>,
}

impl Ergo {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        Ok(Self {
            open_turn: special(&tokenizer, "<ctrl0>")?,
            think_open: special(&tokenizer, "<ctrl1>")?,
            think_close: special(&tokenizer, "<ctrl2>")?,
            call_open: special(&tokenizer, "<ctrl3>")?,
            call_close: special(&tokenizer, "<ctrl4>")?,
            end_turn: special(&tokenizer, "<ctrl100>")?,
            stop_ids: specials(&tokenizer, STOP_TOKENS)?,
            tokenizer,
        })
    }

    /// `\nLabel<ctrl0>`; the conversation's first turn, which [`Instruct::open`]
    /// always writes, carries no newline ahead of it.
    fn head(&self, label: &str, first: bool) -> Vec<u32> {
        let mut tokens = self
            .tokenizer
            .encode(&format!("{}{label}", if first { "" } else { "\n" }));
        tokens.push(self.open_turn);
        tokens
    }

    fn turn(&self, label: &str, first: bool, body: &str) -> Vec<u32> {
        let mut tokens = self.head(label, first);
        tokens.extend(self.tokenizer.encode(body));
        tokens.push(self.end_turn);
        tokens
    }

    /// The template's tool block: the definitions as one compact JSON list.
    fn tool_block(tools: &[String]) -> String {
        let definitions: Vec<String> = tools
            .iter()
            .map(|tool| {
                serde_json::from_str::<serde_json::Value>(tool)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|_| tool.clone())
            })
            .collect();
        format!(
            "\nThe tool definition is:\n\n```json\n[{}]\n```",
            definitions.join(",")
        )
    }
}

impl Instruct for Ergo {
    fn system(&self, msg: &str) -> Vec<u32> {
        self.turn("System", false, msg)
    }

    /// The first turn: the request's system message, or the template's
    /// default one, with the tool block at its end.
    fn open(&self, system: Option<&str>, tools: &[String], _effort: Option<Effort>) -> Vec<u32> {
        let mut body = system.unwrap_or(DEFAULT_SYSTEM).to_string();
        if !tools.is_empty() {
            body.push_str(&Self::tool_block(tools));
        }
        self.turn("System", true, &body)
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.turn("User", false, msg)
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        self.assistant_calls(msg, &[], false)
    }

    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        let mut tokens = self.head("Assistant", false);
        tokens.push(self.think_open);
        tokens.push(self.think_close);
        tokens.extend(self.tokenizer.encode(msg));
        for (name, arguments) in calls {
            tokens.push(self.call_open);
            let name = serde_json::Value::String(name.clone());
            tokens.extend(
                self.tokenizer
                    .encode(&format!("{{\"name\":{name},\"arguments\":{arguments}}}")),
            );
            tokens.push(self.call_close);
        }
        tokens.push(self.end_turn);
        tokens
    }

    fn cue(&self) -> Vec<u32> {
        let mut tokens = self.head("Assistant", false);
        tokens.push(self.think_open);
        tokens
    }

    fn cue_without_thinking(&self) -> Vec<u32> {
        let mut tokens = self.cue();
        tokens.push(self.think_close);
        tokens
    }

    fn seal(&self) -> Vec<u32> {
        vec![self.end_turn]
    }

    fn answer(&self, _name: &str, value: &str) -> Vec<u32> {
        self.turn("CodeExecutor", false, value)
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(GenericChatDecoder::new(
            self.tokenizer.clone(),
            self.stop_ids.clone(),
        ))
    }

    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder> {
        Box::new(ThinkingDecoder::new(
            self.tokenizer.clone(),
            vec![self.think_open],
            self.think_close,
        ))
    }

    fn reasoning_decoder_for_cue(&self, cue: &[u32]) -> Box<dyn ReasoningDecoder> {
        Box::new(ThinkingDecoder::for_cue(
            self.tokenizer.clone(),
            vec![self.think_open],
            self.think_close,
            cue,
        ))
    }

    fn tool_decoder(&self) -> Box<dyn ToolDecoder> {
        Box::new(NoopToolDecoder)
    }
}
