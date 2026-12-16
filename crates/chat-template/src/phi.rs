use std::sync::Arc;

use tokenizer::Tokenizer;

use crate::{
    ChatDecoder, GenericChatDecoder, Instruct, NoopReasoningDecoder, NoopToolDecoder,
    ReasoningDecoder, ToolDecoder, special, specials,
};

pub const STOP_TOKENS: &[&str] = &["<|end|>", "<|endoftext|>"];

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
        Box::new(NoopToolDecoder)
    }
}
