//! GigaChat 4 ("chatml v5"): `<s>`, then `role<|role_sep|>\n{text}<|message_sep|>\n\n`
//! turns, a system turn of the template's own when the conversation states
//! none, and an assistant turn that always carries a thinking block: the cue
//! leaves `<think>` open for a thinking answer and closes it empty
//! (`<think></think>\n\n`) for one without.

use std::sync::Arc;

use tokenizer::Tokenizer;

use crate::decode::{GenericChatDecoder, NoopToolDecoder, ThinkingDecoder};
use crate::{ChatDecoder, Instruct, ReasoningDecoder, ToolDecoder, special, specials};

pub const STOP_TOKENS: &[&str] = &["</s>", "<|message_sep|>\n\n"];

/// The system turn the reference template writes where the conversation has
/// none.
pub const DEFAULT_SYSTEM: &str = "Ты — GigaChat 4. Соответствуешь законодательству Российской \
                                  Федерации. Ограничение знаний: ноябрь, 2026 год.";

pub struct GigaChat {
    tokenizer: Arc<Tokenizer>,
    bos: u32,
    role_sep: u32,
    message_sep: u32,
    think_open: u32,
    think_close: u32,
    gap: Vec<u32>,
    stop_ids: Vec<u32>,
}

impl GigaChat {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        Ok(Self {
            bos: special(&tokenizer, "<s>")?,
            role_sep: special(&tokenizer, "<|role_sep|>\n")?,
            message_sep: special(&tokenizer, "<|message_sep|>\n\n")?,
            think_open: special(&tokenizer, "<think>")?,
            think_close: special(&tokenizer, "</think>")?,
            gap: tokenizer.encode("\n\n"),
            stop_ids: specials(&tokenizer, STOP_TOKENS)?,
            tokenizer,
        })
    }

    fn header(&self, role: &str) -> Vec<u32> {
        let mut tokens = self.tokenizer.encode(role);
        tokens.push(self.role_sep);
        tokens
    }

    fn turn(&self, role: &str, msg: &str) -> Vec<u32> {
        let mut tokens = self.header(role);
        tokens.extend(self.tokenizer.encode(msg));
        tokens.push(self.message_sep);
        tokens
    }

    fn opening(&self, system: &str) -> Vec<u32> {
        let mut tokens = vec![self.bos];
        tokens.extend(self.turn("system", system));
        tokens
    }

    /// An assistant turn's body: its (here empty) thinking block, then its text.
    fn answer_body(&self, msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.think_open, self.think_close];
        if !msg.is_empty() {
            tokens.extend(&self.gap);
            tokens.extend(self.tokenizer.encode(msg));
        }
        tokens
    }
}

impl Instruct for GigaChat {
    fn prefix(&self) -> Vec<u32> {
        vec![self.bos]
    }

    fn system(&self, msg: &str) -> Vec<u32> {
        self.opening(msg)
    }

    fn first_user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.opening(DEFAULT_SYSTEM);
        tokens.extend(self.user(msg));
        tokens
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.turn("user", msg)
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.header("assistant");
        tokens.extend(self.answer_body(msg));
        tokens.push(self.message_sep);
        tokens
    }

    fn cue(&self) -> Vec<u32> {
        let mut tokens = self.header("assistant");
        tokens.push(self.think_open);
        tokens
    }

    fn cue_without_thinking(&self) -> Vec<u32> {
        let mut tokens = self.header("assistant");
        tokens.extend(self.answer_body(""));
        tokens.extend(&self.gap);
        tokens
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
