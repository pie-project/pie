//! Gemma 2 and 3: `<start_of_turn>{role}\n{text}<end_of_turn>\n` turns, the
//! assistant's role written `model`, as both checkpoints' `chat_template`s
//! write them. Neither has a system role: Gemma 3's template writes a
//! leading system message at the head of the first user turn, followed by a
//! blank line ([`SystemPlace::FirstUser`]); Gemma 2's refuses one, and is
//! given Gemma 3's reading. Each turn's text is trimmed, the system
//! message's is not, as the templates do. Gemma 4 has turns of its own
//! (`crate::gemma`).
//!
use std::sync::Arc;

use tokenizer::Tokenizer;

use crate::{
    ChatDecoder, GenericChatDecoder, Instruct, NoopReasoningDecoder, NoopToolDecoder,
    ReasoningDecoder, SystemPlace, ToolDecoder, special, specials,
};

/// A turn ends at `<end_of_turn>`; `<eos>` ends the sequence.
pub const STOP_TOKENS: &[&str] = &["<end_of_turn>", "<eos>"];

pub struct Gemma3 {
    tokenizer: Arc<Tokenizer>,
    bos: u32,
    start: u32,
    end: u32,
    stop_ids: Vec<u32>,
}

impl Gemma3 {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        Ok(Self {
            bos: special(&tokenizer, "<bos>")?,
            start: special(&tokenizer, "<start_of_turn>")?,
            end: special(&tokenizer, "<end_of_turn>")?,
            stop_ids: specials(&tokenizer, STOP_TOKENS)?,
            tokenizer,
        })
    }

    /// `<start_of_turn>{role}\n{lead}{text}<end_of_turn>\n`, `lead` a
    /// folded system message and its blank line, encoded apart from `text`
    /// so a caller finds `text` to put pictures ahead of. Each piece ends in
    /// a newline, and no Gemma 2 or 3 token holds a newline followed by
    /// anything but another, so the pieces encode as the whole would.
    fn turn_led(&self, role: &str, lead: &str, text: &str) -> Vec<u32> {
        let mut tokens = vec![self.start];
        tokens.extend(self.tokenizer.encode(&format!("{role}\n")));
        tokens.extend(self.tokenizer.encode(lead));
        tokens.extend(self.tokenizer.encode(text));
        tokens.push(self.end);
        tokens.extend(self.tokenizer.encode("\n"));
        tokens
    }

    /// `<start_of_turn>{role}\n{text}<end_of_turn>\n`.
    fn turn(&self, role: &str, text: &str) -> Vec<u32> {
        self.turn_led(role, "", text)
    }

    fn opening(&self, turn: Vec<u32>) -> Vec<u32> {
        let mut tokens = vec![self.bos];
        tokens.extend(turn);
        tokens
    }
}

impl Instruct for Gemma3 {
    fn prefix(&self) -> Vec<u32> {
        vec![self.bos]
    }

    /// A system turn: written only where a caller places one itself
    /// ([`SystemPlace::FirstUser`] folds the conversation's own).
    fn system(&self, msg: &str) -> Vec<u32> {
        self.turn("system", msg.trim())
    }

    /// For a caller that does not place the system message where
    /// [`SystemPlace::FirstUser`] says: `<bos>` and a system turn.
    fn open(
        &self,
        system: Option<&str>,
        _tools: &[String],
        _effort: Option<crate::Effort>,
    ) -> Vec<u32> {
        system
            .map(|msg| self.opening(self.system(msg)))
            .unwrap_or_default()
    }

    fn first_user(&self, msg: &str) -> Vec<u32> {
        self.opening(self.user(msg))
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.turn("user", msg.trim())
    }

    fn system_place(&self) -> SystemPlace {
        SystemPlace::FirstUser
    }

    fn user_with_system(&self, system: &str, msg: &str) -> Vec<u32> {
        self.turn_led("user", &format!("{system}\n\n"), msg.trim())
    }

    fn system_user(&self, system: &str, user: &str) -> Vec<u32> {
        self.opening(self.user_with_system(system, user))
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        self.turn("model", msg.trim())
    }

    fn cue(&self) -> Vec<u32> {
        let mut tokens = vec![self.start];
        tokens.extend(self.tokenizer.encode("model\n"));
        tokens
    }

    fn seal(&self) -> Vec<u32> {
        vec![self.end]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::{render, vocabulary};
    use serde_json::Value;
    use tokenizer::Specials;

    /// Conversations rendered by Gemma 3 1B's and Gemma 2 2B's own
    /// `chat_template` (Python jinja2, set up as transformers does).
    const GOLDEN: &str = include_str!("../testdata/gemma.json");
    /// The same, tokenized by each checkpoint's `tokenizer.json`.
    const GOLDEN_IDS: &str = include_str!("../testdata/gemma_ids.json");

    const MARKERS: &[&str] = &["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"];

    fn cases() -> Vec<Value> {
        serde_json::from_str(GOLDEN).unwrap()
    }

    #[test]
    fn every_conversation_renders_as_the_checkpoints_template_does() {
        let cases = cases();
        assert!(cases.len() >= 10);
        let tokenizer = Arc::new(Tokenizer::from_vocab(&vocabulary(MARKERS, GOLDEN)));
        let gemma = Gemma3::try_new(tokenizer.clone()).unwrap();
        for case in &cases {
            let rendered = tokenizer.decode(&render(&gemma, case), Specials::Keep);
            assert_eq!(
                rendered,
                case["expected"].as_str().unwrap(),
                "{}/{}",
                case["template"],
                case["name"]
            );
        }
    }

    /// Only with `GEMMA3_TOKENIZER` and `GEMMA2_TOKENIZER` naming the
    /// checkpoints' `tokenizer.json`: a vocabulary of raw bytes has none of
    /// their ids.
    #[test]
    fn every_conversation_tokenizes_as_the_checkpoints_tokenizer_does() {
        let ids: Value = serde_json::from_str(GOLDEN_IDS).unwrap();
        for (template, var) in [
            ("gemma3", "GEMMA3_TOKENIZER"),
            ("gemma2", "GEMMA2_TOKENIZER"),
        ] {
            let Some(path) = std::env::var_os(var) else {
                continue;
            };
            let tokenizer = Arc::new(Tokenizer::from_file(std::path::Path::new(&path)).unwrap());
            let gemma = Gemma3::try_new(tokenizer).unwrap();
            for case in cases().iter().filter(|c| c["template"] == template) {
                let name = format!("{template}/{}", case["name"].as_str().unwrap());
                let expected: Vec<u32> = serde_json::from_value(ids[&name].clone()).unwrap();
                assert_eq!(render(&gemma, case), expected, "{name}");
            }
        }
    }

    #[test]
    fn a_turn_ends_at_end_of_turn() {
        let tokenizer = Arc::new(Tokenizer::from_vocab(&vocabulary(MARKERS, "")));
        let gemma = Gemma3::try_new(tokenizer.clone()).unwrap();
        let end = tokenizer.token_to_id("<end_of_turn>").unwrap();
        let mut decoder = gemma.chat_decoder();
        let events = decoder.feed(&[end]);
        assert!(matches!(events.last(), Some(crate::ChatEvent::Done(_))));
        assert_eq!(gemma.seal(), vec![end]);
    }
}
