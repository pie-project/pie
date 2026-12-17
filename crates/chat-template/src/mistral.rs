//! Mistral's instruct turns: `<s>`, then `[INST]{user}[/INST]` and
//! `{assistant}</s>`, the generation cue nothing past the user's
//! `[/INST]`. Where the system message goes is the model's own, read from its
//! vocabulary: a tokenizer with `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`
//! (Mistral Small 3.1, Devstral: Mistral's V7 template) writes it in a turn
//! of its own; one without (Ministral 8B: V3) has its template fold the
//! leading system message into the conversation's last message, when that is
//! a user turn, as `{system}\n\n{user}` ([`SystemPlace::LastUser`]). Turn text
//! is written as given, not trimmed, as both templates do.

use std::sync::Arc;

use tokenizer::Tokenizer;

use crate::{
    ChatDecoder, GenericChatDecoder, Instruct, NoopReasoningDecoder, NoopToolDecoder,
    ReasoningDecoder, SystemPlace, ToolDecoder, special,
};

pub struct Mistral {
    tokenizer: Arc<Tokenizer>,
    bos: u32,
    eos: u32,
    inst: u32,
    inst_end: u32,
    /// `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`, where the vocabulary has
    /// them.
    system: Option<(u32, u32)>,
}

impl Mistral {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        let system = match (
            tokenizer.token_to_id("[SYSTEM_PROMPT]"),
            tokenizer.token_to_id("[/SYSTEM_PROMPT]"),
        ) {
            (Some(open), Some(close)) => Some((open, close)),
            (None, None) => None,
            _ => {
                return Err(
                    "this tokenizer has only one of `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`"
                        .into(),
                );
            }
        };
        Ok(Self {
            bos: special(&tokenizer, "<s>")?,
            eos: special(&tokenizer, "</s>")?,
            inst: special(&tokenizer, "[INST]")?,
            inst_end: special(&tokenizer, "[/INST]")?,
            system,
            tokenizer,
        })
    }

    fn inst(&self, text: &str) -> Vec<u32> {
        let mut tokens = vec![self.inst];
        tokens.extend(self.tokenizer.encode(text));
        tokens.push(self.inst_end);
        tokens
    }
}

impl Instruct for Mistral {
    fn prefix(&self) -> Vec<u32> {
        vec![self.bos]
    }

    /// A system turn where the vocabulary marks one. A V3 template has none
    /// and refuses a system message anywhere but first, which
    /// [`SystemPlace::LastUser`] places; one written later is an
    /// instruction turn of its own.
    fn system(&self, msg: &str) -> Vec<u32> {
        match self.system {
            Some((open, close)) => {
                let mut tokens = vec![open];
                tokens.extend(self.tokenizer.encode(msg));
                tokens.push(close);
                tokens
            }
            None => self.inst(msg),
        }
    }

    fn open(
        &self,
        system: Option<&str>,
        _tools: &[String],
        _effort: Option<crate::Effort>,
    ) -> Vec<u32> {
        match (system, self.system) {
            (Some(system), Some(_)) => {
                let mut tokens = vec![self.bos];
                tokens.extend(self.system(system));
                tokens
            }
            _ => Vec::new(),
        }
    }

    fn first_user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.bos];
        tokens.extend(self.user(msg));
        tokens
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.inst(msg)
    }

    fn system_place(&self) -> SystemPlace {
        match self.system {
            Some(_) => SystemPlace::Turn,
            None => SystemPlace::LastUser,
        }
    }

    fn user_with_system(&self, system: &str, msg: &str) -> Vec<u32> {
        match self.system {
            Some(_) => {
                let mut tokens = self.system(system);
                tokens.extend(self.user(msg));
                tokens
            }
            // The reference tokenizer merges across the blank line (Tekken
            // has runs of newlines as one token), so the fold is one text.
            None => self.inst(&format!("{system}\n\n{msg}")),
        }
    }

    fn system_user(&self, system: &str, user: &str) -> Vec<u32> {
        let mut tokens = vec![self.bos];
        tokens.extend(self.user_with_system(system, user));
        tokens
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.tokenizer.encode(msg);
        tokens.push(self.eos);
        tokens
    }

    /// Nothing: the model answers straight after the user's `[/INST]`.
    fn cue(&self) -> Vec<u32> {
        Vec::new()
    }

    fn seal(&self) -> Vec<u32> {
        vec![self.eos]
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(GenericChatDecoder::new(
            self.tokenizer.clone(),
            vec![self.eos],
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

    /// Conversations rendered by Mistral Small 3.1's (V7) and Ministral 8B's
    /// (V3) own `chat_template` (Python jinja2, set up as transformers does).
    /// V7's template writes a dated default system prompt where a request
    /// has none, which Pie does not, so its cases all have one.
    const GOLDEN: &str = include_str!("../testdata/mistral.json");
    /// The same, tokenized by each checkpoint's `tokenizer.json`.
    const GOLDEN_IDS: &str = include_str!("../testdata/mistral_ids.json");

    const V3: &[&str] = &["<s>", "</s>", "[INST]", "[/INST]"];
    const V7: &[&str] = &[
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
    ];

    fn cases(template: &str) -> Vec<Value> {
        let cases: Vec<Value> = serde_json::from_str(GOLDEN).unwrap();
        cases
            .into_iter()
            .filter(|c| c["template"] == template)
            .collect()
    }

    #[test]
    fn every_conversation_renders_as_the_checkpoints_template_does() {
        for (template, markers) in [("v7", V7), ("v3", V3)] {
            let cases = cases(template);
            assert!(cases.len() >= 4, "{template}");
            let tokenizer = Arc::new(Tokenizer::from_vocab(&vocabulary(markers, GOLDEN)));
            let mistral = Mistral::try_new(tokenizer.clone()).unwrap();
            for case in &cases {
                let rendered = tokenizer.decode(&render(&mistral, case), Specials::Keep);
                assert_eq!(
                    rendered,
                    case["expected"].as_str().unwrap(),
                    "{template}/{}",
                    case["name"]
                );
            }
        }
    }

    /// Only with `MISTRAL_V7_TOKENIZER` and `MISTRAL_V3_TOKENIZER` naming
    /// the checkpoints' `tokenizer.json`.
    #[test]
    fn every_conversation_tokenizes_as_the_checkpoints_tokenizer_does() {
        let ids: Value = serde_json::from_str(GOLDEN_IDS).unwrap();
        for (template, var) in [
            ("v7", "MISTRAL_V7_TOKENIZER"),
            ("v3", "MISTRAL_V3_TOKENIZER"),
        ] {
            let Some(path) = std::env::var_os(var) else {
                continue;
            };
            let tokenizer = Arc::new(Tokenizer::from_file(std::path::Path::new(&path)).unwrap());
            let mistral = Mistral::try_new(tokenizer).unwrap();
            for case in &cases(template) {
                let name = format!("{template}/{}", case["name"].as_str().unwrap());
                let expected: Vec<u32> = serde_json::from_value(ids[&name].clone()).unwrap();
                assert_eq!(render(&mistral, case), expected, "{name}");
            }
        }
    }

    #[test]
    fn the_vocabulary_says_where_the_system_message_goes() {
        let place = |markers: &[&str]| {
            let tokenizer = Arc::new(Tokenizer::from_vocab(&vocabulary(markers, "")));
            Mistral::try_new(tokenizer).unwrap().system_place()
        };
        assert_eq!(place(V7), SystemPlace::Turn);
        assert_eq!(place(V3), SystemPlace::LastUser);
        let half = Arc::new(Tokenizer::from_vocab(&vocabulary(
            &[V3, &["[SYSTEM_PROMPT]"]].concat(),
            "",
        )));
        assert!(Mistral::try_new(half).is_err());
    }
}
