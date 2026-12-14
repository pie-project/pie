use std::sync::Arc;
use tokenizer::Specials;

use tokenizer::{Tokenizer, TokenizerDecoder};

use crate::chatml::{JSON_GRAMMAR, tool_names};
use crate::decode::{GenericChatDecoder, NoopToolDecoder, ThinkingDecoder};
use crate::{
    ChatDecoder, Effort, Instruct, ReasoningDecoder, ToolDecoder, ToolEvent, ToolGrammar, special,
    specials,
};

const END_OF_SENTENCE: &str = "<｜end▁of▁sentence｜>";
const END_OF_TURN: &str = "<|EOT|>";

pub const STOP_TOKENS: &[&str] = &[END_OF_SENTENCE, END_OF_TURN];

const TOOL_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const TOOL_CALL_END: &str = "<｜tool▁call▁end｜>";
const TOOL_SEP: &str = "<｜tool▁sep｜>";
const JSON_OPEN: &str = "\n```json\n";
const JSON_CLOSE: &str = "\n```";

pub struct DeepSeek {
    tokenizer: Arc<Tokenizer>,
    /// The token every sequence the model reads opens on.
    bos: u32,
    user_prefix: u32,
    assistant_prefix: u32,
    end_of_sentence: u32,
    stop_ids: Vec<u32>,
    think_open: Vec<u32>,
    think_close: u32,
    /// The result markers, `None` where the tokenizer lacks the tool
    /// tokens: R1's distills, whose tokenizers are their base model's with
    /// the turn markers added. Such a template calls no tools, as a template
    /// without a tool syntax: it describes none, writes no results and
    /// reads no calls.
    tools: Option<ToolMarkers>,
}

struct ToolMarkers {
    outputs_begin: u32,
    outputs_end: u32,
    output_begin: u32,
    output_end: u32,
}

/// Every tool token the protocol writes or the model calls with: a
/// tokenizer without all of them cannot hold a tool turn.
const TOOL_TOKENS: &[&str] = &[
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    TOOL_CALL_BEGIN,
    TOOL_CALL_END,
    TOOL_SEP,
    "<｜tool▁outputs▁begin｜>",
    "<｜tool▁outputs▁end｜>",
    "<｜tool▁output▁begin｜>",
    "<｜tool▁output▁end｜>",
];

impl DeepSeek {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        let end_of_sentence = special(&tokenizer, END_OF_SENTENCE)?;
        let mut think_open = vec![special(&tokenizer, "<think>")?];
        think_open.extend(tokenizer.encode("\n"));

        Ok(Self {
            bos: special(&tokenizer, "<｜begin▁of▁sentence｜>")?,
            user_prefix: special(&tokenizer, "<｜User｜>")?,
            assistant_prefix: special(&tokenizer, "<｜Assistant｜>")?,
            end_of_sentence,
            stop_ids: specials(&tokenizer, STOP_TOKENS)?,
            think_open,
            think_close: special(&tokenizer, "</think>")?,
            tools: Self::tool_markers(&tokenizer),
            tokenizer,
        })
    }

    fn tool_markers(tokenizer: &Tokenizer) -> Option<ToolMarkers> {
        let ids: Vec<u32> = TOOL_TOKENS
            .iter()
            .map(|marker| tokenizer.token_to_id(marker))
            .collect::<Option<_>>()?;
        Some(ToolMarkers {
            outputs_begin: ids[5],
            outputs_end: ids[6],
            output_begin: ids[7],
            output_end: ids[8],
        })
    }

    /// Whether this tokenizer holds the protocol's tool tokens.
    #[must_use]
    pub fn calls_tools(&self) -> bool {
        self.tools.is_some()
    }

    fn without_thinking(msg: &str) -> &str {
        match msg.rfind("</think>") {
            Some(at) => &msg[at + "</think>".len()..],
            None => msg,
        }
    }

    fn tool_system_prompt(tools: &[String]) -> String {
        let mut prompt = String::from(
            "You are a helpful assistant with tool calling capabilities. \
             When a tool call is needed, you MUST use the following format to issue the call:\n\
             <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>FUNCTION_NAME\n\
             ```json\n\
             {\"param1\": \"value1\", \"param2\": \"value2\"}\n\
             ```<｜tool▁call▁end｜><｜tool▁calls▁end｜>\n\n\
             Make sure the JSON is valid.\n\n\
             ## Tools\n\n\
             ### Function\n\n\
             You have the following functions available:\n\n",
        );
        for tool in tools {
            prompt.push_str("\n```json\n");
            prompt.push_str(tool);
            prompt.push_str("\n```\n");
        }
        prompt
    }
}

impl Instruct for DeepSeek {
    fn prefix(&self) -> Vec<u32> {
        vec![self.bos]
    }

    fn system(&self, msg: &str) -> Vec<u32> {
        self.tokenizer.encode(msg)
    }

    /// The conversation opens on BOS, then the system prompt and the tools,
    /// as the reference template writes them; with neither, nothing opens it
    /// here and [`Instruct::first_user`] does.
    fn open(&self, system: Option<&str>, tools: &[String], _effort: Option<Effort>) -> Vec<u32> {
        if system.is_none() && tools.is_empty() {
            return Vec::new();
        }
        let mut tokens = self.prefix();
        tokens.extend(system.map(|msg| self.system(msg)).unwrap_or_default());
        tokens.extend(self.equip(tools));
        tokens
    }

    fn first_user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = self.prefix();
        tokens.extend(self.user(msg));
        tokens
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.user_prefix];
        tokens.extend(self.tokenizer.encode(msg));
        tokens
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        let mut tokens = vec![self.assistant_prefix];
        tokens.extend(self.tokenizer.encode(Self::without_thinking(msg)));
        tokens.push(self.end_of_sentence);
        tokens
    }

    fn cue(&self) -> Vec<u32> {
        vec![self.assistant_prefix]
    }

    fn seal(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    fn equip(&self, tools: &[String]) -> Vec<u32> {
        if tools.is_empty() || self.tools.is_none() {
            return Vec::new();
        }
        self.system(&Self::tool_system_prompt(tools))
    }

    fn answer(&self, _name: &str, value: &str) -> Vec<u32> {
        let Some(m) = &self.tools else {
            return Vec::new();
        };
        let mut tokens = vec![m.outputs_begin, m.output_begin];
        tokens.extend(self.tokenizer.encode(value));
        tokens.push(m.output_end);
        tokens.push(m.outputs_end);
        tokens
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
            self.think_open.clone(),
            self.think_close,
        ))
    }

    fn tool_decoder(&self) -> Box<dyn ToolDecoder> {
        if self.tools.is_none() {
            return Box::new(NoopToolDecoder);
        }
        Box::new(DeepSeekToolDecoder {
            decoder: self.tokenizer.decoder(Specials::Keep),
            accumulated: String::new(),
            inside: false,
        })
    }

    fn tool_call_grammar(&self, tools: &[String]) -> Option<ToolGrammar> {
        self.tools.as_ref()?;
        let alternatives = tool_names(tools)?;
        let source = format!(
            r#"root ::= "<｜tool▁calls▁begin｜>" tool-call+ "<｜tool▁calls▁end｜>"
tool-call ::= "<｜tool▁call▁begin｜>" "function" "<｜tool▁sep｜>" tool-name "\n```json\n" json-object "\n```" "<｜tool▁call▁end｜>"
tool-name ::= {alternatives}
{JSON_GRAMMAR}"#
        );
        Some(ToolGrammar { source })
    }
}

struct DeepSeekToolDecoder {
    decoder: TokenizerDecoder,
    accumulated: String,
    inside: bool,
}

fn parse_call(span: &str) -> Option<(String, String)> {
    let open = span.find(JSON_OPEN)?;
    let header = &span[..open];
    let body = &span[open + JSON_OPEN.len()..];
    let close = body.find(JSON_CLOSE)?;
    let arguments = body[..close].to_string();
    let name = match header.rsplit_once(TOOL_SEP) {
        Some((_, name)) => name,
        None => header.rsplit_once('\n').map_or(header, |(_, name)| name),
    };
    Some((name.trim().to_string(), arguments))
}

impl ToolDecoder for DeepSeekToolDecoder {
    fn feed(&mut self, tokens: &[u32]) -> Vec<ToolEvent> {
        let text = self.decoder.feed(tokens);
        self.accumulated.push_str(&text);

        let mut events = Vec::new();
        loop {
            if self.inside {
                let Some(at) = self.accumulated.find(TOOL_CALL_END) else {
                    return events;
                };
                let span = self.accumulated[..at].to_string();
                self.accumulated = self.accumulated[at + TOOL_CALL_END.len()..].to_string();
                self.inside = false;
                if let Some((name, arguments)) = parse_call(&span) {
                    events.push(ToolEvent::Call(name, arguments));
                }
            } else {
                let Some(at) = self.accumulated.find(TOOL_CALL_BEGIN) else {
                    return events;
                };
                self.accumulated = self.accumulated[at + TOOL_CALL_BEGIN.len()..].to_string();
                self.inside = true;
                events.push(ToolEvent::Start);
            }
        }
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.accumulated.clear();
        self.inside = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &[&str] = &[
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<|EOT|>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
    ];

    fn template(with_tools: bool) -> DeepSeek {
        let mut vocab: Vec<String> = BASE.iter().map(|s| (*s).to_string()).collect();
        if with_tools {
            vocab.extend(TOOL_TOKENS.iter().map(|s| (*s).to_string()));
        }
        vocab.extend(["\n", "x"].map(String::from));
        DeepSeek::try_new(Arc::new(Tokenizer::from_vocab(&vocab))).unwrap()
    }

    #[test]
    fn a_tokenizer_without_the_tool_tokens_calls_no_tools() {
        let tools = ["{\"name\": \"f\"}".to_string()];
        let without = template(false);
        assert!(!without.calls_tools());
        assert_eq!(without.equip(&tools), Vec::<u32>::new());
        assert_eq!(without.answer("f", "x"), Vec::<u32>::new());
        assert!(without.tool_call_grammar(&tools).is_none());
        // The opening is the system message alone, as with no tools.
        assert_eq!(
            without.open(Some("x"), &tools, None),
            without.open(Some("x"), &[], None)
        );

        let with = template(true);
        assert!(with.calls_tools());
        assert!(!with.answer("f", "x").is_empty());
        assert!(with.tool_call_grammar(&tools).is_some());
    }

    #[test]
    fn a_tokenizer_without_the_turn_tokens_is_refused() {
        let vocab: Vec<String> = BASE[..4].iter().map(|s| (*s).to_string()).collect();
        assert!(DeepSeek::try_new(Arc::new(Tokenizer::from_vocab(&vocab))).is_err());
    }
}
