//! Qwen4's format (`tokenizer-compat/chat_template.jinja` beside
//! `Qwen/Qwen4-35B-A3B`, and its reference encoder `encoding_qwen4.py`):
//! ChatML turns, but a conversation always opens on a system turn of its own
//! stating the reasoning effort (`Reasoning effort is set to high.`), the
//! tools after it in the same turn; the request's system message is a system
//! turn of its own after that. Every assistant turn opens a tight thinking
//! block (`<think>…</think>`, no newlines), an earlier one replayed with its
//! reasoning, its calls written straight after its text; each tool result is
//! a `tool` turn of its own. The cue is `<think>`, `<think></think>` with
//! thinking off. Calls are Qwen3-Coder's XML, as Qwen 3.5–3.8 write them.
//!
//! Each piece is tokenized on its own, as the reference encoder tokenizes its
//! segments: a turn's text and the framing around it never merge into one
//! token.

use std::sync::Arc;

use serde_json::Value;
use tokenizer::Tokenizer;

use crate::chatml::tool_names;
use crate::decode::{GenericChatDecoder, ThinkingDecoder};
use crate::json::tojson;
use crate::{
    ChatDecoder, Effort, Instruct, ReasoningDecoder, ToolDecoder, ToolGrammar, special, specials,
};

pub const STOP_TOKENS: &[&str] = &["<|im_end|>", "<|endoftext|>"];

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

pub struct Qwen4 {
    tokenizer: Arc<Tokenizer>,
    think_open: u32,
    think_close: u32,
    stop_ids: Vec<u32>,
}

impl Qwen4 {
    pub fn try_new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        // The tokenizer must spell these as specials.
        let _ = specials(
            &tokenizer,
            &["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"],
        )?;
        Ok(Self {
            think_open: special(&tokenizer, THINK_OPEN)?,
            think_close: special(&tokenizer, THINK_CLOSE)?,
            stop_ids: specials(&tokenizer, STOP_TOKENS)?,
            tokenizer,
        })
    }

    /// `pieces`, each tokenized on its own.
    fn encode(&self, pieces: &[&str]) -> Vec<u32> {
        pieces
            .iter()
            .flat_map(|piece| self.tokenizer.encode(piece))
            .collect()
    }

    fn turn(&self, role: &str, msg: &str) -> Vec<u32> {
        self.encode(&[&format!("<|im_start|>{role}\n"), msg, "<|im_end|>\n"])
    }

    /// The opening system turn: the effort, then the tools.
    fn effort_turn(&self, effort: &str, tools: &[String]) -> Vec<u32> {
        let instruction = format!("Reasoning effort is set to {effort}.");
        let mut tokens = self.encode(&["<|im_start|>system\n", &instruction]);
        if !tools.is_empty() {
            tokens.extend(self.encode(&["\n\n", TOOLS_HEAD]));
            for tool in tools {
                tokens.extend(self.encode(&[&tool_schema(tool), "\n"]));
            }
            tokens.extend(self.encode(&[
                TOOLS_TAIL,
                "<tool_call>\n",
                TOOLS_EXAMPLE,
                "</tool_call>",
            ]));
        }
        tokens.extend(self.encode(&["<|im_end|>\n"]));
        tokens
    }

    fn header(&self) -> Vec<u32> {
        self.encode(&["<|im_start|>assistant\n"])
    }
}

/// The effort the template names: `off` for a request answered without
/// thinking (Pie and its callers pass no effort for one). Qwen4 has no
/// medium; its efforts are xhigh, high (its default), low and off, so
/// [`Effort::Medium`] is written as `high`.
fn effort_name(effort: Option<Effort>) -> &'static str {
    match effort {
        Some(Effort::Xhigh) => "xhigh",
        Some(Effort::Medium) => "high",
        Some(Effort::Low) => "low",
        None => "off",
    }
}

/// A tool as the template writes it: `tojson` of `{"type": "function",
/// "function": …}`, a bare function schema wrapped so.
fn tool_schema(tool: &str) -> String {
    let Ok(Value::Object(mut map)) = serde_json::from_str::<Value>(tool) else {
        return tool.to_string();
    };
    let wrapped = if map.get("type").and_then(Value::as_str) == Some("function")
        && map.contains_key("function")
    {
        Value::Object(map)
    } else {
        let function = map.remove("function").unwrap_or(Value::Object(map));
        serde_json::json!({"type": "function", "function": function})
    };
    tojson(&wrapped)
}

/// An assistant turn's reasoning and answer, split where its thinking block
/// closes, each trimmed as the template trims them.
fn split_reasoning(msg: &str) -> (&str, &str) {
    match msg.rfind(THINK_CLOSE) {
        Some(at) => {
            let head = &msg[..at];
            let reasoning = head
                .rfind(THINK_OPEN)
                .map_or(head, |open| &head[open + THINK_OPEN.len()..]);
            (reasoning.trim(), msg[at + THINK_CLOSE.len()..].trim())
        }
        None => ("", msg.trim()),
    }
}

/// One call's body, between `<tool_call>\n` and `</tool_call>`: a string
/// value as it is, any other as `tojson` writes it.
fn call_body(name: &str, arguments: &str) -> String {
    let mut body = format!("<function={name}>\n");
    if let Ok(Value::Object(arguments)) = serde_json::from_str(arguments) {
        for (key, value) in arguments {
            let value = match value {
                Value::String(s) => s,
                other => tojson(&other),
            };
            body.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
    }
    body.push_str("</function>\n");
    body
}

impl Instruct for Qwen4 {
    fn system(&self, msg: &str) -> Vec<u32> {
        self.turn("system", msg)
    }

    /// The effort's own system turn, then the system message's.
    fn system_thinking(&self, msg: Option<&str>, effort: Effort) -> Vec<u32> {
        self.open(msg, &[], Some(effort))
    }

    fn user(&self, msg: &str) -> Vec<u32> {
        self.turn("user", msg)
    }

    fn assistant(&self, msg: &str) -> Vec<u32> {
        self.assistant_calls(msg, &[], false)
    }

    fn cue(&self) -> Vec<u32> {
        let mut tokens = self.header();
        tokens.push(self.think_open);
        tokens
    }

    fn cue_without_thinking(&self) -> Vec<u32> {
        let mut tokens = self.cue();
        tokens.push(self.think_close);
        tokens
    }

    fn seal(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// The opening system turn with the tools, at the template's default
    /// effort.
    fn equip(&self, tools: &[String]) -> Vec<u32> {
        self.effort_turn(effort_name(Some(Effort::Medium)), tools)
    }

    fn answer(&self, name: &str, value: &str) -> Vec<u32> {
        self.answers(&[(name.to_string(), value.to_string())])
    }

    /// Each result a `tool` turn of its own, its text as it is.
    fn answers(&self, results: &[(String, String)]) -> Vec<u32> {
        results
            .iter()
            .flat_map(|(_, value)| self.encode(&["<|im_start|>tool\n", value, "\n<|im_end|>\n"]))
            .collect()
    }

    /// The effort's system turn, with the tools; then the system message in
    /// a turn of its own.
    fn open(&self, system: Option<&str>, tools: &[String], effort: Option<Effort>) -> Vec<u32> {
        let mut tokens = self.effort_turn(effort_name(effort), tools);
        if let Some(msg) = system {
            tokens.extend(self.system(msg));
        }
        tokens
    }

    /// Every earlier turn keeps its reasoning (`preserve_thinking` defaults
    /// to true), in a block with no newlines; the calls follow the text with
    /// nothing between them.
    fn assistant_calls(&self, msg: &str, calls: &[(String, String)], _current: bool) -> Vec<u32> {
        let (reasoning, answer) = split_reasoning(msg);
        let mut tokens = self.header();
        tokens.push(self.think_open);
        tokens.extend(self.encode(&[reasoning]));
        tokens.push(self.think_close);
        tokens.extend(self.encode(&[answer]));
        for (name, arguments) in calls {
            tokens.extend(self.encode(&[
                "<tool_call>\n",
                &call_body(name, arguments),
                "</tool_call>",
            ]));
        }
        tokens.extend(self.encode(&["<|im_end|>", "\n"]));
        tokens
    }

    fn chat_decoder(&self) -> Box<dyn ChatDecoder> {
        Box::new(GenericChatDecoder::new(
            self.tokenizer.clone(),
            self.stop_ids.clone(),
        ))
    }

    fn reasoning_decoder(&self) -> Box<dyn ReasoningDecoder> {
        Box::new(ThinkingDecoder::opened(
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
        crate::mimo::xml_call_decoder(&self.tokenizer)
    }

    /// Calls one after another with nothing between them, as the template
    /// replays them.
    fn tool_call_grammar(&self, tools: &[String]) -> Option<ToolGrammar> {
        if tools.is_empty() {
            return None;
        }
        let alternatives = tool_names(tools)?;
        let source = format!(
            r#"root ::= tool-call+
tool-call ::= "<tool_call>\n<function=" tool-name ">\n" parameter* "</function>\n</tool_call>"
parameter ::= "<parameter=" parameter-name ">\n" parameter-value "\n</parameter>\n"
parameter-name ::= [A-Za-z0-9_.-]+
parameter-value ::= ([^<] | "<" [^/])*
tool-name ::= {alternatives}"#
        );
        Some(ToolGrammar { source })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolEvent;
    use tokenizer::Specials;

    /// Conversations rendered by Qwen4's `chat_template.jinja` (Python
    /// jinja2, transformers' `tojson`), each with the inputs it was given.
    const GOLDEN: &str = include_str!("../testdata/qwen4.json");

    const MARKERS: &[&str] = &[
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];

    /// A vocabulary of the template's markers and the cases' non-ASCII
    /// characters over raw bytes: what a turn says decodes back to the text
    /// it was written from. With `QWEN4_TOKENIZER` naming Qwen4's
    /// `tokenizer.json`, that one too.
    fn tokenizers() -> Vec<Arc<Tokenizer>> {
        let mut vocab: Vec<String> = MARKERS.iter().map(|m| (*m).to_string()).collect();
        for c in GOLDEN.chars().filter(|c| !c.is_ascii()) {
            if !vocab.contains(&c.to_string()) {
                vocab.push(c.to_string());
            }
        }
        let mut tokenizers = vec![Arc::new(Tokenizer::from_vocab(&vocab))];
        if let Some(path) = std::env::var_os("QWEN4_TOKENIZER") {
            let real = Tokenizer::from_file(std::path::Path::new(&path))
                .expect("QWEN4_TOKENIZER names a tokenizer.json");
            tokenizers.push(Arc::new(real));
        }
        tokenizers
    }

    fn effort(name: &str) -> Option<Effort> {
        match name {
            "xhigh" => Some(Effort::Xhigh),
            "medium" | "default" => Some(Effort::Medium),
            "low" => Some(Effort::Low),
            "off" => None,
            other => panic!("no effort `{other}`"),
        }
    }

    /// `case` as Pie's callers render a conversation: the opening, then each
    /// message, consecutive results together, then the cue.
    fn render(qwen: &Qwen4, case: &Value) -> Vec<u32> {
        let effort = effort(case["effort"].as_str().unwrap());
        let tools: Vec<String> = case["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::to_string)
            .collect();
        let messages = case["messages"].as_array().unwrap();
        let (system, rest) = match messages.first() {
            Some(first) if first["role"] == "system" => (first["content"].as_str(), &messages[1..]),
            _ => (None, &messages[..]),
        };
        let mut tokens = qwen.open(system, &tools, effort);
        let mut results: Vec<(String, String)> = Vec::new();
        for message in rest {
            let text = |key: &str| message[key].as_str().unwrap_or_default().to_string();
            if message["role"] != "tool" && !results.is_empty() {
                tokens.extend(qwen.answers(&std::mem::take(&mut results)));
            }
            match message["role"].as_str().unwrap() {
                "system" => tokens.extend(qwen.system(&text("content"))),
                "user" => tokens.extend(qwen.user(&text("content"))),
                "assistant" => {
                    let body = match message.get("reasoning_content") {
                        Some(reasoning) => format!(
                            "<think>{}</think>{}",
                            reasoning.as_str().unwrap(),
                            text("content")
                        ),
                        None => text("content"),
                    };
                    let calls: Vec<(String, String)> = message["tool_calls"]
                        .as_array()
                        .map(|calls| {
                            calls
                                .iter()
                                .map(|call| {
                                    let function = &call["function"];
                                    (
                                        function["name"].as_str().unwrap().to_string(),
                                        function["arguments"].to_string(),
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    tokens.extend(if calls.is_empty() {
                        qwen.assistant(&body)
                    } else {
                        qwen.assistant_calls(&body, &calls, false)
                    });
                }
                "tool" => results.push((String::new(), text("content"))),
                other => panic!("no role `{other}`"),
            }
        }
        tokens.extend(qwen.answers(&results));
        tokens.extend(if effort.is_some() {
            qwen.cue()
        } else {
            qwen.cue_without_thinking()
        });
        tokens
    }

    /// The same conversations as Qwen4's reference encoder
    /// (`encoding_qwen4.py`) tokenizes them with its `tokenizer.json`.
    const GOLDEN_IDS: &str = include_str!("../testdata/qwen4_ids.json");

    #[test]
    fn qwen4_every_case() {
        every_conversation_renders_as_the_reference_template_does();
        every_conversation_tokenizes_as_the_reference_encoder_does();
        a_call_reads_back_to_its_arguments();
        the_cue_opens_a_thinking_block_and_the_quiet_cue_closes_it();
    }

    fn every_conversation_renders_as_the_reference_template_does() {
        let cases: Vec<Value> = serde_json::from_str(GOLDEN).unwrap();
        assert!(cases.len() >= 10);
        for tokenizer in tokenizers() {
            let qwen = Qwen4::try_new(tokenizer.clone()).unwrap();
            for case in &cases {
                let rendered = tokenizer.decode(&render(&qwen, case), Specials::Keep);
                assert_eq!(
                    rendered,
                    case["expected"].as_str().unwrap(),
                    "{}",
                    case["name"]
                );
            }
        }
    }

    /// Only with `QWEN4_TOKENIZER`: a vocabulary of raw bytes has none of
    /// the reference's ids.
    fn every_conversation_tokenizes_as_the_reference_encoder_does() {
        let Some(path) = std::env::var_os("QWEN4_TOKENIZER") else {
            return;
        };
        let tokenizer = Arc::new(Tokenizer::from_file(std::path::Path::new(&path)).unwrap());
        let qwen = Qwen4::try_new(tokenizer).unwrap();
        let cases: Vec<Value> = serde_json::from_str(GOLDEN).unwrap();
        let ids: Value = serde_json::from_str(GOLDEN_IDS).unwrap();
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let expected: Vec<u32> = serde_json::from_value(ids[name].clone()).unwrap();
            assert_eq!(render(&qwen, case), expected, "{name}");
        }
    }

    fn a_call_reads_back_to_its_arguments() {
        for tokenizer in tokenizers() {
            let qwen = Qwen4::try_new(tokenizer).unwrap();
            let said = qwen.assistant_calls(
                "<think>Read it.</think>Reading.",
                &[
                    ("read".into(), r#"{"path":"a.txt"}"#.into()),
                    ("write".into(), r#"{"path":"b.txt","mode":420}"#.into()),
                ],
                false,
            );
            let mut decoder = qwen.tool_decoder();
            let calls: Vec<(String, String)> = decoder
                .feed(&said)
                .into_iter()
                .filter_map(|event| match event {
                    ToolEvent::Call(name, arguments) => Some((name, arguments)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                calls,
                vec![
                    ("read".to_string(), r#"{"path":"a.txt"}"#.to_string()),
                    (
                        "write".to_string(),
                        r#"{"path":"b.txt","mode":420}"#.to_string()
                    ),
                ]
            );
        }
    }

    fn the_cue_opens_a_thinking_block_and_the_quiet_cue_closes_it() {
        for tokenizer in tokenizers() {
            let qwen = Qwen4::try_new(tokenizer).unwrap();
            assert!(qwen.reasoning_decoder_for_cue(&qwen.cue()).starts_inside());
            assert!(
                !qwen
                    .reasoning_decoder_for_cue(&qwen.cue_without_thinking())
                    .starts_inside()
            );
        }
    }
}
