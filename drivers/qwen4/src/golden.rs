//! The driver against the release's own encoder and parser
//! (`encoding_qwen4.py`; `tests/golden`, made by its `harness/record.py`):
//! every prompt token for token, every refusal, and every answer read back.
//!
//! These need the tokenizer the goldens were recorded with, the release's
//! `tiktoken.model` beside its `tokenizer_config.json`, named by
//! `QWEN4_TOKENIZER` (`cargo test -- --ignored`).

use std::path::Path;
use std::sync::{Arc, OnceLock};

use grammar::grammar::Grammar;
use grammar::matcher::GrammarMatcher;
use inferlet_wire::{ChatProtocol, Envelope, parse_chat_as};
use serde_json::{Value, json};
use tokenizer::{Tokenizer, TokenizerSpec};

use crate::demux::{Demux, Event, Text};
use crate::{Specials, prompt, template};

/// Scenarios whose text is the encoder's and whose tokens are not.
const DIFFERS: &[&str] = &[
    // A message spells a control token: the encoder keeps it text, and a
    // guest's `encode` reads it as the token.
    "history_reasoning_inline",
    "control_tokens_in_text",
    // Two text parts in one message: the encoder encodes each on its own,
    // and the wire hands the driver one text.
    "content_parts",
];

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn tokenizer() -> &'static Arc<Tokenizer> {
    static T: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| {
        let path = std::env::var("QWEN4_TOKENIZER")
            .expect("QWEN4_TOKENIZER names Qwen4-35B-A3B's tiktoken.model");
        // As `models/lib/qwen4.poem` states it.
        let spec: TokenizerSpec = serde_json::from_value(json!({
            "kind": {
                "type": "byte_bpe",
                "split": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                "prefer_whole_token": true,
            },
            "vocab": 248077,
        }))
        .unwrap();
        Arc::new(Tokenizer::from_spec_file(&spec, Path::new(&path)).expect("tokenizer"))
    })
}

fn encode(text: &str) -> Vec<u32> {
    tokenizer().encode(text)
}

/// A token's own bytes, a character it splits left split, as the model's
/// `token_bytes` answers.
fn bytes(token: u32) -> Vec<u8> {
    tokenizer().id_to_token(token).unwrap_or_default()
}

fn specials() -> Specials {
    Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap()
}

#[test]
#[ignore = "needs QWEN4_TOKENIZER: Qwen4-35B-A3B's tiktoken.model"]
fn a_prompt_is_the_tokens_the_releases_encoder_writes() {
    let scenarios = golden("render.scenario.json");
    let expected = golden("render.expected.json");
    assert_eq!(expected.len(), scenarios.len());
    for (scenario, want) in scenarios.iter().zip(&expected) {
        assert_eq!(scenario["name"], want["name"]);
        let name = want["name"].as_str().unwrap();
        let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let prompt = prompt::build(&req, encode);
        if let Some(why) = want["refused"].as_str() {
            assert!(prompt.is_err(), "{name}: the encoder refuses it: {why}");
            continue;
        }
        let tokens = prompt.unwrap_or_else(|e| panic!("{name}: {e}")).tokens;
        let text = tokenizer().decode(&tokens, tokenizer::Specials::Keep);
        assert_eq!(text, want["text"].as_str().unwrap(), "{name}");
        let want: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
        if DIFFERS.contains(&name) {
            assert_ne!(
                tokens, want,
                "{name} is the encoder's now: take it off the list"
            );
        } else {
            assert_eq!(tokens, want, "{name}");
        }
    }
}

#[test]
#[ignore = "needs QWEN4_TOKENIZER: Qwen4-35B-A3B's tiktoken.model"]
fn an_answer_reads_as_the_releases_parser_reads_it() {
    let s = specials();
    assert_eq!(s.stops(), [248046, 248044], "generation_config.json's");
    for want in golden("parse.expected.json") {
        let name = want["name"].as_str().unwrap();
        let mut tokens: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
        // A thinking cue opened the block already.
        let inside = tokens.first() == Some(&s.think_open);
        if inside {
            tokens.remove(0);
        }
        let mut demux = Demux::new(
            || Text::new(bytes),
            (s.think_open, s.think_close),
            inside,
            "SHORTID00000".into(),
            0,
            true,
        );
        let mut events: Vec<Event> = tokens.iter().flat_map(|&t| demux.feed(t)).collect();
        events.extend(demux.finish());
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                Event::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, want["content"].as_str().unwrap_or(""), "{name}");
        assert_eq!(
            demux.reasoning_text,
            want["reasoning_content"].as_str().unwrap_or(""),
            "{name}: reasoning"
        );
        let calls: Vec<Value> = demux
            .tool_calls
            .iter()
            .map(|c| {
                let arguments: Value = serde_json::from_str(&c.arguments).unwrap();
                json!({"name": c.name, "arguments": arguments})
            })
            .collect();
        assert_eq!(json!(calls), want["tool_calls"], "{name}: calls");
    }
}

/// The grammar a forced call is held to between its `<tool_call>` tokens
/// takes what the protocol writes there, for the tools named.
#[test]
#[ignore = "needs QWEN4_TOKENIZER: Qwen4-35B-A3B's tiktoken.model"]
fn a_forced_call_is_held_to_the_protocols_syntax() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name}}).to_string();
    let source = template::call_grammar(&[tool("get_weather"), tool("search")]).unwrap();
    let grammar = Arc::new(Grammar::from_ebnf(&source, "root").unwrap());
    let s = specials();
    let takes = |name: &str, arguments: &str, cut: usize| {
        let turn = template::assistant("", "", &[(name, arguments)]).unwrap();
        let tokens: Vec<u32> = turn.iter().flat_map(|piece| piece.encode(encode)).collect();
        let at = |token: u32| tokens.iter().position(|&t| t == token).unwrap();
        let body = &tokens[at(s.call_open) + 1..at(s.call_close) - cut];
        let mut matcher =
            GrammarMatcher::new(grammar.clone(), tokenizer().clone(), vec![s.call_close], 10);
        body.iter().all(|&t| matcher.accept_token(t)) && matcher.accept_token(s.call_close)
    };
    assert!(takes("get_weather", r#"{"city": "Paris", "days": 3}"#, 0));
    assert!(takes("search", r#"{"query": "a\nb <b>"}"#, 0));
    assert!(takes("search", "{}", 0));
    assert!(!takes("other", "{}", 0));
    assert!(!takes("search", "{}", 1));
}
