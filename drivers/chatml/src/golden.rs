//! The driver against the host's ChatML template, for each variant
//! `models/lib/qwen35.poem` states (`tests/golden`, made by
//! `tests/golden/harness`: compat's prompt over the host's
//! `chat_template::chatml::ChatMLInstruct`, and the host's own decoders).
//!
//! Both need the tokenizer the goldens were recorded with, Qwen3.5's
//! `tokenizer.json`, named by `QWEN35_TOKENIZER` (`cargo test --
//! --ignored`).

use std::sync::OnceLock;

use inferlet_wire::{ChatProtocol, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::demux::{Demux, Event, Text};
use crate::prompt;
use crate::template::{Specials, Template, Variant};

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn tokenizer() -> &'static tokenizer::Tokenizer {
    static T: OnceLock<tokenizer::Tokenizer> = OnceLock::new();
    T.get_or_init(|| {
        let path = std::env::var("QWEN35_TOKENIZER")
            .expect("QWEN35_TOKENIZER names Qwen3.5's tokenizer.json");
        tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect("tokenizer")
    })
}

fn encode(text: &str) -> Vec<u32> {
    tokenizer().encode(text)
}

/// A token's own bytes, a character it splits left split, as the model's
/// `token_bytes` answers.
fn bytes(token: u32) -> Vec<u8> {
    tokenizer()
        .decoded_token_bytes(token)
        .map(<[u8]>::to_vec)
        .unwrap_or_default()
}

fn template(variant: &str) -> Template {
    let args = golden("render.expected.json")
        .into_iter()
        .find(|r| r["variant"] == variant)
        .map(|r| r["driver_args"].clone())
        .unwrap_or_else(|| panic!("no variant {variant}"));
    let specials = Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap();
    Template::new(encode, specials, Variant::of_args(&args).unwrap())
}

#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn a_prompt_is_the_tokens_the_hosts_template_wrote_in_every_variant() {
    let scenarios = golden("render.scenario.json");
    let expected = golden("render.expected.json");
    assert_eq!(expected.len(), 4 * scenarios.len());
    for want in &expected {
        let (variant, name) = (
            want["variant"].as_str().unwrap(),
            want["name"].as_str().unwrap(),
        );
        let t = template(variant);
        let scenario = scenarios.iter().find(|s| s["name"] == name).unwrap();
        let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope)
            .unwrap_or_else(|e| panic!("{variant}/{name}: {e:?}"));
        let prompt = prompt::build(&req, &t).unwrap();
        let want_tokens: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
        assert_eq!(
            prompt.tokens,
            want_tokens,
            "{variant}/{name}:\n got {:?}\nwant {:?}",
            tokenizer().decode(&prompt.tokens, tokenizer::Specials::Keep),
            want["text"]
        );
        let thinks = prompt::thinks(&req);
        assert_eq!(
            thinks,
            want["thinks"].as_bool().unwrap(),
            "{variant}/{name}"
        );
        assert_eq!(
            t.cue_opens(thinks),
            want["starts_inside"].as_bool().unwrap(),
            "{variant}/{name}: the cue's block"
        );
        assert_eq!(
            json!(t.specials.stops()),
            want["stops"],
            "{variant}/{name}: stops"
        );
    }
}

#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn an_output_reads_as_the_hosts_decoders_read_it_in_every_variant() {
    for want in golden("parse.expected.json") {
        let (variant, name) = (
            want["variant"].as_str().unwrap(),
            want["name"].as_str().unwrap(),
        );
        let t = template(variant);
        let inside = want["starts_inside"].as_bool().unwrap();
        assert_eq!(t.cue_opens(true), inside, "{variant}/{name}");
        let mut demux = Demux::new(
            || Text::new(bytes),
            (t.specials.think_open, t.specials.think_close),
            inside,
            "SHORTID00000".into(),
            0,
            true,
            t.variant.xml_tools,
        );
        let tokens: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
        let mut events: Vec<Event> = tokens.iter().flat_map(|&t| demux.feed(t)).collect();
        events.extend(demux.finish());
        let calls: Vec<Value> = demux
            .tool_calls
            .iter()
            .map(|c| {
                let arguments: Value = serde_json::from_str(&c.arguments).unwrap();
                json!({"name": c.name, "arguments": arguments})
            })
            .collect();
        let want_calls: Vec<Value> = want["calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let arguments: Value =
                    serde_json::from_str(c["arguments"].as_str().unwrap()).unwrap();
                json!({"name": c["name"], "arguments": arguments})
            })
            .collect();
        assert_eq!(calls, want_calls, "{variant}/{name}: calls");
        assert_eq!(
            demux.reasoning_text.trim(),
            want["reasoning"].as_str().unwrap().trim(),
            "{variant}/{name}: reasoning"
        );
        // No call's markup leaks out as content.
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                Event::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert!(!text.contains("<tool_call>"), "{variant}/{name}: {text:?}");
    }
}
