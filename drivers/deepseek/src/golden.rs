//! The driver against the host's DeepSeek template and demux, as compat
//! recorded them (`tests/golden`), both since removed: a frozen record.
//!
//! The parse goldens carry each token's bytes, so the demux runs here over
//! them alone. The render goldens need the tokenizer they were recorded
//! with: DeepSeek-R1's `tokenizer.json`, named by `DEEPSEEK_TOKENIZER`
//! (`cargo test -- --ignored`).

use std::cell::RefCell;
use std::collections::HashMap;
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

thread_local! {
    static BYTES: RefCell<HashMap<u32, Vec<u8>>> = RefCell::new(HashMap::new());
}

fn bytes(token: u32) -> Vec<u8> {
    BYTES.with(|b| b.borrow().get(&token).cloned().unwrap_or_default())
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn as_json(events: Vec<Event>) -> Vec<Value> {
    events
        .into_iter()
        .map(|e| match e {
            Event::Reasoning(s) => json!({"reasoning": s}),
            Event::ReasoningEnd => json!("reasoning_end"),
            Event::Text(s) => json!({"text": s}),
            Event::ToolCall(c) => {
                json!({"tool_call": {"id": c.id, "name": c.name, "arguments": c.arguments}})
            }
        })
        .collect()
}

#[test]
fn the_demux_reads_a_turn_as_the_hosts_did() {
    let scenarios = golden("parse.scenario.json");
    let expected = golden("parse.expected.json");
    // The tokens the goldens spell, by their bytes.
    BYTES.with(|b| {
        let mut b = b.borrow_mut();
        for case in &expected {
            for t in case["per_token"].as_array().unwrap() {
                b.insert(
                    t["token"].as_u64().unwrap() as u32,
                    unhex(t["bytes"].as_str().unwrap()),
                );
            }
        }
    });
    let id = |literal: &str| {
        BYTES.with(|b| {
            b.borrow()
                .iter()
                .find(|(_, bytes)| bytes.as_slice() == literal.as_bytes())
                .map(|(&id, _)| id)
                .unwrap_or_else(|| panic!("no golden token spells {literal:?}"))
        })
    };
    let think = (vec![id("<think>"), id("\n")], id("</think>"));
    assert_eq!(scenarios.len(), expected.len());
    for (scenario, want) in scenarios.iter().zip(&expected) {
        let name = want["name"].as_str().unwrap();
        assert_eq!(scenario["name"], want["name"]);
        let tools = scenario["tools"].as_bool().unwrap();
        let mut demux = Demux::new(
            || Text::new(bytes),
            Some(think.clone()),
            false,
            "SHORTID00000".into(),
            0,
            tools,
            true,
        );
        for (i, t) in want["per_token"].as_array().unwrap().iter().enumerate() {
            let token = t["token"].as_u64().unwrap() as u32;
            let got = as_json(demux.feed(token));
            assert_eq!(
                Value::Array(got),
                t["events"],
                "{name}: token {i} ({token})"
            );
        }
        assert_eq!(
            Value::Array(as_json(demux.finish())),
            want["finish"],
            "{name}: finish"
        );
        assert_eq!(
            demux.reasoning_text,
            want["reasoning_text"].as_str().unwrap(),
            "{name}"
        );
        let calls: Vec<Value> = demux
            .tool_calls
            .iter()
            .map(|c| json!({"id": c.id, "name": c.name, "arguments": c.arguments}))
            .collect();
        assert_eq!(Value::Array(calls), want["tool_calls"], "{name}: calls");
    }
}

fn tokenizer() -> &'static tokenizer::Tokenizer {
    static T: OnceLock<tokenizer::Tokenizer> = OnceLock::new();
    T.get_or_init(|| {
        let path = std::env::var("DEEPSEEK_TOKENIZER")
            .expect("DEEPSEEK_TOKENIZER names DeepSeek-R1's tokenizer.json");
        tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect("tokenizer")
    })
}

fn encode(text: &str) -> Vec<u32> {
    tokenizer().encode(text)
}

#[test]
#[ignore = "needs DEEPSEEK_TOKENIZER: DeepSeek-R1's tokenizer.json"]
fn a_prompt_is_the_text_the_hosts_template_wrote() {
    let specials = Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap();
    let t = Template::new(encode, specials, Variant::default()).unwrap();
    let scenarios = golden("render.scenario.json");
    let expected = golden("render.expected.json");
    assert_eq!(scenarios.len(), expected.len());
    let mut split = Vec::new();
    for (scenario, want) in scenarios.iter().zip(&expected) {
        let name = want["name"].as_str().unwrap();
        let envelope = Envelope::parse(&scenario["body"].to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let prompt = prompt::build(&req, &t).unwrap();
        let want_tokens: Vec<u32> = want["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_u64().unwrap() as u32)
            .collect();
        // The host encoded the system prompt and the tools apart; a release
        // encodes its text whole.
        let text = want["text"].as_str().unwrap();
        let host = tokenizer().decode(&want_tokens, tokenizer::Specials::Keep);
        assert_eq!(host, text, "{name}");
        if want_tokens != encode(text) {
            split.push(name);
        }
        assert_eq!(
            prompt.tokens,
            encode(text),
            "{name}:\n got {:?}\nwant {text:?}",
            tokenizer().decode(&prompt.tokens, tokenizer::Specials::Keep),
        );
        assert!(!prompt.thinking, "{name}");
        let stops: Vec<u32> = t.specials.stops().to_vec();
        assert_eq!(json!(stops), want["stops"], "{name}: stops");
    }
    assert_eq!(split, ["tools_system", "two_calls_two_answers"]);
}

/// The specials' ids here, past every byte's; a text's tokens are its bytes.
const LITERALS: [&str; 7] = [
    "<｜begin▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜end▁of▁sentence｜>",
    "<|EOT|>",
    "<think>",
    "</think>",
];

/// A template over byte tokens and the first `held` of [`LITERALS`].
fn spelled(held: usize, args: &Value) -> Template {
    let specials = Specials::find(|literal| {
        LITERALS[..held]
            .iter()
            .position(|l| *l == literal)
            .map(|at| 256 + at as u32)
    })
    .unwrap();
    let encode = |text: &str| text.bytes().map(u32::from).collect();
    Template::new(encode, specials, Variant::of_args(args).unwrap()).unwrap()
}

fn request(body: &Value) -> inferlet_wire::ChatRequest {
    let envelope = Envelope::parse(&body.to_string()).unwrap();
    parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap()
}

#[test]
fn tools_in_a_syntax_it_does_not_write_are_refused() {
    let hi = json!({"role": "user", "content": "hi"});
    let tool = json!({"type": "function", "function": {"name": "f", "parameters": {}}});
    let call = json!({"role": "assistant", "content": null, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]});
    let result = json!({"role": "tool", "tool_call_id": "c", "content": "1"});
    let (v3, none) = (
        spelled(7, &json!({"format": "v3"})),
        spelled(7, &json!({"format": "v3", "tools": "none"})),
    );
    for body in [
        json!({"messages": [hi], "tools": [tool]}),
        json!({"messages": [hi], "tools": [tool], "tool_choice": "none"}),
        json!({"messages": [hi, call, result, hi]}),
    ] {
        let req = request(&body);
        assert!(prompt::tools_written(&req, &v3).is_ok(), "{body}");
        let why = prompt::tools_written(&req, &none).unwrap_err();
        assert!(why.contains("not supported"), "{why}");
    }
    let plain = request(&json!({"messages": [hi]}));
    assert!(prompt::tools_written(&plain, &none).is_ok());
}

#[test]
fn a_prompt_ends_as_its_releases_template_ends_it() {
    let mut inside = 0;
    for case in golden("cue.expected.json") {
        let name = case["name"].as_str().unwrap();
        let held = if case["think_tokens"].as_bool().unwrap() {
            7
        } else {
            5
        };
        let t = spelled(held, &case["driver_args"]);
        let req = request(&case["body"]);
        let prompt = prompt::build(&req, &t).unwrap();
        let spelled: Vec<u8> = prompt
            .tokens
            .iter()
            .flat_map(|&id| match id.checked_sub(256) {
                Some(at) => LITERALS[at as usize].as_bytes().to_vec(),
                None => vec![id as u8],
            })
            .collect();
        let want = case["text"].as_str().unwrap();
        assert_eq!(String::from_utf8(spelled).unwrap(), want, "{name}");
        assert_eq!(
            prompt.thinking,
            want.trim_end().ends_with("<think>"),
            "{name}: whether it ends inside a block"
        );
        inside += usize::from(prompt.thinking);
    }
    assert!(inside > 0, "no golden ends inside a block");
}

/// The releases' own texts over R1's tokenizer, not each release's own.
#[test]
#[ignore = "needs DEEPSEEK_TOKENIZER: DeepSeek-R1's tokenizer.json"]
fn a_prompt_is_the_tokens_of_each_releases_text() {
    let specials = |thinks: bool| {
        let mut specials = Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap();
        specials.think = specials.think.filter(|_| thinks);
        specials
    };
    let mut split = Vec::new();
    for case in golden("cue.expected.json") {
        let variant = Variant::of_args(&case["driver_args"]).unwrap();
        let held = specials(case["think_tokens"].as_bool().unwrap());
        let t = Template::new(encode, held, variant).unwrap();
        let prompt = prompt::build(&request(&case["body"]), &t).unwrap();
        if prompt.tokens != encode(case["text"].as_str().unwrap()) {
            split.push(case["name"].clone());
        }
    }
    assert_eq!(split, Vec::<Value>::new());
}
