//! The driver against the host's ChatML template, for each variant
//! `models/lib/qwen35.poem` states (`tests/golden`, made by
//! compat's prompt over the host's ChatML template, and the host's own
//! decoders, both since removed: a frozen record).
//!
//! Both need the tokenizer the goldens were recorded with, Qwen3.5's
//! `tokenizer.json`, named by `QWEN35_TOKENIZER` (`cargo test --
//! --ignored`).

use std::sync::OnceLock;

use inferlet::pieces::Mark;
use inferlet_wire::{ChatProtocol, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::demux::{Demux, Event, Text};
use crate::prompt;
use crate::template::{Specials, Template, Variant};

fn recorded(name: &str) -> Vec<Value> {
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

/// A run of a prompt, its marks kept.
fn marked(run: &[(Mark, &str)]) -> Vec<u32> {
    golden::encode(tokenizer(), run)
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
    let args = recorded("render.expected.json")
        .into_iter()
        .find(|r| r["variant"] == variant)
        .map(|r| r["driver_args"].clone())
        .unwrap_or_else(|| panic!("no variant {variant}"));
    let specials = Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap();
    Template::new(marked, specials, Variant::of_args(&args).unwrap()).unwrap()
}

/// Where the host split a newline from the text it shares a token with.
const HOST_SPLIT: &[&str] = &[
    "interleaved/tools_empty_system",
    "interleaved/tool_round_no_text",
    "next/tools_empty_system",
    "next/tool_round_no_text",
];

#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn a_prompt_is_the_text_the_hosts_template_wrote_in_every_variant() {
    let scenarios = recorded("render.scenario.json");
    let expected = recorded("render.expected.json");
    assert_eq!(expected.len(), 4 * scenarios.len());
    let mut split = Vec::new();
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
        let prompt = prompt::build(&req, &t, None).unwrap();
        // The host encoded a turn in pieces; a release encodes its text whole.
        let host: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
        let text = want["text"].as_str().unwrap();
        assert_eq!(
            tokenizer().decode(&host, tokenizer::Specials::Keep),
            text,
            "{variant}/{name}"
        );
        if host != encode(text) {
            split.push(format!("{variant}/{name}"));
        }
        assert_eq!(
            prompt.tokens,
            encode(text),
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
    assert_eq!(split, HOST_SPLIT);
}

#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn an_output_reads_as_the_hosts_decoders_read_it_in_every_variant() {
    for want in recorded("parse.expected.json") {
        let (variant, name) = (
            want["variant"].as_str().unwrap(),
            want["name"].as_str().unwrap(),
        );
        let t = template(variant);
        let inside = want["starts_inside"].as_bool().unwrap();
        assert_eq!(t.cue_opens(true), inside, "{variant}/{name}");
        let mut demux = Demux::new(
            || Text::new(bytes),
            t.think,
            inside,
            "SHORTID00000".into(),
            0,
            true,
            t.variant.tools.xml_calls(),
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

/// Where the driver writes a prompt otherwise than a release's own chat
/// template, by the release: no knob covers these.
const DIFFERS: &[(&str, &[&str])] = &[
    ("qwen25", &[]),
    ("qwen3", &[]),
    ("qwen3_2507", &[]),
    ("qwen3_vl", &[]),
    // Its template passes over tools and calls in silence; the driver refuses
    // them.
    (
        "qwen25_vl",
        &[
            "tools_offered",
            "tools_system",
            "tools_empty_system",
            "tools_effort_low",
            "tools_thinking_off",
            "tool_round",
            "tool_round_no_text",
            "tool_round_no_text_reasoning",
            "two_calls_two_results",
            "earlier_loop_then_new_query",
            "loop_continues",
            "nested_args",
            "unicode",
            "compact_args",
            "results_with_outer_newlines",
            "thinking_preserved",
            "thinking_not_preserved",
        ],
    ),
    ("qwen3_coder", &[]),
    // Reasoning is read from `reasoning_content` alone: spelled inline, it stays
    // in the content behind an empty block.
    ("qwen38_flash_next", &["history_reasoning_inline"]),
    // As Qwen 3.8 Flash Next's.
    ("bonsai_2p5", &["history_reasoning_inline"]),
];

/// Where the text is the release's and the tokens are not, by the release: an
/// assistant's answer spells a thinking block, which a template that knows no
/// thinking leaves in it. Qwen3.5's tokenizer, like Qwen 3's, makes the block its tokens
/// (Qwen 2.5's own knows no such token); the driver keeps it text.
const SPELLS: &[(&str, &[&str])] = &[
    ("qwen25", &["history_reasoning_inline"]),
    ("qwen3_2507", &["history_reasoning_inline"]),
    ("qwen3_vl", &["history_reasoning_inline"]),
    ("qwen25_vl", &["history_reasoning_inline"]),
    ("qwen3_coder", &["history_reasoning_inline"]),
];

/// Each release's template over the scenarios, and over those only a release
/// answers for (`release.scenario.json`): its text (`release.expected.json`,
/// recorded by `harness/releases.py`) encoded whole is the driver's prompt with
/// the knobs the release's programs state, except exactly where `DIFFERS` says.
#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn a_prompt_is_the_tokens_of_each_releases_template_but_where_known() {
    let mut scenarios = recorded("render.scenario.json");
    scenarios.extend(recorded("release.scenario.json"));
    let specials = Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap();
    let rows_recorded = recorded("release.expected.json");
    for (release, differs) in DIFFERS {
        let rows: Vec<&Value> = rows_recorded
            .iter()
            .filter(|r| r["release"] == *release)
            .collect();
        assert_eq!(rows.len(), scenarios.len(), "{release}");
        let (mut found, mut spells) = (Vec::new(), Vec::new());
        for want in rows {
            // A conversation the template refuses has no text to compare.
            let Some(text) = want["text"].as_str() else {
                continue;
            };
            let name = want["name"].as_str().unwrap();
            let variant = Variant::of_args(&want["driver_args"]).unwrap();
            let t = Template::new(marked, specials, variant).unwrap();
            let scenario = scenarios.iter().find(|s| s["name"] == name).unwrap();
            let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
            let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope)
                .unwrap_or_else(|e| panic!("{release}/{name}: {e:?}"));
            let Ok(prompt) = prompt::build(&req, &t, None) else {
                found.push(name);
                continue;
            };
            // The template's text is encoded whole, as the release encodes it.
            if tokenizer().decode(&prompt.tokens, tokenizer::Specials::Keep) != text {
                found.push(name);
            } else if prompt.tokens != encode(text) {
                spells.push(name);
            }
        }
        assert_eq!(found, *differs, "{release}");
        let listed = SPELLS.iter().find(|(r, _)| r == release);
        assert_eq!(
            spells,
            listed.map_or(&[][..], |(_, names)| names),
            "{release}"
        );
    }
    assert_eq!(rows_recorded.len(), DIFFERS.len() * scenarios.len());
}

/// A user turn's pictures and texts, in every order a client sends them, as
/// the picture-reading releases' templates write them
/// (`picture.expected.json`). A picture here is the span the template marks,
/// one placeholder long.
#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn a_picture_stands_where_each_releases_template_writes_it() {
    let scenarios = recorded("picture.scenario.json");
    let specials = Specials::find(|literal| tokenizer().token_to_id(literal)).unwrap();
    let rows_recorded = recorded("picture.expected.json");
    assert_eq!(rows_recorded.len() % scenarios.len(), 0);
    assert!(!rows_recorded.is_empty());
    for want in rows_recorded {
        let at = format!("{}/{}", want["release"], want["name"]);
        let variant = Variant::of_args(&want["driver_args"]).unwrap();
        let t = Template::new(marked, specials, variant).unwrap();
        let scenario = scenarios
            .iter()
            .find(|s| s["name"] == want["name"])
            .unwrap();
        let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope)
            .unwrap_or_else(|e| panic!("{at}: {e:?}"));
        let prompt = prompt::build_with(&req, &t, |bytes| {
            let span = encode("<|vision_start|><|image_pad|><|vision_end|>");
            Ok((inferlet::pieces::Span::from(span), bytes.to_vec()))
        })
        .unwrap();
        assert_eq!(
            prompt.tokens,
            encode(want["text"].as_str().unwrap()),
            "{at}"
        );
        let sent: Vec<&Vec<u8>> = req.messages.iter().flat_map(|m| &m.images).collect();
        assert_eq!(prompt.images.iter().collect::<Vec<_>>(), sent, "{at}");
    }
}

/// Qwen 3.8 writes one instruction for `xhigh`, for `high` and for a
/// request that states no effort.
#[test]
#[ignore = "needs QWEN35_TOKENIZER: Qwen3.5's tokenizer.json"]
fn a_high_effort_and_none_stated_read_as_xhigh() {
    let t = template("qwen38");
    let tokens = |effort: Value| {
        let body = json!({"model": "m", "reasoning_effort": effort,
            "messages": [{"role": "user", "content": "Hi"}]});
        let envelope = Envelope::parse(&json!({ "body": body }).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
        prompt::build(&req, &t, None).unwrap().tokens
    };
    let xhigh = tokens(json!("xhigh"));
    assert_eq!(tokens(json!("high")), xhigh);
    assert_eq!(tokens(Value::Null), xhigh);
    assert_ne!(tokens(json!("low")), xhigh);
}

/// Nanbeige 4.3's template over the 28 and over rows of its own
/// (`tests/golden/nanbeige`, recorded by `tests/drivers/release_goldens.py`
/// at a pinned commit), token for token by its own tokenizer.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_prompt_is_the_tokens_of_nanbeiges_template() {
    static T: OnceLock<tokenizer::Tokenizer> = OnceLock::new();
    let release = recorded("nanbeige/releases.json").remove(0);
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let path = format!(
        "{dir}/{}/{}/tokenizer.json",
        release["repo"].as_str().unwrap().replace('/', "--"),
        release["revision"].as_str().unwrap()
    );
    let t = T.get_or_init(|| {
        tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect("tokenizer")
    });
    let specials = Specials::find(|literal| t.token_to_id(literal)).unwrap();
    let variant = Variant::of_args(&release["driver_args"]).unwrap();
    let template = Template::new(
        |run| golden::encode(T.get().unwrap(), run),
        specials,
        variant,
    )
    .unwrap();
    let scenarios = recorded("nanbeige/render.scenario.json");
    let (mut refused, mut differs) = (0, Vec::new());
    for want in recorded("nanbeige/render.expected.json") {
        let name = &want["name"];
        let scenario = scenarios.iter().find(|s| s["name"] == *name).unwrap();
        let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
        let prompt = prompt::build(&req, &template, None);
        if want["refused"].is_string() {
            assert!(prompt.is_err(), "{name}");
            refused += 1;
            continue;
        }
        if json!(prompt.unwrap().tokens) != want["tokens"] {
            differs.push(name.as_str().unwrap().to_string());
        }
    }
    assert!(refused > 0);
    // The template prints a null text as the word `None`. The driver writes
    // none: the request does not tell a null text from an empty one.
    assert_eq!(differs, ["round_null_text"]);
}
