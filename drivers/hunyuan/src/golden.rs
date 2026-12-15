//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::RwLock;

use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::template::{self, STOPS};

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn named<'a>(rows: &'a [Value], name: &Value) -> &'a Value {
    rows.iter().find(|r| &r["name"] == name).unwrap()
}

/// One prompt of one release, and what its template makes of it.
struct Row {
    release: Value,
    req: ChatRequest,
    want: Value,
}

fn rows() -> Vec<Row> {
    let (releases, scenarios) = (golden("releases.json"), golden("render.scenario.json"));
    let rows = golden("render.expected.json");
    assert!(rows.len() > 3 * releases.len());
    rows.into_iter()
        .map(|want| {
            let scenario = named(&scenarios, &want["name"]);
            let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
            Row {
                release: named(&releases, &want["release"]).clone(),
                req: parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap(),
                want,
            }
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for Row { req, want, .. } in rows() {
        let at = format!("{}/{}", want["release"], want["name"]);
        let written = template::write(&req);
        if want["refused"].is_string() {
            assert!(written.is_err(), "{at}: {}", want["refused"]);
            continue;
        }
        assert_eq!(json!(written.unwrap().text()), want["text"], "{at}");
    }
}

#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_prompt_is_the_tokens_the_releases_tokenizer_makes() {
    static TOKENIZER: RwLock<Option<tokenizer::Tokenizer>> = RwLock::new(None);
    fn encode(text: &str) -> Vec<u32> {
        TOKENIZER.read().unwrap().as_ref().unwrap().encode(text)
    }
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let mut loaded = Value::Null;
    for Row { release, req, want } in rows() {
        if want["refused"].is_string() {
            continue;
        }
        if loaded != release["name"] {
            let path = format!(
                "{dir}/{}/{}/tokenizer.json",
                release["repo"].as_str().unwrap().replace('/', "--"),
                release["revision"].as_str().unwrap()
            );
            let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
            for stop in STOPS {
                assert!(t.token_to_id(stop).is_some(), "{}: {stop}", release["name"]);
            }
            *TOKENIZER.write().unwrap() = Some(t);
            loaded = release["name"].clone();
        }
        let prompt = template::write(&req).unwrap().encode(encode);
        assert_eq!(
            json!(prompt.tokens),
            want["tokens"],
            "{}/{}: {}",
            want["release"],
            want["name"],
            want["text"]
        );
        assert!(!prompt.ends.is_empty());
    }
}

/// Forced calls by the tokens the release spells them in, not their text: no
/// mask allows a special token.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn forced_calls_are_allowed_in_the_releases_tokens() {
    use grammar::matcher::GrammarMatcher;
    use std::sync::Arc;
    // An unoptimized build compiles past the host's five seconds.
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let tool = json!({"type": "function", "function": {"name": "f"}}).to_string();
    let call = "<tool_calls:opensource><tool_call:opensource>f<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>é <1</arg_value:opensource><arg_key:opensource>b</arg_key:opensource><arg_value:opensource>[2]</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    for release in golden("releases.json") {
        let at = &release["name"];
        let path = format!(
            "{dir}/{}/{}/tokenizer.json",
            release["repo"].as_str().unwrap().replace('/', "--"),
            release["revision"].as_str().unwrap()
        );
        let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
        let t = Arc::new(t);
        let id = |s: &str| t.token_to_id(s).expect(s);
        let stops = STOPS.map(id).to_vec();
        let compiler = grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits.clone());
        for (single, text) in [
            (true, call.to_string()),
            (
                false,
                call.replace(
                    "</tool_calls",
                    "<tool_call:opensource>f</tool_call:opensource></tool_calls",
                ),
            ),
        ] {
            let grammar = template::tool_call_grammar(std::slice::from_ref(&tool), single).unwrap();
            let compiled = compiler.compile_ebnf(&grammar, "root").unwrap();
            let ids: Vec<u32> = t.encode(&text).into_iter().chain([stops[0]]).collect();
            let mut m = GrammarMatcher::with_compiled(compiled.clone(), stops.clone(), 0);
            let last = ids.len() - 1;
            for (n, id) in ids.into_iter().enumerate() {
                let mask = m.fill_next_token_mask();
                let allows = |id: u32| (mask[id as usize / 32] >> (id % 32)) & 1 == 1;
                assert!(allows(id), "{at}: {id}");
                assert!(
                    n == last || !allows(stops[0]),
                    "{at}: the stop is allowed early"
                );
                assert!(m.accept_token(id), "{at}: {id}");
            }
        }
    }
}
