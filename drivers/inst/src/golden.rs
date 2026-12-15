//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::RwLock;

use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::template::Variant;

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
    time: u64,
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
                time: scenario["time"].as_u64().unwrap(),
                want,
            }
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for Row {
        release,
        req,
        time,
        want,
    } in rows()
    {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        let text = variant.write(&req, time, &[]).unwrap().text();
        assert_eq!(
            json!(text),
            want["text"],
            "{}/{}",
            want["release"],
            want["name"]
        );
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
    for Row {
        release,
        req,
        time,
        want,
    } in rows()
    {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        if loaded != release["name"] {
            let path = format!(
                "{dir}/{}/{}/tokenizer.json",
                release["repo"].as_str().unwrap().replace('/', "--"),
                release["revision"].as_str().unwrap()
            );
            let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
            for stop in variant.stops() {
                assert!(t.token_to_id(stop).is_some(), "{}: {stop}", release["name"]);
            }
            *TOKENIZER.write().unwrap() = Some(t);
            loaded = release["name"].clone();
        }
        let prompt = variant.write(&req, time, &[]).unwrap().encode(encode);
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

/// A forced call by the tokens a release spells it in, not its text: the
/// marker is a special token, which the grammar's mask never allows, and
/// what follows it is allowed token by token, to the stop.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_forced_call_is_allowed_in_the_releases_tokens() {
    use std::sync::Arc;
    // An unoptimized build compiles past the host's five seconds.
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let tool = json!({"type": "function", "function": {"name": "f"}}).to_string();
    let mut held = 0;
    for release in golden("releases.json") {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        let Some(marker) = variant.call_marker() else {
            continue;
        };
        let at = &release["name"];
        let path = format!(
            "{dir}/{}/{}/tokenizer.json",
            release["repo"].as_str().unwrap().replace('/', "--"),
            release["revision"].as_str().unwrap()
        );
        let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
        let t = Arc::new(t);
        let marker_id = t.token_to_id(marker).unwrap();
        let stop = t.token_to_id(variant.stops()[0]).unwrap();
        let grammar = variant
            .tool_call_grammar(std::slice::from_ref(&tool), true)
            .unwrap();
        // The call as the release's template spells one, after its marker.
        let gap = if grammar.starts_with("root ::= \" [") {
            " "
        } else {
            ""
        };
        let call = format!(r#"{gap}[{{"name": "f", "arguments": {{"a": "é 1"}}}}]"#);
        let tokens = t.encode(&format!("{marker}{call}"));
        assert_eq!(tokens[0], marker_id, "{at}");
        let compiled = grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits.clone())
            .compile_ebnf(&grammar, "root")
            .unwrap();
        let mut m = grammar::matcher::GrammarMatcher::with_compiled(compiled, vec![stop], 0);
        let allows = |m: &mut grammar::matcher::GrammarMatcher, id: u32| {
            m.fill_next_token_mask()[id as usize / 32] >> (id % 32) & 1 == 1
        };
        assert!(!allows(&mut m, marker_id), "{at}: a mask allows the marker");
        assert!(!m.accept_token(marker_id), "{at}");
        for &id in &tokens[1..] {
            assert!(!allows(&mut m, stop), "{at}: the stop is allowed early");
            assert!(
                allows(&mut m, id),
                "{at}: {id} {:?}",
                t.decoded_token_bytes(id)
            );
            assert!(m.accept_token(id), "{at}: {id}");
        }
        assert!(allows(&mut m, stop) && m.accept_token(stop), "{at}");
        held += 1;
    }
    assert_eq!(held, 4);
}
