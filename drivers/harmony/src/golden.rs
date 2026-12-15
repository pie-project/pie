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
                time: scenario["time"].as_u64().unwrap_or(0),
                want,
            }
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for row in rows() {
        let Row {
            release,
            req,
            time,
            want,
        } = row;
        template::read_args(&release["driver_args"]).unwrap();
        let at = format!("{}/{}", want["release"], want["name"]);
        let written = template::write(&req, time);
        if want["refused"].is_string() {
            // The one conversation this driver writes and the template does
            // not: reasoning and text ahead of one call, as it answers them.
            let both = want["refused"]
                .as_str()
                .unwrap()
                .contains("Cannot pass both");
            assert_eq!(written.is_ok(), both, "{at}: {}", want["refused"]);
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
    for row in rows() {
        let Row {
            release,
            req,
            time,
            want,
        } = row;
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
        let prompt = template::write(&req, time).unwrap().encode(encode);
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

/// The driver's own golden, written by hand: the template drops every call
/// of a message but its first.
#[test]
fn a_message_of_several_calls_keeps_them_all() {
    for row in golden("calls.json") {
        let envelope = Envelope::parse(&json!({"body": row["body"]}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
        let written = template::write(&req, 0).unwrap();
        assert_eq!(json!(written.text()), row["text"], "{}", row["name"]);
    }
}

/// A held answer by the tokens the release spells it in, through the walk and
/// its grammars: the header's text is the model's own tokens.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_held_answer_is_allowed_in_the_releases_tokens() {
    use crate::forced::{Allowed, Walk};
    use std::sync::Arc;
    // An unoptimized build compiles past the host's five seconds.
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let release = &golden("releases.json")[0];
    let path = format!(
        "{dir}/{}/{}/tokenizer.json",
        release["repo"].as_str().unwrap().replace('/', "--"),
        release["revision"].as_str().unwrap()
    );
    let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
    let t = Arc::new(t);
    let held = crate::Model::find(|s| t.token_to_id(s), |s| t.encode(s)).unwrap();
    let matcher = |compiled, stops: &[u32]| {
        grammar::matcher::GrammarMatcher::with_compiled(compiled, stops.to_vec(), 0)
    };
    let thought = "<|channel|>analysis<|message|>Weather, é.<|end|><|start|>assistant";
    let call = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
                {\"city\": \"Oslo é\"}<|call|>";
    let last = "<|channel|>final<|message|>{\"city\": \"Oslo é\"}<|return|>";
    let schema = r#"{"type": "object", "properties": {"city": {"type": "string"}}}"#;
    for (names, answer) in [(vec!["get", "get_weather"], call), (vec![], last)] {
        for answer in [answer.to_string(), format!("{thought}{answer}")] {
            let names: Vec<String> = names.iter().map(|n| (*n).to_string()).collect();
            let mut walk = Walk::new(held.clone(), names);
            let compiler =
                grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits.clone());
            let mut headers = [false, true].map(|thought| {
                let compiled = compiler
                    .compile_ebnf(&walk.header(thought), "root")
                    .unwrap();
                matcher(compiled, &[held.marks.constrain])
            });
            let options = grammar::json_schema::JsonSchemaOptions::default();
            let compiled = compiler.compile_json_schema(schema, &options).unwrap();
            let mut body = matcher(compiled, &held.stops);
            for id in t.encode(&answer) {
                let spelled = t.decoded_token_bytes(id).unwrap_or_default().to_vec();
                let shown = String::from_utf8_lossy(&spelled).into_owned();
                let m = match walk.allowed() {
                    Allowed::One(only) => {
                        assert_eq!(only, id, "{answer}: {shown}");
                        None
                    }
                    Allowed::Header { thought } => Some(&mut headers[usize::from(thought)]),
                    Allowed::Body(_) => Some(&mut body),
                    Allowed::Thought => None,
                    Allowed::Nothing => panic!("{answer}: {shown} past the end"),
                };
                if let Some(m) = m {
                    let allowed = (m.fill_next_token_mask()[id as usize / 32] >> (id % 32)) & 1;
                    assert_eq!(allowed, 1, "{answer}: {shown}");
                    assert!(m.accept_token(id), "{answer}: {shown}");
                }
                walk.accept(id, &spelled).unwrap();
            }
            assert!(walk.ended(), "{answer}");
        }
    }
}
