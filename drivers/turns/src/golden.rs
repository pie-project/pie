//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::OnceLock;

use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::prompt;
use crate::template::Template;

fn golden(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/golden/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn named<'a>(rows: &'a [Value], name: &Value) -> &'a Value {
    rows.iter().find(|r| &r["name"] == name).unwrap()
}

/// Each row: the release, the request its scenario makes, the row. A release
/// that reads pictures has its own scenarios, every content a list of parts:
/// its template writes nothing for a string.
fn rows() -> Vec<(Value, ChatRequest, Value)> {
    let mut rows = rows_of("");
    rows.extend(rows_of("paddleocr_vl/"));
    rows
}

/// A picture as the release's template writes it, before its processor
/// lays its placeholder out to the picture's size.
const PICTURE: &str = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>";

fn rows_of(dir: &str) -> Vec<(Value, ChatRequest, Value)> {
    let golden = |name: &str| golden(&format!("{dir}{name}"));
    let (releases, scenarios) = (golden("releases.json"), golden("render.scenario.json"));
    let rows = golden("render.expected.json");
    assert_eq!(rows.len(), releases.len() * scenarios.len());
    rows.into_iter()
        .map(|row| {
            let scenario = named(&scenarios, &row["name"]);
            let envelope = Envelope::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
            let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
            (named(&releases, &row["release"]).clone(), req, row)
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for (release, req, row) in rows() {
        let t = Template::of_args(&release["driver_args"]).unwrap();
        assert_eq!(t.refuses(&req), None);
        let pictured = t.chat.unwrap().write(&req, |p, _| {
            p.control(PICTURE);
            Ok(())
        });
        let text = pictured.unwrap().text();
        assert_eq!(
            json!(text),
            row["text"],
            "{}/{}",
            row["release"],
            row["name"]
        );
    }
}

#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_prompt_is_the_tokens_the_releases_tokenizer_makes() {
    static TOKENIZER: OnceLock<std::sync::Mutex<tokenizer::Tokenizer>> = OnceLock::new();
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let mut loaded = Value::Null;
    for (release, req, row) in rows() {
        if loaded != release["name"] {
            let path = format!(
                "{dir}/{}/{}/tokenizer.json",
                release["repo"].as_str().unwrap().replace('/', "--"),
                release["revision"].as_str().unwrap()
            );
            let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
            match TOKENIZER.get() {
                Some(held) => *held.lock().unwrap() = t,
                None => _ = TOKENIZER.set(std::sync::Mutex::new(t)),
            }
            loaded = release["name"].clone();
        }
        let t = Template::of_args(&release["driver_args"]).unwrap();
        t.stop_ids(|s| TOKENIZER.get().unwrap().lock().unwrap().token_to_id(s))
            .unwrap();
        let encode = |text: &str| TOKENIZER.get().unwrap().lock().unwrap().encode(text);
        let prompt =
            prompt::build_with(&req, &t, None, encode, |_| Ok((encode(PICTURE), ()))).unwrap();
        assert_eq!(
            json!(prompt.tokens),
            row["tokens"],
            "{}/{}: {}",
            row["release"],
            row["name"],
            row["text"]
        );
    }
}
