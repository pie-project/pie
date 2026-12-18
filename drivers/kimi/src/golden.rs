//! The driver against the releases' own encoder (`tests/golden`,
//! recorded by `tests/drivers/kimi_goldens.py`): the text of every
//! prompt.

use compat::{ChatProtocol, ChatRequest, Incoming, parse_chat_as};
use serde_json::{Value, json};

use crate::template;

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
            let envelope = Incoming::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
            Row {
                release: named(&releases, &want["release"]).clone(),
                req: parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap(),
                want,
            }
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_encoder_writes() {
    for Row { release, req, want } in rows() {
        template::check_args(&release["driver_args"]).unwrap();
        let at = format!("{}/{}", want["release"], want["name"]);
        match template::write(&req) {
            Ok(segments) => {
                assert_eq!(json!(segments.spelled()), want["text"], "{at}");
            }
            // What the release refuses is refused in its words.
            Err(why) => assert_eq!(json!(why), want["refused"], "{at}"),
        }
    }
}
