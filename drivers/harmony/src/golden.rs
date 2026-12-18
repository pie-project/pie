//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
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
            let envelope = Incoming::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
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

/// The driver's own golden, written by hand: the template drops every call
/// of a message but its first.
#[test]
fn a_message_of_several_calls_keeps_them_all() {
    for row in golden("calls.json") {
        let envelope = Incoming::parse(&json!({"body": row["body"]}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
        let written = template::write(&req, 0).unwrap();
        assert_eq!(json!(written.text()), row["text"], "{}", row["name"]);
    }
}
