//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt.

use compat::{ChatProtocol, ChatRequest, Incoming, parse_chat_as};
use serde_json::{Value, json};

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
            let envelope = Incoming::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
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
