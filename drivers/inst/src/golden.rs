//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt.

use compat::{ChatProtocol, ChatRequest, Incoming, parse_chat_as};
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
            let envelope = Incoming::parse(&json!({"body": scenario["body"]}).to_string()).unwrap();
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
