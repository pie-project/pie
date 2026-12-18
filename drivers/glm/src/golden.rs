//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt.

use compat::{ChatRequest, Incoming, parse_chat_pictured};
use inferlet::pieces::Span;
use serde_json::{Value, json};

use crate::template::Variant;

/// What a release's template writes for a picture, its processor widening the
/// middle token to the picture's own count.
const PICTURE: &str = "<|begin_of_image|><|image|><|end_of_image|>";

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
                req: parse_chat_pictured(&envelope).unwrap().1,
                want,
            }
        })
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for Row { release, req, want } in rows() {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        let at = format!("{}/{}", want["release"], want["name"]);
        // Characters for tokens, so that a picture's place shows.
        let chars = |t: &str| t.chars().map(u32::from).collect::<Vec<u32>>();
        let written = variant.write(&req, &mut |_| Ok(Span::from(chars(PICTURE))));
        if want["refused"].is_string() {
            assert!(written.is_err(), "{at}: {}", want["refused"]);
            continue;
        }
        let written = written
            .unwrap()
            .encode(|run| run.iter().flat_map(|(_, t)| chars(t)).collect());
        let text: String = written
            .tokens
            .into_iter()
            .filter_map(char::from_u32)
            .collect();
        assert_eq!(json!(text), want["text"], "{at}");
    }
}
