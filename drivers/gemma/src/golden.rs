//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt.

use compat::{ChatProtocol, ChatRequest, Incoming, parse_chat_as};
use inferlet::pieces::Span;
use serde_json::{Value, json};

use crate::template::{Format, Variant};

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

/// How a release's template marks a picture, whose tokens its processor
/// writes there, and what stands around them.
fn picture(variant: &Variant) -> (&'static str, String) {
    match variant.format {
        Format::Gemma4 => ("<|image|>", "<|image|>".into()),
        _ => ("<start_of_image>", "\n\n<start_of_image>\n\n".into()),
    }
}

/// `span` for each picture of `req`.
fn spans(req: &ChatRequest, span: &[u32]) -> Vec<Vec<Span>> {
    let pictures = |n: usize| vec![Span::from(span.to_vec()); n];
    req.messages
        .iter()
        .map(|m| pictures(m.images.len()))
        .collect()
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    let bytes = |text: &str| text.bytes().map(u32::from).collect::<Vec<u32>>();
    let mut pictured = 0;
    for Row { release, req, want } in rows() {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        let at = format!("{}/{}", want["release"], want["name"]);
        let (mark, written) = picture(&variant);
        let spans = spans(&req, &bytes(mark));
        pictured += usize::from(spans.iter().any(|m| !m.is_empty()));
        match variant.write(&req, &spans) {
            Ok((pieces, thinking)) => {
                // A byte a token, so that a picture's are read back in place.
                let tokens = pieces.encode(|run| {
                    run.iter()
                        .flat_map(|(_, text)| text.bytes().map(u32::from))
                        .collect()
                });
                let text = tokens.tokens.iter().map(|&b| b as u8).collect();
                let text = String::from_utf8(text).unwrap();
                let release = want["text"].as_str().expect(&at);
                assert_eq!(text, release.replace(mark, &written), "{at}");
                assert_eq!(thinking, text.ends_with("<|channel>thought\n"), "{at}");
            }
            // What the release refuses is refused in its words.
            Err(why) => assert_eq!(json!(why), want["refused"], "{at}"),
        }
    }
    assert!(pictured > 0);
}
