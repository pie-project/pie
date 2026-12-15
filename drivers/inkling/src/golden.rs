//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::RwLock;

use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::demux::Marks;
use crate::frame::{Framing, Held, Kind, Need, call_grammar, names_grammar};
use crate::template::{Format, STOPS};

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

/// Where Inkling's and Inkling-Small's template writes an empty text message
/// and the driver none: turns of calls whose content is `""`. The request
/// does not tell that from null, whose turn the template writes without one
/// (as the model writes its own), and that is what clients send back.
const EMPTY_TEXT: [&str; 5] = [
    "tool_round_no_text",
    "tool_round_no_text_reasoning",
    "earlier_loop_then_new_query",
    "loop_continues",
    "nested_args",
];

/// `row`'s text as the driver is to write it, and its tokens.
fn wanted(row: &Row) -> (Value, Value) {
    const EMPTY: &str = "<|message_model|><|content_text|><|end_message|>";
    let name = row.want["name"].as_str().unwrap();
    let text = row.want["text"].as_str().unwrap();
    let is = row.release["driver_args"]["format"] == "inkling" && EMPTY_TEXT.contains(&name);
    let empty = text.contains(EMPTY) && name != "empty_answer";
    assert_eq!(empty, is, "{}/{name}", row.want["release"]);
    if is {
        // The three ids of the message, taken out of the tokens too.
        let tokens: Vec<u64> = serde_json::from_value(row.want["tokens"].clone()).unwrap();
        let mut kept = Vec::new();
        for id in tokens {
            kept.push(id);
            if kept.ends_with(&[200_001, 200_004, 200_010]) {
                kept.truncate(kept.len() - 3);
            }
        }
        return (json!(text.replace(EMPTY, "")), json!(kept));
    }
    (row.want["text"].clone(), row.want["tokens"].clone())
}

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for row in rows() {
        let format = Format::of_args(&row.release["driver_args"]).unwrap();
        let at = format!("{}/{}", row.want["release"], row.want["name"]);
        let written = format.write(&row.req).unwrap().text();
        assert_eq!(json!(written), wanted(&row).0, "{at}");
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
        let Row { release, req, want } = &row;
        let format = Format::of_args(&release["driver_args"]).unwrap();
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
        let prompt = format.write(req).unwrap().encode(encode);
        assert_eq!(
            json!(prompt.tokens),
            wanted(&row).1,
            "{}/{}: {}",
            want["release"],
            want["name"],
            want["text"]
        );
        assert!(!prompt.ends.is_empty());
    }
}

/// A held answer by the tokens a release writes it in, marker by marker and
/// token by token, through the driver's own [`Framing`]: what it asks for
/// next is what the template wrote, and no stop is allowed early.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_held_answer_is_allowed_in_the_releases_tokens() {
    use std::sync::Arc;
    // An unoptimized build compiles past the host's five seconds.
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let names = vec!["get".to_string(), "get_weather".to_string()];
    let call = |name: &str, args: &str| {
        format!(
            "<|message_model|>{name}<|content_invoke_tool_json|>\
             {{\"name\":\"{name}\",\"args\":{args}}}<|end_message|>"
        )
    };
    let one = call(
        "get_weather",
        r#"{"city":"é \"1","days":[1,-2.5,{"a":null}]}"#,
    );
    let two = format!("{one}{}<|content_model_end_sampling|>", call("get", "{}"));
    let calls = |one| Kind::Calls {
        names: names.clone(),
        one,
    };
    let answer = "<|message_model|><|content_text|>{\"a\": \"é\"}<|end_message|>";
    for release in golden("releases.json") {
        let format = Format::of_args(&release["driver_args"]).unwrap();
        let path = format!(
            "{dir}/{}/{}/tokenizer.json",
            release["repo"].as_str().unwrap().replace('/', "--"),
            release["revision"].as_str().unwrap()
        );
        let t =
            Arc::new(tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path));
        let marks = Marks::find(|s| t.token_to_id(s).ok_or_else(|| s.to_string())).unwrap();
        let compiler = grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits.clone());
        let matcher = |what: Held, until: u32| {
            let compiled = match what {
                Held::Answer => compiler.compile_builtin_json(),
                Held::Name => compiler.compile_ebnf(&names_grammar(&names), "root"),
                Held::Call(at) => compiler.compile_ebnf(&call_grammar(&names[at]), "root"),
            };
            grammar::matcher::GrammarMatcher::with_compiled(compiled.unwrap(), vec![until], 0)
        };
        for (kind, text) in [
            (calls(true), one.as_str()),
            (calls(false), &two),
            (Kind::Answer, answer),
        ] {
            let mut ids = t.encode(text);
            if format.cues() {
                assert_eq!(ids.remove(0), marks.model);
            }
            let mut framing = Framing::new(marks, kind, format.cues());
            let mut ids = ids.into_iter().peekable();
            while framing.need() != Need::Nothing {
                let Need::Text { what, until } = framing.need() else {
                    framing.take(ids.next().unwrap(), "").unwrap();
                    continue;
                };
                let mut m = matcher(what, until);
                let mut written = Vec::new();
                loop {
                    let id = ids.next().unwrap();
                    let mask = m.fill_next_token_mask();
                    let allows = |id: u32| (mask[id as usize / 32] >> (id % 32)) & 1 == 1;
                    let at = format!(
                        "{}: {:?} {id}",
                        release["name"],
                        t.decode(&written, tokenizer::Specials::Keep)
                    );
                    assert!(allows(id), "{at}");
                    for mark in [marks.model, marks.text, marks.end_sampling] {
                        assert!(!allows(mark), "{at}: {mark}");
                    }
                    assert!(m.accept_token(id), "{at}");
                    if id == until {
                        break;
                    }
                    written.push(id);
                }
                framing
                    .take(until, &t.decode(&written, tokenizer::Specials::Keep))
                    .unwrap();
            }
            assert_eq!(ids.next(), None);
        }
    }
}
