//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::RwLock;

use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};

use crate::marked::{Marked, Need, Tags};
use crate::minicpm;
use crate::template::{Forced, Format};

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

#[test]
fn a_prompt_is_the_text_the_releases_template_writes() {
    for Row { release, req, want } in rows() {
        let format = Format::of_args(&release["driver_args"]).unwrap();
        let at = format!("{}/{}", want["release"], want["name"]);
        let written = format.write(&req);
        if want["refused"].is_string() {
            assert!(written.is_err(), "{at}: {}", want["refused"]);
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
    for Row { release, req, want } in rows() {
        if want["refused"].is_string() {
            continue;
        }
        let format = Format::of_args(&release["driver_args"]).unwrap();
        if loaded != release["name"] {
            let path = format!(
                "{dir}/{}/{}/tokenizer.json",
                release["repo"].as_str().unwrap().replace('/', "--"),
                release["revision"].as_str().unwrap()
            );
            let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
            for stop in format.stops() {
                assert!(t.token_to_id(stop).is_some(), "{}: {stop}", release["name"]);
            }
            *TOKENIZER.write().unwrap() = Some(t);
            loaded = release["name"].clone();
        }
        let prompt = format.write(&req).unwrap().encode(encode);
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

/// Forced calls by the tokens a release spells them in, not their text: no
/// mask allows a special token, so a tag that is one is held by its id.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn forced_calls_are_allowed_in_the_releases_tokens() {
    use grammar::matcher::GrammarMatcher;
    use std::sync::Arc;
    // An unoptimized build compiles past the host's five seconds.
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let tools = ["f", "get"]
        .map(|name| json!({"type": "function", "function": {"name": name}}).to_string());
    for release in golden("releases.json") {
        let format = Format::of_args(&release["driver_args"]).unwrap();
        let at = &release["name"];
        let path = format!(
            "{dir}/{}/{}/tokenizer.json",
            release["repo"].as_str().unwrap().replace('/', "--"),
            release["revision"].as_str().unwrap()
        );
        let t = tokenizer::Tokenizer::from_file(std::path::Path::new(&path)).expect(&path);
        let t = Arc::new(t);
        let id = |s: &str| t.token_to_id(s).expect(s);
        let stops: Vec<u32> = format.stops().iter().map(|s| id(s)).collect();
        let compiler = grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits.clone());
        let matcher = |source: &str, until: &[u32]| {
            let compiled = compiler.compile_ebnf(source, "root").unwrap();
            GrammarMatcher::with_compiled(compiled, until.to_vec(), 0)
        };
        let allows = |m: &mut GrammarMatcher, id: u32| {
            (m.fill_next_token_mask()[id as usize / 32] >> (id % 32)) & 1 == 1
        };
        // The calls as the template writes them, past the cue's thinking.
        let (one, more) = match format {
            Format::Dots => (
                "\n<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\né <1\n</parameter>\n</invoke>\n</dots_function_call>",
                "\n<dots_function_call>\n<invoke name=\"get\">\n</invoke>\n</dots_function_call>",
            ),
            Format::Ernie => (
                "<ernie:tool_call>\n<invoke name=\"f\"><parameter name=\"a\">é <1</parameter><parameter name=\"b\">[2]</parameter></invoke>\n</ernie:tool_call>",
                "",
            ),
            Format::GigaChat => (
                "\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"f\">\n<｜GCML｜parameter name=\"a\" string=\"true\">é <1</｜GCML｜parameter>\n<｜GCML｜parameter name=\"b\" string=\"false\">[2, {\"c\": \"</\"}]</｜GCML｜parameter>\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>",
                "",
            ),
            Format::MiniCpm => (
                "\n\n<function name=\"f\"><param name=\"a\">é 1</param><param name=\"b\"><![CDATA[<a>]]\n&]]></param></function>",
                "\n<function name=\"get\"></function>",
            ),
        };
        for (text, single) in [(one.to_string(), true), (format!("{one}{more}"), false)] {
            let ids: Vec<u32> = t.encode(&text).into_iter().chain([stops[0]]).collect();
            let last = ids.len() - 1;
            match format.forced(&tools, single).unwrap() {
                Forced::Text(source) => {
                    let mut m = matcher(&source, &stops);
                    for (n, &id) in ids.iter().enumerate() {
                        assert!(allows(&mut m, id), "{at}: {n} of {text:?}");
                        assert!(
                            !single || n == last || !allows(&mut m, stops[0]),
                            "{at}: early stop"
                        );
                        assert!(m.accept_token(id), "{at}: {n}");
                    }
                }
                Forced::Marked(sources) => {
                    let tags = Tags {
                        function: id(minicpm::FUNCTION),
                        function_end: id(minicpm::FUNCTION_END),
                        param: id(minicpm::PARAM),
                        param_end: id(minicpm::PARAM_END),
                    };
                    let mut marked = Marked::new(tags, stops.clone(), single);
                    let mut m: Option<GrammarMatcher> = None;
                    for (n, &id) in ids.iter().enumerate() {
                        let until = match marked.need() {
                            Need::Tokens(allowed) => allowed,
                            Need::Text { what, until } => {
                                let m = m.get_or_insert_with(|| {
                                    matcher(&sources[what as usize], &until)
                                });
                                assert!(allows(m, id), "{at}: {n} of {text:?}");
                                assert!(m.accept_token(id), "{at}: {n}");
                                until
                            }
                        };
                        if until.contains(&id) {
                            marked.take(id).unwrap();
                            m = None;
                        } else {
                            assert!(m.is_some(), "{at}: {n} of {text:?}");
                        }
                    }
                    assert_eq!(m.map(|_| ()), None, "{at}");
                }
            }
        }
    }
}
