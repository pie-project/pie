//! The driver against the releases' own encoder (`tests/golden`,
//! recorded by `tests/drivers/kimi_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::{Arc, RwLock};

use inferlet::stand_in::{CHARS, StandIns};
use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};
use tokenizer::Tokenizer;

use crate::segments::Vocabulary;
use crate::template::{self, CLOSE, OPEN, SEP, STOOD_IN, STOPS};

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

static TOKENIZER: RwLock<Option<Arc<Tokenizer>>> = RwLock::new(None);

/// The release's tokenizer, where `kimi_goldens.py` keeps it, as the
/// template's vocabulary takes it.
fn load(release: &Value) -> Arc<Tokenizer> {
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let path = format!(
        "{dir}/{}/{}/tiktoken.model",
        release["repo"].as_str().unwrap().replace('/', "--"),
        release["revision"].as_str().unwrap()
    );
    // A rank file states no split: the program that serves the release does.
    let spec = serde_json::from_value(release["tokenizer"].clone()).unwrap();
    let t = Tokenizer::from_spec_file(&spec, std::path::Path::new(&path)).expect(&path);
    let t = Arc::new(t);
    *TOKENIZER.write().unwrap() = Some(t.clone());
    t
}

fn vocabulary(t: &Tokenizer) -> Vocabulary {
    fn held() -> Arc<Tokenizer> {
        TOKENIZER.read().unwrap().clone().unwrap()
    }
    // As the driver asks for them of the host.
    let special = t.special_token_ids().iter();
    let mut controls: Vec<String> = special
        .map(|&id| t.decode(&[id], tokenizer::Specials::Keep))
        .filter(|literal| !literal.is_empty())
        .collect();
    controls.extend(STOOD_IN.map(String::from));
    Vocabulary {
        encode: |text| held().encode(text),
        control: |literal| held().token_to_id(literal),
        controls,
    }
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

/// Walks `tokens` under `grammar` as a driver does, through `stand_ins`:
/// each is allowed where it comes, no stand-in ever is, and the end allows
/// `ends`, nothing before it where the grammar takes one answer (`once`).
fn walk(
    t: &Arc<Tokenizer>,
    grammar: &str,
    stand_ins: &StandIns,
    ends: &[u32],
    tokens: &[u32],
    once: bool,
    at: &str,
) {
    // An unoptimized build compiles past the host's five seconds.
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let compiled = grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits)
        .compile_ebnf(grammar, "root")
        .unwrap();
    let fed: Vec<u32> = ends
        .iter()
        .map(|&id| stand_ins.token(id).unwrap())
        .collect();
    let mut m = grammar::matcher::GrammarMatcher::with_compiled(compiled, fed, 0);
    let stands = CHARS.map(|c| t.encode(&c.to_string())[0]);
    let mask = |m: &mut grammar::matcher::GrammarMatcher| {
        let mask = stand_ins.mask(m.fill_next_token_mask().to_vec());
        let allows = move |id: u32| (mask[id as usize / 32] >> (id % 32)) & 1 == 1;
        for stand in &stands[..3] {
            assert!(!allows(*stand), "{at}: a stand-in is allowed");
        }
        allows
    };
    for &id in tokens {
        let allows = mask(&mut m);
        assert!(!once || !allows(ends[0]), "{at}: the end is allowed early");
        assert!(allows(id), "{at}: {id} {:?}", t.decoded_token_bytes(id));
        assert!(m.accept_token(stand_ins.token(id).unwrap()), "{at}: {id}");
    }
    assert!(mask(&mut m)(ends[0]), "{at}: the end is not allowed");
    assert!(m.accept_token(stand_ins.token(ends[0]).unwrap()), "{at}");
}

/// [`CHARS`] in `t`, for `special`: each one token, that no other holds.
fn stand_ins(t: &Tokenizer, special: &[u32]) -> StandIns {
    let pairs = special.iter().zip(CHARS).map(|(&id, c)| {
        let [stand] = t.encode(&c.to_string())[..] else {
            panic!("{c:?} is not one token");
        };
        let holds = |&id: &u32| {
            let bytes = t.decoded_token_bytes(id);
            bytes.is_some_and(|bytes| bytes.contains(&(c as u8)))
        };
        let held: Vec<u32> = (0..t.vocab_size() as u32).filter(holds).collect();
        assert_eq!(held, [stand], "{c:?}");
        (id, stand)
    });
    StandIns::new(pairs.collect())
}

/// A document ends where its `response` closes, not before; a `pattern` that
/// takes any character takes a stand-in's as text, and never a tag's token.
fn answers_in_json(t: &Arc<Tokenizer>, [open, close, sep]: [u32; 3], at: &str) {
    let limits = grammar::compiler::GrammarLimits {
        max_compile_duration: std::time::Duration::from_secs(300),
        ..Default::default()
    };
    let schema = r#"{"type": "object", "properties": {"a": {"type": "string", "pattern": "^.*$"}},
                     "required": ["a"], "additionalProperties": false}"#;
    let compiled = grammar::compiler::GrammarCompiler::with_limits(t.clone(), limits)
        .compile_json_schema(schema, &Default::default())
        .unwrap();
    let mut m = grammar::matcher::GrammarMatcher::with_compiled(compiled, vec![close], 0);
    let barring = StandIns::barring(vec![open, sep]);
    let mask = |m: &mut grammar::matcher::GrammarMatcher| {
        let mask = barring.mask(m.fill_next_token_mask().to_vec());
        move |id: u32| (mask[id as usize / 32] >> (id % 32)) & 1 == 1
    };
    let stands = CHARS.map(|c| t.encode(&c.to_string())[0]);
    let mut tokens = t.encode("{\"a\": \"x ");
    tokens.extend(stands);
    for id in tokens {
        let allows = mask(&mut m);
        assert!(allows(id), "{at}: {id}");
        assert!(![open, close, sep].into_iter().any(allows), "{at}: a tag");
        assert!(m.accept_token(id), "{at}: {id}");
    }
    for id in t.encode("\"}") {
        assert!(m.accept_token(id), "{at}: {id}");
    }
    let allows = mask(&mut m);
    assert!(allows(close) && !allows(open) && !allows(sep), "{at}");
}

// One test: the vocabulary's functions read one loaded tokenizer.
#[test]
#[ignore = "needs RELEASE_DIR: where kimi_goldens.py keeps the releases' tokenizers"]
fn a_prompt_and_a_forced_call_are_the_releases_tokens() {
    let rows = rows();
    for release in golden("releases.json") {
        let at = release["name"].as_str().unwrap();
        let t = load(&release);
        let v = vocabulary(&t);
        for Row { req, want, .. } in rows.iter().filter(|r| r.release == release) {
            let Ok(segments) = template::write(req) else {
                continue;
            };
            let prompt = segments.encode(&v).unwrap();
            let at = format!("{at}/{}: {}", want["name"], want["text"]);
            assert_eq!(json!(prompt.tokens), want["tokens"], "{at}");
            assert!(!prompt.ends.is_empty());
        }

        let id = |literal: &str| t.token_to_id(literal).unwrap();
        let stand_ins = stand_ins(&t, &STOOD_IN.map(id));
        let ends = STOPS.map(id);
        // A call as the release writes a past one, from its first tag on.
        let call = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "c", "type": "function", "function": {
                    "name": "f\"&1",
                    "arguments": "{\"a\": \"é <\\n\", \"n\": -1.5, \"b\": true, \"z\": null, \"o\": {\"k\": [1]}, \"l\": []}"
                }
            }]}
        ]);
        let envelope = Envelope::parse(&json!({"body": {"messages": call}}).to_string()).unwrap();
        let req = parse_chat_as(&ChatProtocol::OpenAiChat, &envelope).unwrap();
        let written = template::write(&req).unwrap().encode(&v).unwrap().tokens;
        let opens = template::scaffold(false, true).encode(&v).unwrap().tokens;
        let from = written
            .windows(opens.len())
            .position(|w| w == opens)
            .unwrap()
            + opens.len();
        // To the end of the message: what follows is its stop, and the cue.
        let to = from
            + written[from..]
                .iter()
                .position(|&id| id == ends[0])
                .unwrap();
        let tool = json!({"type": "function", "function": {"name": "f\"&1"}}).to_string();
        for one in [true, false] {
            let grammar = template::tool_call_grammar(std::slice::from_ref(&tool), one)
                .unwrap()
                .unwrap();
            walk(
                &t,
                &grammar,
                &stand_ins,
                &ends,
                &written[from..to],
                true,
                at,
            );
        }
        answers_in_json(&t, [OPEN, CLOSE, SEP].map(id), at);
    }
}
