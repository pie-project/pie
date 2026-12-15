//! The driver against the releases' own chat templates (`tests/golden`,
//! recorded by `tests/drivers/release_goldens.py`): the text of every
//! prompt, and its tokens where the releases' tokenizers are on hand.

use std::sync::{Arc, RwLock};

use inferlet::stand_in::{CHARS, StandIns};
use inferlet_wire::{ChatProtocol, ChatRequest, Envelope, parse_chat_as};
use serde_json::{Value, json};
use tokenizer::Tokenizer;

use crate::notation::parse_call;
use crate::template::{CALL_CLOSE, CALL_OPEN, Format, Variant};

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

/// The releases' tokenizer, where `release_goldens.py` keeps it.
fn tokenizer_of(release: &Value) -> Tokenizer {
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let path = format!(
        "{dir}/{}/{}/tokenizer.json",
        release["repo"].as_str().unwrap().replace('/', "--"),
        release["revision"].as_str().unwrap()
    );
    Tokenizer::from_file(std::path::Path::new(&path)).expect(&path)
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
fn spans(req: &ChatRequest, span: &[u32]) -> Vec<Vec<Vec<u32>>> {
    let pictures = |n: usize| vec![span.to_vec(); n];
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
                let tokens = pieces.encode(|text| text.bytes().map(u32::from).collect());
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

#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_prompt_is_the_tokens_the_releases_tokenizer_makes() {
    static TOKENIZER: RwLock<Option<Tokenizer>> = RwLock::new(None);
    fn encode(text: &str) -> Vec<u32> {
        TOKENIZER.read().unwrap().as_ref().unwrap().encode(text)
    }
    let mut loaded = Value::Null;
    for Row { release, req, want } in rows() {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        if loaded != release["name"] {
            let t = tokenizer_of(&release);
            for stop in variant.stops() {
                assert!(t.token_to_id(stop).is_some(), "{}: {stop}", release["name"]);
            }
            *TOKENIZER.write().unwrap() = Some(t);
            loaded = release["name"].clone();
        }
        let (mark, written) = picture(&variant);
        let Ok((pieces, _)) = variant.write(&req, &spans(&req, &encode(mark))) else {
            continue;
        };
        let prompt = pieces.encode(encode);
        let text = want["text"].as_str().unwrap();
        let tokens = if text.contains(mark) && written != mark {
            json!(encode(&text.replace(mark, &written)))
        } else {
            want["tokens"].clone()
        };
        let at = format!("{}/{}: {text}", want["release"], want["name"]);
        assert_eq!(json!(prompt.tokens), tokens, "{at}");
        assert!(!prompt.ends.is_empty());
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

/// A forced call by the tokens the release spells it in: its markers and
/// quotes are special tokens, which no mask allows by itself.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn a_forced_call_is_allowed_in_the_releases_tokens() {
    let tool = json!({"type": "function", "function": {"name": "f-1"}}).to_string();
    let mut held = 0;
    for release in golden("releases.json") {
        let variant = Variant::of_args(&release["driver_args"]).unwrap();
        let grammar = |one| {
            variant
                .tool_call_grammar(std::slice::from_ref(&tool), one)
                .unwrap()
        };
        let Some(one) = grammar(true) else {
            assert!(!variant.has_channels());
            continue;
        };
        let at = release["name"].as_str().unwrap();
        let t = Arc::new(tokenizer_of(&release));
        let id = |literal: &str| t.token_to_id(literal).unwrap();
        let stand_ins = stand_ins(&t, &Variant::stood_in().map(id));
        let ends: Vec<u32> = variant.stops().iter().map(|stop| id(stop)).collect();
        let body = r#"call:f-1{a:<|"|>é }, "1"
<|"|>,b_c:[1,-2.5,true],o:{k:null},e:{},l:[]}"#;
        let call = format!("{CALL_OPEN}{body}{CALL_CLOSE}");
        let tokens = t.encode(&call);
        assert_eq!(tokens[0], id(CALL_OPEN), "{at}");
        walk(&t, &one, &stand_ins, &ends, &tokens, true, at);
        let two = t.encode(&format!("{call}{call}"));
        walk(
            &t,
            &grammar(false).unwrap(),
            &stand_ins,
            &ends,
            &two,
            false,
            at,
        );
        let read = parse_call(body).unwrap();
        assert_eq!(read.0, "f-1");
        assert_eq!(
            read.1,
            "{\"a\":\"é }, \\\"1\\\"\\n\",\"b_c\":[1,-2.5,true],\"o\":{\"k\":null},\"e\":{},\"l\":[]}"
        );
        held += 1;
    }
    assert_eq!(held, 5);
}
