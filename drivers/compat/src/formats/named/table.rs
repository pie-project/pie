//! The Python and JavaScript SDKs' chat formats: this module's, written out
//! as data (`formats.json` in the Python SDK's package, which the JavaScript
//! SDK's build copies). The test here writes the table from the formats and
//! checks the SDK ships it as written; set
//! `PIE_WRITE_FORMATS=1` to write it again after a format changes.
//!
//! A prompt is its runs, each encoded whole (`encode_marked`), of pieces the
//! template wrote (`control`) or the request gave (`data`). Where the request's
//! text or the day's date stands, a piece is a slot the SDK fills.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;

use crate::{ChatRequest, Message, Role, Thinking};
use inferlet::date::ymd;
use inferlet::pieces::{Mark, Span};
use serde_json::{Map, Value, json};

use super::{Bos, Format, NAMES, Tokenizer};

/// What stands for each message's text: an em space either side, so where
/// the template trims a message the table says so, and a character of the
/// private use area no template writes.
const SYSTEM: char = '\u{E000}';
const USER: char = '\u{E001}';
const PAD: char = '\u{2003}';

/// Two days far apart, each digit of their dates different.
const DAY_ONE: u64 = 981_158_400; // 2001-02-03
const DAY_TWO: u64 = 2_048_112_000; // 2034-11-25

/// The date patterns a template writes a day in.
const PATTERNS: [&str; 2] = ["%d %b %Y", "%Y-%m-%d"];

fn date(pattern: &str, time: u64) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let (year, month, day) = ymd(time);
    pattern
        .replace("%d", &format!("{day:02}"))
        .replace("%b", MONTHS[month as usize - 1])
        .replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
}

fn request(system: Option<&str>, user: &str, thinking: Thinking) -> ChatRequest {
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(Message::text(Role::System, system));
    }
    messages.push(Message::text(Role::User, user));
    let mut req = ChatRequest::new(messages);
    req.thinking = thinking;
    req
}

type Runs = Vec<Vec<(Mark, String)>>;

/// Where the recording tokenizer's ids start: a literal's, then a piece's.
const LITERAL: u32 = 1 << 20;
const PIECE: u32 = 1 << 24;

thread_local! {
    /// Each literal the recording tokenizer was asked the id of.
    static LITERALS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// Each piece it encoded, by the call that encoded it.
    static PIECES: RefCell<Vec<(usize, Mark, String)>> = const { RefCell::new(Vec::new()) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// Any literal has a token: one of its own.
fn literal_id(literal: &str) -> Option<u32> {
    LITERALS.with_borrow_mut(|literals| {
        let at = (literals.iter().position(|l| l == literal)).unwrap_or_else(|| {
            literals.push(literal.to_string());
            literals.len() - 1
        });
        Some(LITERAL + at as u32)
    })
}

/// Each piece of a run is a token of its own, recorded with its call.
fn recorded(run: &[(Mark, &str)]) -> Result<Vec<u32>, String> {
    let call = CALLS.replace(CALLS.get() + 1);
    Ok(PIECES.with_borrow_mut(|pieces| {
        (run.iter().filter(|(_, text)| !text.is_empty()))
            .map(|(m, text)| {
                pieces.push((call, *m, (*text).to_string()));
                PIECE + (pieces.len() - 1) as u32
            })
            .collect()
    }))
}

/// A text encoded whole, unmarked: as a template's own text is read.
fn recorded_plain(text: &str) -> Vec<u32> {
    recorded(&[(Mark::Control, text)]).unwrap()
}

/// The runs a recorded prompt's tokens spell: each encoding call's pieces
/// one run, a literal's token joining the run it stands in.
fn spelled(tokens: &[u32]) -> Runs {
    let mut runs: Runs = Vec::new();
    let mut call: Option<Option<usize>> = None;
    for &token in tokens {
        if token >= PIECE {
            let (at, m, text) = PIECES.with_borrow(|p| p[(token - PIECE) as usize].clone());
            if call.is_none_or(|c| c.is_some_and(|c| c != at)) {
                runs.push(Vec::new());
            }
            call = Some(Some(at));
            runs.last_mut().unwrap().push((m, text));
        } else if token >= LITERAL {
            let text = LITERALS.with_borrow(|l| l[(token - LITERAL) as usize].clone());
            if call.is_none() {
                runs.push(Vec::new());
                call = Some(None);
            }
            runs.last_mut().unwrap().push((Mark::Control, text));
        } else {
            panic!("{token} is no token a recorded text spells");
        }
    }
    runs
}

/// The runs `format` writes `req` in at `time`.
fn runs(format: &Format, req: &ChatRequest, time: u64) -> Result<Runs, String> {
    let recording = || Tokenizer {
        marked: recorded,
        plain: recorded_plain,
        id: literal_id,
        bos: None,
    };
    let no_picture = |_: &[u8]| -> Result<Span, String> { unreachable!("no picture") };
    if let Some(encoded) = format.encoded_as_written(req, recording, &no_picture) {
        let encoded = encoded?;
        if format.name() == "qwen4/qwen4" {
            let built = crate::formats::qwen4::prompt::build_with(req, recorded, |b| {
                Ok((no_picture(b)?, ()))
            })?;
            assert_eq!(spelled(&encoded.tokens), spelled(&built.tokens));
            assert_eq!((encoded.ends, encoded.media), (built.ends, built.at));
        }
        return Ok(spelled(&encoded.tokens));
    }
    let spans = vec![Vec::new(); req.messages.len()];
    let pieces = format.pieces(req, &spans, time)?;
    let runs = RefCell::new(Vec::new());
    let tokens = pieces.encode(|run| {
        let run = run.iter().map(|(m, t)| (*m, (*t).to_string())).collect();
        runs.borrow_mut().push(run);
        Vec::new()
    });
    assert!(
        tokens.tokens.is_empty(),
        "`{}` writes tokens no text spells into a prompt of text alone",
        format.name()
    );
    Ok(runs.into_inner())
}

fn mark(mark: Mark) -> &'static str {
    match mark {
        Mark::Control => "control",
        Mark::Data => "data",
    }
}

/// A piece of text, its slots split out: the day's dates, then the
/// messages' text.
fn split(m: Mark, text: &str, out: &mut Vec<Value>) {
    let found = PATTERNS
        .iter()
        .flat_map(|p| [(*p, "today", DAY_ONE), (*p, "yesterday", DAY_ONE - 86_400)])
        .filter_map(|(pattern, slot, time)| {
            let written = date(pattern, time);
            text.find(&written)
                .map(|at| (at, written.len(), pattern, slot))
        })
        .min();
    match found {
        Some((at, len, pattern, slot)) => {
            texts(m, &text[..at], out);
            out.push(json!({ "slot": slot, "mark": mark(m), "date": pattern }));
            split(m, &text[at + len..], out);
        }
        None => texts(m, text, out),
    }
}

/// A piece of text, the messages' text in it split out.
fn texts(m: Mark, text: &str, out: &mut Vec<Value>) {
    let mut rest = text;
    while !rest.is_empty() {
        let next = rest
            .char_indices()
            .find(|(_, c)| *c == SYSTEM || *c == USER);
        let Some((i, c)) = next else {
            out.push(json!({ mark(m): rest }));
            break;
        };
        let mut before = &rest[..i];
        let start = before.ends_with(PAD);
        if start {
            before = &before[..before.len() - PAD.len_utf8()];
        }
        if !before.is_empty() {
            out.push(json!({ mark(m): before }));
        }
        let after = &rest[i + c.len_utf8()..];
        let end = after.starts_with(PAD);
        rest = if end { &after[PAD.len_utf8()..] } else { after };
        let trim = match (start, end) {
            (true, true) => "none",
            (false, true) => "start",
            (true, false) => "end",
            (false, false) => "both",
        };
        let slot = if c == SYSTEM { "system" } else { "user" };
        out.push(json!({ "slot": slot, "mark": mark(m), "trim": trim }));
    }
}

/// Neighbouring pieces of text of one mark, as one.
fn merged(pieces: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for piece in pieces {
        if let Some(last) = out.last_mut() {
            let mut joined = false;
            for key in ["control", "data"] {
                if let (Some(a), Some(b)) = (last[key].as_str(), piece[key].as_str()) {
                    *last = json!({ key: format!("{a}{b}") });
                    joined = true;
                }
            }
            if joined {
                continue;
            }
        }
        out.push(piece);
    }
    out
}

/// The table's prompt, filled as an SDK fills it.
fn fill(prompt: &Value, system: &str, user: &str, time: u64) -> Runs {
    let trim = |text: &str, how: &str| -> String {
        match how {
            "start" => text.trim_start(),
            "end" => text.trim_end(),
            "both" => text.trim(),
            _ => text,
        }
        .to_string()
    };
    let mark_of = |m: &str| {
        if m == "control" {
            Mark::Control
        } else {
            Mark::Data
        }
    };
    prompt["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| {
            run.as_array()
                .unwrap()
                .iter()
                .map(|piece| {
                    if let Some(text) = piece["control"].as_str() {
                        return (Mark::Control, text.to_string());
                    }
                    if let Some(text) = piece["data"].as_str() {
                        return (Mark::Data, text.to_string());
                    }
                    let slot = piece["slot"].as_str().unwrap();
                    let text = match piece["date"].as_str() {
                        Some(pattern) if slot == "yesterday" => date(pattern, time - 86_400),
                        Some(pattern) => date(pattern, time),
                        None if slot == "system" => trim(system, piece["trim"].as_str().unwrap()),
                        None => trim(user, piece["trim"].as_str().unwrap()),
                    };
                    (mark_of(piece["mark"].as_str().unwrap()), text)
                })
                .collect()
        })
        .collect()
}

/// Runs as an encoder sees them: neighbouring pieces of one mark joined.
fn joined(runs: Runs) -> Runs {
    runs.into_iter()
        .map(|run| {
            let mut out: Vec<(Mark, String)> = Vec::new();
            for (m, text) in run {
                match out.last_mut() {
                    Some((last, t)) if *last == m => t.push_str(&text),
                    _ if text.is_empty() => {}
                    _ => out.push((m, text)),
                }
            }
            out
        })
        .collect()
}

/// One prompt of `format`'s, as the table holds it; checked to write what
/// the format writes for other text, on another day.
fn prompt(format: &Format, system: bool, thinking: Thinking) -> Value {
    let padded = |c: char| format!("{PAD}{c}{PAD}");
    let (s, u) = (padded(SYSTEM), padded(USER));
    let req = request(system.then_some(s.as_str()), &u, thinking);
    let written = match runs(format, &req, DAY_ONE) {
        Ok(runs) => runs,
        Err(why) => return json!({ "refused": why }),
    };
    let mut table = Vec::new();
    for run in written {
        let mut pieces = Vec::new();
        for (m, text) in run {
            split(m, &text, &mut pieces);
        }
        table.push(Value::Array(merged(pieces)));
    }
    let table = json!({ "runs": table });
    for (sys, user) in [(" Be terse. ", "  Count from one.\n"), ("x", "y")] {
        let req = request(system.then_some(sys), user, thinking);
        let want = runs(format, &req, DAY_TWO).unwrap();
        let got = fill(&table, sys, user, DAY_TWO);
        assert_eq!(
            joined(got),
            joined(want),
            "`{}`'s table writes another prompt than the format",
            format.name()
        );
    }
    table
}

fn row(format: &Format) -> Value {
    let bos = match format.bos() {
        Bos::Literal(literal) => json!({ "literal": literal }),
        Bos::Role => json!({ "role": "bos" }),
        Bos::None => Value::Null,
    };
    let (stops, optional) = format.stop_literals();
    let mut prompts = Map::new();
    for (said, system) in [("system", true), ("user", false)] {
        let mut asked = Map::new();
        for (name, thinking) in [
            ("default", Thinking::ModelDefault),
            ("thinking", Thinking::Enabled),
            ("no_thinking", Thinking::Disabled),
        ] {
            asked.insert(name.into(), prompt(format, system, thinking));
        }
        prompts.insert(said.into(), Value::Object(asked));
    }
    json!({ "bos": bos, "stops": stops, "optional_stops": optional, "prompts": prompts })
}

fn table() -> String {
    let mut formats = Map::new();
    for name in NAMES {
        formats.insert((*name).into(), row(&Format::named(name).unwrap()));
    }
    let mut text = serde_json::to_string_pretty(&json!({ "formats": formats })).unwrap();
    text.push('\n');
    text
}

#[test]
fn the_sdk_ships_the_formats_as_written() {
    let qwen4 = Format::asked(Some("qwen4")).unwrap();
    assert_eq!(qwen4.vision(), Some(crate::vision::Vision::qwen()));
    assert_eq!(qwen4.bos(), Bos::None);
    assert_eq!(qwen4.stop_literals().0, ["<|im_end|>", "<|endoftext|>"]);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../packages/python/inferlet/src/inferlet/formats.json");
    let written = table();
    if std::env::var_os("PIE_WRITE_FORMATS").is_some() {
        std::fs::write(&path, &written).unwrap();
        return;
    }
    let shipped = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        shipped == written,
        "{} is not the formats as written; run this test with PIE_WRITE_FORMATS=1",
        path.display()
    );
}
