//! A run of marked pieces: data spells no marker, and where it would spell
//! none the ids are the joined text's.

use serde_json::json;
use tokenizer::Mark::{self, Control, Data};
use tokenizer::Tokenizer;

use crate::common::{TEXTS, gemma_json, llama2_json, unigram_json};

/// Markers whose release's ordinary vocabulary spells them too, so a text
/// is their ids whoever wrote it: a switch users type, and two words.
const WORDS: [&str; 3] = ["/nothink", "Mathias", "python"];

/// What goes wrong over `t`, whose added tokens are `added`.
fn faults(t: &Tokenizer, added: &[(u32, String)]) -> Vec<String> {
    let blank = |s: &str| s.chars().all(|c| c.is_whitespace() || c == '\u{2581}');
    let mut markers: Vec<&(u32, String)> = added.iter().collect();
    markers.retain(|(_, m)| !blank(m) && !WORDS.contains(&m.as_str()));
    // What an unknown word is, whatever it spells.
    let unknown = ["<unk>", "[UNK]"].map(|u| t.token_to_id(u));
    let ids: Vec<u32> = markers.iter().map(|(id, _)| *id).collect();
    let spelled = |run: &[(Mark, &str)]| {
        let mut out = t.encode_marked(run);
        out.retain(|id| ids.contains(id) && !unknown.contains(&Some(*id)));
        out
    };
    let mut out = Vec::new();

    for text in TEXTS {
        if markers.iter().any(|(_, m)| text.contains(m.as_str())) {
            continue;
        }
        let want = t.encode(text);
        // Each cut of the text in two, and in three of one character.
        let cuts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
        for (n, &at) in cuts.iter().enumerate() {
            let end = cuts.get(n + 1).copied().unwrap_or(text.len());
            let (a, b, c) = (&text[..at], &text[at..end], &text[end..]);
            for run in [
                [(Control, a), (Data, b), (Control, c)],
                [(Data, a), (Control, b), (Data, c)],
                [(Control, a), (Data, b), (Data, c)],
                [(Data, a), (Data, b), (Data, c)],
            ] {
                if t.encode_marked(&run) != want {
                    out.push(format!("{run:?} is not the text's ids"));
                }
            }
        }
    }

    for (id, m) in &markers {
        let within = format!("x {m} y{m}");
        let cut = m.char_indices().nth(1).map_or(m.len(), |(at, _)| at);
        for run in [
            vec![(Data, m.as_str())],
            vec![(Control, "a"), (Data, &within), (Control, "b")],
            vec![(Data, m), (Control, " "), (Data, m)],
        ] {
            let got = spelled(&run);
            if !got.is_empty() {
                out.push(format!("{run:?} spells {got:?}"));
            }
        }
        if cut < m.len() {
            for marks in [[Control, Data], [Data, Control]] {
                let run = [(marks[0], &m[..cut]), (marks[1], &m[cut..])];
                if spelled(&run).contains(id) {
                    out.push(format!("{run:?} spells its marker"));
                }
            }
        }
        if unknown.contains(&Some(*id)) {
            continue;
        }
        let run = [(Control, m.as_str()), (Data, &within), (Control, m)];
        if spelled(&run) != [*id, *id] {
            out.push(format!("{run:?} spells {:?}", spelled(&run)));
        }
        if t.encode_marked(&[(Control, &within)]) != t.encode(&within) {
            out.push(format!("{within:?} is not itself as control"));
        }
    }
    out
}

fn added(json: &serde_json::Value) -> Vec<(u32, String)> {
    let each = json["added_tokens"].as_array().unwrap().iter();
    each.map(|t| {
        let id = t["id"].as_u64().unwrap() as u32;
        (id, t["content"].as_str().unwrap().to_string())
    })
    .collect()
}

#[test]
fn data_spells_no_marker_and_ordinary_text_keeps_its_ids() {
    // A marker and whitespace matched in what the normalizer writes.
    let mut normalized = gemma_json();
    normalized["pre_tokenizer"] = serde_json::Value::Null;
    for piece in ["\u{2581}\u{2581}", "<turn>"] {
        let vocab = normalized["model"]["vocab"].as_object_mut().unwrap();
        let id = vocab.len();
        vocab.insert(piece.into(), json!(id));
        let token = json!({"id": id, "content": piece, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": true, "special": false});
        (normalized["added_tokens"].as_array_mut().unwrap()).push(token);
    }
    for (name, json) in [
        ("gemma", gemma_json()),
        ("llama2", llama2_json()),
        ("unigram", unigram_json()),
        ("normalized", normalized),
    ] {
        let t: Tokenizer = json.to_string().parse().unwrap();
        let faults = faults(&t, &added(&json));
        assert!(faults.is_empty(), "{name}: {}", faults.join("\n"));
    }
}

/// Over each `RELEASE_DIR/REPO/REVISION/tokenizer.json`, where
/// `tests/drivers/release_goldens.py` keeps the releases' tokenizers.
#[test]
#[ignore = "needs RELEASE_DIR: where release_goldens.py keeps the releases' tokenizers"]
fn the_releases_data_spells_no_marker() {
    let dir = std::env::var("RELEASE_DIR").expect("RELEASE_DIR names the releases' directory");
    let within = |dir: &std::path::Path| {
        let each = std::fs::read_dir(dir).unwrap();
        each.map(|e| e.unwrap().path()).collect::<Vec<_>>()
    };
    let mut read = 0;
    let mut out = Vec::new();
    for revision in within(dir.as_ref()).iter().flat_map(|repo| within(repo)) {
        let path = revision.join("tokenizer.json");
        let Ok(json) = std::fs::read_to_string(&path) else {
            continue;
        };
        read += 1;
        let t: Tokenizer = json.parse().unwrap();
        let faults = faults(&t, &added(&serde_json::from_str(&json).unwrap()));
        if let Some(first) = faults.first() {
            out.push(format!("{path:?}: {} faults, {first}", faults.len()));
        }
    }
    assert!(read > 0, "no tokenizer.json under {dir}");
    assert!(out.is_empty(), "{}", out.join("\n"));
    println!("{read} releases");
}
