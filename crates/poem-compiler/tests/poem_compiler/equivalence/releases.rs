//! The tensors a release holds, from the lists under `releases/`: one a
//! release (or an unreleased size), named by the entry serving it. Each
//! file's head says where its tensors come from.

use std::path::PathBuf;

use super::Held;

/// The tensors `releases/<entry>.txt` lists. A line is a dtype, a shape and
/// a name, where `{0-3,7}` stands for each of those indices in turn.
pub fn listed(entry: &str) -> Vec<Held> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/poem_compiler/releases")
        .join(format!("{entry}.txt"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let mut out = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let mut words = line.split(' ');
        let (Some(dtype), Some(shape), Some(name), None) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            panic!("{path:?}: `{line}`");
        };
        let dtype = match dtype {
            "BF16" => "BF16",
            "F32" => "F32",
            "U8" => "U8",
            "MXFP4" => "MXFP4",
            other => panic!("{path:?}: no fixture stores `{other}`"),
        };
        let shape: Vec<u64> = shape.split('x').map(|d| d.parse().unwrap()).collect();
        for name in spelled(name) {
            out.push((name, shape.clone(), dtype));
        }
    }
    assert!(!out.is_empty(), "{path:?} lists no tensor");
    out
}

/// Every name `pattern` stands for.
fn spelled(pattern: &str) -> Vec<String> {
    let Some((head, rest)) = pattern.split_once('{') else {
        return vec![pattern.to_string()];
    };
    let (set, tail) = rest.split_once('}').expect("a set of indices closes");
    let tails = spelled(tail);
    let mut out = Vec::new();
    for run in set.split(',') {
        let (first, last) = run.split_once('-').unwrap_or((run, run));
        for i in first.parse::<u64>().unwrap()..=last.parse().unwrap() {
            out.extend(tails.iter().map(|t| format!("{head}{i}{t}")));
        }
    }
    out
}
