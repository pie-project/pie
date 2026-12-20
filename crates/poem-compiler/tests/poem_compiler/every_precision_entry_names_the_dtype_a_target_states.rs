//! A model's `precisions(target)` is given the dtype a deployment states its
//! weights at (`--weights`, a catalog row's): the dtype alone, never the
//! activations a precision such as `e4m3g128a8` pairs it with. A list that
//! names such a precision but not its dtype never matches the target it
//! means (GLM-4.5's named only the acted FP8, so `--weights e4m3g128a8`
//! read its table per-channel FP8 and refused).

use std::path::Path;

/// `name`'s dtype without the activations it pairs: `e4m3g128a8` is
/// `e4m3g128`, `mxfp8a8g32` is `mxfp8`, `nvfp4a4` is `nvfp4`.
fn dtype_of(name: &str) -> &str {
    let bytes = name.as_bytes();
    for at in (1..bytes.len().saturating_sub(1)).rev() {
        if bytes[at] == b'a' && matches!(bytes[at + 1], b'4' | b'8') {
            let rest = &name[at + 2..];
            let grouped = rest.is_empty()
                || (rest.starts_with('g') && rest[1..].bytes().all(|b| b.is_ascii_digit()));
            if grouped && bytes[at - 1].is_ascii_digit() {
                return &name[..at];
            }
        }
    }
    name
}

/// The bodies of every `def precisions(target):` in `text`.
fn bodies(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    for (at, line) in lines.iter().enumerate() {
        let Some(indent) = line.find("def precisions(target):") else {
            continue;
        };
        let body: Vec<&str> = lines[at + 1..]
            .iter()
            .take_while(|l| l.trim().is_empty() || l.len() - l.trim_start().len() > indent)
            .copied()
            .collect();
        out.push(body.join("\n"));
    }
    out
}

fn dtypes(body: &str) -> Vec<&str> {
    body.match_indices("dtype.")
        .map(|(at, _)| {
            let rest = &body[at + "dtype.".len()..];
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            &rest[..end]
        })
        .collect()
}

#[test]
fn every_precision_entry_names_the_dtype_a_target_states() {
    let models = crate::programs::models();
    let mut files: Vec<_> = ["lib", ""]
        .iter()
        .flat_map(|sub| std::fs::read_dir(models.join(sub)).unwrap())
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "poem"))
        .collect();
    files.sort();
    let mut unmatched = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).unwrap();
        for body in bodies(&text) {
            let named = dtypes(&body);
            for name in &named {
                let plain = dtype_of(name);
                if plain != *name && !named.contains(&plain) {
                    let at = file.strip_prefix(&models).unwrap_or(Path::new(file));
                    unmatched.push(format!(
                        "{}: `dtype.{name}` without `dtype.{plain}`",
                        at.display()
                    ));
                }
            }
        }
    }
    assert!(
        unmatched.is_empty(),
        "a `precisions(target)` names a precision whose dtype it never matches: {unmatched:#?}"
    );
}
