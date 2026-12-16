//! A program states the model's math and its tokenizer, nothing of what
//! serves it: no `.poem` file names a driver, not even in a comment. Which
//! one serves a model is its configuration's (`[model] driver`).

use std::path::Path;

/// The `.poem` files under `dir`, at any depth.
fn programs(dir: &Path, found: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            programs(&path, found);
        } else if path.extension().is_some_and(|e| e == "poem") {
            found.push(path);
        }
    }
}

/// Whether `line` holds the word "driver" or "drivers", in any case, alone
/// or in a name (`driver_args`, `stated_driver`).
fn names_a_driver(line: &str) -> bool {
    let lower = line.to_lowercase();
    lower.match_indices("driver").any(|(at, _)| {
        let letter = |c: char| c.is_alphanumeric();
        let before = lower[..at].chars().next_back().is_none_or(|c| !letter(c));
        let rest = lower[at + "driver".len()..].trim_start_matches('s');
        before && rest.chars().next().is_none_or(|c| !letter(c))
    })
}

#[test]
fn no_program_names_a_driver() {
    let mut found = Vec::new();
    programs(&crate::equivalence::models(), &mut found);
    assert!(found.len() > 400, "{} programs", found.len());
    let mut hits = Vec::new();
    for path in found {
        let text = std::fs::read_to_string(&path).unwrap();
        for (at, line) in text.lines().enumerate() {
            if names_a_driver(line) {
                hits.push(format!("{}:{}: {line}", path.display(), at + 1));
            }
        }
    }
    assert!(hits.is_empty(), "{}", hits.join("\n"));
    assert!(names_a_driver("# The Driver hands it pixels."));
    assert!(names_a_driver("driver_args = CHAT") && names_a_driver("drivers"));
    assert!(names_a_driver("stated_driver(program)"));
    assert!(!names_a_driver("# a screwdriver, the driverless"));
}
