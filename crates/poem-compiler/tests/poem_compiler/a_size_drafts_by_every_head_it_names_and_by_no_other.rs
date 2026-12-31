//! Of every family whose `model(...)` takes a `drafter`, each size's refusal
//! of one names the heads it has: each of those opens, holds the head as a
//! part and is planned whole, and each word another family drafts by that
//! this size lacks is refused naming it.

use std::collections::BTreeSet;
use std::sync::Mutex;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

fn open(entry: &str) -> Result<Program, String> {
    let models = Source::dir(crate::programs::models());
    poem_compiler::catalog::open_spelled(&models, entry).map_err(|why| format!("{why:#}"))
}

fn with(family: &str, size: &str, drafter: &str) -> String {
    match size {
        "" => format!("{family}(drafter={drafter})"),
        _ => format!("{family}(drafter={drafter},size={size})"),
    }
}

/// The drafters the refusal `why` of `asked` names.
fn named(why: &str, asked: &str) -> Option<Vec<String>> {
    let refused = why.lines().find(|line| line.contains("error: fail:"))?;
    let (said, _) = refused.split_once(&format!(", not `{asked}`"))?;
    let at = said.rfind(" by ").or_else(|| said.rfind(" drafters "))?;
    let quoted = said[at..].split(['`', '"']).skip(1).step_by(2);
    Some(quoted.map(str::to_string).collect())
}

#[test]
fn a_size_drafts_by_every_head_it_names_and_by_no_other() {
    let mut sizes = Vec::new();
    for file in std::fs::read_dir(crate::programs::models()).unwrap() {
        let file = file.unwrap().path();
        let Some(family) = file
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .strip_suffix(".poem")
        else {
            continue;
        };
        let text = std::fs::read_to_string(&file).unwrap();
        let takes = |line: &str| line.starts_with("def model(") && line.contains("drafter = None");
        if !text.lines().any(takes) {
            continue;
        }
        let of = open(family)
            .unwrap_or_else(|why| panic!("{family}: {why}"))
            .sizes();
        for size in if of.is_empty() {
            vec![String::new()]
        } else {
            of
        } {
            let why = open(&with(family, &size, "nothing")).err();
            let why = why.unwrap_or_else(|| panic!("{family} {size} drafts by `nothing`"));
            let heads = named(&why, "nothing");
            let heads = heads.unwrap_or_else(|| panic!("{family} {size} names none: {why}"));
            sizes.push((family.to_string(), size, heads));
        }
    }
    let words: BTreeSet<String> = sizes.iter().flat_map(|(.., heads)| heads.clone()).collect();
    assert!(words.contains("mtp") && words.contains("self"), "{words:?}");

    let next = Mutex::new(
        sizes
            .iter()
            .flat_map(|of| words.iter().map(move |word| (of, word))),
    );
    let check = || {
        loop {
            let Some(((family, size, heads), word)) = next.lock().unwrap().next() else {
                return;
            };
            let entry = with(family, size, word);
            match (open(&entry), heads.contains(word)) {
                (Ok(program), true) => {
                    assert!(
                        program.parts().any(|part| part == word),
                        "{entry}: no such part"
                    );
                    (program.trace(&entry, Platform::Cuda, &Knobs::default()))
                        .unwrap_or_else(|why| panic!("{entry}: {why:#}"));
                }
                (Err(why), false) => {
                    assert_eq!(named(&why, word).as_ref(), Some(heads), "{entry}: {why}");
                }
                (Ok(_), false) => panic!("{entry} opens, and the size names {heads:?} alone"),
                (Err(why), true) => panic!("{entry}, which the size names: {why}"),
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let worker = std::thread::Builder::new().stack_size(64 << 20);
            worker.spawn_scoped(scope, check).unwrap();
        }
    });
}
