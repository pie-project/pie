//! Every entry of `models/` opens: its program evaluates, every call in it
//! matching what it calls. A catalog that holds one that does not is broken
//! for whoever serves it, whichever test reads it next.

use poem::star::{Shelf, Source};

#[test]
fn every_entry_opens() {
    let entries = poem_compiler::catalog::entries();
    assert!(entries.len() > 400, "{} entries", entries.len());
    let mut shelf = Shelf::over(Source::dir(crate::programs::models()));
    let refused: Vec<String> = entries
        .iter()
        .filter_map(|stem| {
            let entry = format!("{stem}.poem");
            shelf
                .open(&entry)
                .err()
                .map(|why| format!("`{entry}`: {why:#}"))
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
