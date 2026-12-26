//! Every entry of `models/` opens: its program evaluates, every call in it
//! matching what it calls. A catalog that holds one that does not is broken
//! for whoever serves it, whichever test reads it next. Each weight it
//! declares is at a dtype it computes in (`poem::compute_dtype`): a serving
//! refuses a weight held at any other as a layout it does not read.

use poem::star::{Knobs, Shelf, Source};

#[test]
fn every_entry_opens() {
    let entries = poem_compiler::catalog::entries();
    assert!(entries.len() > 50, "{} entries", entries.len());
    let mut shelf = Shelf::over(Source::dir(crate::programs::models()));
    let refused: Vec<String> = entries
        .iter()
        .filter_map(|stem| {
            let entry = format!("{stem}.poem");
            let program = match shelf.open(&entry) {
                Ok(program) => program,
                Err(why) => return Some(format!("`{entry}`: {why:#}")),
            };
            let weights = match program.declared_weights(&Knobs::default(), &[]) {
                Ok(weights) => weights,
                Err(why) => return Some(format!("`{entry}`: its weights: {why:?}")),
            };
            let computes_in_none: Vec<String> = (weights.iter())
                .filter(|w| poem::compute_dtype(w.dtype).is_none())
                .map(|w| format!("{} at {:?}", w.name, w.dtype))
                .collect();
            (!computes_in_none.is_empty()).then(|| {
                format!("`{entry}` declares weights at no compute dtype: {computes_in_none:?}")
            })
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
