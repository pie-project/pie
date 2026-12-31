//! An importer's `precisions(target, c)` states by path what departs from how an
//! import stores weights: each path names a weight of one of its family's
//! sizes at least, so one that no longer does is told here, not at an import.

use std::collections::BTreeSet;

use poem::star::{Shelf, Source};
use poem::{Arg, Args, Dtype};

#[test]
fn every_path_an_importer_departs_by_names_a_weight() {
    let mut shelf = Shelf::over(Source::dir(poem_compiler::catalog::models_dir()));
    let mut stray = Vec::new();
    for stem in poem_compiler::catalog::entries() {
        let entry = format!("{stem}.poem");
        let sizes = shelf
            .open(&entry)
            .unwrap_or_else(|e| panic!("{stem}: {e:#}"))
            .sizes();
        let args: Vec<Args> = match sizes.is_empty() {
            true => vec![Args::new()],
            false => (sizes.into_iter())
                .map(|size| Args::new().with("size", Arg::Str(size)))
                .collect(),
        };
        let unmatched = args.iter().map(|args| {
            let program = shelf.open_with_args(&entry, args);
            let unmatched = program.and_then(|p| p.unmatched(Some(Dtype::U4g64)));
            BTreeSet::from_iter(unmatched.unwrap_or_else(|e| panic!("{stem} {args}: {e:#}")))
        });
        let everywhere = unmatched.reduce(|a, b| &a & &b).unwrap_or_default();
        stray.extend(
            everywhere
                .into_iter()
                .map(|path| format!("{stem}: `{path}`")),
        );
    }
    assert!(stray.is_empty(), "{stray:#?}");
}
