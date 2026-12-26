//! A model that keeps kv states the longest context it serves: an engine
//! seats its sequences by it, and guesses where none is stated.

use poem::star::{Knobs, Shelf, Source};
use poem::{Arg, Args, Platform};
use poem_ir::CacheRow;

#[test]
fn every_model_keeping_kv_states_its_context() {
    let mut shelf = Shelf::over(Source::dir(poem_compiler::catalog::models_dir()));
    let mut unstated = Vec::new();
    for stem in poem_compiler::catalog::entries() {
        let entry = format!("{stem}.poem");
        let sizes = shelf
            .open(&entry)
            .unwrap_or_else(|e| panic!("{stem}: {e:#}"))
            .sizes();
        for size in sizes {
            let args = Args::new().with("size", Arg::Str(size));
            let program = (shelf.open_with_args(&entry, &args))
                .unwrap_or_else(|e| panic!("{stem} {args}: {e:#}"));
            if poem::meta::context(&program.meta()).is_some() {
                continue;
            }
            let trace = (program.trace(&stem, Platform::Cuda, &Knobs::default()))
                .unwrap_or_else(|e| panic!("{stem} {args}: {e:#}"));
            if (trace.caches.iter()).any(|cache| matches!(cache, CacheRow::Kv { .. })) {
                unstated.push(format!("{stem} {args}"));
            }
        }
    }
    assert!(unstated.is_empty(), "no `context`: {unstated:#?}");
}
