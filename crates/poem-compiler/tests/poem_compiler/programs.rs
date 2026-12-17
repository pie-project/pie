//! The model programs of `models/`, opened by their entries' names.

use std::path::{Path, PathBuf};

use poem::star::{Program, Source};

pub fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The program `entry` (a path under [`models`]).
pub fn program(entry: &str) -> Program {
    poem_compiler::catalog::open_spelled(&Source::dir(models()), entry)
        .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"))
}

/// The program `entry` spells of the family `family` (`deepseek4.poem`)
/// held in memory with `sizes` after it, adding to its `SIZES`: a test's
/// own size, its release read by the checkout's importer.
pub fn sized(family: &str, sizes: &str, entry: &str) -> Program {
    let mut files = poem::star::shared_files(&models()).expect("the shared files are read");
    let text = std::fs::read_to_string(models().join(family)).expect("the family is read");
    files.retain(|(name, _)| name != family);
    files.push((family.to_string(), text + sizes));
    let source = Source::files(files).expect("the files are held");
    poem_compiler::catalog::open_spelled_with(&source, entry, &models().join("../importers"))
        .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"))
}
