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
