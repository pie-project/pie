//! A model package in Starlark: the layout a deployment's weights take, the
//! forward its rows run and the formats its checkpoints are read in, each
//! evaluated with only the builtins its stage may use.

#![allow(clippy::too_many_arguments)]

mod bind;
mod formats;
mod forward;
mod kept;
pub(crate) mod layout;
mod manifest;
mod media;
mod method;
mod module;
mod ops;
mod ops_by_hand;
mod package;
mod paths;
pub mod pattern;
mod program;
mod run;
pub mod source;
mod state;
mod stored;
mod tokenizers;
mod values;
mod words;

pub use formats::Shared;
pub use manifest::{Model, dtype_of, precision_of};
pub use media::{Image, Media};
pub use method::Method;
pub use package::{is_entry, shared_files};
pub use paths::{AliasOf, aliases, renamed};
pub use program::{Fit, Holding, Knobs, Program, Shelf, same_lanes};
pub use run::{Deploy, ImageSpec};
pub use source::{Source, normalize};
pub use tokenizers::Elsewhere;
pub use values::{precision_word, word};
pub use words::{Word, words};
