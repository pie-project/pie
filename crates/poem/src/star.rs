//! A model package in Starlark: the layout a deployment's weights take, the
//! forward its rows run and the formats its checkpoints are read in, each
//! evaluated with only the builtins its stage may use.

#![allow(clippy::too_many_arguments)]

mod bind;
mod formats;
mod forward;
mod generative;
mod layout;
pub(crate) use layout::of_fact;
mod manifest;
mod media;
mod module;
mod ops;
mod ops_by_hand;
mod package;
mod paths;
pub mod pattern;
mod program;
mod run;
pub mod schema;
mod source;
mod state;
mod tokenizers;
mod values;

pub use formats::Shared;
pub use manifest::{Manifest, Model, Published, Template, Tokenizer, dtype_of, precision_of};
pub use media::{Filter, Image, Laid, Markers, Media, Pad, Place, Resize, Round};
pub use package::{Package, is_entry, shared_files};
pub use paths::{AliasOf, aliases, renamed};
pub use program::{Fit, Holding, Knobs, Program, Shelf, same_lanes};
pub use run::{Deploy, ImageSpec};
pub use schema::{
    AxisRegistry, InstantiatedPackage, Rejection, Schema, SchemaField, SchemaType, SchemaVal,
};
pub use source::{Source, normalize};
pub use values::{precision_word, word};
