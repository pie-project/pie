//! A collection maps names to independent tensors. Values never depend on another
//! tensor, a file position, a name or application metadata.
//! The [v5 wire specification](https://github.com/pie-project/design/blob/main/ztensor/v5.md)
//! fixes the grammar, identifiers, record keys, byte order and validation rules.
//! Standard headers share dtype with callers. Layouts and versioned extension IDs belong to the file format.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

pub mod access;
pub mod extensions;
pub mod layout;
pub mod read;
pub mod term;
pub mod wire;
pub mod write;

pub use read::{Capabilities, Hint, Location, Resolver, Source, Tensor};
pub use write::{Writer, finish};

pub use access::{Blocks, Encoding};
pub use extensions::Extensions;
pub use layout::Layout;
use spec_macros::{sketch, spec};
use std::ops::Range;
pub use term::Type;

#[derive(Debug, Eq, PartialEq)]
pub enum Error {
    InvalidIndex,
    InvalidName(String),
    DuplicateName(String),
    InvalidTerm(String),
    InvalidLayout(String),
    UnknownShard(String),
    SourceChanged(String),
    IncompleteWrite,
    Io(String),
    InvalidRange,
    InvalidPayload,
    Integrity,
    Unsupported(String),
    MissingTensor(String),
    Unavailable,
}

#[spec(
    "A standard type name must round-trip byte for byte. An extension ID describes separate semantics and cannot serve as a synonym for a standard type.",
    "The type defines values, the layout locates fields and the encoding restores bytes. Omission means dense, raw, local and whole-tensor verification.",
    "The checksum covers every decoded byte including internal padding. The stored range is absolute within the selected source."
)]
pub struct Header {
    pub name: String,
    pub shape: Vec<u64>,
    pub ty: Type,
    pub layout: Option<Layout>,
    pub encoding: Option<Encoding>,
    pub shard: Option<String>,
    pub stored: Range<u64>,
    pub xxh3: u64,
    pub blocks: Option<Blocks>,
}

#[spec(
    "Every resolution and cached verification is scoped to the open generation and exact source, range and integrity descriptor. Identical offsets in different sources never alias.",
    "Validate value semantics separately for each name, even when bytes are shared. A descriptor cannot authorize code loading or override standard semantics."
)]
pub struct Container {
    index: wire::Manifest,
    extensions: Extensions,
    root: Box<dyn Source>,
    shards: Box<dyn Resolver>,
    // Stable handles let borrowed views outlive an individual lookup.
    resolved: std::collections::BTreeMap<String, std::sync::OnceLock<Box<dyn Source>>>,
}

impl Container {
    #[spec(
        "Validate the root, manifest and declared ranges before exposing any entry. Do not fetch payloads, resolve shards or execute extensions."
    )]
    #[ensures(
        "A malformed standard term fails the index. An unknown, well-formed extension limits only operations requiring its meaning."
    )]
    pub fn open(root: Box<dyn Source>, shards: Box<dyn Resolver>) -> Result<Self, Error> {
        sketch!(
            "Read the leading magic and footer from the same source. Check the manifest bytes before decoding. Validate each entry and then all overlaps per source."
        )
    }

    #[spec(
        "Bind a frozen set of trusted implementations before the first payload operation. Reject rebinding after use. Retain the original index and never reuse a previous interpretation."
    )]
    pub fn with_extensions(self, extensions: Extensions) -> Result<Self, Error> {
        sketch!("Check the supplied IDs against the built-ins and keep them local to this reader.")
    }

    /// Enumerate exact names deterministically without resolving any payload.
    pub fn headers(&self) -> &[Header] {
        &self.index.tensors
    }

    pub fn manifest(&self) -> &wire::Manifest {
        &self.index
    }

    #[spec(
        "Read decoded bytes. Check the source size before first use. A missing shard affects only its dependents.",
        "An unknown codec prevents decoding. An unknown type or layout still permits byte verification with a known codec."
    )]
    #[ensures(
        "Verify full covering blocks and their table pages, or verify the whole tensor or decline. Return only the requested bytes. An in-bounds empty range needs no I/O."
    )]
    pub fn read(&self, name: &str, decoded: Range<u64>) -> Result<Vec<u8>, Error> {
        sketch!(
            "Resolve the name, validate the range and widen for verification before mapping to stored frames. Cache evidence by immutable source, table and range."
        )
    }

    #[spec(
        "A verified byte range alone cannot authorize interpreting values or following an embedded index."
    )]
    #[ensures(
        "Validate layout contents before use. Reject unknown semantics, illegal indices, invalid ternary digits, invalid booleans and nonzero padding."
    )]
    pub fn validate_values(&self, name: &str) -> Result<(), Error> {
        sketch!(
            "Resolve the layout, verify its decoded planes and check all structural fields before accessing their targets."
        )
    }

    #[spec(
        "A full audit checks each referenced shard in full, every table page, block and decoded tensor checksum. Report incomplete verification explicitly."
    )]
    #[ensures(
        "Include every referenced source in full. Never claim success for a partial check, missing shard or unknown codec."
    )]
    pub fn audit(&self) -> Result<(), Error> {
        sketch!(
            "Verify immutable sources once per generation. Check all entries, including the final short block. Never equate size with integrity."
        )
    }
}
