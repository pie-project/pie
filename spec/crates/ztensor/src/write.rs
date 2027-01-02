//! A write builds a new generation. Updating a collection reuses or copies selected
//! entries from its predecessor. Published files are never modified in place.
use crate::{Container, Error, Header, Layout, Source, wire::Shard};
use spec_macros::{sketch, spec};
use std::io::{Read, Write};

#[spec(
    "The application provides private output streams. None are visible through the new root until commit.",
    "Seal each new shard durably before the root. Commit replaces the root atomically or declines before publication. Discard unpublished work on drop. Preserve generations held by readers."
)]
pub trait Publication {
    fn output(&mut self, shard: Option<&str>) -> Result<&mut dyn Write, Error>;
    fn seal(&mut self, shard: Option<&str>) -> Result<(), Error>;
    fn commit(self: Box<Self>) -> Result<(), Error>;
}

#[spec(
    "Placement is a writer choice. One tensor and its optional table fit in one source. Stronger alignment may add zero gaps. Manifest order never dictates payload order."
)]
pub struct Placement {
    pub shard: Option<String>,
    pub alignment: u64,
    pub block_bytes: Option<u64>,
    pub codec: Option<String>,
}

#[spec(
    "Validate the type against v5 before accepting data. Require the exact standard spelling or a versioned extension ID with explicit layout. Never normalize a foreign name or debug label.",
    "The caller describes decoded input. The writer derives stored offsets, lengths and checksums from what it actually writes."
)]
pub struct Entry {
    pub name: String,
    pub shape: Vec<u64>,
    pub ty: crate::Type,
    pub layout: Option<Layout>,
    pub placement: Placement,
}

#[spec(
    "One stream belongs to one entry and writer. Refuse overrun immediately and underrun on close. A dropped or failed stream cannot leave a publishable partial entry."
)]
pub trait Stream: Write {
    fn remaining(&self) -> u64;
    fn close(self: Box<Self>) -> Result<(), Error>;
}

#[spec(
    "Reject duplicate names, incompatible shard declarations and invalid layouts. A failed write cannot publish a partial root.",
    "Exact byte sharing is optional. Establish equality beyond the checksum and share the complete storage descriptor, including the block table. Validate each view separately."
)]
pub struct Writer {
    output: Box<dyn Publication>,
    index: crate::wire::Manifest,
    incomplete: bool,
    extensions: crate::Extensions,
}

impl Writer {
    #[spec(
        "Begin an unpublished collection. Validate supplied metadata independently of tensor interpretation."
    )]
    pub fn new(output: Box<dyn Publication>, metadata: Option<Vec<u8>>) -> Result<Self, Error> {
        sketch!("Initialize an empty manifest. Keep physical offsets and validation state private.")
    }

    #[spec(
        "Use only the selected handlers and built-ins. Freeze this choice before writing any entry. Reject late changes."
    )]
    pub fn with_extensions(self, extensions: crate::Extensions) -> Result<Self, Error> {
        sketch!("Bind the writer's layout validators and codecs before accepting input.")
    }

    #[spec(
        "Accept exactly the decoded layout length. Reject invalid booleans, t3 bytes, padding and indices. A chunk never starts a new array. Input chunk boundaries never affect decoded checksums or block boundaries."
    )]
    pub fn stream(&mut self, entry: Entry) -> Result<Box<dyn Stream + '_>, Error> {
        sketch!(
            "Validate shape and placement. Accumulate verification data while encoding. Finalize the entry only on successful close."
        )
    }

    #[spec(
        "A complete decoded read has the same result as streaming those bytes. Detect excess input and short reads."
    )]
    pub fn append(&mut self, entry: Entry, data: &mut dyn Read) -> Result<(), Error> {
        sketch!(
            "Feed the stream through EOF and close it. A failure cannot leave an open entry eligible for publication."
        )
    }

    #[spec(
        "Require exactly the declared planes in recursive order and exact byte counts per plane. Generate zero gaps and check unused high bits and ternary digits."
    )]
    pub fn planes(&mut self, entry: Entry, arrays: &[&[u8]]) -> Result<(), Error> {
        sketch!(
            "Derive the plane ranges from the type and layout and stream each part with its padding."
        )
    }

    #[spec(
        "Link an existing immutable source by ID and declared identity. Reference its physical bytes directly, never a chain of roots."
    )]
    #[ensures(
        "Check the source identity, payload and table bounds. Refuse conflicts or an unavailable generation. References may target an existing container's local payload."
    )]
    pub fn link(
        &mut self,
        id: &str,
        identity: &Shard,
        source: &dyn Source,
        local: Header,
    ) -> Result<(), Error> {
        sketch!(
            "Bind the local entry to this source, validate every alias and record one declaration per ID."
        )
    }

    #[spec(
        "Preserve unknown extension fields, stored bytes, decoded checksum and verification data or decline. Rebase payload and table together. Opaque copying proves no value semantics."
    )]
    pub fn copy_stored(&mut self, source: &Container, name: &str) -> Result<(), Error> {
        sketch!(
            "Copy an indexed entry from its pinned generation without executing an extension or resolving a nested manifest."
        )
    }

    #[spec(
        "Reject incomplete streams. Validate the entire index, zero unused root gaps and emit deterministic CBOR. Equal inputs and identical placement and codec choices produce reproducible output."
    )]
    #[ensures(
        "Publish only after all referenced sources and the root are durable. An interrupted publication leaves a complete old or new generation."
    )]
    pub fn publish(self) -> Result<(), Error> {
        sketch!(
            "Finish tables, seal new shards, check ranges, write the index and footer, seal the root and commit."
        )
    }
}

pub fn finish(writer: Writer) -> Result<(), Error> {
    writer.publish()
}
