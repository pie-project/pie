//! Import-time projections. A foreign entry may have no digest, no direct
//! address, several backing stores or a decoder. It cannot stand in for a v5 header.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};
use ztensor::{Error, Layout, Source};

pub struct Imported {
    sources: Vec<Box<dyn Source>>,
    entries: Vec<Entry>,
    metadata: Vec<Attribute>,
}

/// A source-global field, including embedded JSON or a typed array such as GGUF scores.
pub struct Attribute {
    pub origin: usize,
    pub key: String,
    pub wire_type: String,
    pub bytes: Vec<u8>,
}

pub struct Entry {
    pub name: String,
    pub shape: Vec<u64>,
    pub type_id: String,
    pub layout: Option<Layout>,
    pub decoded_bytes: u64,
    pub origin: usize,
    pub attributes: Option<Vec<u8>>,
}

pub enum Verification {
    Checked,
    NoDigest,
}

#[spec(
    "Interpret foreign formats only at import. The caller selects the format and conversion policy. Preserve logical dimensions, storage order, per-source attributes and any companion resources."
)]
#[ensures(
    "Unsupported readers and decoders fail explicitly. Never run object-supplied code or invent a digest for a projection."
)]
#[ensures(
    "Interpret source names only under the declared source format. Never register them as Pie type names. A verified source name may accompany the canonical term in debug output only. PTQ1_0 has 128 ternary codes and one trailing F16 gain in 28 bytes. Preserve its staged digit order when unpacking to g128_t3_f16_n."
)]
#[ensures(
    "Convert to standard dense arrays or retain an explicitly supported versioned layout. Never relabel source records as dense. Reject an inexact mapping."
)]
pub fn inspect(format: &str, source: Box<dyn Source>) -> Result<Imported, Error> {
    sketch!(
        "Check signatures, lengths and references before projecting SafeTensors, GGUF, NPZ, PyTorch, HDF5, ONNX or an entry set."
    )
}

#[spec(
    "Resolve a legacy source by its original descriptor, including its digest algorithm. The application supplies the lookup policy."
)]
pub trait LegacyResolver {
    fn resolve(
        &self,
        id: &str,
        size: u64,
        algorithm: &str,
        digest: &[u8],
    ) -> Result<Box<dyn Source>, Error>;
}

#[spec(
    "Dispatch by the suffix version before parsing the v4 footer. Check the old index, layouts, digests and explicitly resolved data shards under v4 rules."
)]
#[ensures(
    "Rebuild the v5 index. Translate laid to an explicit permutation or a lossless repack. Preserve named weight tables including tokenizer data. Leave their meaning and config interpretation to the application."
)]
#[ensures(
    "Preserve required stronger distribution checks separately. Never relabel an old digest, old block geometry or a layout-only GGUF type as a standard v5 term."
)]
pub fn inspect_v4(
    root: Box<dyn Source>,
    shards: Box<dyn LegacyResolver>,
) -> Result<Imported, Error> {
    sketch!(
        "Resolve old shard references, translate recognized profiles, and reject unrepresentable values unless an explicit import conversion is supplied."
    )
}

impl Imported {
    #[spec(
        "Expose checked global fields with original types, array order, lengths and source identity. Reject ambiguous duplicates within an origin. The import recipe interprets the values."
    )]
    pub fn metadata(&self) -> &[Attribute] {
        &self.metadata
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    #[spec(
        "Decode exactly the selected entry to a private import destination. Keep source identity through projection. Report missing integrity evidence separately from successful verification."
    )]
    pub fn extract(
        &self,
        name: &str,
        output: &mut dyn std::io::Write,
    ) -> Result<Verification, Error> {
        sketch!(
            "Resolve direct or virtual storage, check any declared digest and propagate a short decode or failed write."
        )
    }
}
