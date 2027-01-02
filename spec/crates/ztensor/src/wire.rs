//! All checksums use XXH3-64 with seed zero and the default secret.
//! Authentication belongs to the distribution system.
use crate::{Error, Header};
use spec_macros::{sketch, spec};
use std::ops::Range;

const EMPTY_XXH3: u64 = 0x2d06_8005_38d3_94c2;
pub const MAGIC: [u8; 8] = *b"\x89ZT2\r\n\x1a\n";

#[spec(
    "Both v4 and v5 put the version sixteen bytes before EOF. Inspect that suffix before interpreting version-specific lengths or flags."
)]
pub fn version(leading: [u8; 8], suffix: [u8; 16]) -> Result<u32, Error> {
    if leading != MAGIC || suffix[8..] != MAGIC {
        return Err(Error::InvalidIndex);
    }
    Ok(u32::from_le_bytes(suffix[..4].try_into().unwrap()))
}

pub struct Footer {
    pub manifest: Range<u64>,
    pub xxh3: u64,
}

impl Footer {
    #[spec(
        "Read the version 16 bytes before EOF. Only v5 with a zero reserved word and both magic values is accepted."
    )]
    #[ensures(
        "The nonempty manifest is at most 1 GiB, directly before the 32-byte footer, and excludes the leading magic."
    )]
    pub fn parse(size: u64, leading: [u8; 8], tail: [u8; 32]) -> Result<Self, Error> {
        let actual = version(leading, tail[16..].try_into().unwrap())?;
        if actual != 5 {
            return Err(Error::Unsupported(format!("ztensor version {actual}")));
        }
        if tail[20..24] != [0; 4] {
            return Err(Error::InvalidIndex);
        }
        let length = u64::from_le_bytes(tail[..8].try_into().unwrap());
        if !(1..=1 << 30).contains(&length) || size < 40 + length {
            return Err(Error::InvalidIndex);
        }
        let end = size - 32;
        Ok(Self {
            manifest: end - length..end,
            xxh3: u64::from_le_bytes(tail[8..16].try_into().unwrap()),
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shard {
    pub size: u64,
    pub xxh3: u64,
}

#[spec(
    "Preserve unique UTF-8 names by exact bytes. Names occupy 1–1024 bytes without NUL. Slashes and dots carry no path semantics.",
    "Optional maps are absent when empty. Metadata is a deterministic CBOR map whose removal cannot affect interpretation."
)]
pub struct Manifest {
    pub tensors: Vec<Header>,
    pub shards: std::collections::BTreeMap<String, Shard>,
    pub metadata: Option<Vec<u8>>,
}

impl Manifest {
    #[spec(
        "Verify length and checksum of the exact manifest bytes first. Accept one deterministic CBOR map under v5 §1 and §5.",
        "Require minimal forms, unique text keys in encoded-byte order and depth at most 32 from zero. Bound lengths by the remaining input before allocation. Reject tags, indefinite items, nonfinite floats, trailing bytes and undeclared fields."
    )]
    #[ensures(
        "Parse every type with Type::parse. Validate every record and source range before success. Enforce the entire shard and versioned ID grammars, including lengths and reserved namespace."
    )]
    pub fn decode(footer: &Footer, bytes: &[u8]) -> Result<Self, Error> {
        sketch!(
            "Read descriptors as data. Check shape, type, layout, encoding and integrity geometry independently before validating storage across names."
        )
    }

    #[spec(
        "Use Type::spelling before emitting canonical v5 CBOR. The empty collection has only its empty tensors map."
    )]
    pub fn encode(&self, manifest_start: u64) -> Result<Vec<u8>, Error> {
        sketch!(
            "Order by encoded keys and preserve unknown descriptors. The writer zeroes unused root gaps and checksums exactly the emitted bytes."
        )
    }

    #[spec(
        "Nonempty stored ranges start at multiples of 256 and have positive decoded length. Empty storage is local at offset zero with the empty checksum and no encoding or blocks.",
        "Payload and table fit one source. Root data starts at 8 and ends at the manifest. Each declared shard starts at zero. Ignore empty intervals.",
        "Permit only exact storage aliases with identical source, range, encoding, decoded checksum and block descriptor. The caller checks each alias's type and layout independently during index validation."
    )]
    #[ensures(
        "Reject undeclared sources, arithmetic overflow, partial overlap and overlap between any payload and table."
    )]
    #[ensures(
        "Check even unused shard IDs. Each is 1–64 ASCII bytes, begins with a letter or digit and continues with letters, digits, dots, underscores or hyphens."
    )]
    pub fn check_ranges(&self, manifest_start: u64) -> Result<(), Error> {
        if manifest_start < 8 {
            return Err(Error::InvalidRange);
        }
        for id in self.shards.keys() {
            if id.len() > 64
                || !id.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            {
                return Err(Error::InvalidName(id.clone()));
            }
        }
        let mut aliases = std::collections::BTreeMap::new();
        let mut occupied = Vec::new();
        for h in &self.tensors {
            h.ty.validate(h.layout.as_ref())?;
            let length = h.decoded_bytes()?;
            if length == 0 {
                if h.stored.start != 0
                    || h.shard.is_some()
                    || h.encoding.is_some()
                    || h.blocks.is_some()
                    || h.xxh3 != EMPTY_XXH3
                {
                    return Err(Error::InvalidIndex);
                }
                continue;
            }
            let source = h.shard.as_deref();
            let bounds = match source {
                None => 8..manifest_start,
                Some(id) => {
                    0..self
                        .shards
                        .get(id)
                        .ok_or_else(|| Error::UnknownShard(id.into()))?
                        .size
                }
            };
            if !h.stored.start.is_multiple_of(256) {
                return Err(Error::InvalidRange);
            }
            if let Some(other) = aliases.insert((source, h.stored.start), h) {
                if h.stored != other.stored
                    || h.encoding != other.encoding
                    || h.xxh3 != other.xxh3
                    || h.blocks != other.blocks
                {
                    return Err(Error::InvalidRange);
                }
                continue;
            }
            let table = h.blocks.as_ref().map(|b| b.table(length)).transpose()?;
            for range in std::iter::once(h.stored.clone()).chain(table) {
                if range.start < bounds.start || range.end > bounds.end {
                    return Err(Error::InvalidRange);
                }
                occupied.push((source, range.start, range.end));
            }
        }
        occupied.sort_unstable();
        if occupied
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].2 > w[1].1)
        {
            return Err(Error::InvalidRange);
        }
        Ok(())
    }
}

#[spec(
    "The collection's declared content is independent of placement, shard IDs, compression, verification tables and optional metadata.",
    "Compare exact names, logical shapes, types, layouts, decoded lengths and decoded checksums. These declarations alone establish neither byte equality nor authorization."
)]
#[derive(Debug, Eq, PartialEq)]
pub struct Content<'a> {
    pub shape: &'a [u64],
    pub ty: &'a crate::Type,
    pub layout: Option<&'a crate::Layout>,
    pub decoded_bytes: u64,
    pub xxh3: u64,
}

impl Manifest {
    #[spec(
        "Return an ordered view of declarations without reading payloads. Duplicate names cannot replace an earlier entry."
    )]
    pub fn content(&self) -> Result<std::collections::BTreeMap<&str, Content<'_>>, Error> {
        let mut result = std::collections::BTreeMap::new();
        for h in &self.tensors {
            h.ty.validate(h.layout.as_ref())?;
            if h.name.is_empty() || h.name.len() > 1024 || h.name.contains('\0') {
                return Err(Error::InvalidName(h.name.clone()));
            }
            let entry = Content {
                shape: &h.shape,
                ty: &h.ty,
                layout: h.layout.as_ref(),
                decoded_bytes: h.decoded_bytes()?,
                xxh3: h.xxh3,
            };
            if result.insert(h.name.as_str(), entry).is_some() {
                return Err(Error::DuplicateName(h.name.clone()));
            }
        }
        Ok(result)
    }
}
